/*
 * codegen.c - onnx_model -> FACE-style C99 emission.
 *
 * Two passes over the (topologically ordered) node list:
 *   1. analyze: static shape inference for every tensor, op validation,
 *      scratch-buffer assignment, used-weight marking.
 *   2. emit: write <model>.h / <model>.c per docs/CODEGEN.md.
 *
 * Both passes share the per-op parameter extraction helpers (cg_op_*) so the
 * shapes used for sizing buffers are exactly the shapes used in the loops.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

#include "codegen.h"

#define CG_TOOL_VERSION "0.1.0"
#define CG_MAX_VALUES  (2 * ONNX2C99_MAX_TENSORS)
#define CG_EXPR_MAX    512

/* ---- value registry -------------------------------------------------- */

typedef enum {
    VK_INPUT,   /* graph input: run() parameter input_<i>  */
    VK_OUTPUT,  /* graph output: run() parameter output_<i> */
    VK_WEIGHT,  /* initializer: static const float <m>_w<i>[] */
    VK_SCRATCH  /* intermediate: static float <m>_buf<i>[] */
} cg_val_kind;

typedef struct {
    char        name[ONNX2C99_MAX_NAME];
    cg_val_kind kind;
    int         index;   /* index within its kind */
    int         ndim;
    int64_t     dims[ONNX2C99_MAX_DIMS];
    int         used;    /* referenced as a node input */
} cg_value;

typedef struct {
    const onnx_model      *model;
    const codegen_options *opts;
    char                   uprefix[ONNX2C99_MAX_NAME]; /* uppercase model name */
    cg_value               values[CG_MAX_VALUES];
    int                    n_values;
    int                    n_scratch;
    int                    output_written[ONNX2C99_MAX_GRAPH_IO];
    int                    input_used[ONNX2C99_MAX_GRAPH_IO];
} cg_ctx;

static int64_t cg_flat_size(const int64_t *dims, int ndim)
{
    int64_t n = 1;
    int i;
    for (i = 0; i < ndim; i++) {
        n *= dims[i];
    }
    return n;
}

static void cg_shape_str(const int64_t *dims, int ndim, char *buf, size_t buf_size)
{
    size_t off = 0;
    int i;
    off += (size_t)snprintf(buf + off, buf_size - off, "[");
    for (i = 0; i < ndim && off < buf_size; i++) {
        off += (size_t)snprintf(buf + off, buf_size - off, "%s%lld",
                                i ? ", " : "", (long long)dims[i]);
    }
    if (off < buf_size) {
        snprintf(buf + off, buf_size - off, "]");
    }
}

static cg_value *cg_find(cg_ctx *ctx, const char *name)
{
    int i;
    for (i = 0; i < ctx->n_values; i++) {
        if (strcmp(ctx->values[i].name, name) == 0) {
            return &ctx->values[i];
        }
    }
    return NULL;
}

static cg_value *cg_add(cg_ctx *ctx, const char *name, const int64_t *dims, int ndim,
                        cg_val_kind kind, int index, char *errbuf, size_t errbuf_size)
{
    cg_value *v;
    int i;

    if (ctx->n_values >= CG_MAX_VALUES) {
        snprintf(errbuf, errbuf_size, "too many tensors (max %d)", CG_MAX_VALUES);
        return NULL;
    }
    for (i = 0; i < ndim; i++) {
        if (dims[i] <= 0 || dims[i] > 0x7FFFFFFF) {
            snprintf(errbuf, errbuf_size, "tensor '%s': invalid/non-static dim %lld",
                     name, (long long)dims[i]);
            return NULL;
        }
    }
    if (cg_flat_size(dims, ndim) > 0x7FFFFFFF) {
        snprintf(errbuf, errbuf_size, "tensor '%s': too large", name);
        return NULL;
    }

    v = &ctx->values[ctx->n_values++];
    memset(v, 0, sizeof(*v));
    snprintf(v->name, sizeof(v->name), "%s", name);
    v->kind = kind;
    v->index = index;
    v->ndim = ndim;
    for (i = 0; i < ndim; i++) {
        v->dims[i] = dims[i];
    }
    return v;
}

/* C expression naming the storage of a value. */
static void cg_expr(const cg_ctx *ctx, const cg_value *v, char *buf, size_t buf_size)
{
    switch (v->kind) {
    case VK_INPUT:
        snprintf(buf, buf_size, "input_%d", v->index);
        break;
    case VK_OUTPUT:
        snprintf(buf, buf_size, "output_%d", v->index);
        break;
    case VK_WEIGHT:
        snprintf(buf, buf_size, "%s_w%d", ctx->opts->model_name, v->index);
        break;
    default:
        snprintf(buf, buf_size, "%s_buf%d", ctx->opts->model_name, v->index);
        break;
    }
}

/* Looks up node input `idx` and marks it used. NULL + errbuf on failure. */
static cg_value *cg_in(cg_ctx *ctx, const onnx_node *node, int idx,
                       char *errbuf, size_t errbuf_size)
{
    cg_value *v;
    if (idx >= node->n_inputs || node->inputs[idx][0] == '\0') {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): missing input %d",
                 node->name, node->op_type, idx);
        return NULL;
    }
    v = cg_find(ctx, node->inputs[idx]);
    if (v == NULL) {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): unknown input tensor '%s'",
                 node->name, node->op_type, node->inputs[idx]);
        return NULL;
    }
    v->used = 1;
    if (v->kind == VK_INPUT && v->index < ONNX2C99_MAX_GRAPH_IO) {
        ctx->input_used[v->index] = 1;
    }
    return v;
}

static int cg_has_input(const onnx_node *node, int idx)
{
    return idx < node->n_inputs && node->inputs[idx][0] != '\0';
}

/* Registers a node's single output with the inferred shape. If the name is a
 * graph output it binds to the output parameter, checking the declared shape
 * (when that shape is fully static). */
static cg_value *cg_register_output(cg_ctx *ctx, const onnx_node *node,
                                    const int64_t *dims, int ndim,
                                    char *errbuf, size_t errbuf_size)
{
    const char *name;
    int i;

    if (node->n_outputs < 1 || node->outputs[0][0] == '\0') {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): no output", node->name,
                 node->op_type);
        return NULL;
    }
    if (node->n_outputs > 1) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (%s): multiple outputs are not supported",
                 node->name, node->op_type);
        return NULL;
    }
    name = node->outputs[0];

    for (i = 0; i < ctx->model->n_outputs; i++) {
        if (strcmp(ctx->model->outputs[i].name, name) == 0) {
            const onnx_tensor *decl = &ctx->model->outputs[i];
            int all_static = 1;
            int j;
            for (j = 0; j < decl->ndim; j++) {
                if (decl->dims[j] <= 0) {
                    all_static = 0;
                }
            }
            if (all_static && decl->ndim > 0 &&
                cg_flat_size(decl->dims, decl->ndim) != cg_flat_size(dims, ndim)) {
                snprintf(errbuf, errbuf_size,
                         "graph output '%s': inferred size %lld does not match "
                         "declared size %lld",
                         name, (long long)cg_flat_size(dims, ndim),
                         (long long)cg_flat_size(decl->dims, decl->ndim));
                return NULL;
            }
            ctx->output_written[i] = 1;
            return cg_add(ctx, name, dims, ndim, VK_OUTPUT, i, errbuf, errbuf_size);
        }
    }

    return cg_add(ctx, name, dims, ndim, VK_SCRATCH, ctx->n_scratch++,
                  errbuf, errbuf_size);
}

/* ---- attribute helpers ------------------------------------------------ */

static int64_t attr_i(const onnx_node *n, const char *name, int64_t dflt)
{
    const onnx_attr *a = onnx_node_find_attr(n, name);
    return (a != NULL && a->type == ONNX_ATTR_INT) ? a->i : dflt;
}

static float attr_f(const onnx_node *n, const char *name, float dflt)
{
    const onnx_attr *a = onnx_node_find_attr(n, name);
    return (a != NULL && a->type == ONNX_ATTR_FLOAT) ? a->f : dflt;
}

/* Fills out[count] from an ints attribute, or with `dflt` when absent.
 * Fails when the attribute is present with the wrong element count. */
static int attr_ints(const onnx_node *n, const char *name, int count, int64_t dflt,
                     int64_t *out, char *errbuf, size_t errbuf_size)
{
    const onnx_attr *a = onnx_node_find_attr(n, name);
    int i;
    if (a == NULL) {
        for (i = 0; i < count; i++) {
            out[i] = dflt;
        }
        return 0;
    }
    if (a->type != ONNX_ATTR_INTS || a->n_ints != count) {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): attribute '%s' must have %d ints",
                 n->name, n->op_type, name, count);
        return 1;
    }
    for (i = 0; i < count; i++) {
        out[i] = a->ints[i];
    }
    return 0;
}

/* Rejects auto_pad values other than NOTSET. */
static int check_auto_pad(const onnx_node *n, char *errbuf, size_t errbuf_size)
{
    const onnx_attr *a = onnx_node_find_attr(n, "auto_pad");
    if (a != NULL && a->type == ONNX_ATTR_STRING && strcmp(a->s, "NOTSET") != 0) {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): auto_pad '%s' not supported "
                 "(explicit pads only)", n->name, n->op_type, a->s);
        return 1;
    }
    return 0;
}

/* Formats a float as a C literal that round-trips fp32, e.g. 1.50000000e+00f */
static void cg_float_lit(float v, char *buf, size_t buf_size)
{
    snprintf(buf, buf_size, "%.8ef", (double)v);
}

/* ---- per-op parameter extraction -------------------------------------- */

typedef struct {
    cg_value *a, *b, *c;                /* c NULL when absent */
    int M, K, N;
    int transA, transB;
    float alpha, beta;
    int64_t c_row_stride, c_col_stride; /* element strides into C */
} gemm_params;

static int cg_op_gemm(cg_ctx *ctx, const onnx_node *node, gemm_params *p,
                      char *errbuf, size_t errbuf_size)
{
    memset(p, 0, sizeof(*p));
    p->a = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->a == NULL) {
        return 1;
    }
    p->b = cg_in(ctx, node, 1, errbuf, errbuf_size);
    if (p->b == NULL) {
        return 1;
    }
    if (p->a->ndim != 2 || p->b->ndim != 2) {
        snprintf(errbuf, errbuf_size, "node '%s' (Gemm): A and B must be 2-D",
                 node->name);
        return 1;
    }
    p->transA = (int)attr_i(node, "transA", 0);
    p->transB = (int)attr_i(node, "transB", 0);
    p->alpha = attr_f(node, "alpha", 1.0f);
    p->beta = attr_f(node, "beta", 1.0f);

    p->M = (int)(p->transA ? p->a->dims[1] : p->a->dims[0]);
    p->K = (int)(p->transA ? p->a->dims[0] : p->a->dims[1]);
    p->N = (int)(p->transB ? p->b->dims[0] : p->b->dims[1]);
    if ((p->transB ? p->b->dims[1] : p->b->dims[0]) != p->K) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (Gemm): inner dimensions do not match", node->name);
        return 1;
    }

    if (cg_has_input(node, 2)) {
        int64_t cM, cN;
        p->c = cg_in(ctx, node, 2, errbuf, errbuf_size);
        if (p->c == NULL) {
            return 1;
        }
        if (p->c->ndim > 2) {
            snprintf(errbuf, errbuf_size,
                     "node '%s' (Gemm): C must have rank <= 2", node->name);
            return 1;
        }
        cN = p->c->ndim >= 1 ? p->c->dims[p->c->ndim - 1] : 1;
        cM = p->c->ndim >= 2 ? p->c->dims[p->c->ndim - 2] : 1;
        if ((cN != 1 && cN != p->N) || (cM != 1 && cM != p->M)) {
            snprintf(errbuf, errbuf_size,
                     "node '%s' (Gemm): C shape does not broadcast to output",
                     node->name);
            return 1;
        }
        p->c_col_stride = (cN == 1) ? 0 : 1;
        p->c_row_stride = (cM == 1) ? 0 : cN;
    }
    return 0;
}

typedef struct {
    cg_value *a, *b;
    int M, K, N;
} matmul_params;

static int cg_op_matmul(cg_ctx *ctx, const onnx_node *node, matmul_params *p,
                        char *errbuf, size_t errbuf_size)
{
    memset(p, 0, sizeof(*p));
    p->a = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->a == NULL) {
        return 1;
    }
    p->b = cg_in(ctx, node, 1, errbuf, errbuf_size);
    if (p->b == NULL) {
        return 1;
    }
    if (p->a->ndim != 2 || p->b->ndim != 2) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (MatMul): only 2-D x 2-D is supported", node->name);
        return 1;
    }
    if (p->a->dims[1] != p->b->dims[0]) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (MatMul): inner dimensions do not match", node->name);
        return 1;
    }
    p->M = (int)p->a->dims[0];
    p->K = (int)p->a->dims[1];
    p->N = (int)p->b->dims[1];
    return 0;
}

typedef struct {
    cg_value *a, *b;
    int ndim;
    int64_t odims[ONNX2C99_MAX_DIMS];
    int64_t astride[ONNX2C99_MAX_DIMS];
    int64_t bstride[ONNX2C99_MAX_DIMS];
} add_params;

static int cg_op_add(cg_ctx *ctx, const onnx_node *node, add_params *p,
                     char *errbuf, size_t errbuf_size)
{
    int i;
    int64_t arow[ONNX2C99_MAX_DIMS], brow[ONNX2C99_MAX_DIMS];

    memset(p, 0, sizeof(*p));
    p->a = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->a == NULL) {
        return 1;
    }
    p->b = cg_in(ctx, node, 1, errbuf, errbuf_size);
    if (p->b == NULL) {
        return 1;
    }

    p->ndim = p->a->ndim > p->b->ndim ? p->a->ndim : p->b->ndim;
    if (p->ndim == 0) {
        p->ndim = 1; /* scalar + scalar: one element */
        p->odims[0] = 1;
        p->astride[0] = 0;
        p->bstride[0] = 0;
        return 0;
    }

    /* Right-align both shapes against the output rank (numpy rules). */
    for (i = 0; i < p->ndim; i++) {
        int ai = i - (p->ndim - p->a->ndim);
        int bi = i - (p->ndim - p->b->ndim);
        int64_t ad = ai >= 0 ? p->a->dims[ai] : 1;
        int64_t bd = bi >= 0 ? p->b->dims[bi] : 1;
        if (ad != bd && ad != 1 && bd != 1) {
            snprintf(errbuf, errbuf_size,
                     "node '%s' (Add): shapes do not broadcast", node->name);
            return 1;
        }
        p->odims[i] = ad > bd ? ad : bd;
        arow[i] = ad;
        brow[i] = bd;
    }

    /* Row-major element strides; stride 0 on broadcast dimensions. */
    {
        int64_t as = 1, bs = 1;
        for (i = p->ndim - 1; i >= 0; i--) {
            p->astride[i] = (arow[i] == 1) ? 0 : as;
            p->bstride[i] = (brow[i] == 1) ? 0 : bs;
            as *= arow[i];
            bs *= brow[i];
        }
    }
    return 0;
}

typedef struct {
    cg_value *x;
    int64_t rows, cols; /* rows = prod(dims[:axis]), cols = prod(dims[axis:]) */
} flatten_params;

static int cg_op_flatten(cg_ctx *ctx, const onnx_node *node, flatten_params *p,
                         char *errbuf, size_t errbuf_size)
{
    int64_t axis;
    int i;

    memset(p, 0, sizeof(*p));
    p->x = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->x == NULL) {
        return 1;
    }
    axis = attr_i(node, "axis", 1);
    if (axis < 0) {
        axis += p->x->ndim;
    }
    if (axis < 0 || axis > p->x->ndim) {
        snprintf(errbuf, errbuf_size, "node '%s' (Flatten): axis out of range",
                 node->name);
        return 1;
    }
    p->rows = 1;
    p->cols = 1;
    for (i = 0; i < p->x->ndim; i++) {
        if (i < axis) {
            p->rows *= p->x->dims[i];
        } else {
            p->cols *= p->x->dims[i];
        }
    }
    return 0;
}

typedef struct {
    cg_value *x;
    int rows, cols; /* softmax over the last axis: cols */
} softmax_params;

static int cg_op_softmax(cg_ctx *ctx, const onnx_node *node, softmax_params *p,
                         char *errbuf, size_t errbuf_size)
{
    int64_t axis, dflt;

    memset(p, 0, sizeof(*p));
    p->x = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->x == NULL) {
        return 1;
    }
    if (p->x->ndim < 1) {
        snprintf(errbuf, errbuf_size, "node '%s' (Softmax): input must have rank >= 1",
                 node->name);
        return 1;
    }
    dflt = ctx->model->opset >= 13 ? -1 : 1;
    axis = attr_i(node, "axis", dflt);
    if (axis < 0) {
        axis += p->x->ndim;
    }
    if (axis != p->x->ndim - 1) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (Softmax): only the last axis is supported", node->name);
        return 1;
    }
    p->cols = (int)p->x->dims[p->x->ndim - 1];
    p->rows = (int)(cg_flat_size(p->x->dims, p->x->ndim) / p->cols);
    return 0;
}

typedef struct {
    cg_value *x, *w, *bias; /* bias NULL when absent */
    int N, C, H, W;         /* input */
    int M, KH, KW;          /* filters */
    int SH, SW, PT, PL, PB, PR, DH, DW;
    int OH, OW;
} conv_params;

static int cg_op_conv(cg_ctx *ctx, const onnx_node *node, conv_params *p,
                      char *errbuf, size_t errbuf_size)
{
    int64_t strides[2], pads[4], dilations[2];
    int64_t group;

    memset(p, 0, sizeof(*p));
    p->x = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->x == NULL) {
        return 1;
    }
    p->w = cg_in(ctx, node, 1, errbuf, errbuf_size);
    if (p->w == NULL) {
        return 1;
    }
    if (p->x->ndim != 4 || p->w->ndim != 4) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (Conv): only 2-D convolution (4-D tensors) is supported",
                 node->name);
        return 1;
    }
    group = attr_i(node, "group", 1);
    if (group != 1) {
        snprintf(errbuf, errbuf_size, "node '%s' (Conv): group=%lld not supported "
                 "(groups=1 only)", node->name, (long long)group);
        return 1;
    }
    if (check_auto_pad(node, errbuf, errbuf_size)) {
        return 1;
    }
    if (attr_ints(node, "strides", 2, 1, strides, errbuf, errbuf_size) ||
        attr_ints(node, "pads", 4, 0, pads, errbuf, errbuf_size) ||
        attr_ints(node, "dilations", 2, 1, dilations, errbuf, errbuf_size)) {
        return 1;
    }

    p->N = (int)p->x->dims[0];
    p->C = (int)p->x->dims[1];
    p->H = (int)p->x->dims[2];
    p->W = (int)p->x->dims[3];
    p->M = (int)p->w->dims[0];
    p->KH = (int)p->w->dims[2];
    p->KW = (int)p->w->dims[3];
    if (p->w->dims[1] != p->C) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (Conv): weight channel count %lld does not match input "
                 "channels %d", node->name, (long long)p->w->dims[1], p->C);
        return 1;
    }
    {
        const onnx_attr *ks = onnx_node_find_attr(node, "kernel_shape");
        if (ks != NULL && ks->type == ONNX_ATTR_INTS &&
            (ks->n_ints != 2 || ks->ints[0] != p->KH || ks->ints[1] != p->KW)) {
            snprintf(errbuf, errbuf_size,
                     "node '%s' (Conv): kernel_shape does not match weight tensor",
                     node->name);
            return 1;
        }
    }

    p->SH = (int)strides[0];
    p->SW = (int)strides[1];
    p->PT = (int)pads[0];
    p->PL = (int)pads[1];
    p->PB = (int)pads[2];
    p->PR = (int)pads[3];
    p->DH = (int)dilations[0];
    p->DW = (int)dilations[1];

    p->OH = (p->H + p->PT + p->PB - ((p->KH - 1) * p->DH + 1)) / p->SH + 1;
    p->OW = (p->W + p->PL + p->PR - ((p->KW - 1) * p->DW + 1)) / p->SW + 1;
    if (p->OH <= 0 || p->OW <= 0) {
        snprintf(errbuf, errbuf_size, "node '%s' (Conv): non-positive output size",
                 node->name);
        return 1;
    }

    if (cg_has_input(node, 2)) {
        p->bias = cg_in(ctx, node, 2, errbuf, errbuf_size);
        if (p->bias == NULL) {
            return 1;
        }
        if (cg_flat_size(p->bias->dims, p->bias->ndim) != p->M) {
            snprintf(errbuf, errbuf_size,
                     "node '%s' (Conv): bias size does not match filter count",
                     node->name);
            return 1;
        }
    }
    return 0;
}

typedef struct {
    cg_value *x;
    int N, C, H, W;
    int KH, KW, SH, SW, PT, PL, PB, PR, DH, DW;
    int OH, OW;
} pool_params;

static int cg_op_maxpool(cg_ctx *ctx, const onnx_node *node, pool_params *p,
                         char *errbuf, size_t errbuf_size)
{
    int64_t kernel[2], strides[2], pads[4], dilations[2];

    memset(p, 0, sizeof(*p));
    p->x = cg_in(ctx, node, 0, errbuf, errbuf_size);
    if (p->x == NULL) {
        return 1;
    }
    if (p->x->ndim != 4) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (MaxPool): only 2-D pooling (4-D tensors) is supported",
                 node->name);
        return 1;
    }
    if (node->n_outputs > 1) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (MaxPool): Indices output not supported", node->name);
        return 1;
    }
    if (check_auto_pad(node, errbuf, errbuf_size)) {
        return 1;
    }
    if (onnx_node_find_attr(node, "kernel_shape") == NULL) {
        snprintf(errbuf, errbuf_size,
                 "node '%s' (MaxPool): kernel_shape attribute is required", node->name);
        return 1;
    }
    if (attr_ints(node, "kernel_shape", 2, 1, kernel, errbuf, errbuf_size) ||
        attr_ints(node, "strides", 2, 1, strides, errbuf, errbuf_size) ||
        attr_ints(node, "pads", 4, 0, pads, errbuf, errbuf_size) ||
        attr_ints(node, "dilations", 2, 1, dilations, errbuf, errbuf_size)) {
        return 1;
    }
    if (attr_i(node, "ceil_mode", 0) != 0) {
        snprintf(errbuf, errbuf_size, "node '%s' (MaxPool): ceil_mode not supported",
                 node->name);
        return 1;
    }

    p->N = (int)p->x->dims[0];
    p->C = (int)p->x->dims[1];
    p->H = (int)p->x->dims[2];
    p->W = (int)p->x->dims[3];
    p->KH = (int)kernel[0];
    p->KW = (int)kernel[1];
    p->SH = (int)strides[0];
    p->SW = (int)strides[1];
    p->PT = (int)pads[0];
    p->PL = (int)pads[1];
    p->PB = (int)pads[2];
    p->PR = (int)pads[3];
    p->DH = (int)dilations[0];
    p->DW = (int)dilations[1];

    p->OH = (p->H + p->PT + p->PB - ((p->KH - 1) * p->DH + 1)) / p->SH + 1;
    p->OW = (p->W + p->PL + p->PR - ((p->KW - 1) * p->DW + 1)) / p->SW + 1;
    if (p->OH <= 0 || p->OW <= 0) {
        snprintf(errbuf, errbuf_size, "node '%s' (MaxPool): non-positive output size",
                 node->name);
        return 1;
    }
    return 0;
}

/* ---- emission helpers -------------------------------------------------- */

/* Builds an index expression like "i0 * 240 + i1 * 16 + i3" from per-axis
 * element strides; yields "0" when every stride is zero. */
static void cg_index_expr(const int64_t *strides, int ndim, char *buf, size_t buf_size)
{
    size_t off = 0;
    int i, first = 1;

    buf[0] = '\0';
    for (i = 0; i < ndim; i++) {
        if (strides[i] == 0) {
            continue;
        }
        if (strides[i] == 1) {
            off += (size_t)snprintf(buf + off, buf_size - off, "%si%d",
                                    first ? "" : " + ", i);
        } else {
            off += (size_t)snprintf(buf + off, buf_size - off, "%si%d * %lld",
                                    first ? "" : " + ", i, (long long)strides[i]);
        }
        first = 0;
        if (off >= buf_size) {
            return;
        }
    }
    if (first) {
        snprintf(buf, buf_size, "0");
    }
}

static void cg_banner(FILE *f, const cg_ctx *ctx, const char *path, int is_header)
{
    char datebuf[32];
    time_t now = time(NULL);
    struct tm *tmv = localtime(&now);
    const char *base = path;
    const char *p;

    for (p = path; *p != '\0'; p++) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    if (tmv == NULL || strftime(datebuf, sizeof(datebuf), "%Y-%m-%d", tmv) == 0) {
        snprintf(datebuf, sizeof(datebuf), "unknown");
    }

    fprintf(f,
            "/*\n"
            " * %s - generated FACE-style C99 inference %s.\n"
            " *\n"
            " * Tool         : onnx2c99 %s\n"
            " * Source model : %s\n"
            " * Opset        : %lld\n"
            " * Generated    : %s\n"
            " *\n"
            " * DO NOT EDIT - regenerate with onnx2c99 instead.\n"
            " */\n",
            base, is_header ? "header" : "source",
            CG_TOOL_VERSION, ctx->opts->source_model_file,
            (long long)ctx->model->opset, datebuf);
}

/* Emits the <model>_run signature (no trailing ';' or newline). Falls back
 * to one parameter per line when a single line would exceed 100 columns. */
static void cg_signature(FILE *f, const cg_ctx *ctx)
{
    const onnx_model *m = ctx->model;
    char line[1024];
    size_t off = 0;
    int i;

    off += (size_t)snprintf(line + off, sizeof(line) - off, "void %s_run(",
                            ctx->opts->model_name);
    for (i = 0; i < m->n_inputs && off < sizeof(line); i++) {
        off += (size_t)snprintf(line + off, sizeof(line) - off,
                                "%sconst float *restrict input_%d",
                                i ? ", " : "", i);
    }
    for (i = 0; i < m->n_outputs && off < sizeof(line); i++) {
        off += (size_t)snprintf(line + off, sizeof(line) - off,
                                ", float *restrict output_%d", i);
    }
    off += (size_t)snprintf(line + off, sizeof(line) - off, ")");

    if (off < 100) {
        fprintf(f, "%s", line);
        return;
    }

    /* Long form: one parameter per line, aligned under the open paren. */
    {
        int indent = (int)strlen(ctx->opts->model_name) + 10;
        int n = 0;
        fprintf(f, "void %s_run(", ctx->opts->model_name);
        for (i = 0; i < m->n_inputs; i++, n++) {
            fprintf(f, "%s%*sconst float *restrict input_%d",
                    n ? ",\n" : "", n ? indent : 0, "", i);
        }
        for (i = 0; i < m->n_outputs; i++, n++) {
            fprintf(f, "%s%*sfloat *restrict output_%d",
                    n ? ",\n" : "", n ? indent : 0, "", i);
        }
        fprintf(f, ")");
    }
}

/* ---- per-op code emission ---------------------------------------------- */

static void cg_emit_gemm(cg_ctx *ctx, const gemm_params *p, const cg_value *out,
                         FILE *f)
{
    char ea[CG_EXPR_MAX], eb[CG_EXPR_MAX], ec[CG_EXPR_MAX], eo[CG_EXPR_MAX];
    char a_idx[64], b_idx[64], lit[32];

    cg_expr(ctx, p->a, ea, sizeof(ea));
    cg_expr(ctx, p->b, eb, sizeof(eb));
    cg_expr(ctx, out, eo, sizeof(eo));

    if (p->transA) {
        snprintf(a_idx, sizeof(a_idx), "k * %d + i", p->M);
    } else {
        snprintf(a_idx, sizeof(a_idx), "i * %d + k", p->K);
    }
    if (p->transB) {
        snprintf(b_idx, sizeof(b_idx), "j * %d + k", p->K);
    } else {
        snprintf(b_idx, sizeof(b_idx), "k * %d + j", p->N);
    }

    fprintf(f, "    {\n");
    fprintf(f, "        for (int i = 0; i < %d; i++) {\n", p->M);
    fprintf(f, "            for (int j = 0; j < %d; j++) {\n", p->N);
    fprintf(f, "                float acc = 0.0f;\n");
    fprintf(f, "                for (int k = 0; k < %d; k++) {\n", p->K);
    fprintf(f, "                    acc += %s[%s] * %s[%s];\n", ea, a_idx, eb, b_idx);
    fprintf(f, "                }\n");

    if (p->alpha != 1.0f) {
        cg_float_lit(p->alpha, lit, sizeof(lit));
        fprintf(f, "                acc *= %s;\n", lit);
    }
    if (p->c != NULL && p->beta != 0.0f) {
        char c_idx[64];
        size_t w = 0;
        cg_expr(ctx, p->c, ec, sizeof(ec));
        c_idx[0] = '\0';
        if (p->c_row_stride != 0) {
            w += (size_t)snprintf(c_idx + w, sizeof(c_idx) - w, "i * %lld",
                                  (long long)p->c_row_stride);
        }
        if (p->c_col_stride != 0) {
            w += (size_t)snprintf(c_idx + w, sizeof(c_idx) - w, "%sj",
                                  w ? " + " : "");
        }
        if (w == 0) {
            snprintf(c_idx, sizeof(c_idx), "0");
        }
        if (p->beta != 1.0f) {
            cg_float_lit(p->beta, lit, sizeof(lit));
            fprintf(f, "                acc += %s * %s[%s];\n", lit, ec, c_idx);
        } else {
            fprintf(f, "                acc += %s[%s];\n", ec, c_idx);
        }
    }
    fprintf(f, "                %s[i * %d + j] = acc;\n", eo, p->N);
    fprintf(f, "            }\n");
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

static void cg_emit_matmul(cg_ctx *ctx, const matmul_params *p, const cg_value *out,
                           FILE *f)
{
    char ea[CG_EXPR_MAX], eb[CG_EXPR_MAX], eo[CG_EXPR_MAX];

    cg_expr(ctx, p->a, ea, sizeof(ea));
    cg_expr(ctx, p->b, eb, sizeof(eb));
    cg_expr(ctx, out, eo, sizeof(eo));

    fprintf(f, "    {\n");
    fprintf(f, "        for (int i = 0; i < %d; i++) {\n", p->M);
    fprintf(f, "            for (int j = 0; j < %d; j++) {\n", p->N);
    fprintf(f, "                float acc = 0.0f;\n");
    fprintf(f, "                for (int k = 0; k < %d; k++) {\n", p->K);
    fprintf(f, "                    acc += %s[i * %d + k] * %s[k * %d + j];\n",
            ea, p->K, eb, p->N);
    fprintf(f, "                }\n");
    fprintf(f, "                %s[i * %d + j] = acc;\n", eo, p->N);
    fprintf(f, "            }\n");
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

static void cg_emit_add(cg_ctx *ctx, const add_params *p, const cg_value *out, FILE *f)
{
    char ea[CG_EXPR_MAX], eb[CG_EXPR_MAX], eo[CG_EXPR_MAX];
    char ia[128], ib[128], io[128];
    int64_t ostride[ONNX2C99_MAX_DIMS] = {0};
    int d;

    cg_expr(ctx, p->a, ea, sizeof(ea));
    cg_expr(ctx, p->b, eb, sizeof(eb));
    cg_expr(ctx, out, eo, sizeof(eo));

    {
        int64_t s = 1;
        for (d = p->ndim - 1; d >= 0; d--) {
            ostride[d] = (p->odims[d] == 1) ? 0 : s;
            s *= p->odims[d];
        }
    }
    cg_index_expr(p->astride, p->ndim, ia, sizeof(ia));
    cg_index_expr(p->bstride, p->ndim, ib, sizeof(ib));
    cg_index_expr(ostride, p->ndim, io, sizeof(io));

    fprintf(f, "    {\n");
    for (d = 0; d < p->ndim; d++) {
        fprintf(f, "%*sfor (int i%d = 0; i%d < %lld; i%d++) {\n",
                8 + 4 * d, "", d, d, (long long)p->odims[d], d);
    }
    fprintf(f, "%*s%s[%s] = %s[%s] + %s[%s];\n",
            8 + 4 * p->ndim, "", eo, io, ea, ia, eb, ib);
    for (d = p->ndim - 1; d >= 0; d--) {
        fprintf(f, "%*s}\n", 8 + 4 * d, "");
    }
    fprintf(f, "    }\n");
}

static void cg_emit_copy(cg_ctx *ctx, const cg_value *in, const cg_value *out,
                         int64_t count, FILE *f)
{
    char ei[CG_EXPR_MAX], eo[CG_EXPR_MAX];

    cg_expr(ctx, in, ei, sizeof(ei));
    cg_expr(ctx, out, eo, sizeof(eo));
    fprintf(f, "    {\n");
    fprintf(f, "        for (int i = 0; i < %lld; i++) {\n", (long long)count);
    fprintf(f, "            %s[i] = %s[i];\n", eo, ei);
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

static void cg_emit_relu(cg_ctx *ctx, const cg_value *in, const cg_value *out, FILE *f)
{
    char ei[CG_EXPR_MAX], eo[CG_EXPR_MAX];
    long long count = (long long)cg_flat_size(in->dims, in->ndim);

    cg_expr(ctx, in, ei, sizeof(ei));
    cg_expr(ctx, out, eo, sizeof(eo));
    fprintf(f, "    {\n");
    fprintf(f, "        for (int i = 0; i < %lld; i++) {\n", count);
    fprintf(f, "            %s[i] = fmaxf(%s[i], 0.0f);\n", eo, ei);
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

static void cg_emit_softmax(cg_ctx *ctx, const softmax_params *p, const cg_value *out,
                            FILE *f)
{
    char ei[CG_EXPR_MAX], eo[CG_EXPR_MAX];

    cg_expr(ctx, p->x, ei, sizeof(ei));
    cg_expr(ctx, out, eo, sizeof(eo));
    fprintf(f, "    {\n");
    fprintf(f, "        for (int i = 0; i < %d; i++) {\n", p->rows);
    fprintf(f, "            float maxv = %s[i * %d];\n", ei, p->cols);
    fprintf(f, "            float sum = 0.0f;\n");
    fprintf(f, "            for (int j = 1; j < %d; j++) {\n", p->cols);
    fprintf(f, "                if (%s[i * %d + j] > maxv) {\n", ei, p->cols);
    fprintf(f, "                    maxv = %s[i * %d + j];\n", ei, p->cols);
    fprintf(f, "                }\n");
    fprintf(f, "            }\n");
    fprintf(f, "            for (int j = 0; j < %d; j++) {\n", p->cols);
    fprintf(f, "                %s[i * %d + j] = expf(%s[i * %d + j] - maxv);\n",
            eo, p->cols, ei, p->cols);
    fprintf(f, "                sum += %s[i * %d + j];\n", eo, p->cols);
    fprintf(f, "            }\n");
    fprintf(f, "            for (int j = 0; j < %d; j++) {\n", p->cols);
    fprintf(f, "                %s[i * %d + j] /= sum;\n", eo, p->cols);
    fprintf(f, "            }\n");
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

static void cg_emit_conv(cg_ctx *ctx, const conv_params *p, const cg_value *out, FILE *f)
{
    char ex[CG_EXPR_MAX], ew[CG_EXPR_MAX], eb[CG_EXPR_MAX], eo[CG_EXPR_MAX];
    const int in_chw = p->C * p->H * p->W;
    const int in_hw = p->H * p->W;
    const int w_ckk = p->C * p->KH * p->KW;
    const int w_kk = p->KH * p->KW;
    const int out_mhw = p->M * p->OH * p->OW;
    const int out_hw = p->OH * p->OW;

    cg_expr(ctx, p->x, ex, sizeof(ex));
    cg_expr(ctx, p->w, ew, sizeof(ew));
    cg_expr(ctx, out, eo, sizeof(eo));
    if (p->bias != NULL) {
        cg_expr(ctx, p->bias, eb, sizeof(eb));
    }

    fprintf(f, "    {\n");
    fprintf(f, "        for (int n = 0; n < %d; n++) {\n", p->N);
    fprintf(f, "        for (int m = 0; m < %d; m++) {\n", p->M);
    fprintf(f, "            for (int oy = 0; oy < %d; oy++) {\n", p->OH);
    fprintf(f, "            for (int ox = 0; ox < %d; ox++) {\n", p->OW);
    if (p->bias != NULL) {
        fprintf(f, "                float acc = %s[m];\n", eb);
    } else {
        fprintf(f, "                float acc = 0.0f;\n");
    }
    fprintf(f, "                for (int c = 0; c < %d; c++) {\n", p->C);
    fprintf(f, "                for (int ky = 0; ky < %d; ky++) {\n", p->KH);
    if (p->DH == 1) {
        fprintf(f, "                    const int iy = oy * %d - %d + ky;\n",
                p->SH, p->PT);
    } else {
        fprintf(f, "                    const int iy = oy * %d - %d + ky * %d;\n",
                p->SH, p->PT, p->DH);
    }
    fprintf(f, "                    if (iy >= 0 && iy < %d) {\n", p->H);
    fprintf(f, "                        for (int kx = 0; kx < %d; kx++) {\n", p->KW);
    if (p->DW == 1) {
        fprintf(f, "                            const int ix = ox * %d - %d + kx;\n",
                p->SW, p->PL);
    } else {
        fprintf(f,
                "                            const int ix = ox * %d - %d + kx * %d;\n",
                p->SW, p->PL, p->DW);
    }
    fprintf(f, "                            if (ix >= 0 && ix < %d) {\n", p->W);
    fprintf(f, "                                acc += %s[n * %d + c * %d"
               " + iy * %d + ix]\n", ex, in_chw, in_hw, p->W);
    fprintf(f, "                                    * %s[m * %d + c * %d"
               " + ky * %d + kx];\n", ew, w_ckk, w_kk, p->KW);
    fprintf(f, "                            }\n");
    fprintf(f, "                        }\n");
    fprintf(f, "                    }\n");
    fprintf(f, "                }\n");
    fprintf(f, "                }\n");
    fprintf(f, "                %s[n * %d + m * %d + oy * %d + ox] = acc;\n",
            eo, out_mhw, out_hw, p->OW);
    fprintf(f, "            }\n");
    fprintf(f, "            }\n");
    fprintf(f, "        }\n");
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

static void cg_emit_maxpool(cg_ctx *ctx, const pool_params *p, const cg_value *out,
                            FILE *f)
{
    char ex[CG_EXPR_MAX], eo[CG_EXPR_MAX];
    const int in_chw = p->C * p->H * p->W;
    const int in_hw = p->H * p->W;
    const int out_chw = p->C * p->OH * p->OW;
    const int out_hw = p->OH * p->OW;

    cg_expr(ctx, p->x, ex, sizeof(ex));
    cg_expr(ctx, out, eo, sizeof(eo));

    fprintf(f, "    {\n");
    fprintf(f, "        for (int n = 0; n < %d; n++) {\n", p->N);
    fprintf(f, "        for (int c = 0; c < %d; c++) {\n", p->C);
    fprintf(f, "            for (int oy = 0; oy < %d; oy++) {\n", p->OH);
    fprintf(f, "            for (int ox = 0; ox < %d; ox++) {\n", p->OW);
    fprintf(f, "                float best = -HUGE_VALF;\n");
    fprintf(f, "                for (int ky = 0; ky < %d; ky++) {\n", p->KH);
    if (p->DH == 1) {
        fprintf(f, "                    const int iy = oy * %d - %d + ky;\n",
                p->SH, p->PT);
    } else {
        fprintf(f, "                    const int iy = oy * %d - %d + ky * %d;\n",
                p->SH, p->PT, p->DH);
    }
    fprintf(f, "                    if (iy >= 0 && iy < %d) {\n", p->H);
    fprintf(f, "                        for (int kx = 0; kx < %d; kx++) {\n", p->KW);
    if (p->DW == 1) {
        fprintf(f, "                            const int ix = ox * %d - %d + kx;\n",
                p->SW, p->PL);
    } else {
        fprintf(f,
                "                            const int ix = ox * %d - %d + kx * %d;\n",
                p->SW, p->PL, p->DW);
    }
    fprintf(f, "                            if (ix >= 0 && ix < %d) {\n", p->W);
    fprintf(f, "                                const float v =\n");
    fprintf(f, "                                    %s[n * %d + c * %d"
               " + iy * %d + ix];\n", ex, in_chw, in_hw, p->W);
    fprintf(f, "                                if (v > best) {\n");
    fprintf(f, "                                    best = v;\n");
    fprintf(f, "                                }\n");
    fprintf(f, "                            }\n");
    fprintf(f, "                        }\n");
    fprintf(f, "                    }\n");
    fprintf(f, "                }\n");
    fprintf(f, "                %s[n * %d + c * %d + oy * %d + ox] = best;\n",
            eo, out_chw, out_hw, p->OW);
    fprintf(f, "            }\n");
    fprintf(f, "            }\n");
    fprintf(f, "        }\n");
    fprintf(f, "        }\n");
    fprintf(f, "    }\n");
}

/* ---- op dispatch --------------------------------------------------------
 * mode: f == NULL -> analyze (register the node's output shape);
 *       f != NULL -> emit code for the node into the run() body.
 */
static int cg_node(cg_ctx *ctx, const onnx_node *node, FILE *f,
                   char *errbuf, size_t errbuf_size)
{
    const char *op = node->op_type;
    int64_t odims[ONNX2C99_MAX_DIMS];
    int ondim = 0;

    if (f != NULL && node->n_outputs > 0) {
        char in_shape[128] = "?";
        char out_shape[128] = "?";
        const cg_value *iv = node->n_inputs > 0 ? cg_find(ctx, node->inputs[0]) : NULL;
        const cg_value *ov = cg_find(ctx, node->outputs[0]);
        if (iv != NULL) {
            cg_shape_str(iv->dims, iv->ndim, in_shape, sizeof(in_shape));
        }
        if (ov != NULL) {
            cg_shape_str(ov->dims, ov->ndim, out_shape, sizeof(out_shape));
        }
        fprintf(f, "\n    /* %s '%s': %s -> %s */\n", op, node->name, in_shape,
                out_shape);
    }

    if (strcmp(op, "Gemm") == 0) {
        gemm_params p;
        if (cg_op_gemm(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        odims[0] = p.M;
        odims[1] = p.N;
        ondim = 2;
        if (f == NULL) {
            return cg_register_output(ctx, node, odims, ondim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_gemm(ctx, &p, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    if (strcmp(op, "MatMul") == 0) {
        matmul_params p;
        if (cg_op_matmul(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        odims[0] = p.M;
        odims[1] = p.N;
        ondim = 2;
        if (f == NULL) {
            return cg_register_output(ctx, node, odims, ondim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_matmul(ctx, &p, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    if (strcmp(op, "Add") == 0) {
        add_params p;
        int d;
        if (cg_op_add(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        for (d = 0; d < p.ndim; d++) {
            odims[d] = p.odims[d];
        }
        ondim = p.ndim;
        if (f == NULL) {
            return cg_register_output(ctx, node, odims, ondim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_add(ctx, &p, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    if (strcmp(op, "Relu") == 0) {
        cg_value *x = cg_in(ctx, node, 0, errbuf, errbuf_size);
        if (x == NULL) {
            return 1;
        }
        if (f == NULL) {
            return cg_register_output(ctx, node, x->dims, x->ndim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_relu(ctx, x, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    if (strcmp(op, "Flatten") == 0) {
        flatten_params p;
        if (cg_op_flatten(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        odims[0] = p.rows;
        odims[1] = p.cols;
        ondim = 2;
        if (f == NULL) {
            return cg_register_output(ctx, node, odims, ondim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_copy(ctx, p.x, cg_find(ctx, node->outputs[0]),
                     p.rows * p.cols, f);
        return 0;
    }

    if (strcmp(op, "Softmax") == 0) {
        softmax_params p;
        if (cg_op_softmax(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        if (f == NULL) {
            return cg_register_output(ctx, node, p.x->dims, p.x->ndim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_softmax(ctx, &p, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    if (strcmp(op, "Conv") == 0) {
        conv_params p;
        if (cg_op_conv(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        odims[0] = p.N;
        odims[1] = p.M;
        odims[2] = p.OH;
        odims[3] = p.OW;
        ondim = 4;
        if (f == NULL) {
            return cg_register_output(ctx, node, odims, ondim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_conv(ctx, &p, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    if (strcmp(op, "MaxPool") == 0) {
        pool_params p;
        if (cg_op_maxpool(ctx, node, &p, errbuf, errbuf_size)) {
            return 1;
        }
        odims[0] = p.N;
        odims[1] = p.C;
        odims[2] = p.OH;
        odims[3] = p.OW;
        ondim = 4;
        if (f == NULL) {
            return cg_register_output(ctx, node, odims, ondim, errbuf,
                                      errbuf_size) == NULL;
        }
        cg_emit_maxpool(ctx, &p, cg_find(ctx, node->outputs[0]), f);
        return 0;
    }

    snprintf(errbuf, errbuf_size, "unsupported op '%s' (node '%s')", op, node->name);
    return 1;
}

/* ---- file emission ------------------------------------------------------ */

static int cg_emit_header(cg_ctx *ctx, char *errbuf, size_t errbuf_size)
{
    const onnx_model *m = ctx->model;
    FILE *f = fopen(ctx->opts->header_path, "wb");
    char shape[128];
    int i, j;

    if (f == NULL) {
        snprintf(errbuf, errbuf_size, "cannot open '%s' for writing",
                 ctx->opts->header_path);
        return 1;
    }

    cg_banner(f, ctx, ctx->opts->header_path, 1);
    fprintf(f,
            "/*\n"
            " * NOT REENTRANT: %s_run() uses internal static scratch buffers and\n"
            " * must not be called concurrently from multiple threads.\n"
            " */\n",
            ctx->opts->model_name);
    fprintf(f, "#ifndef %s_H\n#define %s_H\n\n", ctx->uprefix, ctx->uprefix);

    for (i = 0; i < m->n_inputs; i++) {
        const cg_value *v = cg_find(ctx, m->inputs[i].name);
        cg_shape_str(v->dims, v->ndim, shape, sizeof(shape));
        fprintf(f, "/* Input %d: '%s' shape %s */\n", i, m->inputs[i].name, shape);
        fprintf(f, "#define %s_INPUT_%d_SIZE (%lld)\n", ctx->uprefix, i,
                (long long)cg_flat_size(v->dims, v->ndim));
        for (j = 0; j < v->ndim; j++) {
            fprintf(f, "#define %s_INPUT_%d_DIM_%d (%lld)\n", ctx->uprefix, i, j,
                    (long long)v->dims[j]);
        }
        fprintf(f, "\n");
    }

    for (i = 0; i < m->n_outputs; i++) {
        const cg_value *v = cg_find(ctx, m->outputs[i].name);
        cg_shape_str(v->dims, v->ndim, shape, sizeof(shape));
        fprintf(f, "/* Output %d: '%s' shape %s */\n", i, m->outputs[i].name, shape);
        fprintf(f, "#define %s_OUTPUT_%d_SIZE (%lld)\n", ctx->uprefix, i,
                (long long)cg_flat_size(v->dims, v->ndim));
        for (j = 0; j < v->ndim; j++) {
            fprintf(f, "#define %s_OUTPUT_%d_DIM_%d (%lld)\n", ctx->uprefix, i, j,
                    (long long)v->dims[j]);
        }
        fprintf(f, "\n");
    }

    fprintf(f,
            "/*\n"
            " * Runs one inference pass. All buffers are caller-allocated, flat\n"
            " * row-major (NCHW for 4-D tensors). Inputs and outputs must not alias.\n"
            " */\n");
    cg_signature(f, ctx);
    fprintf(f, ";\n\n#endif /* %s_H */\n", ctx->uprefix);

    if (ferror(f)) {
        fclose(f);
        snprintf(errbuf, errbuf_size, "write error on '%s'", ctx->opts->header_path);
        return 1;
    }
    fclose(f);
    return 0;
}

static const char *cg_basename(const char *path)
{
    const char *b = path;
    const char *p;
    for (p = path; *p != '\0'; p++) {
        if (*p == '/' || *p == '\\') {
            b = p + 1;
        }
    }
    return b;
}

static int cg_emit_source(cg_ctx *ctx, char *errbuf, size_t errbuf_size)
{
    const onnx_model *m = ctx->model;
    FILE *f = fopen(ctx->opts->source_path, "wb");
    char shape[128];
    int i;

    if (f == NULL) {
        snprintf(errbuf, errbuf_size, "cannot open '%s' for writing",
                 ctx->opts->source_path);
        return 1;
    }

    cg_banner(f, ctx, ctx->opts->source_path, 0);
    fprintf(f, "#include \"%s\"\n\n#include <math.h>\n\n",
            cg_basename(ctx->opts->header_path));

    /* Weights (only the ones the graph actually uses; an unreferenced array
     * would trip -Werror=unused-const-variable in strict builds). */
    for (i = 0; i < m->n_initializers; i++) {
        const onnx_tensor *t = &m->initializers[i];
        const cg_value *v = cg_find(ctx, t->name);
        int64_t count;
        int64_t k;

        if (v == NULL || !v->used) {
            continue;
        }
        count = cg_flat_size(v->dims, v->ndim);
        cg_shape_str(v->dims, v->ndim, shape, sizeof(shape));
        fprintf(f, "/* Weight '%s' shape %s (%lld floats) */\n", t->name, shape,
                (long long)count);
        fprintf(f, "static const float %s_w%d[%lld] = {\n", ctx->opts->model_name,
                v->index, (long long)count);
        for (k = 0; k < count; k++) {
            char lit[32];
            cg_float_lit(t->data[k], lit, sizeof(lit));
            if (k % 4 == 0) {
                fprintf(f, "    ");
            }
            fprintf(f, "%s%s", lit, k + 1 < count ? "," : "");
            fprintf(f, (k % 4 == 3 || k + 1 == count) ? "\n" : " ");
        }
        fprintf(f, "};\n\n");
    }

    /* Scratch buffers for intermediate activations (rule 6: static storage,
     * internal linkage; this is what makes <model>_run non-reentrant). */
    for (i = 0; i < ctx->n_values; i++) {
        const cg_value *v = &ctx->values[i];
        if (v->kind != VK_SCRATCH) {
            continue;
        }
        cg_shape_str(v->dims, v->ndim, shape, sizeof(shape));
        fprintf(f, "/* Scratch '%s' shape %s */\n", v->name, shape);
        fprintf(f, "static float %s_buf%d[%lld];\n\n", ctx->opts->model_name,
                v->index, (long long)cg_flat_size(v->dims, v->ndim));
    }

    /* Public entry point. */
    fprintf(f,
            "/*\n"
            " * %s_run - one inference pass over the '%s' graph (%d node%s).\n",
            ctx->opts->model_name, m->graph_name[0] ? m->graph_name : "model",
            m->n_nodes, m->n_nodes == 1 ? "" : "s");
    for (i = 0; i < m->n_inputs; i++) {
        const cg_value *v = cg_find(ctx, m->inputs[i].name);
        cg_shape_str(v->dims, v->ndim, shape, sizeof(shape));
        fprintf(f, " * input_%d : %s\n", i, shape);
    }
    for (i = 0; i < m->n_outputs; i++) {
        const cg_value *v = cg_find(ctx, m->outputs[i].name);
        cg_shape_str(v->dims, v->ndim, shape, sizeof(shape));
        fprintf(f, " * output_%d: %s\n", i, shape);
    }
    fprintf(f, " * Not reentrant (static scratch buffers).\n */\n");
    cg_signature(f, ctx);
    fprintf(f, "\n{\n");

    for (i = 0; i < m->n_inputs; i++) {
        if (!ctx->input_used[i]) {
            fprintf(f, "    (void)input_%d; /* unused by this graph */\n", i);
        }
    }

    for (i = 0; i < m->n_nodes; i++) {
        if (cg_node(ctx, &m->nodes[i], f, errbuf, errbuf_size)) {
            fclose(f);
            return 1;
        }
    }

    fprintf(f, "}\n");

    if (ferror(f)) {
        fclose(f);
        snprintf(errbuf, errbuf_size, "write error on '%s'", ctx->opts->source_path);
        return 1;
    }
    fclose(f);
    return 0;
}

/* ---- entry point --------------------------------------------------------- */

int codegen_emit(const onnx_model *model, const codegen_options *opts,
                 char *errbuf, size_t errbuf_size)
{
    cg_ctx *ctx;
    int i, rc = 1;

    if (errbuf != NULL && errbuf_size > 0) {
        errbuf[0] = '\0';
    }
    if (model->n_nodes == 0) {
        snprintf(errbuf, errbuf_size, "model has no nodes");
        return 1;
    }
    if (model->n_inputs == 0 || model->n_outputs == 0) {
        snprintf(errbuf, errbuf_size, "model must have at least one runtime input "
                 "and one output");
        return 1;
    }

    ctx = (cg_ctx *)calloc(1, sizeof(*ctx));
    if (ctx == NULL) {
        snprintf(errbuf, errbuf_size, "out of memory");
        return 1;
    }
    ctx->model = model;
    ctx->opts = opts;
    for (i = 0; opts->model_name[i] != '\0' &&
                i + 1 < (int)sizeof(ctx->uprefix); i++) {
        ctx->uprefix[i] = (char)toupper((unsigned char)opts->model_name[i]);
    }
    ctx->uprefix[i] = '\0';

    /* Register weights. */
    for (i = 0; i < model->n_initializers; i++) {
        const onnx_tensor *t = &model->initializers[i];
        if (cg_add(ctx, t->name, t->dims, t->ndim, VK_WEIGHT, i,
                   errbuf, errbuf_size) == NULL) {
            goto done;
        }
    }

    /* Register runtime inputs; a dynamic leading (batch) dim becomes 1. */
    for (i = 0; i < model->n_inputs; i++) {
        const onnx_tensor *t = &model->inputs[i];
        int64_t dims[ONNX2C99_MAX_DIMS];
        int j;
        for (j = 0; j < t->ndim; j++) {
            dims[j] = t->dims[j];
            if (dims[j] <= 0) {
                if (j == 0) {
                    dims[j] = 1; /* dynamic batch -> 1 */
                } else {
                    snprintf(errbuf, errbuf_size,
                             "input '%s': dynamic dimension %d is not supported",
                             t->name, j);
                    goto done;
                }
            }
        }
        if (cg_add(ctx, t->name, dims, t->ndim, VK_INPUT, i,
                   errbuf, errbuf_size) == NULL) {
            goto done;
        }
    }

    /* Pass 1: shape inference / validation. */
    for (i = 0; i < model->n_nodes; i++) {
        if (cg_node(ctx, &model->nodes[i], NULL, errbuf, errbuf_size)) {
            goto done;
        }
    }
    for (i = 0; i < model->n_outputs; i++) {
        if (!ctx->output_written[i]) {
            snprintf(errbuf, errbuf_size, "graph output '%s' is not produced by "
                     "any node", model->outputs[i].name);
            goto done;
        }
    }

    /* Pass 2: emit files. */
    if (cg_emit_header(ctx, errbuf, errbuf_size)) {
        goto done;
    }
    if (cg_emit_source(ctx, errbuf, errbuf_size)) {
        goto done;
    }
    rc = 0;

done:
    free(ctx);
    return rc;
}
