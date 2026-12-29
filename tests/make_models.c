/*
 * make_models.c - builds the test ONNX models + reference IO values, in C.
 *
 * Usage: make_models <output_dir>
 *
 * Emits into <output_dir>:
 *   mlp.onnx     Flatten -> Gemm -> Relu -> Gemm -> Softmax  (in 1x1x4x4, out 1x3)
 *   mlp_io.txt   flat input values one per line, a blank line, then the
 *                expected flat output values (computed here in plain C).
 *   conv.onnx    Conv -> Relu -> MaxPool -> Flatten -> MatMul -> Add
 *                (in 1x1x8x8, out 1x5)
 *   conv_io.txt  same format as mlp_io.txt.
 *
 * The models are serialized with the protobuf-c generated code (the same
 * onnx.pb-c.c the converter parses with), so this doubles as a pack/unpack
 * round-trip test. Weights come from a fixed-seed LCG, so the fixtures are
 * deterministic. W1/W2/Wc/Wm/Bc/Bm use raw_data; B1/B2 use float_data, so
 * both TensorProto payload forms are exercised.
 *
 * The reference outputs are computed by straightforward handwritten float
 * loops - an implementation independent of the *emitted* code, though not of
 * the operator definitions themselves.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnx.pb-c.h"

/* ---- deterministic pseudo-random weights ------------------------------ */

static uint32_t g_rng;

/* Uniform in [-scale, scale). */
static float frand(float scale)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return scale * (2.0f * ((float)(g_rng >> 8) / 16777216.0f) - 1.0f);
}

static void fill(float *dst, size_t n, float scale)
{
    size_t i;
    for (i = 0; i < n; i++) {
        dst[i] = frand(scale);
    }
}

/* ---- protobuf construction helpers ------------------------------------ */

#define DTYPE_FLOAT 1

/* raw_data bytes for every raw-encoded weight of the model being built.
 * ONNX defines raw_data as little-endian, so values are encoded byte-wise
 * (host byte order independent) into this pool. */
static uint8_t g_raw_pool[16384];
static size_t g_raw_used;

static uint8_t *encode_le_floats(const float *data, size_t count)
{
    uint8_t *out = g_raw_pool + g_raw_used;
    size_t i;

    if (count * 4 > sizeof(g_raw_pool) - g_raw_used) {
        fprintf(stderr, "make_models: raw_data pool exhausted\n");
        exit(1);
    }
    for (i = 0; i < count; i++) {
        uint32_t u;
        memcpy(&u, &data[i], sizeof(u));
        out[4 * i + 0] = (uint8_t)(u & 0xFFu);
        out[4 * i + 1] = (uint8_t)((u >> 8) & 0xFFu);
        out[4 * i + 2] = (uint8_t)((u >> 16) & 0xFFu);
        out[4 * i + 3] = (uint8_t)((u >> 24) & 0xFFu);
    }
    g_raw_used += count * 4;
    return out;
}

static void set_weight_raw(Onnx__TensorProto *t, char *name, int64_t *dims,
                           size_t ndim, float *data, size_t count)
{
    onnx__tensor_proto__init(t);
    t->name = name;
    t->n_dims = ndim;
    t->dims = dims;
    t->data_type = DTYPE_FLOAT;
    t->raw_data.len = count * 4;
    t->raw_data.data = encode_le_floats(data, count);
}

static void set_weight_floats(Onnx__TensorProto *t, char *name, int64_t *dims,
                              size_t ndim, float *data, size_t count)
{
    onnx__tensor_proto__init(t);
    t->name = name;
    t->n_dims = ndim;
    t->dims = dims;
    t->data_type = DTYPE_FLOAT;
    t->n_float_data = count;
    t->float_data = data;
}

/* A ValueInfoProto and every sub-message it needs, in one bundle. */
typedef struct {
    Onnx__ValueInfoProto vi;
    Onnx__TypeProto ty;
    Onnx__TypeProto__Tensor tt;
    Onnx__TensorShapeProto shape;
    Onnx__TensorShapeProto__Dimension dim[8];
    Onnx__TensorShapeProto__Dimension *dimp[8];
} value_info_box;

static void set_value_info(value_info_box *b, char *name, const int64_t *dims,
                           size_t ndim)
{
    size_t i;

    onnx__value_info_proto__init(&b->vi);
    onnx__type_proto__init(&b->ty);
    onnx__type_proto__tensor__init(&b->tt);
    onnx__tensor_shape_proto__init(&b->shape);
    for (i = 0; i < ndim; i++) {
        onnx__tensor_shape_proto__dimension__init(&b->dim[i]);
        b->dim[i].value_case = ONNX__TENSOR_SHAPE_PROTO__DIMENSION__VALUE_DIM_VALUE;
        b->dim[i].dim_value = dims[i];
        b->dimp[i] = &b->dim[i];
    }
    b->shape.n_dim = ndim;
    b->shape.dim = b->dimp;
    b->tt.elem_type = DTYPE_FLOAT;
    b->tt.shape = &b->shape;
    b->ty.value_case = ONNX__TYPE_PROTO__VALUE_TENSOR_TYPE;
    b->ty.tensor_type = &b->tt;
    b->vi.name = name;
    b->vi.type = &b->ty;
}

static void set_attr_int(Onnx__AttributeProto *a, char *name, int64_t v)
{
    onnx__attribute_proto__init(a);
    a->name = name;
    a->type = ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__INT;
    a->i = v;
}

static void set_attr_ints(Onnx__AttributeProto *a, char *name, int64_t *v,
                          size_t n)
{
    onnx__attribute_proto__init(a);
    a->name = name;
    a->type = ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__INTS;
    a->n_ints = n;
    a->ints = v;
}

static void set_node(Onnx__NodeProto *n, char *op_type, char **inputs,
                     size_t n_inputs, char **outputs, size_t n_outputs,
                     Onnx__AttributeProto **attrs, size_t n_attrs)
{
    onnx__node_proto__init(n);
    n->op_type = op_type;
    n->name = op_type; /* unique enough for these tiny graphs */
    n->n_input = n_inputs;
    n->input = inputs;
    n->n_output = n_outputs;
    n->output = outputs;
    n->n_attribute = n_attrs;
    n->attribute = attrs;
}

static int write_model(const char *dir, const char *file, Onnx__GraphProto *g)
{
    Onnx__ModelProto m;
    Onnx__OperatorSetIdProto opset;
    Onnx__OperatorSetIdProto *opsets[1];
    char path[1024];
    uint8_t *buf;
    size_t size;
    FILE *f;

    onnx__model_proto__init(&m);
    onnx__operator_set_id_proto__init(&opset);
    opset.domain = "";
    opset.version = 13;
    opsets[0] = &opset;
    m.ir_version = 8;
    m.producer_name = "onnx2c99-tests";
    m.n_opset_import = 1;
    m.opset_import = opsets;
    m.graph = g;

    size = onnx__model_proto__get_packed_size(&m);
    buf = (uint8_t *)malloc(size);
    if (buf == NULL) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    onnx__model_proto__pack(&m, buf);

    snprintf(path, sizeof(path), "%s/%s", dir, file);
    f = fopen(path, "wb");
    if (f == NULL || fwrite(buf, 1, size, f) != size) {
        fprintf(stderr, "cannot write '%s'\n", path);
        if (f != NULL) {
            fclose(f);
        }
        free(buf);
        return 1;
    }
    fclose(f);
    free(buf);
    printf("wrote %s (%u bytes)\n", path, (unsigned)size);
    return 0;
}

/* Writes flat inputs, a blank line, then flat expected outputs. */
static int write_io(const char *dir, const char *file, const float *x,
                    size_t nx, const float *y, size_t ny)
{
    char path[1024];
    FILE *f;
    size_t i;

    snprintf(path, sizeof(path), "%s/%s", dir, file);
    f = fopen(path, "w");
    if (f == NULL) {
        fprintf(stderr, "cannot write '%s'\n", path);
        return 1;
    }
    for (i = 0; i < nx; i++) {
        fprintf(f, "%.9e\n", (double)x[i]);
    }
    fprintf(f, "\n");
    for (i = 0; i < ny; i++) {
        fprintf(f, "%.9e\n", (double)y[i]);
    }
    fclose(f);
    printf("wrote %s\n", path);
    return 0;
}

/* ---- MLP: Flatten -> Gemm -> Relu -> Gemm -> Softmax ------------------- */

static int make_mlp(const char *dir)
{
    static float w1[8 * 16], b1[8], w2[3 * 8], b2[3], x[16];
    float fc1[8], fc2[3], y[3];
    float maxv, sum;
    int j, k;

    /* Weights, then the input, from one fixed-seed stream. */
    g_rng = 42;
    fill(w1, 8 * 16, 0.5f);
    fill(b1, 8, 0.1f);
    fill(w2, 3 * 8, 0.5f);
    fill(b2, 3, 0.1f);
    fill(x, 16, 1.0f);

    /* Reference: Gemm(transB=1) twice, Relu between, Softmax last axis. */
    for (j = 0; j < 8; j++) {
        float acc = b1[j];
        for (k = 0; k < 16; k++) {
            acc += x[k] * w1[j * 16 + k];
        }
        fc1[j] = fmaxf(acc, 0.0f);
    }
    for (j = 0; j < 3; j++) {
        float acc = b2[j];
        for (k = 0; k < 8; k++) {
            acc += fc1[k] * w2[j * 8 + k];
        }
        fc2[j] = acc;
    }
    maxv = fc2[0];
    for (j = 1; j < 3; j++) {
        if (fc2[j] > maxv) {
            maxv = fc2[j];
        }
    }
    sum = 0.0f;
    for (j = 0; j < 3; j++) {
        y[j] = expf(fc2[j] - maxv);
        sum += y[j];
    }
    for (j = 0; j < 3; j++) {
        y[j] /= sum;
    }

    {
        static int64_t d_w1[] = {8, 16}, d_b1[] = {8}, d_w2[] = {3, 8}, d_b2[] = {3};
        static int64_t d_x[] = {1, 1, 4, 4}, d_y[] = {1, 3};
        Onnx__TensorProto tw1, tb1, tw2, tb2;
        Onnx__TensorProto *inits[4];
        value_info_box vx, vy;
        Onnx__ValueInfoProto *gin[1], *gout[1];
        Onnx__AttributeProto a_flat, a_gemm1, a_gemm2, a_soft;
        Onnx__AttributeProto *at_flat[1], *at_gemm1[1], *at_gemm2[1], *at_soft[1];
        Onnx__NodeProto n_flat, n_fc1, n_relu, n_fc2, n_soft;
        Onnx__NodeProto *nodes[5];
        Onnx__GraphProto g;

        set_weight_raw(&tw1, "W1", d_w1, 2, w1, 8 * 16);
        set_weight_floats(&tb1, "B1", d_b1, 1, b1, 8);
        set_weight_raw(&tw2, "W2", d_w2, 2, w2, 3 * 8);
        set_weight_floats(&tb2, "B2", d_b2, 1, b2, 3);
        inits[0] = &tw1; inits[1] = &tb1; inits[2] = &tw2; inits[3] = &tb2;

        set_value_info(&vx, "x", d_x, 4);
        set_value_info(&vy, "y", d_y, 2);
        gin[0] = &vx.vi;
        gout[0] = &vy.vi;

        set_attr_int(&a_flat, "axis", 1);
        at_flat[0] = &a_flat;
        set_attr_int(&a_gemm1, "transB", 1);
        at_gemm1[0] = &a_gemm1;
        set_attr_int(&a_gemm2, "transB", 1);
        at_gemm2[0] = &a_gemm2;
        set_attr_int(&a_soft, "axis", -1);
        at_soft[0] = &a_soft;

        {
            static char *i_flat[] = {"x"},              o_flat[] = "flat";
            static char *i_fc1[]  = {"flat", "W1", "B1"}, o_fc1[]  = "fc1";
            static char *i_relu[] = {"fc1"},             o_relu[] = "act1";
            static char *i_fc2[]  = {"act1", "W2", "B2"}, o_fc2[]  = "fc2";
            static char *i_soft[] = {"fc2"},             o_soft[] = "y";
            static char *o_flat_l[] = {o_flat}, *o_fc1_l[] = {o_fc1};
            static char *o_relu_l[] = {o_relu}, *o_fc2_l[] = {o_fc2};
            static char *o_soft_l[] = {o_soft};

            set_node(&n_flat, "Flatten", i_flat, 1, o_flat_l, 1, at_flat, 1);
            set_node(&n_fc1, "Gemm", i_fc1, 3, o_fc1_l, 1, at_gemm1, 1);
            set_node(&n_relu, "Relu", i_relu, 1, o_relu_l, 1, NULL, 0);
            set_node(&n_fc2, "Gemm", i_fc2, 3, o_fc2_l, 1, at_gemm2, 1);
            set_node(&n_soft, "Softmax", i_soft, 1, o_soft_l, 1, at_soft, 1);
        }
        nodes[0] = &n_flat; nodes[1] = &n_fc1; nodes[2] = &n_relu;
        nodes[3] = &n_fc2; nodes[4] = &n_soft;

        onnx__graph_proto__init(&g);
        g.name = "mlp";
        g.n_node = 5;
        g.node = nodes;
        g.n_initializer = 4;
        g.initializer = inits;
        g.n_input = 1;
        g.input = gin;
        g.n_output = 1;
        g.output = gout;

        if (write_model(dir, "mlp.onnx", &g)) {
            return 1;
        }
    }

    return write_io(dir, "mlp_io.txt", x, 16, y, 3);
}

/* ---- ConvNet: Conv -> Relu -> MaxPool -> Flatten -> MatMul -> Add ------ */

static int make_conv(const char *dir)
{
    static float wc[4 * 1 * 3 * 3], bc[4], wm[64 * 5], bm[5], x[64];
    static float conv[4 * 8 * 8], pool[4 * 4 * 4];
    float y[5];
    int m, oy, ox, ky, kx, j, k;

    g_rng = 7;
    fill(wc, 4 * 1 * 3 * 3, 0.5f);
    fill(bc, 4, 0.1f);
    fill(wm, 64 * 5, 0.3f);
    fill(bm, 5, 0.1f);
    fill(x, 64, 1.0f);

    /* Conv 3x3, pads 1, stride 1: (1,1,8,8) -> (1,4,8,8). */
    for (m = 0; m < 4; m++) {
        for (oy = 0; oy < 8; oy++) {
            for (ox = 0; ox < 8; ox++) {
                float acc = bc[m];
                for (ky = 0; ky < 3; ky++) {
                    for (kx = 0; kx < 3; kx++) {
                        int iy = oy + ky - 1;
                        int ix = ox + kx - 1;
                        if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                            acc += x[iy * 8 + ix] * wc[(m * 9) + ky * 3 + kx];
                        }
                    }
                }
                /* Relu fused into the reference here. */
                conv[m * 64 + oy * 8 + ox] = fmaxf(acc, 0.0f);
            }
        }
    }
    /* MaxPool 2x2 stride 2: (1,4,8,8) -> (1,4,4,4). */
    for (m = 0; m < 4; m++) {
        for (oy = 0; oy < 4; oy++) {
            for (ox = 0; ox < 4; ox++) {
                float best = conv[m * 64 + (2 * oy) * 8 + 2 * ox];
                for (ky = 0; ky < 2; ky++) {
                    for (kx = 0; kx < 2; kx++) {
                        float v = conv[m * 64 + (2 * oy + ky) * 8 + (2 * ox + kx)];
                        if (v > best) {
                            best = v;
                        }
                    }
                }
                pool[m * 16 + oy * 4 + ox] = best;
            }
        }
    }
    /* Flatten (64) -> MatMul with (64,5) -> Add bias (5). */
    for (j = 0; j < 5; j++) {
        float acc = 0.0f;
        for (k = 0; k < 64; k++) {
            acc += pool[k] * wm[k * 5 + j];
        }
        y[j] = acc + bm[j];
    }

    {
        static int64_t d_wc[] = {4, 1, 3, 3}, d_bc[] = {4};
        static int64_t d_wm[] = {64, 5}, d_bm[] = {5};
        static int64_t d_x[] = {1, 1, 8, 8}, d_y[] = {1, 5};
        static int64_t kshape[] = {3, 3}, cpads[] = {1, 1, 1, 1};
        static int64_t cstrides[] = {1, 1}, cdil[] = {1, 1};
        static int64_t pshape[] = {2, 2}, pstrides[] = {2, 2};
        Onnx__TensorProto twc, tbc, twm, tbm;
        Onnx__TensorProto *inits[4];
        value_info_box vx, vy;
        Onnx__ValueInfoProto *gin[1], *gout[1];
        Onnx__AttributeProto a_ck, a_cp, a_cs, a_cd, a_pk, a_ps, a_flat;
        Onnx__AttributeProto *at_conv[4], *at_pool[2], *at_flat[1];
        Onnx__NodeProto n_conv, n_relu, n_pool, n_flat, n_mm, n_add;
        Onnx__NodeProto *nodes[6];
        Onnx__GraphProto g;

        set_weight_raw(&twc, "Wc", d_wc, 4, wc, 4 * 9);
        set_weight_raw(&tbc, "Bc", d_bc, 1, bc, 4);
        set_weight_raw(&twm, "Wm", d_wm, 2, wm, 64 * 5);
        set_weight_raw(&tbm, "Bm", d_bm, 1, bm, 5);
        inits[0] = &twc; inits[1] = &tbc; inits[2] = &twm; inits[3] = &tbm;

        set_value_info(&vx, "x", d_x, 4);
        set_value_info(&vy, "y", d_y, 2);
        gin[0] = &vx.vi;
        gout[0] = &vy.vi;

        set_attr_ints(&a_ck, "kernel_shape", kshape, 2);
        set_attr_ints(&a_cp, "pads", cpads, 4);
        set_attr_ints(&a_cs, "strides", cstrides, 2);
        set_attr_ints(&a_cd, "dilations", cdil, 2);
        at_conv[0] = &a_ck; at_conv[1] = &a_cp;
        at_conv[2] = &a_cs; at_conv[3] = &a_cd;
        set_attr_ints(&a_pk, "kernel_shape", pshape, 2);
        set_attr_ints(&a_ps, "strides", pstrides, 2);
        at_pool[0] = &a_pk; at_pool[1] = &a_ps;
        set_attr_int(&a_flat, "axis", 1);
        at_flat[0] = &a_flat;

        {
            static char *i_conv[] = {"x", "Wc", "Bc"}, o_conv[] = "conv";
            static char *i_relu[] = {"conv"},          o_relu[] = "act";
            static char *i_pool[] = {"act"},           o_pool[] = "pool";
            static char *i_flat[] = {"pool"},          o_flat[] = "flat";
            static char *i_mm[]   = {"flat", "Wm"},    o_mm[]   = "mm";
            static char *i_add[]  = {"mm", "Bm"},      o_add[]  = "y";
            static char *o_conv_l[] = {o_conv}, *o_relu_l[] = {o_relu};
            static char *o_pool_l[] = {o_pool}, *o_flat_l[] = {o_flat};
            static char *o_mm_l[] = {o_mm}, *o_add_l[] = {o_add};

            set_node(&n_conv, "Conv", i_conv, 3, o_conv_l, 1, at_conv, 4);
            set_node(&n_relu, "Relu", i_relu, 1, o_relu_l, 1, NULL, 0);
            set_node(&n_pool, "MaxPool", i_pool, 1, o_pool_l, 1, at_pool, 2);
            set_node(&n_flat, "Flatten", i_flat, 1, o_flat_l, 1, at_flat, 1);
            set_node(&n_mm, "MatMul", i_mm, 2, o_mm_l, 1, NULL, 0);
            set_node(&n_add, "Add", i_add, 2, o_add_l, 1, NULL, 0);
        }
        nodes[0] = &n_conv; nodes[1] = &n_relu; nodes[2] = &n_pool;
        nodes[3] = &n_flat; nodes[4] = &n_mm; nodes[5] = &n_add;

        onnx__graph_proto__init(&g);
        g.name = "convnet";
        g.n_node = 6;
        g.node = nodes;
        g.n_initializer = 4;
        g.initializer = inits;
        g.n_input = 1;
        g.input = gin;
        g.n_output = 1;
        g.output = gout;

        if (write_model(dir, "conv.onnx", &g)) {
            return 1;
        }
    }

    return write_io(dir, "conv_io.txt", x, 64, y, 5);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: make_models <output_dir>\n");
        return 2;
    }
    if (sizeof(float) != 4) {
        fprintf(stderr, "make_models: needs 32-bit IEEE-754 float\n");
        return 1;
    }
    if (make_mlp(argv[1]) || make_conv(argv[1])) {
        return 1;
    }
    return 0;
}
