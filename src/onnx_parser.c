/*
 * onnx_parser.c - ONNX ModelProto -> onnx_model, via protobuf-c.
 *
 * All wire-format decoding is done by the protoc-generated onnx.pb-c.c
 * (compiled from the official onnx.proto; regenerate with
 * scripts/linux/gen-onnx-pb.sh or scripts/windows/gen-onnx-pb.ps1). This
 * file only converts the unpacked protobuf structs into the fixed-capacity
 * onnx_model tables that codegen consumes, validating the fp32-only subset
 * we support along the way.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnx_parser.h"
#include "onnx.pb-c.h"

/* The converter (like the ONNX format) requires IEEE-754 binary32 floats;
 * fail the build on anything else rather than misread weights. */
typedef char onnx2c99_float_is_32bit[(sizeof(float) == 4) ? 1 : -1];

/* ---- small helpers -------------------------------------------------- */

/* Decodes one little-endian IEEE-754 fp32 value (the ONNX raw_data byte
 * order) independently of the host's byte order. */
static float le_bytes_to_float(const uint8_t *p)
{
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

const onnx_tensor *onnx_model_find_initializer(const onnx_model *m, const char *name)
{
    int i;
    for (i = 0; i < m->n_initializers; i++) {
        if (strcmp(m->initializers[i].name, name) == 0) {
            return &m->initializers[i];
        }
    }
    return NULL;
}

const onnx_attr *onnx_node_find_attr(const onnx_node *n, const char *name)
{
    int i;
    for (i = 0; i < n->n_attrs; i++) {
        if (strcmp(n->attrs[i].name, name) == 0) {
            return &n->attrs[i];
        }
    }
    return NULL;
}

/* Copies a NUL-terminated string into a fixed buffer; fails if it does not
 * fit. protobuf-c guarantees `src` is non-NULL (empty string when unset). */
static int copy_name(char *dst, size_t dst_size, const char *src,
                     char *errbuf, size_t errbuf_size, const char *what)
{
    size_t len = strlen(src);
    if (len + 1 > dst_size) {
        snprintf(errbuf, errbuf_size, "%s too long (%u bytes, max %u)",
                 what, (unsigned)len, (unsigned)(dst_size - 1));
        return 1;
    }
    memcpy(dst, src, len + 1);
    return 0;
}

/* ---- AttributeProto -> onnx_attr -------------------------------------- */

static int convert_attr(const Onnx__AttributeProto *src, onnx_attr *dst,
                        char *errbuf, size_t errbuf_size)
{
    size_t i;

    memset(dst, 0, sizeof(*dst));
    if (copy_name(dst->name, sizeof(dst->name), src->name, errbuf, errbuf_size,
                  "attribute name")) {
        return 1;
    }

    switch (src->type) {
    case ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__FLOAT:
        dst->type = ONNX_ATTR_FLOAT;
        dst->f = src->f;
        break;
    case ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__INT:
        dst->type = ONNX_ATTR_INT;
        dst->i = src->i;
        break;
    case ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__STRING:
        dst->type = ONNX_ATTR_STRING;
        if (src->s.len + 1 > sizeof(dst->s)) {
            snprintf(errbuf, errbuf_size, "attribute '%s': string value too long",
                     dst->name);
            return 1;
        }
        memcpy(dst->s, src->s.data, src->s.len);
        dst->s[src->s.len] = '\0';
        break;
    case ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__FLOATS:
        dst->type = ONNX_ATTR_FLOATS;
        if (src->n_floats > ONNX2C99_MAX_DIMS) {
            snprintf(errbuf, errbuf_size, "attribute '%s': too many float values",
                     dst->name);
            return 1;
        }
        dst->n_floats = (int)src->n_floats;
        for (i = 0; i < src->n_floats; i++) {
            dst->floats[i] = src->floats[i];
        }
        break;
    case ONNX__ATTRIBUTE_PROTO__ATTRIBUTE_TYPE__INTS:
        dst->type = ONNX_ATTR_INTS;
        if (src->n_ints > ONNX2C99_MAX_DIMS) {
            snprintf(errbuf, errbuf_size, "attribute '%s': too many int values",
                     dst->name);
            return 1;
        }
        dst->n_ints = (int)src->n_ints;
        for (i = 0; i < src->n_ints; i++) {
            dst->ints[i] = src->ints[i];
        }
        break;
    default:
        /* Tensor/graph/... attributes only occur on ops codegen rejects
         * anyway; keep the attribute as UNDEFINED so the op check fires
         * with the better "unsupported op" message. */
        dst->type = ONNX_ATTR_UNDEFINED;
        break;
    }
    return 0;
}

/* ---- TensorProto (initializer) -> onnx_tensor -------------------------- */

static int convert_initializer(const Onnx__TensorProto *src, onnx_tensor *dst,
                               char *errbuf, size_t errbuf_size)
{
    int64_t count = 1;
    float *data;
    size_t i;

    memset(dst, 0, sizeof(*dst));
    if (copy_name(dst->name, sizeof(dst->name), src->name, errbuf, errbuf_size,
                  "initializer name")) {
        return 1;
    }

    if (src->data_type != ONNX_DTYPE_FLOAT) {
        snprintf(errbuf, errbuf_size,
                 "initializer '%s': data type %d not supported (fp32 only)",
                 dst->name, (int)src->data_type);
        return 1;
    }
    dst->dtype = ONNX_DTYPE_FLOAT;

    if (src->n_dims > ONNX2C99_MAX_DIMS) {
        snprintf(errbuf, errbuf_size, "initializer '%s': too many dimensions",
                 dst->name);
        return 1;
    }
    dst->ndim = (int)src->n_dims;
    for (i = 0; i < src->n_dims; i++) {
        if (src->dims[i] <= 0) {
            snprintf(errbuf, errbuf_size, "initializer '%s': invalid dimension",
                     dst->name);
            return 1;
        }
        dst->dims[i] = src->dims[i];
        count *= src->dims[i];
    }

    data = (float *)malloc((size_t)count * sizeof(float));
    if (data == NULL) {
        snprintf(errbuf, errbuf_size, "initializer '%s': out of memory", dst->name);
        return 1;
    }

    if (src->raw_data.len > 0) {
        if (src->raw_data.len != (size_t)count * sizeof(float)) {
            snprintf(errbuf, errbuf_size,
                     "initializer '%s': raw_data size does not match shape",
                     dst->name);
            free(data);
            return 1;
        }
        /* raw_data is little-endian IEEE-754 fp32 per the ONNX spec;
         * decode byte-wise so big-endian hosts work too. */
        for (i = 0; i < (size_t)count; i++) {
            data[i] = le_bytes_to_float(src->raw_data.data + 4 * i);
        }
    } else if (src->n_float_data > 0) {
        if (src->n_float_data != (size_t)count) {
            snprintf(errbuf, errbuf_size,
                     "initializer '%s': float_data count does not match shape",
                     dst->name);
            free(data);
            return 1;
        }
        for (i = 0; i < src->n_float_data; i++) {
            data[i] = src->float_data[i];
        }
    } else {
        snprintf(errbuf, errbuf_size, "initializer '%s': no tensor data",
                 dst->name);
        free(data);
        return 1;
    }

    /* Ownership note: the copy lives until process exit; the converter is a
     * one-shot tool and does not free parsed models. */
    dst->data = data;
    return 0;
}

/* ---- ValueInfoProto (graph input/output) -> onnx_tensor ---------------- */

static int convert_value_info(const Onnx__ValueInfoProto *src, onnx_tensor *dst,
                              char *errbuf, size_t errbuf_size)
{
    const Onnx__TypeProto__Tensor *tt;
    size_t i;

    memset(dst, 0, sizeof(*dst));
    if (copy_name(dst->name, sizeof(dst->name), src->name, errbuf, errbuf_size,
                  "value name")) {
        return 1;
    }

    if (src->type == NULL ||
        src->type->value_case != ONNX__TYPE_PROTO__VALUE_TENSOR_TYPE ||
        src->type->tensor_type == NULL) {
        snprintf(errbuf, errbuf_size,
                 "value '%s': only tensor types are supported", dst->name);
        return 1;
    }
    tt = src->type->tensor_type;

    if (tt->elem_type != ONNX_DTYPE_FLOAT) {
        snprintf(errbuf, errbuf_size,
                 "value '%s': element type %d not supported (fp32 only)",
                 dst->name, (int)tt->elem_type);
        return 1;
    }
    dst->dtype = ONNX_DTYPE_FLOAT;

    if (tt->shape != NULL) {
        if (tt->shape->n_dim > ONNX2C99_MAX_DIMS) {
            snprintf(errbuf, errbuf_size, "value '%s': too many dimensions",
                     dst->name);
            return 1;
        }
        dst->ndim = (int)tt->shape->n_dim;
        for (i = 0; i < tt->shape->n_dim; i++) {
            const Onnx__TensorShapeProto__Dimension *d = tt->shape->dim[i];
            /* Symbolic/unknown dims become 0; codegen rejects them where a
             * static size is required. */
            dst->dims[i] =
                (d->value_case == ONNX__TENSOR_SHAPE_PROTO__DIMENSION__VALUE_DIM_VALUE)
                    ? d->dim_value : 0;
        }
    }
    return 0;
}

/* ---- NodeProto -> onnx_node -------------------------------------------- */

static int convert_node(const Onnx__NodeProto *src, onnx_node *dst,
                        char *errbuf, size_t errbuf_size)
{
    size_t i;

    memset(dst, 0, sizeof(*dst));
    if (copy_name(dst->op_type, sizeof(dst->op_type), src->op_type,
                  errbuf, errbuf_size, "node op_type") ||
        copy_name(dst->name, sizeof(dst->name), src->name,
                  errbuf, errbuf_size, "node name")) {
        return 1;
    }

    if (src->n_input > ONNX2C99_MAX_NODE_IO || src->n_output > ONNX2C99_MAX_NODE_IO) {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): too many inputs/outputs",
                 dst->name, dst->op_type);
        return 1;
    }
    dst->n_inputs = (int)src->n_input;
    for (i = 0; i < src->n_input; i++) {
        if (copy_name(dst->inputs[i], sizeof(dst->inputs[i]), src->input[i],
                      errbuf, errbuf_size, "node input name")) {
            return 1;
        }
    }
    dst->n_outputs = (int)src->n_output;
    for (i = 0; i < src->n_output; i++) {
        if (copy_name(dst->outputs[i], sizeof(dst->outputs[i]), src->output[i],
                      errbuf, errbuf_size, "node output name")) {
            return 1;
        }
    }

    if (src->n_attribute > ONNX2C99_MAX_ATTRS) {
        snprintf(errbuf, errbuf_size, "node '%s' (%s): too many attributes",
                 dst->name, dst->op_type);
        return 1;
    }
    dst->n_attrs = (int)src->n_attribute;
    for (i = 0; i < src->n_attribute; i++) {
        if (convert_attr(src->attribute[i], &dst->attrs[i], errbuf, errbuf_size)) {
            return 1;
        }
    }
    return 0;
}

/* ---- ModelProto -> onnx_model ------------------------------------------ */

int onnx_parse(const uint8_t *data, size_t len, onnx_model *model,
               char *errbuf, size_t errbuf_size)
{
    Onnx__ModelProto *mp;
    const Onnx__GraphProto *g;
    size_t i;
    int rc = 1;

    memset(model, 0, sizeof(*model));
    errbuf[0] = '\0';

    mp = onnx__model_proto__unpack(NULL, len, data);
    if (mp == NULL) {
        snprintf(errbuf, errbuf_size, "not a valid ONNX model (protobuf "
                 "decode failed)");
        return 1;
    }
    g = mp->graph;
    if (g == NULL) {
        snprintf(errbuf, errbuf_size, "model has no graph");
        goto out;
    }

    if (copy_name(model->graph_name, sizeof(model->graph_name), g->name,
                  errbuf, errbuf_size, "graph name")) {
        goto out;
    }

    /* Default-domain opset version. */
    for (i = 0; i < mp->n_opset_import; i++) {
        const char *dom = mp->opset_import[i]->domain;
        if (dom[0] == '\0' || strcmp(dom, "ai.onnx") == 0) {
            model->opset = mp->opset_import[i]->version;
        }
    }

    /* Initializers (weights). */
    if (g->n_initializer > ONNX2C99_MAX_TENSORS) {
        snprintf(errbuf, errbuf_size, "too many initializers (max %d)",
                 ONNX2C99_MAX_TENSORS);
        goto out;
    }
    if (g->n_sparse_initializer > 0) {
        snprintf(errbuf, errbuf_size, "sparse initializers are not supported");
        goto out;
    }
    for (i = 0; i < g->n_initializer; i++) {
        if (convert_initializer(g->initializer[i],
                                &model->initializers[model->n_initializers],
                                errbuf, errbuf_size)) {
            goto out;
        }
        model->n_initializers++;
    }

    /* Graph inputs, excluding ones that just name an initializer. */
    for (i = 0; i < g->n_input; i++) {
        if (onnx_model_find_initializer(model, g->input[i]->name) != NULL) {
            continue;
        }
        if (model->n_inputs >= ONNX2C99_MAX_GRAPH_IO) {
            snprintf(errbuf, errbuf_size, "too many graph inputs (max %d)",
                     ONNX2C99_MAX_GRAPH_IO);
            goto out;
        }
        if (convert_value_info(g->input[i], &model->inputs[model->n_inputs],
                               errbuf, errbuf_size)) {
            goto out;
        }
        model->n_inputs++;
    }

    if (g->n_output > ONNX2C99_MAX_GRAPH_IO) {
        snprintf(errbuf, errbuf_size, "too many graph outputs (max %d)",
                 ONNX2C99_MAX_GRAPH_IO);
        goto out;
    }
    for (i = 0; i < g->n_output; i++) {
        if (convert_value_info(g->output[i], &model->outputs[model->n_outputs],
                               errbuf, errbuf_size)) {
            goto out;
        }
        model->n_outputs++;
    }

    /* Nodes (ONNX guarantees topological order). */
    if (g->n_node > ONNX2C99_MAX_NODES) {
        snprintf(errbuf, errbuf_size, "too many nodes (max %d)", ONNX2C99_MAX_NODES);
        goto out;
    }
    for (i = 0; i < g->n_node; i++) {
        if (convert_node(g->node[i], &model->nodes[model->n_nodes],
                         errbuf, errbuf_size)) {
            goto out;
        }
        model->n_nodes++;
    }

    rc = 0;
out:
    onnx__model_proto__free_unpacked(mp, NULL);
    return rc;
}
