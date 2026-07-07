/*
 * onnx_parser.c - ONNX ModelProto (protobuf wire format) -> onnx_model.
 *
 * Field numbers used below come from onnx.proto3 (see onnx_parser.h for the
 * ones that matter most). This file only decodes the subset of messages the
 * MVP op set needs: ModelProto, GraphProto, NodeProto, AttributeProto,
 * TensorProto and ValueInfoProto/TypeProto/TensorShapeProto (for shapes).
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include "onnx_parser.h"
#include "pb_reader.h"

/* ---- small helpers -------------------------------------------------- */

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

/* Copies a length-delimited byte string into a NUL-terminated buffer.
 * Fails (nonzero) if it does not fit. */
static int copy_name(char *dst, size_t dst_size, const uint8_t *src, size_t len,
                      char *errbuf, size_t errbuf_size, const char *what)
{
    if (len + 1 > dst_size) {
        snprintf(errbuf, errbuf_size, "%s too long (%u bytes, max %u)",
                 what, (unsigned)len, (unsigned)(dst_size - 1));
        return 1;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
    return 0;
}

/* ---- AttributeProto --------------------------------------------------
 * name=1 (LEN string), f=2 (FIXED32 float), i=3 (VARINT int64),
 * s=4 (LEN bytes), floats=7 (packed LEN or unpacked FIXED32 repeated),
 * ints=8 (packed LEN or unpacked VARINT repeated). The `type` field (20)
 * is not needed: the value field actually present tells us the type.
 */
static int parse_attr(const uint8_t *data, size_t len, onnx_attr *a,
                       char *errbuf, size_t errbuf_size)
{
    pb_reader r;
    pb_init(&r, data, len);
    memset(a, 0, sizeof(*a));

    while (!pb_at_end(&r)) {
        uint32_t fn;
        pb_wire_type wt;
        if (!pb_read_tag(&r, &fn, &wt)) {
            break;
        }
        switch (fn) {
        case 1: { /* name */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error || copy_name(a->name, sizeof(a->name), p, l, errbuf, errbuf_size,
                                      "attribute name")) {
                return 1;
            }
            break;
        }
        case 2: /* f */
            if (wt == PB_WIRE_FIXED32) {
                uint32_t bits = pb_read_fixed32(&r);
                memcpy(&a->f, &bits, sizeof(float));
                a->type = ONNX_ATTR_FLOAT;
            } else {
                pb_skip(&r, wt);
            }
            break;
        case 3: /* i */
            if (wt == PB_WIRE_VARINT) {
                a->i = (int64_t)pb_read_varint(&r);
                a->type = ONNX_ATTR_INT;
            } else {
                pb_skip(&r, wt);
            }
            break;
        case 4: { /* s */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (l + 1 > sizeof(a->s)) {
                snprintf(errbuf, errbuf_size, "attribute '%s': string value too long",
                         a->name);
                return 1;
            }
            memcpy(a->s, p, l);
            a->s[l] = '\0';
            a->type = ONNX_ATTR_STRING;
            break;
        }
        case 7: /* floats */
            a->type = ONNX_ATTR_FLOATS;
            if (wt == PB_WIRE_LEN) {
                size_t l;
                const uint8_t *p = pb_read_bytes(&r, &l);
                pb_reader sub;
                if (r.error) {
                    return 1;
                }
                pb_init(&sub, p, l);
                while (!pb_at_end(&sub)) {
                    uint32_t bits;
                    if ((size_t)(sub.end - sub.ptr) < 4) {
                        sub.error = 1;
                        break;
                    }
                    bits = pb_read_fixed32(&sub);
                    if (a->n_floats >= ONNX2C99_MAX_DIMS) {
                        snprintf(errbuf, errbuf_size,
                                 "attribute '%s': too many float values", a->name);
                        return 1;
                    }
                    memcpy(&a->floats[a->n_floats], &bits, sizeof(float));
                    a->n_floats++;
                }
                if (sub.error) {
                    snprintf(errbuf, errbuf_size, "attribute '%s': malformed floats", a->name);
                    return 1;
                }
            } else if (wt == PB_WIRE_FIXED32) {
                uint32_t bits = pb_read_fixed32(&r);
                if (a->n_floats >= ONNX2C99_MAX_DIMS) {
                    snprintf(errbuf, errbuf_size, "attribute '%s': too many float values",
                             a->name);
                    return 1;
                }
                memcpy(&a->floats[a->n_floats], &bits, sizeof(float));
                a->n_floats++;
            } else {
                pb_skip(&r, wt);
            }
            break;
        case 8: /* ints */
            a->type = ONNX_ATTR_INTS;
            if (wt == PB_WIRE_LEN) {
                size_t l;
                const uint8_t *p = pb_read_bytes(&r, &l);
                pb_reader sub;
                if (r.error) {
                    return 1;
                }
                pb_init(&sub, p, l);
                while (!pb_at_end(&sub)) {
                    int64_t v = (int64_t)pb_read_varint(&sub);
                    if (sub.error) {
                        break;
                    }
                    if (a->n_ints >= ONNX2C99_MAX_DIMS) {
                        snprintf(errbuf, errbuf_size,
                                 "attribute '%s': too many int values", a->name);
                        return 1;
                    }
                    a->ints[a->n_ints++] = v;
                }
                if (sub.error) {
                    snprintf(errbuf, errbuf_size, "attribute '%s': malformed ints", a->name);
                    return 1;
                }
            } else if (wt == PB_WIRE_VARINT) {
                int64_t v = (int64_t)pb_read_varint(&r);
                if (a->n_ints >= ONNX2C99_MAX_DIMS) {
                    snprintf(errbuf, errbuf_size, "attribute '%s': too many int values",
                             a->name);
                    return 1;
                }
                a->ints[a->n_ints++] = v;
            } else {
                pb_skip(&r, wt);
            }
            break;
        default:
            pb_skip(&r, wt);
            break;
        }
        if (r.error) {
            snprintf(errbuf, errbuf_size, "malformed AttributeProto");
            return 1;
        }
    }
    return 0;
}

/* ---- NodeProto ---------------------------------------------------------
 * input=1 (repeated string), output=2 (repeated string), name=3 (string),
 * op_type=4 (string), attribute=5 (repeated AttributeProto).
 */
static int parse_node(const uint8_t *data, size_t len, onnx_node *n,
                       char *errbuf, size_t errbuf_size)
{
    pb_reader r;
    pb_init(&r, data, len);
    memset(n, 0, sizeof(*n));

    while (!pb_at_end(&r)) {
        uint32_t fn;
        pb_wire_type wt;
        if (!pb_read_tag(&r, &fn, &wt)) {
            break;
        }
        switch (fn) {
        case 1: { /* input */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (n->n_inputs >= ONNX2C99_MAX_NODE_IO) {
                snprintf(errbuf, errbuf_size, "node '%s': too many inputs", n->name);
                return 1;
            }
            if (copy_name(n->inputs[n->n_inputs], sizeof(n->inputs[0]), p, l,
                          errbuf, errbuf_size, "node input name")) {
                return 1;
            }
            n->n_inputs++;
            break;
        }
        case 2: { /* output */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (n->n_outputs >= ONNX2C99_MAX_NODE_IO) {
                snprintf(errbuf, errbuf_size, "node '%s': too many outputs", n->name);
                return 1;
            }
            if (copy_name(n->outputs[n->n_outputs], sizeof(n->outputs[0]), p, l,
                          errbuf, errbuf_size, "node output name")) {
                return 1;
            }
            n->n_outputs++;
            break;
        }
        case 3: { /* name */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error || copy_name(n->name, sizeof(n->name), p, l, errbuf, errbuf_size,
                                      "node name")) {
                return 1;
            }
            break;
        }
        case 4: { /* op_type */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error || copy_name(n->op_type, sizeof(n->op_type), p, l, errbuf,
                                      errbuf_size, "op_type")) {
                return 1;
            }
            break;
        }
        case 5: { /* attribute */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (n->n_attrs >= ONNX2C99_MAX_ATTRS) {
                snprintf(errbuf, errbuf_size, "node '%s': too many attributes", n->name);
                return 1;
            }
            if (parse_attr(p, l, &n->attrs[n->n_attrs], errbuf, errbuf_size)) {
                return 1;
            }
            n->n_attrs++;
            break;
        }
        default:
            pb_skip(&r, wt);
            break;
        }
        if (r.error) {
            snprintf(errbuf, errbuf_size, "malformed NodeProto");
            return 1;
        }
    }
    return 0;
}

/* ---- TensorProto -------------------------------------------------------
 * dims=1 (repeated int64, packed or not), data_type=2 (int32),
 * float_data=4 (repeated float, packed or not), name=8 (string),
 * raw_data=9 (bytes).
 */
static int parse_tensor(const uint8_t *data, size_t len, onnx_tensor *t,
                         char *errbuf, size_t errbuf_size)
{
    pb_reader r;
    int32_t data_type = 0;
    const uint8_t *raw_data = NULL;
    size_t raw_len = 0;

    /* Packed/unpacked float_data collected directly into a heap buffer since
     * we don't know the element count in advance (may differ from product
     * of dims for malformed inputs; we validate below). */
    float *fdata = NULL;
    size_t fdata_n = 0;
    size_t fdata_cap = 0;

    pb_init(&r, data, len);
    memset(t, 0, sizeof(*t));

    while (!pb_at_end(&r)) {
        uint32_t fn;
        pb_wire_type wt;
        if (!pb_read_tag(&r, &fn, &wt)) {
            break;
        }
        switch (fn) {
        case 1: /* dims */
            if (wt == PB_WIRE_LEN) {
                size_t l;
                const uint8_t *p = pb_read_bytes(&r, &l);
                pb_reader sub;
                if (r.error) {
                    free(fdata);
                    return 1;
                }
                pb_init(&sub, p, l);
                while (!pb_at_end(&sub)) {
                    int64_t v = (int64_t)pb_read_varint(&sub);
                    if (sub.error) {
                        break;
                    }
                    if (t->ndim >= ONNX2C99_MAX_DIMS) {
                        snprintf(errbuf, errbuf_size, "tensor '%s': too many dims", t->name);
                        free(fdata);
                        return 1;
                    }
                    t->dims[t->ndim++] = v;
                }
            } else if (wt == PB_WIRE_VARINT) {
                int64_t v = (int64_t)pb_read_varint(&r);
                if (t->ndim >= ONNX2C99_MAX_DIMS) {
                    snprintf(errbuf, errbuf_size, "tensor '%s': too many dims", t->name);
                    free(fdata);
                    return 1;
                }
                t->dims[t->ndim++] = v;
            } else {
                pb_skip(&r, wt);
            }
            break;
        case 2: /* data_type */
            if (wt == PB_WIRE_VARINT) {
                data_type = (int32_t)pb_read_varint(&r);
            } else {
                pb_skip(&r, wt);
            }
            break;
        case 4: /* float_data */
            if (wt == PB_WIRE_LEN) {
                size_t l;
                const uint8_t *p = pb_read_bytes(&r, &l);
                pb_reader sub;
                if (r.error) {
                    free(fdata);
                    return 1;
                }
                pb_init(&sub, p, l);
                while (!pb_at_end(&sub)) {
                    uint32_t bits;
                    float v;
                    if ((size_t)(sub.end - sub.ptr) < 4) {
                        sub.error = 1;
                        break;
                    }
                    bits = pb_read_fixed32(&sub);
                    memcpy(&v, &bits, sizeof(float));
                    if (fdata_n >= fdata_cap) {
                        size_t new_cap = fdata_cap ? fdata_cap * 2 : 64;
                        float *tmp = (float *)realloc(fdata, new_cap * sizeof(float));
                        if (!tmp) {
                            snprintf(errbuf, errbuf_size, "out of memory");
                            free(fdata);
                            return 1;
                        }
                        fdata = tmp;
                        fdata_cap = new_cap;
                    }
                    fdata[fdata_n++] = v;
                }
            } else if (wt == PB_WIRE_FIXED32) {
                uint32_t bits = pb_read_fixed32(&r);
                float v;
                memcpy(&v, &bits, sizeof(float));
                if (fdata_n >= fdata_cap) {
                    size_t new_cap = fdata_cap ? fdata_cap * 2 : 64;
                    float *tmp = (float *)realloc(fdata, new_cap * sizeof(float));
                    if (!tmp) {
                        snprintf(errbuf, errbuf_size, "out of memory");
                        free(fdata);
                        return 1;
                    }
                    fdata = tmp;
                    fdata_cap = new_cap;
                }
                fdata[fdata_n++] = v;
            } else {
                pb_skip(&r, wt);
            }
            break;
        case 8: { /* name */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error || copy_name(t->name, sizeof(t->name), p, l, errbuf, errbuf_size,
                                      "tensor name")) {
                free(fdata);
                return 1;
            }
            break;
        }
        case 9: /* raw_data */
            if (wt == PB_WIRE_LEN) {
                raw_data = pb_read_bytes(&r, &raw_len);
                if (r.error) {
                    free(fdata);
                    return 1;
                }
            } else {
                pb_skip(&r, wt);
            }
            break;
        default:
            pb_skip(&r, wt);
            break;
        }
        if (r.error) {
            snprintf(errbuf, errbuf_size, "malformed TensorProto");
            free(fdata);
            return 1;
        }
    }

    /* fp32 only for now. data_type 0 (unset) is treated as an error too:
     * every real initializer has an explicit type. */
    if (data_type != ONNX_DTYPE_FLOAT) {
        snprintf(errbuf, errbuf_size,
                 "initializer '%s': unsupported data_type %d (fp32 only)",
                 t->name, data_type);
        free(fdata);
        return 1;
    }
    t->dtype = data_type;

    {
        size_t count = 1;
        int i;
        for (i = 0; i < t->ndim; i++) {
            if (t->dims[i] < 0) {
                snprintf(errbuf, errbuf_size, "initializer '%s': negative dimension", t->name);
                free(fdata);
                return 1;
            }
            count *= (size_t)t->dims[i];
        }
        if (t->ndim == 0) {
            count = 1; /* scalar */
        }

        if (raw_data != NULL) {
            if (raw_len != count * sizeof(float)) {
                snprintf(errbuf, errbuf_size,
                         "initializer '%s': raw_data size %u does not match shape "
                         "(expected %u floats)",
                         t->name, (unsigned)raw_len, (unsigned)count);
                free(fdata);
                return 1;
            }
            {
                float *copy = (float *)malloc(count * sizeof(float));
                if (count > 0 && !copy) {
                    snprintf(errbuf, errbuf_size, "out of memory");
                    free(fdata);
                    return 1;
                }
                if (count > 0) {
                    memcpy(copy, raw_data, count * sizeof(float));
                }
                t->data = copy;
            }
            free(fdata);
        } else if (fdata != NULL || count == 0) {
            if (fdata_n != count) {
                snprintf(errbuf, errbuf_size,
                         "initializer '%s': float_data count %u does not match shape "
                         "(expected %u)",
                         t->name, (unsigned)fdata_n, (unsigned)count);
                free(fdata);
                return 1;
            }
            /* Shrink-fit not necessary; hand the buffer straight to the model. */
            t->data = fdata;
        } else {
            snprintf(errbuf, errbuf_size,
                     "initializer '%s': no raw_data or float_data payload", t->name);
            return 1;
        }
    }

    return 0;
}

/* ---- ValueInfoProto / TypeProto / TensorShapeProto ---------------------
 * Fills only name + shape (data stays NULL: these describe graph I/O, not
 * weights).
 */
static int parse_value_info(const uint8_t *data, size_t len, onnx_tensor *t,
                             char *errbuf, size_t errbuf_size)
{
    pb_reader r;
    pb_init(&r, data, len);
    memset(t, 0, sizeof(*t));

    while (!pb_at_end(&r)) {
        uint32_t fn;
        pb_wire_type wt;
        if (!pb_read_tag(&r, &fn, &wt)) {
            break;
        }
        if (fn == 1 && wt == PB_WIRE_LEN) { /* name */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error || copy_name(t->name, sizeof(t->name), p, l, errbuf, errbuf_size,
                                      "value_info name")) {
                return 1;
            }
        } else if (fn == 2 && wt == PB_WIRE_LEN) { /* type: TypeProto */
            size_t tl;
            const uint8_t *tp = pb_read_bytes(&r, &tl);
            pb_reader tr;
            if (r.error) {
                return 1;
            }
            pb_init(&tr, tp, tl);
            while (!pb_at_end(&tr)) {
                uint32_t tfn;
                pb_wire_type twt;
                if (!pb_read_tag(&tr, &tfn, &twt)) {
                    break;
                }
                if (tfn == 1 && twt == PB_WIRE_LEN) { /* tensor_type: Tensor */
                    size_t sl;
                    const uint8_t *sp = pb_read_bytes(&tr, &sl);
                    pb_reader sr;
                    if (tr.error) {
                        return 1;
                    }
                    pb_init(&sr, sp, sl);
                    while (!pb_at_end(&sr)) {
                        uint32_t sfn;
                        pb_wire_type swt;
                        if (!pb_read_tag(&sr, &sfn, &swt)) {
                            break;
                        }
                        if (sfn == 1 && swt == PB_WIRE_VARINT) { /* elem_type */
                            t->dtype = (int32_t)pb_read_varint(&sr);
                        } else if (sfn == 2 && swt == PB_WIRE_LEN) { /* shape */
                            size_t shl;
                            const uint8_t *shp = pb_read_bytes(&sr, &shl);
                            pb_reader shr;
                            if (sr.error) {
                                return 1;
                            }
                            pb_init(&shr, shp, shl);
                            while (!pb_at_end(&shr)) {
                                uint32_t dfn;
                                pb_wire_type dwt;
                                if (!pb_read_tag(&shr, &dfn, &dwt)) {
                                    break;
                                }
                                if (dfn == 1 && dwt == PB_WIRE_LEN) { /* dim (Dimension) */
                                    size_t dl;
                                    const uint8_t *dp = pb_read_bytes(&shr, &dl);
                                    pb_reader dr;
                                    int64_t dim_value = -1; /* dynamic unless overwritten */
                                    if (shr.error) {
                                        return 1;
                                    }
                                    pb_init(&dr, dp, dl);
                                    while (!pb_at_end(&dr)) {
                                        uint32_t vfn;
                                        pb_wire_type vwt;
                                        if (!pb_read_tag(&dr, &vfn, &vwt)) {
                                            break;
                                        }
                                        if (vfn == 1 && vwt == PB_WIRE_VARINT) {
                                            dim_value = (int64_t)pb_read_varint(&dr);
                                        } else {
                                            pb_skip(&dr, vwt);
                                        }
                                    }
                                    if (dr.error) {
                                        snprintf(errbuf, errbuf_size,
                                                 "malformed TensorShapeProto.Dimension");
                                        return 1;
                                    }
                                    if (t->ndim >= ONNX2C99_MAX_DIMS) {
                                        snprintf(errbuf, errbuf_size,
                                                 "value_info '%s': too many dims", t->name);
                                        return 1;
                                    }
                                    t->dims[t->ndim++] = dim_value;
                                } else {
                                    pb_skip(&shr, dwt);
                                }
                            }
                            if (shr.error) {
                                snprintf(errbuf, errbuf_size, "malformed TensorShapeProto");
                                return 1;
                            }
                        } else {
                            pb_skip(&sr, swt);
                        }
                    }
                    if (sr.error) {
                        snprintf(errbuf, errbuf_size, "malformed TypeProto.Tensor");
                        return 1;
                    }
                } else {
                    pb_skip(&tr, twt);
                }
            }
            if (tr.error) {
                snprintf(errbuf, errbuf_size, "malformed TypeProto");
                return 1;
            }
        } else {
            pb_skip(&r, wt);
        }
        if (r.error) {
            snprintf(errbuf, errbuf_size, "malformed ValueInfoProto");
            return 1;
        }
    }

    if (t->dtype != 0 && t->dtype != ONNX_DTYPE_FLOAT) {
        snprintf(errbuf, errbuf_size,
                 "'%s': unsupported data type %d (fp32 only)", t->name, t->dtype);
        return 1;
    }
    t->dtype = ONNX_DTYPE_FLOAT;
    return 0;
}

/* ---- GraphProto ---------------------------------------------------------
 * node=1 (repeated NodeProto), initializer=5 (repeated TensorProto),
 * input=11 (repeated ValueInfoProto), output=12 (repeated ValueInfoProto).
 */
static int parse_graph(const uint8_t *data, size_t len, onnx_model *model,
                        char *errbuf, size_t errbuf_size)
{
    pb_reader r;
    onnx_tensor tmp_inputs[ONNX2C99_MAX_GRAPH_IO];
    int n_tmp_inputs = 0;
    int i;

    pb_init(&r, data, len);

    while (!pb_at_end(&r)) {
        uint32_t fn;
        pb_wire_type wt;
        if (!pb_read_tag(&r, &fn, &wt)) {
            break;
        }
        if (wt != PB_WIRE_LEN) {
            pb_skip(&r, wt);
            if (r.error) {
                break;
            }
            continue;
        }

        if (fn == 1) { /* node */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (model->n_nodes >= ONNX2C99_MAX_NODES) {
                snprintf(errbuf, errbuf_size, "too many nodes (max %d)", ONNX2C99_MAX_NODES);
                return 1;
            }
            if (parse_node(p, l, &model->nodes[model->n_nodes], errbuf, errbuf_size)) {
                return 1;
            }
            model->n_nodes++;
        } else if (fn == 5) { /* initializer */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (model->n_initializers >= ONNX2C99_MAX_TENSORS) {
                snprintf(errbuf, errbuf_size, "too many initializers (max %d)",
                         ONNX2C99_MAX_TENSORS);
                return 1;
            }
            if (parse_tensor(p, l, &model->initializers[model->n_initializers], errbuf,
                              errbuf_size)) {
                return 1;
            }
            model->n_initializers++;
        } else if (fn == 11) { /* input */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (n_tmp_inputs >= ONNX2C99_MAX_GRAPH_IO) {
                snprintf(errbuf, errbuf_size, "too many graph inputs (max %d)",
                         ONNX2C99_MAX_GRAPH_IO);
                return 1;
            }
            if (parse_value_info(p, l, &tmp_inputs[n_tmp_inputs], errbuf, errbuf_size)) {
                return 1;
            }
            n_tmp_inputs++;
        } else if (fn == 12) { /* output */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            if (r.error) {
                return 1;
            }
            if (model->n_outputs >= ONNX2C99_MAX_GRAPH_IO) {
                snprintf(errbuf, errbuf_size, "too many graph outputs (max %d)",
                         ONNX2C99_MAX_GRAPH_IO);
                return 1;
            }
            if (parse_value_info(p, l, &model->outputs[model->n_outputs], errbuf,
                                  errbuf_size)) {
                return 1;
            }
            model->n_outputs++;
        } else {
            size_t l;
            (void)pb_read_bytes(&r, &l); /* unknown LEN field: skip its payload */
        }

        if (r.error) {
            snprintf(errbuf, errbuf_size, "malformed GraphProto");
            return 1;
        }
    }

    /* Graph inputs that are actually initializers (weights) are filtered
     * out; everything else becomes a runtime input. */
    for (i = 0; i < n_tmp_inputs; i++) {
        if (onnx_model_find_initializer(model, tmp_inputs[i].name) != NULL) {
            continue;
        }
        if (model->n_inputs >= ONNX2C99_MAX_GRAPH_IO) {
            snprintf(errbuf, errbuf_size, "too many runtime graph inputs (max %d)",
                     ONNX2C99_MAX_GRAPH_IO);
            return 1;
        }
        model->inputs[model->n_inputs++] = tmp_inputs[i];
    }

    return 0;
}

int onnx_parse(const uint8_t *data, size_t len, onnx_model *model,
               char *errbuf, size_t errbuf_size)
{
    pb_reader r;
    const uint8_t *graph_ptr = NULL;
    size_t graph_len = 0;
    int have_graph = 0;

    memset(model, 0, sizeof(*model));
    if (errbuf != NULL && errbuf_size > 0) {
        errbuf[0] = '\0';
    }

    pb_init(&r, data, len);

    while (!pb_at_end(&r)) {
        uint32_t fn;
        pb_wire_type wt;
        if (!pb_read_tag(&r, &fn, &wt)) {
            break;
        }

        if (fn == 7 && wt == PB_WIRE_LEN) { /* graph */
            graph_ptr = pb_read_bytes(&r, &graph_len);
            if (r.error) {
                snprintf(errbuf, errbuf_size, "malformed ModelProto.graph");
                return 1;
            }
            have_graph = 1;
        } else if (fn == 8 && wt == PB_WIRE_LEN) { /* opset_import */
            size_t l;
            const uint8_t *p = pb_read_bytes(&r, &l);
            pb_reader sub;
            char domain[ONNX2C99_MAX_NAME];
            int64_t version = 0;

            if (r.error) {
                snprintf(errbuf, errbuf_size, "malformed ModelProto.opset_import");
                return 1;
            }
            domain[0] = '\0';
            pb_init(&sub, p, l);
            while (!pb_at_end(&sub)) {
                uint32_t sfn;
                pb_wire_type swt;
                if (!pb_read_tag(&sub, &sfn, &swt)) {
                    break;
                }
                if (sfn == 1 && swt == PB_WIRE_LEN) { /* domain */
                    size_t dl;
                    const uint8_t *dp = pb_read_bytes(&sub, &dl);
                    if (sub.error) {
                        break;
                    }
                    if (dl + 1 <= sizeof(domain)) {
                        memcpy(domain, dp, dl);
                        domain[dl] = '\0';
                    }
                } else if (sfn == 2 && swt == PB_WIRE_VARINT) { /* version */
                    version = (int64_t)pb_read_varint(&sub);
                } else {
                    pb_skip(&sub, swt);
                }
            }
            if (domain[0] == '\0') {
                /* Default/onnx domain: this is the opset version we report. */
                model->opset = version;
            }
        } else {
            pb_skip(&r, wt);
        }

        if (r.error) {
            snprintf(errbuf, errbuf_size, "malformed ModelProto");
            return 1;
        }
    }

    if (!have_graph) {
        snprintf(errbuf, errbuf_size, "ModelProto has no graph (field 7)");
        return 1;
    }

    return parse_graph(graph_ptr, graph_len, model, errbuf, errbuf_size);
}
