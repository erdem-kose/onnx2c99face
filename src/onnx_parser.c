/* onnx_parser.c - ONNX ModelProto -> onnx_model. TODO: implement. */
#include <stdio.h>
#include <string.h>

#include "onnx_parser.h"
#include "pb_reader.h"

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

int onnx_parse(const uint8_t *data, size_t len, onnx_model *model,
               char *errbuf, size_t errbuf_size)
{
    /* TODO:
     *  1. Walk ModelProto with pb_reader; find graph (field 7) and the
     *     default-domain opset version (field 8).
     *  2. Parse GraphProto: nodes, initializers, inputs, outputs.
     *  3. Decode TensorProto: name, dims, data_type (fp32 only for now),
     *     payload from raw_data or packed float_data.
     *  4. Resolve shapes from ValueInfoProto (type -> tensor_type -> shape).
     *  5. Validate limits (ONNX2C99_MAX_*) and reject non-fp32 tensors with
     *     a clear error message.
     */
    (void)data; (void)len;
    memset(model, 0, sizeof(*model));
    snprintf(errbuf, errbuf_size, "onnx_parse: not implemented yet");
    return 1;
}
