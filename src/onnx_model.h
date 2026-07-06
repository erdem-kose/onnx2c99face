/*
 * onnx_model.h - in-memory representation of the subset of ONNX we support.
 *
 * Filled in by onnx_parser from the .onnx protobuf; consumed by codegen.
 * fp32 only. Fixed-capacity arrays keep the converter allocation-simple;
 * bump the ONNX2C99_MAX_* limits if a real model exceeds them.
 */
#ifndef ONNX2C99_ONNX_MODEL_H
#define ONNX2C99_ONNX_MODEL_H

#include <stddef.h>
#include <stdint.h>

#define ONNX2C99_MAX_NAME       256
#define ONNX2C99_MAX_DIMS       8
#define ONNX2C99_MAX_TENSORS    1024  /* initializers + value_infos */
#define ONNX2C99_MAX_NODES      1024
#define ONNX2C99_MAX_NODE_IO    16
#define ONNX2C99_MAX_ATTRS      16
#define ONNX2C99_MAX_GRAPH_IO   16

/* ONNX TensorProto.DataType values we care about. */
#define ONNX_DTYPE_FLOAT 1

typedef struct {
    char    name[ONNX2C99_MAX_NAME];
    int32_t dtype;                    /* ONNX_DTYPE_* */
    int     ndim;
    int64_t dims[ONNX2C99_MAX_DIMS];
    /* Non-NULL for initializers (weights): points into a heap copy of the
     * fp32 payload, element count = product of dims. NULL for pure shape
     * info (graph inputs/outputs, value_info). */
    const float *data;
} onnx_tensor;

typedef enum {
    ONNX_ATTR_UNDEFINED = 0,
    ONNX_ATTR_FLOAT = 1,
    ONNX_ATTR_INT = 2,
    ONNX_ATTR_STRING = 3,
    ONNX_ATTR_FLOATS = 6,
    ONNX_ATTR_INTS = 7
} onnx_attr_type;

typedef struct {
    char           name[ONNX2C99_MAX_NAME];
    onnx_attr_type type;
    float          f;
    int64_t        i;
    char           s[ONNX2C99_MAX_NAME];
    int            n_ints;
    int64_t        ints[ONNX2C99_MAX_DIMS];
    int            n_floats;
    float          floats[ONNX2C99_MAX_DIMS];
} onnx_attr;

typedef struct {
    char      op_type[ONNX2C99_MAX_NAME];
    char      name[ONNX2C99_MAX_NAME];
    int       n_inputs;
    char      inputs[ONNX2C99_MAX_NODE_IO][ONNX2C99_MAX_NAME];
    int       n_outputs;
    char      outputs[ONNX2C99_MAX_NODE_IO][ONNX2C99_MAX_NAME];
    int       n_attrs;
    onnx_attr attrs[ONNX2C99_MAX_ATTRS];
} onnx_node;

typedef struct {
    char        graph_name[ONNX2C99_MAX_NAME];
    int64_t     opset;

    int         n_nodes;
    onnx_node   nodes[ONNX2C99_MAX_NODES];   /* topological (ONNX guarantees) */

    /* Weights/initializers. */
    int         n_initializers;
    onnx_tensor initializers[ONNX2C99_MAX_TENSORS];

    /* Graph inputs excluding initializers (i.e. the real runtime inputs). */
    int         n_inputs;
    onnx_tensor inputs[ONNX2C99_MAX_GRAPH_IO];

    int         n_outputs;
    onnx_tensor outputs[ONNX2C99_MAX_GRAPH_IO];
} onnx_model;

/* Convenience lookups (NULL if not found). */
const onnx_tensor *onnx_model_find_initializer(const onnx_model *m, const char *name);
const onnx_attr   *onnx_node_find_attr(const onnx_node *n, const char *name);

#endif /* ONNX2C99_ONNX_MODEL_H */
