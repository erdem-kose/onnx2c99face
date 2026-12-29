/*
 * ops_layout.c - Transpose and Concat (fp32 and int8).
 *
 * The fp32 and int8 variants share their index planning; only the element
 * copy differs (the library may not use memcpy: <string.h> is outside the
 * allowed header set).
 */
#include "ops_layout.h"

/* Transpose plan: output dims, and for each output axis the element stride
 * of the corresponding input axis. */
typedef struct {
    int    ndim;
    size_t out_dims[O2C_MAX_DIMS];
    size_t src_strides[O2C_MAX_DIMS];
    size_t count;
} transpose_plan;

static int transpose_plan_init(transpose_plan *tp, const size_t *in_dims,
                               const int *perm, int ndim)
{
    size_t in_strides[O2C_MAX_DIMS];
    int seen[O2C_MAX_DIMS];
    size_t s = 1;
    int d;

    if (ndim < 1 || ndim > O2C_MAX_DIMS) {
        return O2C_EINVAL;
    }
    for (d = 0; d < ndim; d++) {
        seen[d] = 0;
    }
    for (d = 0; d < ndim; d++) {
        if (perm[d] < 0 || perm[d] >= ndim || seen[perm[d]]) {
            return O2C_EINVAL;
        }
        seen[perm[d]] = 1;
    }
    for (d = ndim - 1; d >= 0; d--) {
        in_strides[d] = s;
        s *= in_dims[d];
    }
    tp->ndim = ndim;
    tp->count = s;
    for (d = 0; d < ndim; d++) {
        tp->out_dims[d] = in_dims[perm[d]];
        tp->src_strides[d] = in_strides[perm[d]];
    }
    return O2C_OK;
}

/* Odometer over the output index; returns the next source offset. */
static size_t transpose_step(const transpose_plan *tp, size_t *idx, size_t src)
{
    int d;
    for (d = tp->ndim - 1; d >= 0; d--) {
        idx[d]++;
        src += tp->src_strides[d];
        if (idx[d] < tp->out_dims[d]) {
            return src;
        }
        src -= tp->src_strides[d] * tp->out_dims[d];
        idx[d] = 0;
    }
    return src;
}

int o2c_transpose_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                      const size_t *in_dims, const int *perm, int ndim)
{
    transpose_plan tp;
    size_t idx[O2C_MAX_DIMS] = {0};
    size_t src = 0;
    size_t i;

    if (transpose_plan_init(&tp, in_dims, perm, ndim) != O2C_OK) {
        return O2C_EINVAL;
    }
    for (i = 0; i < tp.count; i++) {
        y[i] = x[src];
        src = transpose_step(&tp, idx, src);
    }
    return O2C_OK;
}

int o2c_transpose_i8(const int8_t *O2C_RESTRICT x, int8_t *O2C_RESTRICT y,
                     const size_t *in_dims, const int *perm, int ndim)
{
    transpose_plan tp;
    size_t idx[O2C_MAX_DIMS] = {0};
    size_t src = 0;
    size_t i;

    if (transpose_plan_init(&tp, in_dims, perm, ndim) != O2C_OK) {
        return O2C_EINVAL;
    }
    for (i = 0; i < tp.count; i++) {
        y[i] = x[src];
        src = transpose_step(&tp, idx, src);
    }
    return O2C_OK;
}

void o2c_concat_f32(const float *const *inputs, const size_t *axis_sizes,
                    size_t n_inputs, size_t outer, size_t inner,
                    float *O2C_RESTRICT y)
{
    size_t o, t, k;
    size_t w = 0;

    for (o = 0; o < outer; o++) {
        for (t = 0; t < n_inputs; t++) {
            const size_t chunk = axis_sizes[t] * inner;
            const float *src = inputs[t] + o * chunk;
            for (k = 0; k < chunk; k++) {
                y[w++] = src[k];
            }
        }
    }
}

void o2c_concat_i8(const int8_t *const *inputs, const size_t *axis_sizes,
                   size_t n_inputs, size_t outer, size_t inner,
                   int8_t *O2C_RESTRICT y)
{
    size_t o, t, k;
    size_t w = 0;

    for (o = 0; o < outer; o++) {
        for (t = 0; t < n_inputs; t++) {
            const size_t chunk = axis_sizes[t] * inner;
            const int8_t *src = inputs[t] + o * chunk;
            for (k = 0; k < chunk; k++) {
                y[w++] = src[k];
            }
        }
    }
}
