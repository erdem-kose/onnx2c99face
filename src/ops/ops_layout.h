/*
 * ops_layout.h - data movement: Transpose and Concat (fp32 and int8).
 *
 * Reshape, Flatten, Squeeze, Unsqueeze and Identity do not move data in a
 * row-major layout: use o2c_identity_f32 / o2c_identity_i8 (or nothing at
 * all, by aliasing the buffer).
 */
#ifndef O2C_OPS_LAYOUT_H
#define O2C_OPS_LAYOUT_H

#include "ops_common.h"

/*
 * y = transpose(x, perm): x has shape in_dims[ndim], y has shape
 * in_dims[perm[0]], ..., in_dims[perm[ndim-1]]. Returns O2C_EINVAL (and
 * writes nothing) if ndim is out of 1..O2C_MAX_DIMS or perm is not a
 * permutation of 0..ndim-1.
 */
int o2c_transpose_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                      const size_t *in_dims, const int *perm, int ndim);
int o2c_transpose_i8(const int8_t *O2C_RESTRICT x, int8_t *O2C_RESTRICT y,
                     const size_t *in_dims, const int *perm, int ndim);

/*
 * Concat along one axis. Every input is viewed as [outer, axis_sizes[i],
 * inner] (outer = prod(dims[:axis]), inner = prod(dims[axis+1:]), equal for
 * all inputs); y is [outer, sum(axis_sizes), inner].
 */
void o2c_concat_f32(const float *const *inputs, const size_t *axis_sizes,
                    size_t n_inputs, size_t outer, size_t inner,
                    float *O2C_RESTRICT y);
void o2c_concat_i8(const int8_t *const *inputs, const size_t *axis_sizes,
                   size_t n_inputs, size_t outer, size_t inner,
                   int8_t *O2C_RESTRICT y);

#endif /* O2C_OPS_LAYOUT_H */
