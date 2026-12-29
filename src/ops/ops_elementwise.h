/*
 * ops_elementwise.h - unary and broadcasting binary element-wise operators.
 *
 * Unary kernels take n elements; binary kernels take an o2c_bcast plan
 * (ops_common.h) that describes the numpy-style broadcast of a and b into y,
 * which holds bc->count elements. All kernels may run in place.
 */
#ifndef O2C_OPS_ELEMENTWISE_H
#define O2C_OPS_ELEMENTWISE_H

#include "ops_common.h"

/* ---- fp32 unary --------------------------------------------------------- */

void o2c_identity_f32(const float *x, float *y, size_t n);  /* also Reshape/Flatten/Squeeze */
void o2c_relu_f32(const float *x, float *y, size_t n);
void o2c_leaky_relu_f32(const float *x, float *y, size_t n, float alpha);
void o2c_clip_f32(const float *x, float *y, size_t n, float lo, float hi);
void o2c_abs_f32(const float *x, float *y, size_t n);
void o2c_neg_f32(const float *x, float *y, size_t n);
void o2c_floor_f32(const float *x, float *y, size_t n);
void o2c_ceil_f32(const float *x, float *y, size_t n);
void o2c_sqrt_f32(const float *x, float *y, size_t n);
void o2c_exp_f32(const float *x, float *y, size_t n);
void o2c_log_f32(const float *x, float *y, size_t n);
void o2c_reciprocal_f32(const float *x, float *y, size_t n);

/* ---- fp32 binary (broadcasting) ----------------------------------------- */

void o2c_add_f32(const o2c_bcast *bc, const float *a, const float *b, float *y);
void o2c_sub_f32(const o2c_bcast *bc, const float *a, const float *b, float *y);
void o2c_mul_f32(const o2c_bcast *bc, const float *a, const float *b, float *y);
void o2c_div_f32(const o2c_bcast *bc, const float *a, const float *b, float *y);
void o2c_max_f32(const o2c_bcast *bc, const float *a, const float *b, float *y);
void o2c_min_f32(const o2c_bcast *bc, const float *a, const float *b, float *y);

/* ---- int8 unary (ONNX integer semantics, saturating) -------------------- */

void o2c_identity_i8(const int8_t *x, int8_t *y, size_t n);
void o2c_relu_i8(const int8_t *x, int8_t *y, size_t n);            /* max(x, 0) */
void o2c_clip_i8(const int8_t *x, int8_t *y, size_t n, int8_t lo, int8_t hi);
void o2c_abs_i8(const int8_t *x, int8_t *y, size_t n);             /* |-128| -> 127 */
void o2c_neg_i8(const int8_t *x, int8_t *y, size_t n);             /* -(-128) -> 127 */

/* ---- int8 binary (broadcasting, saturating) ----------------------------- */

void o2c_add_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y);
void o2c_sub_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y);
void o2c_mul_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y);
void o2c_max_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y);
void o2c_min_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y);

#endif /* O2C_OPS_ELEMENTWISE_H */
