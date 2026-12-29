/*
 * ops_matmul.h - matrix products: MatMul, Gemm (fp32), MatMulInteger and
 * QLinearMatMul (int8).
 *
 * All matrices are row-major. Output buffers must not overlap inputs.
 * Integer products accumulate in int64, so no intermediate can overflow
 * (signed overflow would be undefined behavior in C).
 */
#ifndef O2C_OPS_MATMUL_H
#define O2C_OPS_MATMUL_H

#include "ops_common.h"

/* y[M,N] = a[M,K] x b[K,N]. */
void o2c_matmul_f32(const float *O2C_RESTRICT a, const float *O2C_RESTRICT b,
                    float *O2C_RESTRICT y, size_t M, size_t K, size_t N);

typedef struct {
    size_t M, K, N;   /* y is [M, N]; op(a) is [M, K]; op(b) is [K, N] */
    int    trans_a;   /* nonzero: a is stored [K, M] */
    int    trans_b;   /* nonzero: b is stored [N, K] */
    float  alpha;
    float  beta;
    size_t c_rows;    /* shape of C: rows 1 or M, cols 1 or N (broadcast);  */
    size_t c_cols;    /* ignored when c == NULL                             */
} o2c_gemm_params;

/* y = alpha * op(a) x op(b) + beta * C, C broadcast to [M, N]; c may be
 * NULL (no bias). */
void o2c_gemm_f32(const o2c_gemm_params *p, const float *O2C_RESTRICT a,
                  const float *O2C_RESTRICT b, const float *O2C_RESTRICT c,
                  float *O2C_RESTRICT y);

/*
 * MatMulInteger: y[M,N] = (a - a_zp) x (b - b_zp), int32 output (saturated).
 * b_zp holds n_bzp values: 1 (per-tensor) or N (per output column).
 */
void o2c_matmul_integer_i8(const int8_t *O2C_RESTRICT a, int8_t a_zp,
                           const int8_t *O2C_RESTRICT b, const int8_t *b_zp, size_t n_bzp,
                           int32_t *O2C_RESTRICT y, size_t M, size_t K, size_t N);

/*
 * QLinearMatMul:
 *   y = saturate(round((a_scale * b_scale[j] / y_scale)
 *                      * sum_k (a - a_zp)(b - b_zp[j])) + y_zp)
 * b_scale / b_zp hold n_bq values: 1 (per-tensor) or N (per column j).
 * Requantization is done in fp32 with round-half-to-even.
 */
void o2c_qlinear_matmul_i8(const int8_t *O2C_RESTRICT a, float a_scale, int8_t a_zp,
                           const int8_t *O2C_RESTRICT b, const float *b_scale,
                           const int8_t *b_zp, size_t n_bq,
                           int8_t *O2C_RESTRICT y, float y_scale, int8_t y_zp,
                           size_t M, size_t K, size_t N);

#endif /* O2C_OPS_MATMUL_H */
