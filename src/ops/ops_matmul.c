/*
 * ops_matmul.c - matrix products (fp32 and int8).
 */
#include "ops_matmul.h"

void o2c_matmul_f32(const float *O2C_RESTRICT a, const float *O2C_RESTRICT b,
                    float *O2C_RESTRICT y, size_t M, size_t K, size_t N)
{
    size_t i, j, k;

    for (i = 0; i < M; i++) {
        for (j = 0; j < N; j++) {
            float acc = 0.0f;
            for (k = 0; k < K; k++) {
                acc += a[i * K + k] * b[k * N + j];
            }
            y[i * N + j] = acc;
        }
    }
}

void o2c_gemm_f32(const o2c_gemm_params *p, const float *O2C_RESTRICT a,
                  const float *O2C_RESTRICT b, const float *O2C_RESTRICT c,
                  float *O2C_RESTRICT y)
{
    const size_t M = p->M;
    const size_t K = p->K;
    const size_t N = p->N;
    /* Element strides into C for the broadcast; 0 on a broadcast axis. */
    const size_t c_rs = (p->c_rows == 1u) ? 0u : p->c_cols;
    const size_t c_cs = (p->c_cols == 1u) ? 0u : 1u;
    size_t i, j, k;

    for (i = 0; i < M; i++) {
        for (j = 0; j < N; j++) {
            float acc = 0.0f;
            for (k = 0; k < K; k++) {
                const float av = p->trans_a ? a[k * M + i] : a[i * K + k];
                const float bv = p->trans_b ? b[j * K + k] : b[k * N + j];
                acc += av * bv;
            }
            acc *= p->alpha;
            if (c != NULL) {
                acc += p->beta * c[i * c_rs + j * c_cs];
            }
            y[i * N + j] = acc;
        }
    }
}

/* sum_k (a[i,k] - a_zp) * (b[k,j] - b_zp), exact in int64. */
static int64_t dot_i8(const int8_t *a, int8_t a_zp, const int8_t *b, int8_t b_zp,
                      size_t i, size_t j, size_t K, size_t N)
{
    int64_t acc = 0;
    size_t k;

    for (k = 0; k < K; k++) {
        const int32_t av = (int32_t)a[i * K + k] - (int32_t)a_zp;
        const int32_t bv = (int32_t)b[k * N + j] - (int32_t)b_zp;
        acc += (int64_t)(av * bv); /* |av * bv| <= 65536: fits in int32 */
    }
    return acc;
}

void o2c_matmul_integer_i8(const int8_t *O2C_RESTRICT a, int8_t a_zp,
                           const int8_t *O2C_RESTRICT b, const int8_t *b_zp, size_t n_bzp,
                           int32_t *O2C_RESTRICT y, size_t M, size_t K, size_t N)
{
    size_t i, j;

    for (i = 0; i < M; i++) {
        for (j = 0; j < N; j++) {
            const int8_t bz = b_zp[(n_bzp == 1u) ? 0u : j];
            y[i * N + j] = o2c_sat_i32_i64(dot_i8(a, a_zp, b, bz, i, j, K, N));
        }
    }
}

void o2c_qlinear_matmul_i8(const int8_t *O2C_RESTRICT a, float a_scale, int8_t a_zp,
                           const int8_t *O2C_RESTRICT b, const float *b_scale,
                           const int8_t *b_zp, size_t n_bq,
                           int8_t *O2C_RESTRICT y, float y_scale, int8_t y_zp,
                           size_t M, size_t K, size_t N)
{
    size_t i, j;

    for (j = 0; j < N; j++) {
        const size_t q = (n_bq == 1u) ? 0u : j;
        const float mult = a_scale * b_scale[q] / y_scale;
        for (i = 0; i < M; i++) {
            const int64_t acc = dot_i8(a, a_zp, b, b_zp[q], i, j, K, N);
            const float r = o2c_round_half_even_f32((float)acc * mult) + (float)y_zp;
            y[i * N + j] = o2c_sat_i8_f32(r);
        }
    }
}
