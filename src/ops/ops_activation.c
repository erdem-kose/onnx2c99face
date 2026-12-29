/*
 * ops_activation.c - nonlinear activations and normalization (fp32).
 */
#include <math.h>

#include "ops_activation.h"

void o2c_sigmoid_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        /* expf(-x) overflows to +inf for very negative x, giving 0 - the
         * correct limit - so no special casing is needed. */
        y[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

void o2c_tanh_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = tanhf(x[i]);
    }
}

void o2c_hard_sigmoid_f32(const float *x, float *y, size_t n, float alpha, float beta)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = fmaxf(0.0f, fminf(1.0f, alpha * x[i] + beta));
    }
}

/* Shared body: log_form == 0 -> softmax, 1 -> log-softmax. */
static void softmax_impl(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                         size_t outer, size_t axis_len, size_t inner, int log_form)
{
    size_t o, k, j;

    if (axis_len == 0u) {
        return;
    }
    for (o = 0; o < outer; o++) {
        for (j = 0; j < inner; j++) {
            const size_t base = o * axis_len * inner + j;
            float maxv = x[base];
            float sum = 0.0f;

            for (k = 1; k < axis_len; k++) {
                const float v = x[base + k * inner];
                if (v > maxv) {
                    maxv = v;
                }
            }
            for (k = 0; k < axis_len; k++) {
                const float e = expf(x[base + k * inner] - maxv);
                sum += e;
                if (!log_form) {
                    y[base + k * inner] = e;
                }
            }
            if (log_form) {
                const float lse = logf(sum);
                for (k = 0; k < axis_len; k++) {
                    y[base + k * inner] = x[base + k * inner] - maxv - lse;
                }
            } else {
                for (k = 0; k < axis_len; k++) {
                    y[base + k * inner] /= sum;
                }
            }
        }
    }
}

void o2c_softmax_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                     size_t outer, size_t axis_len, size_t inner)
{
    softmax_impl(x, y, outer, axis_len, inner, 0);
}

void o2c_log_softmax_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                         size_t outer, size_t axis_len, size_t inner)
{
    softmax_impl(x, y, outer, axis_len, inner, 1);
}

void o2c_batch_norm_f32(const float *x, float *y, size_t N, size_t C, size_t spatial,
                        const float *scale, const float *bias, const float *mean,
                        const float *var, float epsilon)
{
    size_t n, c, s;

    for (c = 0; c < C; c++) {
        /* Fold to y = x * k + d per channel. */
        const float k = scale[c] / sqrtf(var[c] + epsilon);
        const float d = bias[c] - mean[c] * k;
        for (n = 0; n < N; n++) {
            const size_t base = (n * C + c) * spatial;
            for (s = 0; s < spatial; s++) {
                y[base + s] = x[base + s] * k + d;
            }
        }
    }
}
