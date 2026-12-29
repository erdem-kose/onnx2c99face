/*
 * ops_quant.c - int8 quantize / dequantize and quantized element-wise ops.
 */
#include "ops_quant.h"

void o2c_quantize_linear_f32_i8(const float *O2C_RESTRICT x, int8_t *O2C_RESTRICT y,
                                size_t n, float scale, int8_t zero_point)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = o2c_quantize_one(x[i], scale, zero_point);
    }
}

void o2c_dequantize_linear_i8_f32(const int8_t *O2C_RESTRICT x, float *O2C_RESTRICT y,
                                  size_t n, float scale, int8_t zero_point)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = (float)((int32_t)x[i] - (int32_t)zero_point) * scale;
    }
}

void o2c_quantize_linear_axis_f32_i8(const float *O2C_RESTRICT x,
                                     int8_t *O2C_RESTRICT y, size_t outer,
                                     size_t channels, size_t inner,
                                     const float *scale, const int8_t *zero_point)
{
    size_t o, c, k;
    for (o = 0; o < outer; o++) {
        for (c = 0; c < channels; c++) {
            const size_t base = (o * channels + c) * inner;
            for (k = 0; k < inner; k++) {
                y[base + k] = o2c_quantize_one(x[base + k], scale[c], zero_point[c]);
            }
        }
    }
}

void o2c_dequantize_linear_axis_i8_f32(const int8_t *O2C_RESTRICT x,
                                       float *O2C_RESTRICT y, size_t outer,
                                       size_t channels, size_t inner,
                                       const float *scale, const int8_t *zero_point)
{
    size_t o, c, k;
    for (o = 0; o < outer; o++) {
        for (c = 0; c < channels; c++) {
            const size_t base = (o * channels + c) * inner;
            const int32_t zp = (int32_t)zero_point[c];
            for (k = 0; k < inner; k++) {
                y[base + k] = (float)((int32_t)x[base + k] - zp) * scale[c];
            }
        }
    }
}

typedef enum { QOP_ADD, QOP_MUL } qop;

static void qlinear_binary(qop op, const o2c_bcast *bc,
                           const int8_t *a, float a_scale, int8_t a_zp,
                           const int8_t *b, float b_scale, int8_t b_zp,
                           int8_t *y, float y_scale, int8_t y_zp)
{
    o2c_bcast_iter it;
    size_t i;

    o2c_bcast_iter_init(&it);
    for (i = 0; i < bc->count; i++) {
        const size_t ia = bc->trivial ? i : it.ia;
        const size_t ib = bc->trivial ? i : it.ib;
        const float av = (float)((int32_t)a[ia] - (int32_t)a_zp) * a_scale;
        const float bv = (float)((int32_t)b[ib] - (int32_t)b_zp) * b_scale;
        const float r = (op == QOP_ADD) ? (av + bv) : (av * bv);
        y[i] = o2c_quantize_one(r, y_scale, y_zp);
        if (!bc->trivial) {
            o2c_bcast_iter_next(bc, &it);
        }
    }
}

void o2c_qlinear_add_i8(const o2c_bcast *bc,
                        const int8_t *a, float a_scale, int8_t a_zp,
                        const int8_t *b, float b_scale, int8_t b_zp,
                        int8_t *y, float y_scale, int8_t y_zp)
{
    qlinear_binary(QOP_ADD, bc, a, a_scale, a_zp, b, b_scale, b_zp, y, y_scale, y_zp);
}

void o2c_qlinear_mul_i8(const o2c_bcast *bc,
                        const int8_t *a, float a_scale, int8_t a_zp,
                        const int8_t *b, float b_scale, int8_t b_zp,
                        int8_t *y, float y_scale, int8_t y_zp)
{
    qlinear_binary(QOP_MUL, bc, a, a_scale, a_zp, b, b_scale, b_zp, y, y_scale, y_zp);
}
