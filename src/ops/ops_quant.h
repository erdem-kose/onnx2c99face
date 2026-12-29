/*
 * ops_quant.h - int8 quantization: QuantizeLinear, DequantizeLinear and the
 * quantized element-wise QLinearAdd / QLinearMul.
 *
 * Linear quantization: real = (q - zero_point) * scale.
 * QuantizeLinear: q = saturate(round_half_even(x / scale) + zero_point);
 * a NaN input produces 0 (see o2c_sat_i8_f32).
 */
#ifndef O2C_OPS_QUANT_H
#define O2C_OPS_QUANT_H

#include "ops_common.h"

/* Per-tensor. x and y must not overlap. */
void o2c_quantize_linear_f32_i8(const float *O2C_RESTRICT x, int8_t *O2C_RESTRICT y,
                                size_t n, float scale, int8_t zero_point);
void o2c_dequantize_linear_i8_f32(const int8_t *O2C_RESTRICT x, float *O2C_RESTRICT y,
                                  size_t n, float scale, int8_t zero_point);

/*
 * Per-axis: the tensor is viewed as [outer, channels, inner] and channel c
 * uses scale[c] / zero_point[c] (ONNX `axis` attribute; e.g. per-output-
 * channel conv weights are outer = 1, channels = M, inner = C*KH*KW).
 */
void o2c_quantize_linear_axis_f32_i8(const float *O2C_RESTRICT x,
                                     int8_t *O2C_RESTRICT y, size_t outer,
                                     size_t channels, size_t inner,
                                     const float *scale, const int8_t *zero_point);
void o2c_dequantize_linear_axis_i8_f32(const int8_t *O2C_RESTRICT x,
                                       float *O2C_RESTRICT y, size_t outer,
                                       size_t channels, size_t inner,
                                       const float *scale, const int8_t *zero_point);

/*
 * QLinearAdd / QLinearMul (com.microsoft domain, as produced by ONNX Runtime
 * quantization tools), broadcasting per the o2c_bcast plan:
 *   y = quantize(op(dequantize(a), dequantize(b)), y_scale, y_zp)
 * May run in place.
 */
void o2c_qlinear_add_i8(const o2c_bcast *bc,
                        const int8_t *a, float a_scale, int8_t a_zp,
                        const int8_t *b, float b_scale, int8_t b_zp,
                        int8_t *y, float y_scale, int8_t y_zp);
void o2c_qlinear_mul_i8(const o2c_bcast *bc,
                        const int8_t *a, float a_scale, int8_t a_zp,
                        const int8_t *b, float b_scale, int8_t b_zp,
                        int8_t *y, float y_scale, int8_t y_zp);

#endif /* O2C_OPS_QUANT_H */
