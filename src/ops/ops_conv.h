/*
 * ops_conv.h - 2-D convolution, NCHW: Conv (fp32) and QLinearConv (int8).
 *
 * Weights are [M, C/group, KH, KW]. Explicit padding only (auto_pad NOTSET);
 * an auto_pad SAME_* model is handled by computing the pads at generation
 * time. Fill the geometry fields, then call o2c_conv2d_init once to
 * validate them and compute OH / OW.
 */
#ifndef O2C_OPS_CONV_H
#define O2C_OPS_CONV_H

#include "ops_common.h"

typedef struct {
    size_t N, C, H, W;        /* input  [N, C, H, W] */
    size_t M;                 /* output channels (filters) */
    size_t KH, KW;            /* kernel */
    size_t SH, SW;            /* strides (>= 1) */
    size_t PT, PL, PB, PR;    /* pads: top, left, bottom, right */
    size_t DH, DW;            /* dilations (>= 1) */
    size_t group;             /* >= 1, divides C and M */
    size_t OH, OW;            /* output spatial size: set by o2c_conv2d_init */
} o2c_conv2d_params;

/* Validates the geometry and fills OH / OW. O2C_OK or O2C_EINVAL. */
int o2c_conv2d_init(o2c_conv2d_params *p);

/* y[N, M, OH, OW] = conv(x, w) + bias[M]; bias may be NULL. */
void o2c_conv2d_f32(const o2c_conv2d_params *p, const float *O2C_RESTRICT x,
                    const float *O2C_RESTRICT w, const float *O2C_RESTRICT bias,
                    float *O2C_RESTRICT y);

/*
 * QLinearConv. w_scale / w_zp hold n_wq values: 1 (per-tensor) or M (per
 * output channel). bias (may be NULL) is int32 with scale x_scale*w_scale
 * and zero point 0, as ONNX specifies. Padding contributes x_zp (i.e. real
 * zero). Accumulation is exact (int64); requantization in fp32 with
 * round-half-to-even.
 */
void o2c_qlinear_conv2d_i8(const o2c_conv2d_params *p,
                           const int8_t *O2C_RESTRICT x, float x_scale, int8_t x_zp,
                           const int8_t *O2C_RESTRICT w, const float *w_scale,
                           const int8_t *w_zp, size_t n_wq,
                           const int32_t *O2C_RESTRICT bias,
                           int8_t *O2C_RESTRICT y, float y_scale, int8_t y_zp);

#endif /* O2C_OPS_CONV_H */
