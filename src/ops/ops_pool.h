/*
 * ops_pool.h - 2-D pooling, NCHW: MaxPool, AveragePool, GlobalAveragePool,
 * GlobalMaxPool (fp32 and int8).
 *
 * Explicit padding, floor output rounding (ceil_mode = 0). Fill the geometry
 * fields, then call o2c_pool2d_init once to validate them and compute
 * OH / OW.
 *
 * int8 MaxPool / GlobalMaxPool work directly on quantized data (max is
 * monotonic, so input and output share scale and zero point). The int8
 * average pools are quantized: they dequantize, average, and requantize.
 */
#ifndef O2C_OPS_POOL_H
#define O2C_OPS_POOL_H

#include "ops_common.h"

typedef struct {
    size_t N, C, H, W;        /* input [N, C, H, W] */
    size_t KH, KW;            /* kernel */
    size_t SH, SW;            /* strides (>= 1) */
    size_t PT, PL, PB, PR;    /* pads: top, left, bottom, right */
    size_t DH, DW;            /* dilations (>= 1; MaxPool, AveragePool >= opset 19) */
    int    count_include_pad; /* AveragePool: padded taps count in the divisor */
    size_t OH, OW;            /* set by o2c_pool2d_init */
} o2c_pool2d_params;

/* Validates the geometry (pads must be smaller than the dilated kernel, as
 * ONNX requires) and fills OH / OW. O2C_OK or O2C_EINVAL. */
int o2c_pool2d_init(o2c_pool2d_params *p);

void o2c_maxpool2d_f32(const o2c_pool2d_params *p, const float *O2C_RESTRICT x,
                       float *O2C_RESTRICT y);
void o2c_maxpool2d_i8(const o2c_pool2d_params *p, const int8_t *O2C_RESTRICT x,
                      int8_t *O2C_RESTRICT y);

void o2c_avgpool2d_f32(const o2c_pool2d_params *p, const float *O2C_RESTRICT x,
                       float *O2C_RESTRICT y);
/* Quantized average pool (QLinearAveragePool); padding is real zero. */
void o2c_qlinear_avgpool2d_i8(const o2c_pool2d_params *p,
                              const int8_t *O2C_RESTRICT x, float x_scale, int8_t x_zp,
                              int8_t *O2C_RESTRICT y, float y_scale, int8_t y_zp);

/* Global pools over [NC, spatial] -> [NC] (N*C rows of H*W elements). */
void o2c_global_avgpool_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                            size_t nc, size_t spatial);
void o2c_global_maxpool_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                            size_t nc, size_t spatial);
void o2c_global_maxpool_i8(const int8_t *O2C_RESTRICT x, int8_t *O2C_RESTRICT y,
                           size_t nc, size_t spatial);
/* QLinearGlobalAveragePool. */
void o2c_qlinear_global_avgpool_i8(const int8_t *O2C_RESTRICT x, float x_scale,
                                   int8_t x_zp, int8_t *O2C_RESTRICT y, float y_scale,
                                   int8_t y_zp, size_t nc, size_t spatial);

#endif /* O2C_OPS_POOL_H */
