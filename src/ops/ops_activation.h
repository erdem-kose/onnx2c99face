/*
 * ops_activation.h - nonlinear activations and normalization (fp32).
 *
 * Softmax / LogSoftmax follow opset-13 semantics: normalization along one
 * axis. The tensor is viewed as [outer, axis_len, inner], where
 * outer = prod(dims[:axis]) and inner = prod(dims[axis+1:]).
 */
#ifndef O2C_OPS_ACTIVATION_H
#define O2C_OPS_ACTIVATION_H

#include "ops_common.h"

/* Element-wise; may run in place. */
void o2c_sigmoid_f32(const float *x, float *y, size_t n);
void o2c_tanh_f32(const float *x, float *y, size_t n);
/* y = max(0, min(1, alpha * x + beta)); ONNX defaults alpha 0.2, beta 0.5. */
void o2c_hard_sigmoid_f32(const float *x, float *y, size_t n, float alpha, float beta);

/* Numerically stable (max-subtracted). x and y must not overlap. */
void o2c_softmax_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                     size_t outer, size_t axis_len, size_t inner);
void o2c_log_softmax_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                         size_t outer, size_t axis_len, size_t inner);

/*
 * BatchNormalization, inference mode, x viewed as [N, C, spatial]:
 *   y = scale[c] * (x - mean[c]) / sqrt(var[c] + epsilon) + bias[c]
 * May run in place.
 */
void o2c_batch_norm_f32(const float *x, float *y, size_t N, size_t C, size_t spatial,
                        const float *scale, const float *bias, const float *mean,
                        const float *var, float epsilon);

#endif /* O2C_OPS_ACTIVATION_H */
