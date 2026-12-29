/*
 * ops.h - umbrella header of the onnx2c99 operator library (libonnx2c99_ops).
 *
 * Portable, FACE-style C99 kernels for the simplest ONNX operators in fp32
 * and int8. See ops_common.h for the conventions (naming, saturation,
 * quantization, aliasing) and docs/OPS.md for the operator table.
 */
#ifndef O2C_OPS_H
#define O2C_OPS_H

#include "ops_common.h"
#include "ops_elementwise.h"
#include "ops_activation.h"
#include "ops_matmul.h"
#include "ops_conv.h"
#include "ops_pool.h"
#include "ops_layout.h"
#include "ops_quant.h"

#endif /* O2C_OPS_H */
