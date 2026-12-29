# Operator library (`src/ops`, `libonnx2c99_ops`)

Portable C99 kernels for the simplest ONNX operators, in fp32 and int8.
The library is standalone: link `onnx2c99_ops` and include `ops.h`.

## Rules

The library obeys the generated-code rules in [CODEGEN.md](CODEGEN.md),
and the build enforces them (`-std=c99 -Werror -Wconversion -Wshadow
-Wfloat-equal ...` on GCC/Clang):

- Only `<stddef.h>`, `<stdint.h>` and `<math.h>`. No `malloc`, recursion,
  I/O, global state, `goto` or `setjmp`.
- **No CPU-specific code**: no intrinsics, inline assembly, `-march` flags,
  endianness or alignment assumptions.
- **No implementation-defined integer behavior**: values are clamped before
  every narrowing conversion, and there are no signed right shifts. Integer
  products accumulate in `int64_t`, so signed overflow (undefined behavior)
  cannot happen.
- Rounding is round-half-to-even, done in plain C. It does not depend on
  the floating-point environment's rounding mode.
- All buffers are caller-provided, flat and row-major (NCHW).

## Naming

`o2c_<op>_<type>`:

| Suffix | Meaning |
|--------|---------|
| `_f32` | fp32 tensors |
| `_i8`  | int8 tensors, ONNX integer semantics, **saturating** on overflow (ONNX leaves it unspecified; saturation is the well-defined choice) |
| `o2c_qlinear_*_i8`, `o2c_quantize_*`, `o2c_dequantize_*` | quantized int8: `real = (q - zero_point) * scale` |

## Operators

| ONNX op | fp32 | int8 |
|---------|------|------|
| Identity / Reshape / Flatten / Squeeze | `o2c_identity_f32` | `o2c_identity_i8` |
| Relu | `o2c_relu_f32` | `o2c_relu_i8` |
| LeakyRelu | `o2c_leaky_relu_f32` | |
| Clip | `o2c_clip_f32` | `o2c_clip_i8` |
| Abs, Neg | `o2c_abs_f32`, `o2c_neg_f32` | `o2c_abs_i8`, `o2c_neg_i8` |
| Floor, Ceil, Sqrt, Exp, Log, Reciprocal | `o2c_floor_f32` ... | |
| Add, Sub, Mul (broadcast) | `o2c_add_f32` ... | `o2c_add_i8` ... (saturating) |
| Div (broadcast) | `o2c_div_f32` | |
| Max, Min (broadcast) | `o2c_max_f32`, `o2c_min_f32` | `o2c_max_i8`, `o2c_min_i8` |
| Sigmoid, Tanh, HardSigmoid | `o2c_sigmoid_f32` ... | |
| Softmax, LogSoftmax (any axis) | `o2c_softmax_f32`, `o2c_log_softmax_f32` | |
| BatchNormalization (inference) | `o2c_batch_norm_f32` | |
| MatMul (2-D) | `o2c_matmul_f32` | |
| Gemm | `o2c_gemm_f32` | |
| MatMulInteger | | `o2c_matmul_integer_i8` (int32 out) |
| QLinearMatMul | | `o2c_qlinear_matmul_i8` (per-tensor or per-column b) |
| Conv (2-D, groups, dilation, pads) | `o2c_conv2d_f32` | |
| QLinearConv | | `o2c_qlinear_conv2d_i8` (per-channel weights, int32 bias) |
| MaxPool (2-D) | `o2c_maxpool2d_f32` | `o2c_maxpool2d_i8` |
| AveragePool (2-D) | `o2c_avgpool2d_f32` | `o2c_qlinear_avgpool2d_i8` |
| GlobalAveragePool | `o2c_global_avgpool_f32` | `o2c_qlinear_global_avgpool_i8` |
| GlobalMaxPool | `o2c_global_maxpool_f32` | `o2c_global_maxpool_i8` |
| Transpose (N-D) | `o2c_transpose_f32` | `o2c_transpose_i8` |
| Concat | `o2c_concat_f32` | `o2c_concat_i8` |
| QuantizeLinear | | `o2c_quantize_linear_f32_i8`, `..._axis_...` |
| DequantizeLinear | | `o2c_dequantize_linear_i8_f32`, `..._axis_...` |
| QLinearAdd, QLinearMul (com.microsoft) | | `o2c_qlinear_add_i8`, `o2c_qlinear_mul_i8` |

Broadcasting binary ops take an `o2c_bcast` plan built once by
`o2c_bcast_init`. Conv and pooling take a geometry struct validated once by
`o2c_conv2d_init` / `o2c_pool2d_init`, which also computes the output size.
Because all of these depend only on shapes, they can be computed at code
generation time.

## Example

```c
#include "ops.h"

static const size_t xd[] = {2, 3}, bd[] = {3};
float x[6], b[3], y[6];
o2c_bcast bc;

if (o2c_bcast_init(&bc, xd, 2, bd, 1) == O2C_OK) {
    o2c_add_f32(&bc, x, b, y);   /* y = x + b, b broadcast over rows */
    o2c_relu_f32(y, y, 6);       /* element-wise kernels run in place */
}
```

## Building and linking

```sh
cmake -B build                            # static: libonnx2c99_ops.a / onnx2c99_ops.lib
cmake -B build -DONNX2C99_OPS_SHARED=ON   # shared: .so / .dylib / .dll
cmake --build build
cmake --install build --prefix /opt/onnx2c99
#   -> lib/libonnx2c99_ops.*, include/onnx2c99_ops/ops.h
```

In-tree CMake projects use `target_link_libraries(app PRIVATE onnx2c99_ops)`.
`libm` is linked for you on POSIX.

## Tests

`tests/test_ops.c` checks every kernel against hand-computed expected
values. The cases cover broadcasting, padding, stride, dilation, groups,
per-channel quantization, round-half-to-even ties, saturation and NaN. It
runs as the `ops_unit` ctest.
