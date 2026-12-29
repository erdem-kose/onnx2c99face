/*
 * ops_common.h - shared types and helpers of the onnx2c99 operator library.
 *
 * The library in src/ops is a set of plain, portable C99 kernels for the
 * simplest ONNX operators in fp32 and int8. It follows the same FACE-style
 * rules as the generated model code (docs/CODEGEN.md):
 *
 *   - strict ISO C99; only <stddef.h>, <stdint.h> and <math.h> are used
 *   - no dynamic allocation, no recursion, no I/O, no global state
 *   - no CPU-specific code: no intrinsics, no inline assembly, no
 *     endianness or alignment assumptions, no reliance on
 *     implementation-defined integer behavior (narrowing conversions are
 *     always clamped first; signed right shifts are never used)
 *   - all tensors are caller-allocated, flat, row-major (NCHW for 4-D)
 *
 * Naming: o2c_<op>_<type>, where <type> is
 *   f32  fp32 tensors (float)
 *   i8   int8 tensors with ONNX integer semantics. ONNX leaves integer
 *        overflow unspecified; these kernels SATURATE to [-128, 127]
 *        (e.g. o2c_neg_i8(-128) == 127), which is well-defined and the
 *        safer choice for safety-critical code.
 * Quantized operators carry their ONNX names (o2c_qlinear_matmul_i8, ...)
 * and use per-tensor (or, where ONNX allows it, per-axis) scale/zero_point:
 *   real = (q - zero_point) * scale
 *
 * Aliasing: element-wise kernels (unary ops, and binary ops whose output
 * has the same shape as the operand) may run in place, i.e. y == x. All
 * other kernels require non-overlapping buffers; their pointers are
 * declared O2C_RESTRICT.
 */
#ifndef O2C_OPS_COMMON_H
#define O2C_OPS_COMMON_H

#include <stddef.h>
#include <stdint.h>

/* `restrict` is a C99 keyword; degrade gracefully for C++ / C89 users. */
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 199901L)
#define O2C_RESTRICT restrict
#else
#define O2C_RESTRICT
#endif

/* Maximum tensor rank handled by the N-D kernels (broadcast, transpose). */
#define O2C_MAX_DIMS 8

/* Status codes of the validating helpers (o2c_*_init, o2c_transpose_*). */
#define O2C_OK      0
#define O2C_EINVAL (-1)

/* ---- numpy-style broadcasting for binary element-wise ops ------------- */

/*
 * Broadcast plan for y = op(a, b). Build it once with o2c_bcast_init (it
 * can be built at code-generation time and emitted as a constant) and pass
 * it to the binary kernels. Strides are element strides into a / b, zero on
 * broadcast axes.
 */
typedef struct {
    int    ndim;                       /* output rank, 1..O2C_MAX_DIMS */
    size_t out_dims[O2C_MAX_DIMS];
    size_t a_strides[O2C_MAX_DIMS];
    size_t b_strides[O2C_MAX_DIMS];
    size_t count;                      /* product of out_dims */
    int    trivial;                    /* a, b and y all have `count` elems */
} o2c_bcast;

/*
 * Fills *bc for operands of shape a_dims[a_ndim] and b_dims[b_ndim]
 * (rank 0 = scalar). Returns O2C_OK, or O2C_EINVAL when the shapes do not
 * broadcast, a dimension is 0, or the rank exceeds O2C_MAX_DIMS.
 */
int o2c_bcast_init(o2c_bcast *bc, const size_t *a_dims, int a_ndim,
                   const size_t *b_dims, int b_ndim);

/* Iteration state over a broadcast output (internal to the kernels, but
 * public so that generated code can reuse it). */
typedef struct {
    size_t idx[O2C_MAX_DIMS];
    size_t ia;  /* current element offset into a */
    size_t ib;  /* current element offset into b */
} o2c_bcast_iter;

void o2c_bcast_iter_init(o2c_bcast_iter *it);
void o2c_bcast_iter_next(const o2c_bcast *bc, o2c_bcast_iter *it);

/* ---- scalar helpers ----------------------------------------------------- */

/* Rounds to the nearest integer, ties to even (the rounding ONNX specifies
 * for QuantizeLinear). Independent of the floating-point environment's
 * current rounding mode. NaN is returned unchanged. */
float o2c_round_half_even_f32(float v);

/* Converts to int8 with saturation; NaN maps to 0. `v` should already be
 * integral (see o2c_round_half_even_f32). */
int8_t o2c_sat_i8_f32(float v);

/* Saturates a 32-bit / 64-bit integer to int8 / int32. */
int8_t  o2c_sat_i8_i32(int32_t v);
int32_t o2c_sat_i32_i64(int64_t v);

/* Quantizes one real value: saturate(round_half_even(v / scale) + zp). */
int8_t o2c_quantize_one(float v, float scale, int8_t zero_point);

#endif /* O2C_OPS_COMMON_H */
