/*
 * ops_elementwise.c - unary and broadcasting binary element-wise operators.
 */
#include <math.h>

#include "ops_elementwise.h"

/* ---- fp32 unary --------------------------------------------------------- */

void o2c_identity_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = x[i];
    }
}

void o2c_relu_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = fmaxf(x[i], 0.0f);
    }
}

void o2c_leaky_relu_f32(const float *x, float *y, size_t n, float alpha)
{
    size_t i;
    for (i = 0; i < n; i++) {
        const float v = x[i];
        y[i] = (v >= 0.0f) ? v : alpha * v;
    }
}

void o2c_clip_f32(const float *x, float *y, size_t n, float lo, float hi)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = fminf(fmaxf(x[i], lo), hi);
    }
}

void o2c_abs_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = fabsf(x[i]);
    }
}

void o2c_neg_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = -x[i];
    }
}

void o2c_floor_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = floorf(x[i]);
    }
}

void o2c_ceil_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = ceilf(x[i]);
    }
}

void o2c_sqrt_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = sqrtf(x[i]);
    }
}

void o2c_exp_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = expf(x[i]);
    }
}

void o2c_log_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = logf(x[i]);
    }
}

void o2c_reciprocal_f32(const float *x, float *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = 1.0f / x[i];
    }
}

/* ---- binary dispatch ---------------------------------------------------- */

typedef enum {
    O2C_BIN_ADD,
    O2C_BIN_SUB,
    O2C_BIN_MUL,
    O2C_BIN_DIV,
    O2C_BIN_MAX,
    O2C_BIN_MIN
} o2c_binop;

static float bin_f32(o2c_binop op, float a, float b)
{
    switch (op) {
    case O2C_BIN_ADD:
        return a + b;
    case O2C_BIN_SUB:
        return a - b;
    case O2C_BIN_MUL:
        return a * b;
    case O2C_BIN_DIV:
        return a / b;
    case O2C_BIN_MAX:
        return fmaxf(a, b);
    default:
        return fminf(a, b);
    }
}

/* int8 operands are widened to int32 first, so no intermediate overflows;
 * the result is saturated back to int8. Division is intentionally absent
 * (integer Div has truncation/zero-divisor semantics best left to the
 * caller). */
static int8_t bin_i8(o2c_binop op, int8_t a, int8_t b)
{
    const int32_t wa = (int32_t)a;
    const int32_t wb = (int32_t)b;
    int32_t r;

    switch (op) {
    case O2C_BIN_ADD:
        r = wa + wb;
        break;
    case O2C_BIN_SUB:
        r = wa - wb;
        break;
    case O2C_BIN_MUL:
        r = wa * wb;
        break;
    case O2C_BIN_MAX:
        r = (wa > wb) ? wa : wb;
        break;
    default:
        r = (wa < wb) ? wa : wb;
        break;
    }
    return o2c_sat_i8_i32(r);
}

static void binary_f32(o2c_binop op, const o2c_bcast *bc, const float *a,
                       const float *b, float *y)
{
    size_t i;

    if (bc->trivial) {
        for (i = 0; i < bc->count; i++) {
            y[i] = bin_f32(op, a[i], b[i]);
        }
    } else {
        o2c_bcast_iter it;
        o2c_bcast_iter_init(&it);
        for (i = 0; i < bc->count; i++) {
            y[i] = bin_f32(op, a[it.ia], b[it.ib]);
            o2c_bcast_iter_next(bc, &it);
        }
    }
}

static void binary_i8(o2c_binop op, const o2c_bcast *bc, const int8_t *a,
                      const int8_t *b, int8_t *y)
{
    size_t i;

    if (bc->trivial) {
        for (i = 0; i < bc->count; i++) {
            y[i] = bin_i8(op, a[i], b[i]);
        }
    } else {
        o2c_bcast_iter it;
        o2c_bcast_iter_init(&it);
        for (i = 0; i < bc->count; i++) {
            y[i] = bin_i8(op, a[it.ia], b[it.ib]);
            o2c_bcast_iter_next(bc, &it);
        }
    }
}

/* ---- fp32 binary -------------------------------------------------------- */

void o2c_add_f32(const o2c_bcast *bc, const float *a, const float *b, float *y)
{
    binary_f32(O2C_BIN_ADD, bc, a, b, y);
}

void o2c_sub_f32(const o2c_bcast *bc, const float *a, const float *b, float *y)
{
    binary_f32(O2C_BIN_SUB, bc, a, b, y);
}

void o2c_mul_f32(const o2c_bcast *bc, const float *a, const float *b, float *y)
{
    binary_f32(O2C_BIN_MUL, bc, a, b, y);
}

void o2c_div_f32(const o2c_bcast *bc, const float *a, const float *b, float *y)
{
    binary_f32(O2C_BIN_DIV, bc, a, b, y);
}

void o2c_max_f32(const o2c_bcast *bc, const float *a, const float *b, float *y)
{
    binary_f32(O2C_BIN_MAX, bc, a, b, y);
}

void o2c_min_f32(const o2c_bcast *bc, const float *a, const float *b, float *y)
{
    binary_f32(O2C_BIN_MIN, bc, a, b, y);
}

/* ---- int8 unary --------------------------------------------------------- */

void o2c_identity_i8(const int8_t *x, int8_t *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = x[i];
    }
}

void o2c_relu_i8(const int8_t *x, int8_t *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = (x[i] > 0) ? x[i] : (int8_t)0;
    }
}

void o2c_clip_i8(const int8_t *x, int8_t *y, size_t n, int8_t lo, int8_t hi)
{
    size_t i;
    for (i = 0; i < n; i++) {
        int8_t v = x[i];
        if (v < lo) {
            v = lo;
        }
        if (v > hi) {
            v = hi;
        }
        y[i] = v;
    }
}

void o2c_abs_i8(const int8_t *x, int8_t *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        const int32_t v = (int32_t)x[i];
        y[i] = o2c_sat_i8_i32((v < 0) ? -v : v);
    }
}

void o2c_neg_i8(const int8_t *x, int8_t *y, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        y[i] = o2c_sat_i8_i32(-(int32_t)x[i]);
    }
}

/* ---- int8 binary -------------------------------------------------------- */

void o2c_add_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y)
{
    binary_i8(O2C_BIN_ADD, bc, a, b, y);
}

void o2c_sub_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y)
{
    binary_i8(O2C_BIN_SUB, bc, a, b, y);
}

void o2c_mul_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y)
{
    binary_i8(O2C_BIN_MUL, bc, a, b, y);
}

void o2c_max_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y)
{
    binary_i8(O2C_BIN_MAX, bc, a, b, y);
}

void o2c_min_i8(const o2c_bcast *bc, const int8_t *a, const int8_t *b, int8_t *y)
{
    binary_i8(O2C_BIN_MIN, bc, a, b, y);
}
