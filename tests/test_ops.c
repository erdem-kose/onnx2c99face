/*
 * test_ops.c - unit tests for the operator library in src/ops.
 *
 * Every expected value below was worked out by hand (the arithmetic is in
 * the comments), so the tests are independent of the kernels' own loops.
 * Built with the same strict C99 flags as the generated model code.
 *
 * Exit status 0 when every check passes.
 */
#include <math.h>
#include <stdio.h>

#include "ops.h"

static int g_checks;
static int g_failures;

static void check_f32(const char *what, const float *got, const float *want, size_t n)
{
    size_t i;
    g_checks++;
    for (i = 0; i < n; i++) {
        const float tol = 1e-5f * (1.0f + fabsf(want[i]));
        if (!(fabsf(got[i] - want[i]) <= tol)) {
            printf("FAIL %s[%u]: got %.8g want %.8g\n", what, (unsigned)i,
                   (double)got[i], (double)want[i]);
            g_failures++;
            return;
        }
    }
}

static void check_i8(const char *what, const int8_t *got, const int8_t *want, size_t n)
{
    size_t i;
    g_checks++;
    for (i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            printf("FAIL %s[%u]: got %d want %d\n", what, (unsigned)i, (int)got[i],
                   (int)want[i]);
            g_failures++;
            return;
        }
    }
}

static void check_i32(const char *what, const int32_t *got, const int32_t *want,
                      size_t n)
{
    size_t i;
    g_checks++;
    for (i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            printf("FAIL %s[%u]: got %ld want %ld\n", what, (unsigned)i,
                   (long)got[i], (long)want[i]);
            g_failures++;
            return;
        }
    }
}

static void check_int(const char *what, int got, int want)
{
    g_checks++;
    if (got != want) {
        printf("FAIL %s: got %d want %d\n", what, got, want);
        g_failures++;
    }
}

#define N_OF(a) (sizeof(a) / sizeof((a)[0]))

/* ---- common helpers ----------------------------------------------------- */

static void test_common(void)
{
    const float in[] = {0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, 2.4f, 2.6f, -2.6f, 7.0f};
    const float want[] = {0.0f, 2.0f, 2.0f, 0.0f, -2.0f, -2.0f, 2.0f, 3.0f, -3.0f, 7.0f};
    float got[N_OF(in)];
    size_t i;

    for (i = 0; i < N_OF(in); i++) {
        got[i] = o2c_round_half_even_f32(in[i]);
    }
    check_f32("round_half_even", got, want, N_OF(in));

    {
        const int8_t w[] = {127, -128, 0, 5, -5};
        int8_t g[5];
        g[0] = o2c_sat_i8_f32(200.0f);
        g[1] = o2c_sat_i8_f32(-200.0f);
        g[2] = o2c_sat_i8_f32(NAN);
        g[3] = o2c_sat_i8_f32(5.0f);
        g[4] = o2c_sat_i8_i32(-5);
        check_i8("sat_i8", g, w, 5);
    }
    {
        const int32_t w[] = {INT32_MAX, INT32_MIN, 42};
        int32_t g[3];
        g[0] = o2c_sat_i32_i64((int64_t)INT32_MAX + 10);
        g[1] = o2c_sat_i32_i64((int64_t)INT32_MIN - 10);
        g[2] = o2c_sat_i32_i64(42);
        check_i32("sat_i32", g, w, 3);
    }
}

/* ---- element-wise ------------------------------------------------------- */

static void test_unary_f32(void)
{
    const float x[] = {-2.0f, -0.5f, 0.0f, 1.5f, 4.0f};
    float y[5];

    {
        const float w[] = {0.0f, 0.0f, 0.0f, 1.5f, 4.0f};
        o2c_relu_f32(x, y, 5);
        check_f32("relu_f32", y, w, 5);
    }
    {
        const float w[] = {-0.2f, -0.05f, 0.0f, 1.5f, 4.0f};
        o2c_leaky_relu_f32(x, y, 5, 0.1f);
        check_f32("leaky_relu_f32", y, w, 5);
    }
    {
        const float w[] = {-1.0f, -0.5f, 0.0f, 1.0f, 1.0f};
        o2c_clip_f32(x, y, 5, -1.0f, 1.0f);
        check_f32("clip_f32", y, w, 5);
    }
    {
        const float w[] = {2.0f, 0.5f, 0.0f, 1.5f, 4.0f};
        o2c_abs_f32(x, y, 5);
        check_f32("abs_f32", y, w, 5);
    }
    {
        const float w[] = {2.0f, 0.5f, -0.0f, -1.5f, -4.0f};
        o2c_neg_f32(x, y, 5);
        check_f32("neg_f32", y, w, 5);
    }
    {
        const float w[] = {-2.0f, -1.0f, 0.0f, 1.0f, 4.0f};
        o2c_floor_f32(x, y, 5);
        check_f32("floor_f32", y, w, 5);
    }
    {
        const float w[] = {-2.0f, -0.0f, 0.0f, 2.0f, 4.0f};
        o2c_ceil_f32(x, y, 5);
        check_f32("ceil_f32", y, w, 5);
    }
    {
        const float sx[] = {0.0f, 1.0f, 4.0f, 2.25f};
        const float w[] = {0.0f, 1.0f, 2.0f, 1.5f};
        o2c_sqrt_f32(sx, y, 4);
        check_f32("sqrt_f32", y, w, 4);
    }
    {
        const float ex[] = {0.0f, 1.0f, -1.0f};
        const float w[] = {1.0f, 2.71828183f, 0.36787944f};
        float back[3];
        o2c_exp_f32(ex, y, 3);
        check_f32("exp_f32", y, w, 3);
        o2c_log_f32(y, back, 3); /* log(exp(x)) == x */
        check_f32("log_f32", back, ex, 3);
    }
    {
        const float rx[] = {2.0f, -4.0f, 0.5f};
        const float w[] = {0.5f, -0.25f, 2.0f};
        o2c_reciprocal_f32(rx, y, 3);
        check_f32("reciprocal_f32", y, w, 3);
    }
    {
        /* In place must work for element-wise kernels. */
        float buf[] = {-1.0f, 2.0f};
        const float w[] = {0.0f, 2.0f};
        o2c_relu_f32(buf, buf, 2);
        check_f32("relu_f32 in place", buf, w, 2);
    }
    {
        const float ix[] = {1.0f, 2.0f, 3.0f};
        o2c_identity_f32(ix, y, 3);
        check_f32("identity_f32", y, ix, 3);
    }
}

static void test_unary_i8(void)
{
    int8_t y[4];
    {
        const int8_t x[] = {-5, 0, 7, -128};
        const int8_t w[] = {0, 0, 7, 0};
        o2c_relu_i8(x, y, 4);
        check_i8("relu_i8", y, w, 4);
    }
    {
        const int8_t x[] = {-100, 0, 100, -10};
        const int8_t w[] = {-10, 0, 10, -10};
        o2c_clip_i8(x, y, 4, -10, 10);
        check_i8("clip_i8", y, w, 4);
    }
    {
        const int8_t x[] = {-128, -3, 5, 0};
        const int8_t w[] = {127, 3, 5, 0}; /* |-128| saturates */
        o2c_abs_i8(x, y, 4);
        check_i8("abs_i8", y, w, 4);
    }
    {
        const int8_t x[] = {-128, 127, 0, 1};
        const int8_t w[] = {127, -127, 0, -1}; /* -(-128) saturates */
        o2c_neg_i8(x, y, 4);
        check_i8("neg_i8", y, w, 4);
    }
    {
        const int8_t x[] = {1, -2, 3, -4};
        o2c_identity_i8(x, y, 4);
        check_i8("identity_i8", y, x, 4);
    }
}

static void test_binary(void)
{
    o2c_bcast bc;
    const size_t d23[] = {2, 3};
    const size_t d3[] = {3};
    const size_t d21[] = {2, 1};
    const size_t d13[] = {1, 3};
    const size_t d2[] = {2};
    const float a23[] = {1, 2, 3, 4, 5, 6};
    float y[6];

    /* [2,3] + [3]: row vector broadcast. */
    {
        const float b[] = {10, 20, 30};
        const float w[] = {11, 22, 33, 14, 25, 36};
        check_int("bcast [2,3]+[3]", o2c_bcast_init(&bc, d23, 2, d3, 1), O2C_OK);
        o2c_add_f32(&bc, a23, b, y);
        check_f32("add_f32 row bcast", y, w, 6);
    }
    /* [2,3] + [2,1]: column broadcast. */
    {
        const float b[] = {100, 200};
        const float w[] = {101, 102, 103, 204, 205, 206};
        o2c_bcast_init(&bc, d23, 2, d21, 2);
        o2c_add_f32(&bc, a23, b, y);
        check_f32("add_f32 col bcast", y, w, 6);
    }
    /* [2,1] * [1,3]: both operands broadcast (outer product). */
    {
        const float a[] = {1, 2};
        const float b[] = {10, 20, 30};
        const float w[] = {10, 20, 30, 20, 40, 60};
        o2c_bcast_init(&bc, d21, 2, d13, 2);
        check_int("bcast count", (int)bc.count, 6);
        o2c_mul_f32(&bc, a, b, y);
        check_f32("mul_f32 outer", y, w, 6);
    }
    /* [3] - scalar (rank 0). */
    {
        const float a[] = {1, 2, 3};
        const float s[] = {5};
        const float w[] = {-4, -3, -2};
        o2c_bcast_init(&bc, d3, 1, NULL, 0);
        o2c_sub_f32(&bc, a, s, y);
        check_f32("sub_f32 scalar", y, w, 3);
    }
    /* Same-shape div / max / min. */
    {
        const float a[] = {1, -4, 9};
        const float b[] = {2, 2, -3};
        o2c_bcast_init(&bc, d3, 1, d3, 1);
        check_int("bcast trivial", bc.trivial, 1);
        {
            const float w[] = {0.5f, -2.0f, -3.0f};
            o2c_div_f32(&bc, a, b, y);
            check_f32("div_f32", y, w, 3);
        }
        {
            const float w[] = {2, 2, 9};
            o2c_max_f32(&bc, a, b, y);
            check_f32("max_f32", y, w, 3);
        }
        {
            const float w[] = {1, -4, -3};
            o2c_min_f32(&bc, a, b, y);
            check_f32("min_f32", y, w, 3);
        }
    }
    check_int("bcast mismatch", o2c_bcast_init(&bc, d23, 2, d2, 1), O2C_EINVAL);

    /* int8, saturating. */
    {
        const int8_t a[] = {100, -100, 1};
        const int8_t b[] = {100, -100, 2};
        int8_t yi[3];
        o2c_bcast_init(&bc, d3, 1, d3, 1);
        {
            const int8_t w[] = {127, -128, 3};
            o2c_add_i8(&bc, a, b, yi);
            check_i8("add_i8 sat", yi, w, 3);
        }
        {
            const int8_t w[] = {0, 0, -1};
            o2c_sub_i8(&bc, a, b, yi);
            check_i8("sub_i8", yi, w, 3);
        }
        {
            const int8_t w[] = {127, 127, 2}; /* 10000 saturates */
            o2c_mul_i8(&bc, a, b, yi);
            check_i8("mul_i8 sat", yi, w, 3);
        }
    }
    {
        const int8_t a[] = {-128, 5, -7};
        const int8_t s[] = {-1};
        int8_t yi[3];
        o2c_bcast_init(&bc, d3, 1, NULL, 0);
        {
            const int8_t w[] = {127, -5, 7}; /* -128 * -1 = 128 saturates */
            o2c_mul_i8(&bc, a, s, yi);
            check_i8("mul_i8 scalar", yi, w, 3);
        }
        {
            const int8_t w[] = {-1, 5, -1};
            o2c_max_i8(&bc, a, s, yi);
            check_i8("max_i8", yi, w, 3);
        }
        {
            const int8_t w[] = {-128, -1, -7};
            o2c_min_i8(&bc, a, s, yi);
            check_i8("min_i8", yi, w, 3);
        }
    }
}

/* ---- activations -------------------------------------------------------- */

static void test_activation(void)
{
    float y[4];
    {
        const float x[] = {0.0f, 2.0f, -2.0f, -200.0f};
        /* 1 / (1 + e^-2) = 0.88079708 */
        const float w[] = {0.5f, 0.88079708f, 0.11920292f, 0.0f};
        o2c_sigmoid_f32(x, y, 4);
        check_f32("sigmoid_f32", y, w, 4);
    }
    {
        const float x[] = {0.0f, 1.0f, -1.0f};
        const float w[] = {0.0f, 0.76159416f, -0.76159416f};
        o2c_tanh_f32(x, y, 3);
        check_f32("tanh_f32", y, w, 3);
    }
    {
        const float x[] = {-10.0f, 0.0f, 10.0f, 1.0f};
        const float w[] = {0.0f, 0.5f, 1.0f, 0.7f};
        o2c_hard_sigmoid_f32(x, y, 4, 0.2f, 0.5f);
        check_f32("hard_sigmoid_f32", y, w, 4);
    }
    {
        const float x[] = {1.0f, 2.0f, 3.0f};
        const float w[] = {0.09003057f, 0.24472847f, 0.66524096f};
        const float wl[] = {-2.40760596f, -1.40760596f, -0.40760596f};
        o2c_softmax_f32(x, y, 1, 3, 1);
        check_f32("softmax_f32 last axis", y, w, 3);
        o2c_log_softmax_f32(x, y, 1, 3, 1);
        check_f32("log_softmax_f32", y, wl, 3);
    }
    {
        /* [2,2] along axis 0 (inner = 2): column {0,0} -> {.5,.5}; column
         * {1,3} -> {1/(1+e^2), e^2/(1+e^2)}. */
        const float x[] = {0.0f, 1.0f, 0.0f, 3.0f};
        const float w[] = {0.5f, 0.11920292f, 0.5f, 0.88079708f};
        o2c_softmax_f32(x, y, 1, 2, 2);
        check_f32("softmax_f32 axis 0", y, w, 4);
    }
    {
        /* ch0: 2*(x-1)/sqrt(4) + 0 = x-1; ch1: 1*(x-3)/sqrt(1) + 1 = x-2. */
        const float x[] = {1, 2, 3, 4};
        const float scale[] = {2, 1}, bias[] = {0, 1}, mean[] = {1, 3};
        const float var[] = {3.99f, 0.99f};
        const float w[] = {0, 1, 1, 2};
        o2c_batch_norm_f32(x, y, 1, 2, 2, scale, bias, mean, var, 0.01f);
        check_f32("batch_norm_f32", y, w, 4);
    }
}

/* ---- matrix products ---------------------------------------------------- */

static void test_matmul(void)
{
    /* a = [[1,2,3],[4,5,6]], b = [[7,8],[9,10],[11,12]]
     * a x b = [[58,64],[139,154]] */
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {7, 8, 9, 10, 11, 12};
    const float ab[] = {58, 64, 139, 154};
    float y[4];

    o2c_matmul_f32(a, b, y, 2, 3, 2);
    check_f32("matmul_f32", y, ab, 4);

    {
        /* Same product from transposed storage, alpha 2, beta .5, C [1,2]
         * row broadcast: 2*ab + .5*[10,20] = [[121,138],[283,318]]. */
        const float at[] = {1, 4, 2, 5, 3, 6};    /* a^T, [3,2] */
        const float bt[] = {7, 9, 11, 8, 10, 12}; /* b^T, [2,3] */
        const float c[] = {10, 20};
        const float w[] = {121, 138, 283, 318};
        o2c_gemm_params p;
        p.M = 2; p.K = 3; p.N = 2;
        p.trans_a = 1; p.trans_b = 1;
        p.alpha = 2.0f; p.beta = 0.5f;
        p.c_rows = 1; p.c_cols = 2;
        o2c_gemm_f32(&p, at, bt, c, y);
        check_f32("gemm_f32 trans+bcast", y, w, 4);

        /* No C, no transposes, alpha 1 == plain matmul. C [2,1] ignored. */
        p.trans_a = 0; p.trans_b = 0; p.alpha = 1.0f;
        o2c_gemm_f32(&p, a, b, NULL, y);
        check_f32("gemm_f32 no C", y, ab, 4);

        /* Column-vector C [2,1]: adds 1 to row 0, 2 to row 1. */
        {
            const float cc[] = {1, 2};
            const float wc[] = {59, 65, 141, 156};
            p.beta = 1.0f; p.c_rows = 2; p.c_cols = 1;
            o2c_gemm_f32(&p, a, b, cc, y);
            check_f32("gemm_f32 C column", y, wc, 4);
        }
    }

    {
        /* a = {3,-2} - 1 = {2,-3}; b = [[1,2],[3,5]], b_zp per column {0,1}
         * -> columns {1,3} and {1,4}: y = {2-9, 2-12} = {-7,-10}. */
        const int8_t ai[] = {3, -2};
        const int8_t bi[] = {1, 2, 3, 5};
        const int8_t bzp[] = {0, 1};
        const int32_t w[] = {-7, -10};
        int32_t yi[2];
        o2c_matmul_integer_i8(ai, 1, bi, bzp, 2, yi, 1, 2, 2);
        check_i32("matmul_integer_i8", yi, w, 2);

        /* QLinearMatMul on the same data, a_scale .5, b_scale {1,.25},
         * y_scale 1, y_zp 3:
         *   col0: -7 * .5   = -3.5  -> -4 (tie to even) + 3 = -1
         *   col1: -10 * .125 = -1.25 -> -1 + 3 = 2 */
        {
            const float bs[] = {1.0f, 0.25f};
            const int8_t wq[] = {-1, 2};
            int8_t yq[2];
            o2c_qlinear_matmul_i8(ai, 0.5f, 1, bi, bs, bzp, 2, yq, 1.0f, 3, 1, 2, 2);
            check_i8("qlinear_matmul_i8", yq, wq, 2);
        }
        /* Per-tensor b, saturation: 127*127*... with y_scale tiny. */
        {
            const int8_t big[] = {127, 127};
            const int8_t bcol[] = {127, 127};
            const int8_t zp0[] = {0};
            const float s1[] = {1.0f};
            const int8_t wq[] = {127};
            int8_t yq[1];
            o2c_qlinear_matmul_i8(big, 1.0f, 0, bcol, s1, zp0, 1, yq, 1.0f, 0, 1, 2, 1);
            check_i8("qlinear_matmul_i8 sat", yq, wq, 1);
        }
    }
}

/* ---- convolution -------------------------------------------------------- */

static o2c_conv2d_params conv_geom(size_t C, size_t H, size_t W, size_t M, size_t K,
                                   size_t stride, size_t pad, size_t dil, size_t group)
{
    o2c_conv2d_params p;
    p.N = 1; p.C = C; p.H = H; p.W = W; p.M = M;
    p.KH = K; p.KW = K;
    p.SH = stride; p.SW = stride;
    p.PT = pad; p.PL = pad; p.PB = pad; p.PR = pad;
    p.DH = dil; p.DW = dil;
    p.group = group;
    p.OH = 0; p.OW = 0;
    return p;
}

static void test_conv(void)
{
    const float x9[] = {1, 2, 3, 4, 5, 6, 7, 8, 9}; /* 1x1x3x3 */
    float y[8];

    {
        /* 3x3 ones, pad 1, stride 2 -> 2x2; each output sums the in-bounds
         * part of its window: {1+2+4+5, 2+3+5+6, 4+5+7+8, 5+6+8+9}. */
        const float w[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        const float bias[] = {0.5f};
        const float want[] = {12.5f, 16.5f, 24.5f, 28.5f};
        o2c_conv2d_params p = conv_geom(1, 3, 3, 1, 3, 2, 1, 1, 1);
        check_int("conv2d_init pad/stride", o2c_conv2d_init(&p), O2C_OK);
        check_int("conv2d OH", (int)p.OH, 2);
        o2c_conv2d_f32(&p, x9, w, bias, y);
        check_f32("conv2d_f32 pad/stride", y, want, 4);
    }
    {
        /* 2x2 ones, dilation 2 -> 1x1 summing the corners 1+3+7+9. */
        const float w[] = {1, 1, 1, 1};
        const float want[] = {20};
        o2c_conv2d_params p = conv_geom(1, 3, 3, 1, 2, 1, 0, 2, 1);
        check_int("conv2d_init dilation", o2c_conv2d_init(&p), O2C_OK);
        o2c_conv2d_f32(&p, x9, w, NULL, y);
        check_f32("conv2d_f32 dilation", y, want, 1);
    }
    {
        /* Depthwise (group 2): ch0 * 2, ch1 * 3 with 1x1 kernels. */
        const float x[] = {1, 2, 3, 4, 5, 6, 7, 8};
        const float w[] = {2, 3};
        const float want[] = {2, 4, 6, 8, 15, 18, 21, 24};
        o2c_conv2d_params p = conv_geom(2, 2, 2, 2, 1, 1, 0, 1, 2);
        check_int("conv2d_init group", o2c_conv2d_init(&p), O2C_OK);
        o2c_conv2d_f32(&p, x, w, NULL, y);
        check_f32("conv2d_f32 group", y, want, 8);
    }
    {
        o2c_conv2d_params p = conv_geom(1, 3, 3, 1, 4, 1, 0, 1, 1); /* 4x4 > 3x3 */
        check_int("conv2d_init too big", o2c_conv2d_init(&p), O2C_EINVAL);
        p = conv_geom(3, 3, 3, 2, 1, 1, 0, 1, 2); /* C=3 not divisible by 2 */
        check_int("conv2d_init bad group", o2c_conv2d_init(&p), O2C_EINVAL);
    }

    {
        /* QLinearConv, 1x1 kernels, per-channel weights.
         * x = {2,3,4,5} - x_zp 1 = {1,2,3,4}, x_scale .5
         * ch0: w 2 - 0 = 2, w_scale 1,  bias 1: acc {3,5,7,9} * .5
         *      = {1.5,2.5,3.5,4.5} -> {2,2,4,4} (ties to even)
         * ch1: w -1 - 1 = -2, w_scale .5, bias 0: acc {-2,-4,-6,-8} * .25
         *      = {-.5,-1,-1.5,-2} -> {0,-1,-2,-2} */
        const int8_t x[] = {2, 3, 4, 5};
        const int8_t w[] = {2, -1};
        const float ws[] = {1.0f, 0.5f};
        const int8_t wz[] = {0, 1};
        const int32_t bias[] = {1, 0};
        const int8_t want[] = {2, 2, 4, 4, 0, -1, -2, -2};
        int8_t yq[8];
        o2c_conv2d_params p = conv_geom(1, 2, 2, 2, 1, 1, 0, 1, 1);
        o2c_conv2d_init(&p);
        o2c_qlinear_conv2d_i8(&p, x, 0.5f, 1, w, ws, wz, 2, bias, yq, 1.0f, 0);
        check_i8("qlinear_conv2d_i8 per-channel", yq, want, 8);
    }
    {
        /* Padding contributes real zero: 1x1 input {3} with x_zp 1 under a
         * 3x3 ones kernel, pad 1 -> acc = (3-1)*1 = 2, y_zp 10 -> 12. */
        const int8_t x[] = {3};
        const int8_t w[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        const float ws[] = {1.0f};
        const int8_t wz[] = {0};
        const int8_t want[] = {12};
        int8_t yq[1];
        o2c_conv2d_params p = conv_geom(1, 1, 1, 1, 3, 1, 1, 1, 1);
        check_int("qconv init pad", o2c_conv2d_init(&p), O2C_OK);
        o2c_qlinear_conv2d_i8(&p, x, 1.0f, 1, w, ws, wz, 1, NULL, yq, 1.0f, 10);
        check_i8("qlinear_conv2d_i8 pad", yq, want, 1);
    }
}

/* ---- pooling ------------------------------------------------------------ */

static o2c_pool2d_params pool_geom(size_t H, size_t W, size_t K, size_t stride,
                                   size_t pad, int include_pad)
{
    o2c_pool2d_params p;
    p.N = 1; p.C = 1; p.H = H; p.W = W;
    p.KH = K; p.KW = K;
    p.SH = stride; p.SW = stride;
    p.PT = pad; p.PL = pad; p.PB = pad; p.PR = pad;
    p.DH = 1; p.DW = 1;
    p.count_include_pad = include_pad;
    p.OH = 0; p.OW = 0;
    return p;
}

static void test_pool(void)
{
    const float x9[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float y[9];

    {
        float x16[16];
        const float want[] = {5, 7, 13, 15};
        o2c_pool2d_params p = pool_geom(4, 4, 2, 2, 0, 0);
        size_t i;
        for (i = 0; i < 16; i++) {
            x16[i] = (float)i;
        }
        check_int("pool2d_init", o2c_pool2d_init(&p), O2C_OK);
        o2c_maxpool2d_f32(&p, x16, y);
        check_f32("maxpool2d_f32", y, want, 4);
    }
    {
        /* 3x3, k2 s2 pad 1 -> 2x2: windows {1}, {2,3}, {4,7}, {5,6,8,9}. */
        const float want[] = {1, 3, 7, 9};
        o2c_pool2d_params p = pool_geom(3, 3, 2, 2, 1, 0);
        check_int("pool2d_init pad", o2c_pool2d_init(&p), O2C_OK);
        o2c_maxpool2d_f32(&p, x9, y);
        check_f32("maxpool2d_f32 pad", y, want, 4);
    }
    {
        const int8_t x[] = {-5, -3, -128, -100};
        const int8_t want[] = {-3};
        int8_t yi[1];
        o2c_pool2d_params p = pool_geom(2, 2, 2, 1, 0, 0);
        o2c_pool2d_init(&p);
        o2c_maxpool2d_i8(&p, x, yi);
        check_i8("maxpool2d_i8", yi, want, 1);
    }
    {
        const float want[] = {3, 4, 6, 7};
        o2c_pool2d_params p = pool_geom(3, 3, 2, 1, 0, 0);
        o2c_pool2d_init(&p);
        o2c_avgpool2d_f32(&p, x9, y);
        check_f32("avgpool2d_f32", y, want, 4);
    }
    {
        /* k3 s1 pad 1 on 3x3: corner window holds {1,2,4,5}; centre all 9. */
        o2c_pool2d_params p = pool_geom(3, 3, 3, 1, 1, 0);
        float got[2];
        const float want_ex[] = {3.0f, 5.0f};       /* 12/4, 45/9 */
        const float want_in[] = {1.3333334f, 5.0f}; /* 12/9, 45/9 */
        o2c_pool2d_init(&p);
        o2c_avgpool2d_f32(&p, x9, y);
        got[0] = y[0];
        got[1] = y[4];
        check_f32("avgpool2d_f32 exclude pad", got, want_ex, 2);
        p.count_include_pad = 1;
        o2c_avgpool2d_f32(&p, x9, y);
        got[0] = y[0];
        got[1] = y[4];
        check_f32("avgpool2d_f32 include pad", got, want_in, 2);
    }
    {
        /* x - zp = {0,1,2,4}, sum 7; mult x_scale/y_scale = 2:
         * 7 * 2 / 4 = 3.5 -> 4 (tie to even) + y_zp -1 = 3 */
        const int8_t x[] = {1, 2, 3, 5};
        const int8_t want[] = {3};
        int8_t yi[1];
        o2c_pool2d_params p = pool_geom(2, 2, 2, 1, 0, 0);
        o2c_pool2d_init(&p);
        o2c_qlinear_avgpool2d_i8(&p, x, 1.0f, 1, yi, 0.5f, -1);
        check_i8("qlinear_avgpool2d_i8", yi, want, 1);
    }
    {
        o2c_pool2d_params p = pool_geom(3, 3, 2, 1, 2, 0); /* pad 2 >= kernel 2 */
        check_int("pool2d_init pad too big", o2c_pool2d_init(&p), O2C_EINVAL);
    }
    {
        const float x[] = {1, 2, 3, 4, 10, 20, 30, 40};
        const float wa[] = {2.5f, 25.0f};
        const float wm[] = {4.0f, 40.0f};
        o2c_global_avgpool_f32(x, y, 2, 4);
        check_f32("global_avgpool_f32", y, wa, 2);
        o2c_global_maxpool_f32(x, y, 2, 4);
        check_f32("global_maxpool_f32", y, wm, 2);
    }
    {
        const int8_t x[] = {-128, -128, 127, 127, 1, 2, 3, 4};
        int8_t yi[2];
        {
            const int8_t w[] = {127, 4};
            o2c_global_maxpool_i8(x, yi, 2, 4);
            check_i8("global_maxpool_i8", yi, w, 2);
        }
        {
            /* row0: sum -2, /4 = -0.5 -> 0 (tie to even);
             * row1: sum 10, /4 = 2.5 -> 2 (tie to even) */
            const int8_t w[] = {0, 2};
            o2c_qlinear_global_avgpool_i8(x, 1.0f, 0, yi, 1.0f, 0, 2, 4);
            check_i8("qlinear_global_avgpool_i8", yi, w, 2);
        }
    }
}

/* ---- layout ------------------------------------------------------------- */

static void test_layout(void)
{
    {
        const float x[] = {1, 2, 3, 4, 5, 6};
        const size_t dims[] = {2, 3};
        const int perm[] = {1, 0};
        const float want[] = {1, 4, 2, 5, 3, 6};
        float y[6];
        check_int("transpose_f32 rc", o2c_transpose_f32(x, y, dims, perm, 2), O2C_OK);
        check_f32("transpose_f32 2d", y, want, 6);
    }
    {
        /* [2,1,3] perm {2,0,1} -> [3,2,1]: y[c][a][0] = x[a][0][c]. */
        const int8_t x[] = {0, 1, 2, 3, 4, 5};
        const size_t dims[] = {2, 1, 3};
        const int perm[] = {2, 0, 1};
        const int8_t want[] = {0, 3, 1, 4, 2, 5};
        int8_t y[6];
        check_int("transpose_i8 rc", o2c_transpose_i8(x, y, dims, perm, 3), O2C_OK);
        check_i8("transpose_i8 3d", y, want, 6);
    }
    {
        const float x[] = {1, 2};
        const size_t dims[] = {1, 2};
        const int bad[] = {0, 0};
        float y[2];
        check_int("transpose bad perm", o2c_transpose_f32(x, y, dims, bad, 2), O2C_EINVAL);
    }
    {
        /* [2,1] ++ [2,2] along axis 1 -> [2,3]. */
        const float a[] = {1, 2};
        const float b[] = {3, 4, 5, 6};
        const float *ins[2];
        const size_t sizes[] = {1, 2};
        const float want[] = {1, 3, 4, 2, 5, 6};
        float y[6];
        ins[0] = a;
        ins[1] = b;
        o2c_concat_f32(ins, sizes, 2, 2, 1, y);
        check_f32("concat_f32 axis 1", y, want, 6);
    }
    {
        /* [1,2] ++ [2,2] along axis 0 (outer 1, inner 2). */
        const int8_t a[] = {1, 2};
        const int8_t b[] = {3, 4, 5, 6};
        const int8_t *ins[2];
        const size_t sizes[] = {1, 2};
        const int8_t want[] = {1, 2, 3, 4, 5, 6};
        int8_t y[6];
        ins[0] = a;
        ins[1] = b;
        o2c_concat_i8(ins, sizes, 2, 1, 2, y);
        check_i8("concat_i8 axis 0", y, want, 6);
    }
}

/* ---- quantization ------------------------------------------------------- */

static void test_quant(void)
{
    {
        /* scale .5, zp 1: x/s = {0,1,-1,2,200,-200,.5,1.5}
         * round {0,1,-1,2,200,-200,0,2} + 1, saturated. */
        const float x[] = {0.0f, 0.5f, -0.5f, 1.0f, 100.0f, -100.0f, 0.25f, 0.75f};
        const int8_t want[] = {1, 2, 0, 3, 127, -128, 1, 3};
        int8_t y[8];
        o2c_quantize_linear_f32_i8(x, y, 8, 0.5f, 1);
        check_i8("quantize_linear", y, want, 8);
    }
    {
        const int8_t x[] = {1, 2, 0, -128};
        const float want[] = {0.0f, 0.5f, -0.5f, -64.5f};
        float y[4];
        o2c_dequantize_linear_i8_f32(x, y, 4, 0.5f, 1);
        check_f32("dequantize_linear", y, want, 4);
    }
    {
        /* [1,2,2], axis 1: ch0 scale 1 zp 0; ch1 scale .5 zp -1. */
        const float x[] = {1, 2, 1, 2};
        const float s[] = {1.0f, 0.5f};
        const int8_t z[] = {0, -1};
        const int8_t want[] = {1, 2, 1, 3};
        const float back[] = {1, 2, 1, 2};
        int8_t q[4];
        float y[4];
        o2c_quantize_linear_axis_f32_i8(x, q, 1, 2, 2, s, z);
        check_i8("quantize_linear_axis", q, want, 4);
        o2c_dequantize_linear_axis_i8_f32(q, y, 1, 2, 2, s, z);
        check_f32("dequantize_linear_axis", y, back, 4);
    }
    {
        /* a = {10,20} * .1 = {1,2}; b = scalar (4-2) * .5 = 1.
         * add {2,3} / .25 = {8,12} - 5 = {3,7}
         * mul {1,2} / .25 = {4,8}  - 5 = {-1,3} */
        const int8_t a[] = {10, 20};
        const int8_t b[] = {4};
        const size_t d2[] = {2};
        o2c_bcast bc;
        int8_t y[2];
        o2c_bcast_init(&bc, d2, 1, NULL, 0);
        {
            const int8_t want[] = {3, 7};
            o2c_qlinear_add_i8(&bc, a, 0.1f, 0, b, 0.5f, 2, y, 0.25f, -5);
            check_i8("qlinear_add_i8", y, want, 2);
        }
        {
            const int8_t want[] = {-1, 3};
            o2c_qlinear_mul_i8(&bc, a, 0.1f, 0, b, 0.5f, 2, y, 0.25f, -5);
            check_i8("qlinear_mul_i8", y, want, 2);
        }
    }
}

int main(void)
{
    test_common();
    test_unary_f32();
    test_unary_i8();
    test_binary();
    test_activation();
    test_matmul();
    test_conv();
    test_pool();
    test_layout();
    test_quant();

    printf("%d checks, %d failure%s\n", g_checks, g_failures, g_failures == 1 ? "" : "s");
    printf("%s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
