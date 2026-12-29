/*
 * ops_pool.c - 2-D pooling, NCHW (fp32 and int8).
 */
#include <math.h>

#include "ops_pool.h"

static size_t pool_extent(size_t in, size_t pad0, size_t pad1, size_t k, size_t s,
                          size_t d)
{
    const size_t eff = (k - 1u) * d + 1u;
    const size_t padded = in + pad0 + pad1;
    if (padded < eff) {
        return 0u;
    }
    return (padded - eff) / s + 1u;
}

int o2c_pool2d_init(o2c_pool2d_params *p)
{
    size_t eff_h, eff_w;

    if (p->N == 0u || p->C == 0u || p->H == 0u || p->W == 0u ||
        p->KH == 0u || p->KW == 0u || p->SH == 0u || p->SW == 0u ||
        p->DH == 0u || p->DW == 0u) {
        return O2C_EINVAL;
    }
    eff_h = (p->KH - 1u) * p->DH + 1u;
    eff_w = (p->KW - 1u) * p->DW + 1u;
    if (p->PT >= eff_h || p->PB >= eff_h || p->PL >= eff_w || p->PR >= eff_w) {
        return O2C_EINVAL;
    }
    p->OH = pool_extent(p->H, p->PT, p->PB, p->KH, p->SH, p->DH);
    p->OW = pool_extent(p->W, p->PL, p->PR, p->KW, p->SW, p->DW);
    if (p->OH == 0u || p->OW == 0u) {
        return O2C_EINVAL;
    }
    return O2C_OK;
}

/*
 * Input coordinate of kernel tap (ky, kx) for output (oy, ox); negative or
 * >= H/W means the tap falls in the padding. The pool kinds differ only in
 * how taps are combined, so each kernel keeps its own small loop rather than
 * going through function pointers.
 */
#define O2C_POOL_IY(p, oy, ky) \
    ((ptrdiff_t)((oy) * (p)->SH + (ky) * (p)->DH) - (ptrdiff_t)(p)->PT)
#define O2C_POOL_IX(p, ox, kx) \
    ((ptrdiff_t)((ox) * (p)->SW + (kx) * (p)->DW) - (ptrdiff_t)(p)->PL)

void o2c_maxpool2d_f32(const o2c_pool2d_params *p, const float *O2C_RESTRICT x,
                       float *O2C_RESTRICT y)
{
    const size_t planes = p->N * p->C;
    size_t pl, oy, ox, ky, kx;

    for (pl = 0; pl < planes; pl++) {
        const float *xp = x + pl * p->H * p->W;
        float *yp = y + pl * p->OH * p->OW;
        for (oy = 0; oy < p->OH; oy++) {
            for (ox = 0; ox < p->OW; ox++) {
                float best = -HUGE_VALF;
                for (ky = 0; ky < p->KH; ky++) {
                    const ptrdiff_t iy = O2C_POOL_IY(p, oy, ky);
                    if (iy < 0 || iy >= (ptrdiff_t)p->H) {
                        continue;
                    }
                    for (kx = 0; kx < p->KW; kx++) {
                        const ptrdiff_t ix = O2C_POOL_IX(p, ox, kx);
                        float v;
                        if (ix < 0 || ix >= (ptrdiff_t)p->W) {
                            continue;
                        }
                        v = xp[(size_t)iy * p->W + (size_t)ix];
                        if (v > best) {
                            best = v;
                        }
                    }
                }
                yp[oy * p->OW + ox] = best;
            }
        }
    }
}

void o2c_maxpool2d_i8(const o2c_pool2d_params *p, const int8_t *O2C_RESTRICT x,
                      int8_t *O2C_RESTRICT y)
{
    const size_t planes = p->N * p->C;
    size_t pl, oy, ox, ky, kx;

    for (pl = 0; pl < planes; pl++) {
        const int8_t *xp = x + pl * p->H * p->W;
        int8_t *yp = y + pl * p->OH * p->OW;
        for (oy = 0; oy < p->OH; oy++) {
            for (ox = 0; ox < p->OW; ox++) {
                int8_t best = (int8_t)-128;
                for (ky = 0; ky < p->KH; ky++) {
                    const ptrdiff_t iy = O2C_POOL_IY(p, oy, ky);
                    if (iy < 0 || iy >= (ptrdiff_t)p->H) {
                        continue;
                    }
                    for (kx = 0; kx < p->KW; kx++) {
                        const ptrdiff_t ix = O2C_POOL_IX(p, ox, kx);
                        int8_t v;
                        if (ix < 0 || ix >= (ptrdiff_t)p->W) {
                            continue;
                        }
                        v = xp[(size_t)iy * p->W + (size_t)ix];
                        if (v > best) {
                            best = v;
                        }
                    }
                }
                yp[oy * p->OW + ox] = best;
            }
        }
    }
}

void o2c_avgpool2d_f32(const o2c_pool2d_params *p, const float *O2C_RESTRICT x,
                       float *O2C_RESTRICT y)
{
    const size_t planes = p->N * p->C;
    size_t pl, oy, ox, ky, kx;

    for (pl = 0; pl < planes; pl++) {
        const float *xp = x + pl * p->H * p->W;
        float *yp = y + pl * p->OH * p->OW;
        for (oy = 0; oy < p->OH; oy++) {
            for (ox = 0; ox < p->OW; ox++) {
                float sum = 0.0f;
                size_t count = 0;
                for (ky = 0; ky < p->KH; ky++) {
                    const ptrdiff_t iy = O2C_POOL_IY(p, oy, ky);
                    if (iy < 0 || iy >= (ptrdiff_t)p->H) {
                        continue;
                    }
                    for (kx = 0; kx < p->KW; kx++) {
                        const ptrdiff_t ix = O2C_POOL_IX(p, ox, kx);
                        if (ix < 0 || ix >= (ptrdiff_t)p->W) {
                            continue;
                        }
                        sum += xp[(size_t)iy * p->W + (size_t)ix];
                        count++;
                    }
                }
                if (p->count_include_pad) {
                    count = p->KH * p->KW;
                }
                yp[oy * p->OW + ox] = (count > 0u) ? sum / (float)count : 0.0f;
            }
        }
    }
}

void o2c_qlinear_avgpool2d_i8(const o2c_pool2d_params *p,
                              const int8_t *O2C_RESTRICT x, float x_scale, int8_t x_zp,
                              int8_t *O2C_RESTRICT y, float y_scale, int8_t y_zp)
{
    const size_t planes = p->N * p->C;
    const float mult = x_scale / y_scale;
    size_t pl, oy, ox, ky, kx;

    for (pl = 0; pl < planes; pl++) {
        const int8_t *xp = x + pl * p->H * p->W;
        int8_t *yp = y + pl * p->OH * p->OW;
        for (oy = 0; oy < p->OH; oy++) {
            for (ox = 0; ox < p->OW; ox++) {
                int32_t sum = 0; /* |sum| <= 255 * KH * KW */
                size_t count = 0;
                float r;
                for (ky = 0; ky < p->KH; ky++) {
                    const ptrdiff_t iy = O2C_POOL_IY(p, oy, ky);
                    if (iy < 0 || iy >= (ptrdiff_t)p->H) {
                        continue;
                    }
                    for (kx = 0; kx < p->KW; kx++) {
                        const ptrdiff_t ix = O2C_POOL_IX(p, ox, kx);
                        if (ix < 0 || ix >= (ptrdiff_t)p->W) {
                            continue;
                        }
                        sum += (int32_t)xp[(size_t)iy * p->W + (size_t)ix] -
                               (int32_t)x_zp;
                        count++;
                    }
                }
                if (p->count_include_pad) {
                    count = p->KH * p->KW;
                }
                r = (count > 0u) ? (float)sum * mult / (float)count : 0.0f;
                yp[oy * p->OW + ox] =
                    o2c_sat_i8_f32(o2c_round_half_even_f32(r) + (float)y_zp);
            }
        }
    }
}

#undef O2C_POOL_IY
#undef O2C_POOL_IX

void o2c_global_avgpool_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                            size_t nc, size_t spatial)
{
    size_t i, s;
    for (i = 0; i < nc; i++) {
        float sum = 0.0f;
        for (s = 0; s < spatial; s++) {
            sum += x[i * spatial + s];
        }
        y[i] = (spatial > 0u) ? sum / (float)spatial : 0.0f;
    }
}

void o2c_global_maxpool_f32(const float *O2C_RESTRICT x, float *O2C_RESTRICT y,
                            size_t nc, size_t spatial)
{
    size_t i, s;
    for (i = 0; i < nc; i++) {
        float best = -HUGE_VALF;
        for (s = 0; s < spatial; s++) {
            if (x[i * spatial + s] > best) {
                best = x[i * spatial + s];
            }
        }
        y[i] = best;
    }
}

void o2c_global_maxpool_i8(const int8_t *O2C_RESTRICT x, int8_t *O2C_RESTRICT y,
                           size_t nc, size_t spatial)
{
    size_t i, s;
    for (i = 0; i < nc; i++) {
        int8_t best = (int8_t)-128;
        for (s = 0; s < spatial; s++) {
            if (x[i * spatial + s] > best) {
                best = x[i * spatial + s];
            }
        }
        y[i] = best;
    }
}

void o2c_qlinear_global_avgpool_i8(const int8_t *O2C_RESTRICT x, float x_scale,
                                   int8_t x_zp, int8_t *O2C_RESTRICT y, float y_scale,
                                   int8_t y_zp, size_t nc, size_t spatial)
{
    const float mult = x_scale / y_scale;
    size_t i, s;

    for (i = 0; i < nc; i++) {
        int64_t sum = 0; /* spatial may be large: keep it exact */
        float r;
        for (s = 0; s < spatial; s++) {
            sum += (int64_t)x[i * spatial + s] - (int64_t)x_zp;
        }
        r = (spatial > 0u) ? (float)sum * mult / (float)spatial : 0.0f;
        y[i] = o2c_sat_i8_f32(o2c_round_half_even_f32(r) + (float)y_zp);
    }
}
