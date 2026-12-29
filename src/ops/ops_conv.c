/*
 * ops_conv.c - 2-D convolution, NCHW (fp32 and int8).
 *
 * Input coordinates are computed in ptrdiff_t because padding makes them
 * negative near the borders; all buffer indexing is size_t.
 */
#include "ops_conv.h"

/* Output extent along one axis: floor((in + pads - eff_kernel) / stride) + 1,
 * or 0 when the (dilated) kernel does not fit. */
static size_t out_extent(size_t in, size_t pad0, size_t pad1, size_t k, size_t s,
                         size_t d)
{
    const size_t eff = (k - 1u) * d + 1u;
    const size_t padded = in + pad0 + pad1;
    if (padded < eff) {
        return 0u;
    }
    return (padded - eff) / s + 1u;
}

int o2c_conv2d_init(o2c_conv2d_params *p)
{
    if (p->N == 0u || p->C == 0u || p->H == 0u || p->W == 0u || p->M == 0u ||
        p->KH == 0u || p->KW == 0u || p->SH == 0u || p->SW == 0u ||
        p->DH == 0u || p->DW == 0u || p->group == 0u ||
        (p->C % p->group) != 0u || (p->M % p->group) != 0u) {
        return O2C_EINVAL;
    }
    p->OH = out_extent(p->H, p->PT, p->PB, p->KH, p->SH, p->DH);
    p->OW = out_extent(p->W, p->PL, p->PR, p->KW, p->SW, p->DW);
    if (p->OH == 0u || p->OW == 0u) {
        return O2C_EINVAL;
    }
    return O2C_OK;
}

void o2c_conv2d_f32(const o2c_conv2d_params *p, const float *O2C_RESTRICT x,
                    const float *O2C_RESTRICT w, const float *O2C_RESTRICT bias,
                    float *O2C_RESTRICT y)
{
    const size_t cg = p->C / p->group;  /* input channels per group */
    const size_t mg = p->M / p->group;  /* filters per group */
    size_t n, m, oy, ox, c, ky, kx;

    for (n = 0; n < p->N; n++) {
        for (m = 0; m < p->M; m++) {
            const size_t c0 = (m / mg) * cg;
            for (oy = 0; oy < p->OH; oy++) {
                for (ox = 0; ox < p->OW; ox++) {
                    float acc = (bias != NULL) ? bias[m] : 0.0f;
                    for (c = 0; c < cg; c++) {
                        const size_t xc = (n * p->C + c0 + c) * p->H;
                        const size_t wc = (m * cg + c) * p->KH;
                        for (ky = 0; ky < p->KH; ky++) {
                            const ptrdiff_t iy = (ptrdiff_t)(oy * p->SH + ky * p->DH) -
                                                 (ptrdiff_t)p->PT;
                            if (iy < 0 || iy >= (ptrdiff_t)p->H) {
                                continue;
                            }
                            for (kx = 0; kx < p->KW; kx++) {
                                const ptrdiff_t ix =
                                    (ptrdiff_t)(ox * p->SW + kx * p->DW) -
                                    (ptrdiff_t)p->PL;
                                if (ix < 0 || ix >= (ptrdiff_t)p->W) {
                                    continue;
                                }
                                acc += x[(xc + (size_t)iy) * p->W + (size_t)ix] *
                                       w[(wc + ky) * p->KW + kx];
                            }
                        }
                    }
                    y[((n * p->M + m) * p->OH + oy) * p->OW + ox] = acc;
                }
            }
        }
    }
}

void o2c_qlinear_conv2d_i8(const o2c_conv2d_params *p,
                           const int8_t *O2C_RESTRICT x, float x_scale, int8_t x_zp,
                           const int8_t *O2C_RESTRICT w, const float *w_scale,
                           const int8_t *w_zp, size_t n_wq,
                           const int32_t *O2C_RESTRICT bias,
                           int8_t *O2C_RESTRICT y, float y_scale, int8_t y_zp)
{
    const size_t cg = p->C / p->group;
    const size_t mg = p->M / p->group;
    const int32_t xz = (int32_t)x_zp;
    size_t n, m, oy, ox, c, ky, kx;

    for (m = 0; m < p->M; m++) {
        const size_t q = (n_wq == 1u) ? 0u : m;
        const int32_t wz = (int32_t)w_zp[q];
        const float mult = x_scale * w_scale[q] / y_scale;
        const size_t c0 = (m / mg) * cg;

        for (n = 0; n < p->N; n++) {
            for (oy = 0; oy < p->OH; oy++) {
                for (ox = 0; ox < p->OW; ox++) {
                    /* Padded taps hold x_zp, i.e. (x - x_zp) == 0: skipping
                     * them is exact. */
                    int64_t acc = (bias != NULL) ? (int64_t)bias[m] : 0;
                    float r;
                    for (c = 0; c < cg; c++) {
                        const size_t xc = (n * p->C + c0 + c) * p->H;
                        const size_t wc = (m * cg + c) * p->KH;
                        for (ky = 0; ky < p->KH; ky++) {
                            const ptrdiff_t iy = (ptrdiff_t)(oy * p->SH + ky * p->DH) -
                                                 (ptrdiff_t)p->PT;
                            if (iy < 0 || iy >= (ptrdiff_t)p->H) {
                                continue;
                            }
                            for (kx = 0; kx < p->KW; kx++) {
                                const ptrdiff_t ix =
                                    (ptrdiff_t)(ox * p->SW + kx * p->DW) -
                                    (ptrdiff_t)p->PL;
                                int32_t xv, wv;
                                if (ix < 0 || ix >= (ptrdiff_t)p->W) {
                                    continue;
                                }
                                xv = (int32_t)x[(xc + (size_t)iy) * p->W + (size_t)ix] - xz;
                                wv = (int32_t)w[(wc + ky) * p->KW + kx] - wz;
                                acc += (int64_t)(xv * wv);
                            }
                        }
                    }
                    r = o2c_round_half_even_f32((float)acc * mult) + (float)y_zp;
                    y[((n * p->M + m) * p->OH + oy) * p->OW + ox] = o2c_sat_i8_f32(r);
                }
            }
        }
    }
}
