/*
 * ops_common.c - broadcasting plan/iterator and scalar conversion helpers.
 */
#include <math.h>

#include "ops_common.h"

int o2c_bcast_init(o2c_bcast *bc, const size_t *a_dims, int a_ndim,
                   const size_t *b_dims, int b_ndim)
{
    size_t a_ext[O2C_MAX_DIMS];
    size_t b_ext[O2C_MAX_DIMS];
    size_t as = 1;
    size_t bs = 1;
    size_t a_count = 1;
    size_t b_count = 1;
    int ndim;
    int i;

    if (a_ndim < 0 || b_ndim < 0 || a_ndim > O2C_MAX_DIMS || b_ndim > O2C_MAX_DIMS) {
        return O2C_EINVAL;
    }
    ndim = (a_ndim > b_ndim) ? a_ndim : b_ndim;
    if (ndim == 0) {
        ndim = 1; /* scalar op scalar: one element */
    }

    /* Right-align both shapes against the output rank. */
    for (i = 0; i < ndim; i++) {
        int ai = i - (ndim - a_ndim);
        int bi = i - (ndim - b_ndim);
        size_t ad = (ai >= 0) ? a_dims[ai] : 1u;
        size_t bd = (bi >= 0) ? b_dims[bi] : 1u;
        if (ad == 0u || bd == 0u) {
            return O2C_EINVAL;
        }
        if (ad != bd && ad != 1u && bd != 1u) {
            return O2C_EINVAL;
        }
        a_ext[i] = ad;
        b_ext[i] = bd;
        bc->out_dims[i] = (ad > bd) ? ad : bd;
    }

    bc->ndim = ndim;
    bc->count = 1;
    for (i = ndim - 1; i >= 0; i--) {
        bc->a_strides[i] = (a_ext[i] == 1u) ? 0u : as;
        bc->b_strides[i] = (b_ext[i] == 1u) ? 0u : bs;
        as *= a_ext[i];
        bs *= b_ext[i];
        bc->count *= bc->out_dims[i];
        a_count *= a_ext[i];
        b_count *= b_ext[i];
    }
    bc->trivial = (a_count == bc->count && b_count == bc->count) ? 1 : 0;
    return O2C_OK;
}

void o2c_bcast_iter_init(o2c_bcast_iter *it)
{
    int i;
    for (i = 0; i < O2C_MAX_DIMS; i++) {
        it->idx[i] = 0;
    }
    it->ia = 0;
    it->ib = 0;
}

/* Odometer step over the output index; offsets are updated incrementally so
 * no multiplication per element is needed. Stepping past the last element
 * wraps back to all-zero, which is harmless. */
void o2c_bcast_iter_next(const o2c_bcast *bc, o2c_bcast_iter *it)
{
    int d;
    for (d = bc->ndim - 1; d >= 0; d--) {
        it->idx[d]++;
        it->ia += bc->a_strides[d];
        it->ib += bc->b_strides[d];
        if (it->idx[d] < bc->out_dims[d]) {
            return;
        }
        /* This axis wrapped: undo its whole contribution, carry left. */
        it->ia -= bc->a_strides[d] * bc->out_dims[d];
        it->ib -= bc->b_strides[d] * bc->out_dims[d];
        it->idx[d] = 0;
    }
}

float o2c_round_half_even_f32(float v)
{
    float r = floorf(v);
    float frac = v - r; /* exact for every finite float */

    if (frac > 0.5f) {
        r += 1.0f;
    } else if (frac >= 0.5f) {
        /* Exactly 0.5: a tie, pick the even neighbor. fmodf(r, 2) is
         * exactly 0 or +-1 here, so compare against 0.5 rather than test
         * floats for equality. */
        if (fabsf(fmodf(r, 2.0f)) > 0.5f) {
            r += 1.0f;
        }
    }
    return r;
}

int8_t o2c_sat_i8_f32(float v)
{
    if (v >= 127.0f) {
        return (int8_t)127;
    }
    if (v <= -128.0f) {
        return (int8_t)-128;
    }
    if (v > -128.0f) {
        return (int8_t)v; /* in range: exact for integral v */
    }
    return (int8_t)0; /* only NaN fails every comparison above */
}

int8_t o2c_sat_i8_i32(int32_t v)
{
    if (v > 127) {
        return (int8_t)127;
    }
    if (v < -128) {
        return (int8_t)-128;
    }
    return (int8_t)v;
}

int32_t o2c_sat_i32_i64(int64_t v)
{
    if (v > (int64_t)INT32_MAX) {
        return INT32_MAX;
    }
    if (v < (int64_t)INT32_MIN) {
        return INT32_MIN;
    }
    return (int32_t)v;
}

int8_t o2c_quantize_one(float v, float scale, int8_t zero_point)
{
    float q = o2c_round_half_even_f32(v / scale) + (float)zero_point;
    return o2c_sat_i8_f32(q);
}
