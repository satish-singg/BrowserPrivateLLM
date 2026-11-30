// kquant.c - k-quant weight kernels (Q4_K, Q5_K, Q6_K) with Q8_K activations, as ggml's CPU backend
// computes them: wasm32-freestanding (no libc, no libm) and native C. See kquant.h.
//
// Blocks (as stored in the GGUF file, 256 values each)
//   Q4_K (144 bytes): fp16 d, fp16 dmin, 12 bytes of 6-bit scales and mins for 8 sub-blocks of 32,
//                     128 bytes of 4-bit values. w = d * sc_j * q - dmin * m_j, q in [0, 15].
//   Q5_K (176 bytes): as Q4_K plus 32 bytes holding the fifth bit of each value, q in [0, 31].
//   Q6_K (210 bytes): 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales for sub-blocks
//                     of 16, fp16 d. w = d * sc_j * (q - 32), q in [0, 63].
// Activations: Q8_K, ggml's quantize_row_q8_K_ref (the same on every CPU): per 256 values the signed
// value of largest magnitude max, iscale = -127 / max, q = min(127, round-half-even(iscale * x)),
// d = 1 / iscale (float32, not rounded to fp16), and the sum of each 16 q values.
//
// Dot product of one row with one activation super-block: the integer sum over sub-blocks of
// scale_j * sum(q_w * q_x) is exact (well inside int32); Q4_K and Q5_K subtract the min term
// sum_j m_j * (bsum of sub-block j) in integers too. The float result per super-block is
// (fp16(d) * d_x) * isum - (fp16(dmin) * d_x) * msum, added in super-block order. Every build (scalar,
// SIMD128) computes the same integers and the same float operations in the same order, so all builds
// give bit-identical results.
#include <stddef.h>
#include <stdint.h>
#include "fp16.h"
#include "status.h"
#include "arena.h"
#include "kquant.h"

#if defined(__wasm__)
#  define BPL_WASM 1
#  define EXPORT(name) __attribute__((export_name(#name)))
#else
#  define BPL_WASM 0
#  define EXPORT(name)
#endif
#if !defined(BPL_SCALAR) && !(BPL_WASM && defined(__wasm_simd128__))
#  define BPL_SCALAR 1
#endif
#ifndef BPL_SCALAR
#  include <wasm_simd128.h>
#endif

typedef signed char i8;
typedef unsigned char u8;
typedef int32_t i32;
typedef int16_t i16;
typedef uint32_t u32;
typedef uint64_t u64;

#define QK 256

typedef struct __attribute__((packed)) { u16 d, dmin; u8 scales[12]; u8 qs[128]; } block_q4_K;
typedef struct __attribute__((packed)) { u16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]; } block_q5_K;
typedef struct __attribute__((packed)) { u8 ql[128]; u8 qh[64]; i8 scales[16]; u16 d; } block_q6_K;
_Static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
_Static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");
_Static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

static inline int is_finite(float x) { return x - x == 0.f; }
static inline float absf(float x) { return x < 0.f ? -x : x; }
// ggml's nearest_int: round half to even for |v| < 2^22 (default rounding mode, no contraction)
static inline i32 round_even(float v) {
    volatile float c = 12582912.f;
    return (i32)((v + c) - c);
}

// ---------------------------------------------------------------------------------------------
// Q8_K activations

static void quantize_x_q8_k_raw(const float *x, u32 K, i8 *xq, float *xd, i16 *bs) {
    for (u32 b = 0; b < K / QK; b++) {
        const float *xb = x + (size_t)b * QK;
        i8 *q = xq + (size_t)b * QK;
        float amax = 0.f, mx = 0.f;
        for (int j = 0; j < QK; j++) { float a = absf(xb[j]); if (a > amax) { amax = a; mx = xb[j]; } }
        if (amax == 0.f) {
            xd[b] = 0.f;
            for (int j = 0; j < QK; j++) q[j] = 0;
            for (int j = 0; j < QK / 16; j++) bs[b * 16 + j] = 0;
            continue;
        }
        const float iscale = -127.f / mx;
        for (int j = 0; j < QK; j++) { i32 v = round_even(iscale * xb[j]); q[j] = (i8)(v > 127 ? 127 : v); }
        for (int j = 0; j < QK / 16; j++) {
            i32 s = 0;
            for (int i = 0; i < 16; i++) s += q[j * 16 + i];
            bs[b * 16 + j] = (i16)s;
        }
        xd[b] = 1.f / iscale;
    }
}

// Checked: x, xd 4-byte and bs 2-byte aligned; all in the arena and pairwise disjoint; every x finite;
// every block's scale finite (a block whose largest value is a tiny subnormal is refused). Nothing is
// written on error.
EXPORT(bpl_quantize_x_q8_k)
int32_t bpl_quantize_x_q8_k(const float *x, uint32_t K, int8_t *xq, float *xd, int16_t *bs) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (K == 0 || K % QK || K > (1u << 20)) return BPL_E_BAD_K;
    if (!bpl_aligned(x, 4) || !bpl_aligned(xd, 4) || !bpl_aligned(bs, 2)) return BPL_E_ALIGN;
    u64 nb = K / QK;
    if (!bpl_in_arena(x, (u64)K * 4) || !bpl_in_arena(xq, K) || !bpl_in_arena(xd, nb * 4) || !bpl_in_arena(bs, nb * 32))
        return BPL_E_BOUNDS;
    if (bpl_overlap(x, (u64)K * 4, xq, K) || bpl_overlap(x, (u64)K * 4, xd, nb * 4) || bpl_overlap(x, (u64)K * 4, bs, nb * 32) ||
        bpl_overlap(xq, K, xd, nb * 4) || bpl_overlap(xq, K, bs, nb * 32) || bpl_overlap(xd, nb * 4, bs, nb * 32))
        return BPL_E_ALIAS;
    for (u32 k = 0; k < K; k++) if (!is_finite(x[k])) return BPL_E_NONFINITE_INPUT;
    for (u32 b = 0; b < nb; b++) {
        float amax = 0.f, mx = 0.f;
        for (int j = 0; j < QK; j++) { float a = absf(x[b * QK + j]); if (a > amax) { amax = a; mx = x[b * QK + j]; } }
        if (amax != 0.f && (!is_finite(-127.f / mx) || !is_finite(mx / -127.f))) return BPL_E_SCALE_OVERFLOW;
    }
    quantize_x_q8_k_raw(x, K, (i8 *)xq, xd, bs);
    return BPL_OK;
}

// ---------------------------------------------------------------------------------------------
// Scales and mins of Q4_K and Q5_K: ggml's get_scale_min_k4 for the 8 sub-blocks.
static inline void scale_min_k4(const u8 *q, u8 *sc, u8 *mn) {
    for (int j = 0; j < 8; j++) {
        if (j < 4) { sc[j] = q[j] & 63; mn[j] = q[j + 4] & 63; }
        else {
            sc[j] = (u8)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            mn[j] = (u8)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }
}

// Integer dot products of one super-block. Weights are unpacked to small non-negative or signed
// integers, multiplied by the int8 activations, summed per sub-block and scaled by its integer scale.
#ifdef BPL_SCALAR
static inline i32 isum_q4_k(const block_q4_K *w, const i8 *x, const u8 *sc) {
    i32 s = 0;
    for (int j = 0; j < 4; j++) {
        const u8 *q = w->qs + 32 * j;
        const i8 *xl = x + 64 * j, *xh = xl + 32;
        i32 sl = 0, sh = 0;
        for (int l = 0; l < 32; l++) { sl += (q[l] & 0xF) * xl[l]; sh += (q[l] >> 4) * xh[l]; }
        s += sl * sc[2 * j] + sh * sc[2 * j + 1];
    }
    return s;
}
static inline i32 isum_q5_k(const block_q5_K *w, const i8 *x, const u8 *sc) {
    i32 s = 0;
    for (int j = 0; j < 4; j++) {
        const u8 *q = w->qs + 32 * j;
        const i8 *xl = x + 64 * j, *xh = xl + 32;
        i32 sl = 0, sh = 0;
        for (int l = 0; l < 32; l++) {
            sl += ((q[l] & 0xF) | (((w->qh[l] >> (2 * j)) & 1) << 4)) * xl[l];
            sh += ((q[l] >> 4) | (((w->qh[l] >> (2 * j + 1)) & 1) << 4)) * xh[l];
        }
        s += sl * sc[2 * j] + sh * sc[2 * j + 1];
    }
    return s;
}
static inline i32 isum_q6_k(const block_q6_K *w, const i8 *x) {
    const u8 *ql = w->ql, *qh = w->qh;
    const i8 *sc = w->scales;
    i32 s = 0;
    for (int n = 0; n < 2; n++) {
        for (int h = 0; h < 2; h++) {
            i32 s1 = 0, s2 = 0, s3 = 0, s4 = 0;
            for (int l = 16 * h; l < 16 * h + 16; l++) {
                s1 += (((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32) * x[l];
                s2 += (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32) * x[l + 32];
                s3 += (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32) * x[l + 64];
                s4 += (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32) * x[l + 96];
            }
            s += s1 * sc[h] + s2 * sc[h + 2] + s3 * sc[h + 4] + s4 * sc[h + 6];
        }
        ql += 64; qh += 32; sc += 8; x += 128;
    }
    return s;
}
#else
// sum of 16 int8 x int8 products as an i32x4 (exact: both operands widened to i16 first)
static inline v128_t dot16(v128_t w, v128_t x) {
    return wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w), wasm_i16x8_extend_low_i8x16(x)),
                          wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w), wasm_i16x8_extend_high_i8x16(x)));
}
static inline i32 hsum(v128_t a) {
    return wasm_i32x4_extract_lane(a, 0) + wasm_i32x4_extract_lane(a, 1) + wasm_i32x4_extract_lane(a, 2) + wasm_i32x4_extract_lane(a, 3);
}
static inline i32 isum_q4_k(const block_q4_K *w, const i8 *x, const u8 *sc) {
    const v128_t m4 = wasm_i8x16_splat(0x0F);
    v128_t acc = wasm_i32x4_splat(0);
    for (int j = 0; j < 4; j++) {
        v128_t b0 = wasm_v128_load(w->qs + 32 * j), b1 = wasm_v128_load(w->qs + 32 * j + 16);
        const i8 *xl = x + 64 * j;
        v128_t lo = wasm_i32x4_add(dot16(wasm_v128_and(b0, m4), wasm_v128_load(xl)), dot16(wasm_v128_and(b1, m4), wasm_v128_load(xl + 16)));
        v128_t hi = wasm_i32x4_add(dot16(wasm_u8x16_shr(b0, 4), wasm_v128_load(xl + 32)), dot16(wasm_u8x16_shr(b1, 4), wasm_v128_load(xl + 48)));
        acc = wasm_i32x4_add(acc, wasm_i32x4_mul(lo, wasm_i32x4_splat(sc[2 * j])));
        acc = wasm_i32x4_add(acc, wasm_i32x4_mul(hi, wasm_i32x4_splat(sc[2 * j + 1])));
    }
    return hsum(acc);
}
static inline i32 isum_q5_k(const block_q5_K *w, const i8 *x, const u8 *sc) {
    const v128_t m4 = wasm_i8x16_splat(0x0F), one = wasm_i8x16_splat(1);
    const v128_t h0 = wasm_v128_load(w->qh), h1 = wasm_v128_load(w->qh + 16);
    v128_t acc = wasm_i32x4_splat(0);
    for (int j = 0; j < 4; j++) {
        v128_t b0 = wasm_v128_load(w->qs + 32 * j), b1 = wasm_v128_load(w->qs + 32 * j + 16);
        v128_t l0 = wasm_v128_or(wasm_v128_and(b0, m4), wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(h0, 2 * j), one), 4));
        v128_t l1 = wasm_v128_or(wasm_v128_and(b1, m4), wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(h1, 2 * j), one), 4));
        v128_t u0 = wasm_v128_or(wasm_u8x16_shr(b0, 4), wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(h0, 2 * j + 1), one), 4));
        v128_t u1 = wasm_v128_or(wasm_u8x16_shr(b1, 4), wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(h1, 2 * j + 1), one), 4));
        const i8 *xl = x + 64 * j;
        v128_t lo = wasm_i32x4_add(dot16(l0, wasm_v128_load(xl)), dot16(l1, wasm_v128_load(xl + 16)));
        v128_t hi = wasm_i32x4_add(dot16(u0, wasm_v128_load(xl + 32)), dot16(u1, wasm_v128_load(xl + 48)));
        acc = wasm_i32x4_add(acc, wasm_i32x4_mul(lo, wasm_i32x4_splat(sc[2 * j])));
        acc = wasm_i32x4_add(acc, wasm_i32x4_mul(hi, wasm_i32x4_splat(sc[2 * j + 1])));
    }
    return hsum(acc);
}
static inline i32 isum_q6_k(const block_q6_K *w, const i8 *x) {
    const v128_t m4 = wasm_i8x16_splat(0x0F), m2 = wasm_i8x16_splat(3), o32 = wasm_i8x16_splat(32);
    const u8 *ql = w->ql, *qh = w->qh;
    const i8 *sc = w->scales;
    v128_t acc = wasm_i32x4_splat(0);
    for (int n = 0; n < 2; n++) {
        for (int h = 0; h < 2; h++) {
            v128_t L0 = wasm_v128_load(ql + 16 * h), L1 = wasm_v128_load(ql + 32 + 16 * h), H = wasm_v128_load(qh + 16 * h);
            v128_t q1 = wasm_i8x16_sub(wasm_v128_or(wasm_v128_and(L0, m4), wasm_i8x16_shl(wasm_v128_and(H, m2), 4)), o32);
            v128_t q2 = wasm_i8x16_sub(wasm_v128_or(wasm_v128_and(L1, m4), wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(H, 2), m2), 4)), o32);
            v128_t q3 = wasm_i8x16_sub(wasm_v128_or(wasm_u8x16_shr(L0, 4), wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(H, 4), m2), 4)), o32);
            v128_t q4 = wasm_i8x16_sub(wasm_v128_or(wasm_u8x16_shr(L1, 4), wasm_i8x16_shl(wasm_u8x16_shr(H, 6), 4)), o32);
            const i8 *xx = x + 16 * h;
            acc = wasm_i32x4_add(acc, wasm_i32x4_mul(dot16(q1, wasm_v128_load(xx)), wasm_i32x4_splat(sc[h])));
            acc = wasm_i32x4_add(acc, wasm_i32x4_mul(dot16(q2, wasm_v128_load(xx + 32)), wasm_i32x4_splat(sc[h + 2])));
            acc = wasm_i32x4_add(acc, wasm_i32x4_mul(dot16(q3, wasm_v128_load(xx + 64)), wasm_i32x4_splat(sc[h + 4])));
            acc = wasm_i32x4_add(acc, wasm_i32x4_mul(dot16(q4, wasm_v128_load(xx + 96)), wasm_i32x4_splat(sc[h + 6])));
        }
        ql += 64; qh += 32; sc += 8; x += 128;
    }
    return hsum(acc);
}
#endif

static inline i32 msum_k(const u8 *mn, const i16 *bs) {
    i32 s = 0;
    for (int j = 0; j < 16; j++) s += bs[j] * mn[j / 2];
    return s;
}

// Unchecked kernels: rows r0..r1-1 of W (nsb super-blocks per row).
static void matmul_q4_k(const block_q4_K *W, const i8 *xq, const float *xd, const i16 *bs, float *out, u32 nsb, u32 r0, u32 r1) {
    for (u32 r = r0; r < r1; r++) {
        const block_q4_K *w = W + (size_t)r * nsb;
        float acc = 0.f;
        for (u32 b = 0; b < nsb; b++) {
            u8 sc[8], mn[8];
            scale_min_k4(w[b].scales, sc, mn);
            const i32 is = isum_q4_k(&w[b], xq + (size_t)b * QK, sc), ms = msum_k(mn, bs + b * 16);
            acc += (bpl_fp16_to_f32(w[b].d) * xd[b]) * (float)is;
            acc -= (bpl_fp16_to_f32(w[b].dmin) * xd[b]) * (float)ms;
        }
        out[r] = acc;
    }
}
static void matmul_q5_k(const block_q5_K *W, const i8 *xq, const float *xd, const i16 *bs, float *out, u32 nsb, u32 r0, u32 r1) {
    for (u32 r = r0; r < r1; r++) {
        const block_q5_K *w = W + (size_t)r * nsb;
        float acc = 0.f;
        for (u32 b = 0; b < nsb; b++) {
            u8 sc[8], mn[8];
            scale_min_k4(w[b].scales, sc, mn);
            const i32 is = isum_q5_k(&w[b], xq + (size_t)b * QK, sc), ms = msum_k(mn, bs + b * 16);
            acc += (bpl_fp16_to_f32(w[b].d) * xd[b]) * (float)is;
            acc -= (bpl_fp16_to_f32(w[b].dmin) * xd[b]) * (float)ms;
        }
        out[r] = acc;
    }
}
static void matmul_q6_k(const block_q6_K *W, const i8 *xq, const float *xd, float *out, u32 nsb, u32 r0, u32 r1) {
    for (u32 r = r0; r < r1; r++) {
        const block_q6_K *w = W + (size_t)r * nsb;
        float acc = 0.f;
        for (u32 b = 0; b < nsb; b++)
            acc += (bpl_fp16_to_f32(w[b].d) * xd[b]) * (float)isum_q6_k(&w[b], xq + (size_t)b * QK);
        out[r] = acc;
    }
}

static int layout_of(const bpl_tensor *t) {
    if (bpl_tensor_ready_as(t, BPL_LAYOUT_Q4_K)) return BPL_LAYOUT_Q4_K;
    if (bpl_tensor_ready_as(t, BPL_LAYOUT_Q5_K)) return BPL_LAYOUT_Q5_K;
    if (bpl_tensor_ready_as(t, BPL_LAYOUT_Q6_K)) return BPL_LAYOUT_Q6_K;
    return 0;
}

// Checked matmul: as bpl_matmul_q8_0 (bounds, alignment, overlap of every pair of buffers, row range),
// and the activations must be what bpl_quantize_x_q8_k produces: int8 in [-127, 127], finite scales,
// and block sums that match the values.
EXPORT(bpl_matmul_k)
int32_t bpl_matmul_k(const bpl_tensor *t, const int8_t *xq, const float *xd, const int16_t *bs, float *out, uint32_t r0, uint32_t r1) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    const int layout = layout_of(t);
    if (!layout) return BPL_E_STATE;
    if (r0 > r1 || r1 > t->rows) return BPL_E_RANGE;
    if (!bpl_aligned(xd, 4) || !bpl_aligned(bs, 2) || !bpl_aligned(out, 4)) return BPL_E_ALIGN;
    const u32 K = t->K; const u64 nb = K / QK;
    if (!bpl_in_arena(xq, K) || !bpl_in_arena(xd, nb * 4) || !bpl_in_arena(bs, nb * 32) || !bpl_in_arena(out, (u64)r1 * 4)) return BPL_E_BOUNDS;
    const void *o = (const u8 *)out + (u64)r0 * 4;
    const u64 olen = (u64)(r1 - r0) * 4;
    const void *W = t->data; const u64 wl = t->bytes;
    const void *buf[5] = {W, xq, xd, bs, t};
    const u64 len[5] = {wl, K, nb * 4, nb * 32, sizeof *t};
    for (int i = 0; i < 5; i++) {               // the output against every input, and every pair of inputs
        if (bpl_overlap(o, olen, buf[i], len[i])) return BPL_E_ALIAS;
        for (int j = i + 1; j < 5; j++) if (bpl_overlap(buf[i], len[i], buf[j], len[j])) return BPL_E_ALIAS;
    }
    for (u64 b = 0; b < nb; b++) {
        if (!is_finite(xd[b])) return BPL_E_BAD_ACTIVATION;
        for (int j = 0; j < 16; j++) {
            i32 s = 0;
            for (int i = 0; i < 16; i++) { i8 v = xq[b * QK + j * 16 + i]; if (v == -128) return BPL_E_BAD_ACTIVATION; s += v; }
            if (s != bs[b * 16 + j]) return BPL_E_BAD_ACTIVATION;
        }
    }
    if (r0 == r1) return BPL_OK;
    const u32 nsb = K / QK;
    if (layout == BPL_LAYOUT_Q4_K) matmul_q4_k((const block_q4_K *)W, (const i8 *)xq, xd, bs, out, nsb, r0, r1);
    else if (layout == BPL_LAYOUT_Q5_K) matmul_q5_k((const block_q5_K *)W, (const i8 *)xq, xd, bs, out, nsb, r0, r1);
    else matmul_q6_k((const block_q6_K *)W, (const i8 *)xq, xd, out, nsb, r0, r1);
    return BPL_OK;
}

// ---------------------------------------------------------------------------------------------
// Dequantisation of one row, in ggml's order of float operations (dequantize_row_q4_K / q5_K / q6_K).
EXPORT(bpl_dequant_row_k)
int32_t bpl_dequant_row_k(const bpl_tensor *t, uint32_t r, float *y) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    const int layout = layout_of(t);
    if (!layout) return BPL_E_STATE;
    if (r >= t->rows) return BPL_E_RANGE;
    if (!bpl_aligned(y, 4)) return BPL_E_ALIGN;
    if (!bpl_in_arena(y, (u64)t->K * 4)) return BPL_E_BOUNDS;
    if (bpl_overlap(y, (u64)t->K * 4, t->data, t->bytes) || bpl_overlap(y, (u64)t->K * 4, t, sizeof *t)) return BPL_E_ALIAS;
    const u32 nsb = t->K / QK;
    for (u32 b = 0; b < nsb; b++) {
        if (layout == BPL_LAYOUT_Q6_K) {
            const block_q6_K *x = (const block_q6_K *)t->data + (size_t)r * nsb + b;
            const float d = bpl_fp16_to_f32(x->d);
            const u8 *ql = x->ql, *qh = x->qh;
            const i8 *sc = x->scales;
            for (int n = 0; n < QK; n += 128) {
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const i8 q1 = (i8)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const i8 q2 = (i8)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const i8 q3 = (i8)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const i8 q4 = (i8)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        } else {
            const int q5 = layout == BPL_LAYOUT_Q5_K;
            const block_q4_K *x4 = (const block_q4_K *)t->data + (size_t)r * nsb + b;
            const block_q5_K *x5 = (const block_q5_K *)t->data + (size_t)r * nsb + b;
            const float d = bpl_fp16_to_f32(q5 ? x5->d : x4->d), mn = bpl_fp16_to_f32(q5 ? x5->dmin : x4->dmin);
            u8 sc[8], m[8];
            scale_min_k4(q5 ? x5->scales : x4->scales, sc, m);
            const u8 *q = q5 ? x5->qs : x4->qs;
            for (int j = 0; j < 4; j++) {
                const float d1 = d * sc[2 * j], m1 = mn * m[2 * j], d2 = d * sc[2 * j + 1], m2 = mn * m[2 * j + 1];
                for (int l = 0; l < 32; l++) *y++ = d1 * ((q[l] & 0xF) + (q5 && (x5->qh[l] & (1u << (2 * j))) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * ((q[l] >> 4) + (q5 && (x5->qh[l] & (2u << (2 * j))) ? 16 : 0)) - m2;
                q += 32;
            }
        }
    }
    return BPL_OK;
}
