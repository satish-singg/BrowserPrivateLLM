// q8_0.c - Q8_0 kernels: wasm32-freestanding (no libc, no libm) and native C.
//
// Weight layouts
//   GGUF   : each row is K/32 blocks of { fp16 d; int8 qs[32] } (34 bytes, ggml block_q8_0).
//   Rows   : the runtime layout. Each row is K int8 values followed by K/32 fp16 scales
//            (same bytes as GGUF, regrouped so the int8 values are contiguous).
// Activations are quantised once per matmul to Q8_0: xq = K int8 in [-127, 127], xs = K/32 f32 scales.
//
// Variants (one source):
//   BPL_SCALAR     plain scalar code; chosen automatically for native builds and wasm builds without simd128
//   (default wasm) simd128: i16 widening + i32x4.dot_i16x8_s
//   BPL_RELAXED    relaxed SIMD: i32x4.relaxed_dot_i8x16_i7x16_add_s
//
// Relaxed SIMD safety: the instruction's intermediate i16 pair sums may saturate or wrap depending
// on the platform. Operand a (signed) is the sign-adjusted activation, operand b (7-bit) is |weight|.
// Both stay within [-127, 127] / [0, 127], so a pair sum is at most 2 * 127 * 127 = 32258 < 32767:
// no saturation, identical results on every platform. repack_q8_0_rows rejects weights equal to -128
// and the activation quantiser clamps to [-127, 127], so only validated data reaches the kernels.
//
// Preconditions for every kernel: K is a positive multiple of 32 (repack_q8_0_rows checks it),
// r0 <= r1, and the buffers do not overlap.
#include <stddef.h>
#include "fp16.h"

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
#if defined(BPL_SCALAR) && defined(BPL_RELAXED)
#  undef BPL_RELAXED
#endif
#ifndef BPL_SCALAR
#  include <wasm_simd128.h>
#endif

typedef signed char i8;
typedef unsigned char u8;
typedef int i32;

typedef struct __attribute__((packed)) { u16 d; i8 qs[32]; } block_q8_0;
_Static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// ---------------------------------------------------------------------------------------------
// Activation quantisation (scalar; runs once per matmul on K values).
// Matches ggml quantize_row_q8_0: d = amax / 127, q = round-half-away(x / d), clamped to +-127.
static inline float bpl_absf(float x) { return x < 0.f ? -x : x; }
// Exact round-half-away-from-zero (roundf semantics) without libm: v - trunc(v) is exact in float,
// so values such as 0.49999997f are not pushed over 0.5 by an inexact addition.
static inline i32 bpl_round_away(float v) {
    i32 i = (i32)v;
    float f = v - (float)i;
    if (f >= 0.5f) i++; else if (f <= -0.5f) i--;
    return i;
}

EXPORT(quantize_x_q8_0)
void quantize_x_q8_0(const float *restrict x, u32 K, i8 *restrict xq, float *restrict xs) {
    for (u32 b = 0; b < K / 32; b++) {
        const float *xb = x + (size_t)b * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; j++) { float a = bpl_absf(xb[j]); if (a > amax) amax = a; }
        float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        xs[b] = d;
        for (int j = 0; j < 32; j++) {
            i32 q = bpl_round_away(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xq[(size_t)b * 32 + j] = (i8)q;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GGUF -> Rows repack with validation. Returns 0 on success, or a negative error code:
//   -1  a weight equals -128 (outside the range the kernels guarantee)
//   -2  a block scale is Inf or NaN
//   -3  K is zero or not a multiple of 32
// On error dst is left partially written and must not be used.
EXPORT(repack_q8_0_rows)
i32 repack_q8_0_rows(const block_q8_0 *restrict src, u8 *restrict dst, u32 rows, u32 K) {
    if (K == 0 || (K % 32) != 0) return -3;
    size_t nb = K / 32, stride = (size_t)K + nb * 2;
    for (u32 r = 0; r < rows; r++) {
        const block_q8_0 *in = src + (size_t)r * nb;
        i8 *q = (i8 *)(dst + (size_t)r * stride);
        u16 *sc = (u16 *)(dst + (size_t)r * stride + K);
        for (size_t b = 0; b < nb; b++) {
            if (!bpl_fp16_is_finite(in[b].d)) return -2;
            sc[b] = in[b].d;
#ifdef BPL_SCALAR
            for (int j = 0; j < 32; j++) {
                i8 v = in[b].qs[j];
                if (v == -128) return -1;
                q[b * 32 + j] = v;
            }
#else
            v128_t lo = wasm_v128_load(in[b].qs), hi = wasm_v128_load(in[b].qs + 16);
            v128_t m128 = wasm_i8x16_splat(-128);
            if (wasm_v128_any_true(wasm_v128_or(wasm_i8x16_eq(lo, m128), wasm_i8x16_eq(hi, m128)))) return -1;
            wasm_v128_store(q + b * 32, lo);
            wasm_v128_store(q + b * 32 + 16, hi);
#endif
        }
    }
    return 0;
}

EXPORT(rows_stride_q8_0) u32 rows_stride_q8_0(u32 K) { return K + (K / 32) * 2; }

// ---------------------------------------------------------------------------------------------
// Block dot products. An activation block is prepared once (xprep) and reused for up to four
// weight rows. Every variant sums the same 32 integer products exactly; only the lane grouping of
// the int32 partials differs between variants, so builds can differ from each other by float
// rounding, while every build is deterministic and gives each row the same result whether it is
// computed alone or in a group of four.
#ifdef BPL_SCALAR
typedef const i8 *xprep;
static inline xprep prep_x(const i8 *x) { return x; }
static inline float block_dot(const i8 *w, xprep x) {
    i32 d = 0;
    for (int j = 0; j < 32; j++) d += (i32)w[j] * (i32)x[j];
    return (float)d;
}
typedef float racc;
#define ACC_ZERO 0.f
#define ACC_ADD(acc, w, xp, s) ((acc) + block_dot((w), (xp)) * (s))
#define ACC_SUM(acc) (acc)
#else
#  ifdef BPL_RELAXED
typedef struct { v128_t a, b; } xprep;
static inline xprep prep_x(const i8 *x) { xprep p = { wasm_v128_load(x), wasm_v128_load(x + 16) }; return p; }
static inline v128_t half_dot(v128_t w, v128_t x, v128_t acc) {
    v128_t neg = wasm_i8x16_lt(w, wasm_i8x16_splat(0));
    v128_t xs = wasm_v128_bitselect(wasm_i8x16_neg(x), x, neg);      // sign(w) * x, in [-127, 127]
    return wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xs, wasm_i8x16_abs(w), acc);
}
static inline v128_t block_dot(const i8 *w, xprep x) {
    v128_t acc = half_dot(wasm_v128_load(w), x.a, wasm_i32x4_splat(0));
    return half_dot(wasm_v128_load(w + 16), x.b, acc);
}
#  else
typedef struct { v128_t l0, h0, l1, h1; } xprep;                      // activations widened to i16 once
static inline xprep prep_x(const i8 *x) {
    v128_t a = wasm_v128_load(x), b = wasm_v128_load(x + 16);
    xprep p = { wasm_i16x8_extend_low_i8x16(a), wasm_i16x8_extend_high_i8x16(a),
                wasm_i16x8_extend_low_i8x16(b), wasm_i16x8_extend_high_i8x16(b) };
    return p;
}
static inline v128_t block_dot(const i8 *w, xprep x) {
    v128_t a = wasm_v128_load(w), b = wasm_v128_load(w + 16);
    v128_t acc = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a), x.l0);
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a), x.h0));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(b), x.l1));
    return wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(b), x.h1));
}
#  endif
typedef v128_t racc;
#define ACC_ZERO wasm_f32x4_splat(0.f)
#define ACC_ADD(acc, w, xp, s) wasm_f32x4_add((acc), wasm_f32x4_mul(wasm_f32x4_convert_i32x4(block_dot((w), (xp))), wasm_f32x4_splat(s)))
#define ACC_SUM(acc) (wasm_f32x4_extract_lane((acc), 0) + wasm_f32x4_extract_lane((acc), 1) + \
                      wasm_f32x4_extract_lane((acc), 2) + wasm_f32x4_extract_lane((acc), 3))
#endif

// Row access for the two layouts: int8 pointer and fp16 scale of block b in row r.
#define GGUF_Q(W, r, nb, b)   ((W)[(size_t)(r) * (nb) + (b)].qs)
#define GGUF_D(W, r, nb, b)   ((W)[(size_t)(r) * (nb) + (b)].d)
#define ROWS_Q(W, r, st, b)   ((const i8 *)((W) + (size_t)(r) * (st)) + (size_t)(b) * 32)
#define ROWS_D(W, r, st, K, b) (((const u16 *)((W) + (size_t)(r) * (st) + (K)))[b])

// out[r] = sum_k W[r,k] * x[k] for rows r0..r1-1. Four rows at a time share each prepared
// activation block; the remainder runs one row at a time with identical arithmetic per row.
#define MATMUL_BODY(QPTR, DVAL)                                                                  \
    u32 r = r0;                                                                                  \
    for (; r + 4 <= r1; r += 4) {                                                                \
        racc a0 = ACC_ZERO, a1 = ACC_ZERO, a2 = ACC_ZERO, a3 = ACC_ZERO;                         \
        for (size_t b = 0; b < nb; b++) {                                                        \
            xprep xp = prep_x(xq + b * 32);                                                      \
            float xsb = xs[b];                                                                   \
            a0 = ACC_ADD(a0, QPTR(r + 0, b), xp, bpl_fp16_to_f32(DVAL(r + 0, b)) * xsb);         \
            a1 = ACC_ADD(a1, QPTR(r + 1, b), xp, bpl_fp16_to_f32(DVAL(r + 1, b)) * xsb);         \
            a2 = ACC_ADD(a2, QPTR(r + 2, b), xp, bpl_fp16_to_f32(DVAL(r + 2, b)) * xsb);         \
            a3 = ACC_ADD(a3, QPTR(r + 3, b), xp, bpl_fp16_to_f32(DVAL(r + 3, b)) * xsb);         \
        }                                                                                        \
        out[r + 0] = ACC_SUM(a0); out[r + 1] = ACC_SUM(a1);                                      \
        out[r + 2] = ACC_SUM(a2); out[r + 3] = ACC_SUM(a3);                                      \
    }                                                                                            \
    for (; r < r1; r++) {                                                                        \
        racc a = ACC_ZERO;                                                                       \
        for (size_t b = 0; b < nb; b++)                                                          \
            a = ACC_ADD(a, QPTR(r, b), prep_x(xq + b * 32), bpl_fp16_to_f32(DVAL(r, b)) * xs[b]); \
        out[r] = ACC_SUM(a);                                                                     \
    }

EXPORT(matmul_q8_0_gguf)
void matmul_q8_0_gguf(const block_q8_0 *restrict W, const i8 *restrict xq, const float *restrict xs,
                      float *restrict out, u32 K, u32 r0, u32 r1) {
    size_t nb = K / 32;
#define QP(r, b) GGUF_Q(W, r, nb, b)
#define DV(r, b) GGUF_D(W, r, nb, b)
    MATMUL_BODY(QP, DV)
#undef QP
#undef DV
}

EXPORT(matmul_q8_0_rows)
void matmul_q8_0_rows(const u8 *restrict W, const i8 *restrict xq, const float *restrict xs,
                      float *restrict out, u32 K, u32 r0, u32 r1) {
    size_t nb = K / 32, st = (size_t)K + nb * 2;
#define QP(r, b) ROWS_Q(W, r, st, b)
#define DV(r, b) ROWS_D(W, r, st, K, b)
    MATMUL_BODY(QP, DV)
#undef QP
#undef DV
}

// ---------------------------------------------------------------------------------------------
// Test and capability hooks.
EXPORT(fp16_to_f32) float fp16_to_f32(u32 h) { return bpl_fp16_to_f32((u16)h); }

// Dot product of two fixed 32-value vectors inside the guaranteed range. The JavaScript side
// compares the result with the exact integer answer before it enables a relaxed-SIMD build.
static volatile i8 probe_w[32] = { 127, -127, 1, -1, 64, -64, 127, 127, -127, -127, 0, 5, -5, 100, -100, 33,
                                   -33, 12, -12, 127, -127, 99, -99, 1, 2, 3, -4, 126, -126, 127, -127, 50 };
static volatile i8 probe_x[32] = { 127, 127, -127, -127, 127, -127, 127, -127, 127, -127, 9, -8, 7, -6, 5, -4,
                                   3, -2, 1, 0, 127, -127, 127, -127, 64, -64, 32, -32, 127, 127, -127, -127 };
EXPORT(probe_block_dot) i32 probe_block_dot(void) {
    i8 w[32], x[32];                       // volatile reads stop the compiler folding the probe away
    for (int j = 0; j < 32; j++) { w[j] = probe_w[j]; x[j] = probe_x[j]; }
#ifdef BPL_SCALAR
    return (i32)block_dot(w, prep_x(x));
#else
    v128_t v = block_dot(w, prep_x(x));
    return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) +
           wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
#endif
}

#if BPL_WASM
// Initialised static data: with --shared-memory the linker emits passive segments that are copied
// once, so a second instance on the same memory must not reset this value.
static volatile u32 g_segment_probe = 0x5EED1234u;
EXPORT(segment_probe_addr) u32 segment_probe_addr(void) { return (u32)(size_t)&g_segment_probe; }
#endif
