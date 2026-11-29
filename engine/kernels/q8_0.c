// q8_0.c - Q8_0 kernels for wasm32-freestanding (no libc, no libm).
//
// Weight layouts
//   GGUF   : each row is K/32 blocks of { fp16 d; int8 qs[32] } (34 bytes, ggml block_q8_0).
//   Rows   : the runtime layout. Each row is K int8 values followed by K/32 fp16 scales
//            (same bytes as GGUF, regrouped so the int8 values are contiguous).
// Activations are quantised once per matmul to Q8_0: xq = K int8 in [-127, 127], xs = K/32 f32 scales.
//
// Build variants (one source):
//   -DBPL_SCALAR   plain scalar code, no SIMD
//   (default)      simd128: i16 widening + i32x4.dot_i16x8_s
//   -DBPL_RELAXED  relaxed SIMD: i32x4.relaxed_dot_i8x16_i7x16_add_s
//
// Relaxed SIMD safety: the instruction's intermediate i16 pair sums may saturate or wrap depending
// on the platform. Operand a (signed) is the sign-adjusted activation, operand b (7-bit) is |weight|.
// Both stay within [-127, 127] / [0, 127], so a pair sum is at most 2 * 127 * 127 = 32258 < 32767:
// no saturation, identical results on every platform. The loader rejects weights equal to -128 and
// the activation quantiser clamps to [-127, 127] to keep that guarantee.
#include "fp16.h"
#ifndef BPL_SCALAR
#include <wasm_simd128.h>
#endif

typedef signed char i8;
typedef unsigned char u8;
typedef int i32;

typedef struct __attribute__((packed)) { u16 d; i8 qs[32]; } block_q8_0;
_Static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

#define EXPORT(name) __attribute__((export_name(#name)))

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
void quantize_x_q8_0(const float *x, u32 K, i8 *xq, float *xs) {
    for (u32 b = 0; b < K / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; j++) { float a = bpl_absf(xb[j]); if (a > amax) amax = a; }
        float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        xs[b] = d;
        for (int j = 0; j < 32; j++) {
            i32 q = bpl_round_away(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xq[b * 32 + j] = (i8)q;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GGUF -> Rows repack with validation. Returns 0 on success, or a negative error code:
//   -1  a weight equals -128 (outside the range the kernels guarantee)
//   -2  a block scale is Inf or NaN
// On error dst is left partially written and must not be used.
EXPORT(repack_q8_0_rows)
i32 repack_q8_0_rows(const block_q8_0 *src, u8 *dst, u32 rows, u32 K) {
    u32 nb = K / 32, stride = K + nb * 2;
    for (u32 r = 0; r < rows; r++) {
        const block_q8_0 *in = src + (unsigned long)r * nb;
        i8 *q = (i8 *)(dst + (unsigned long)r * stride);
        u16 *sc = (u16 *)(dst + (unsigned long)r * stride + K);
        for (u32 b = 0; b < nb; b++) {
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
// Block dot products. Every variant sums the same 32 integer products; only the lane grouping
// differs, so results can differ from each other by float rounding of the per-lane partials.
#ifdef BPL_SCALAR
static inline float block_dot(const i8 *w, const i8 *x) {
    i32 d = 0;
    for (int j = 0; j < 32; j++) d += (i32)w[j] * (i32)x[j];
    return (float)d;
}
#define ROW_ACC_INIT float acc = 0.f
#define ROW_ACC_ADD(w, x, s) acc += block_dot((w), (x)) * (s)
#define ROW_ACC_SUM acc
#else
static inline v128_t block_dot(const i8 *w, const i8 *x) {
    v128_t acc = wasm_i32x4_splat(0);
    for (int h = 0; h < 32; h += 16) {
        v128_t a = wasm_v128_load(w + h), b = wasm_v128_load(x + h);
#ifdef BPL_RELAXED
        v128_t neg = wasm_i8x16_lt(a, wasm_i8x16_splat(0));
        v128_t xs = wasm_v128_bitselect(wasm_i8x16_neg(b), b, neg);   // sign(w) * x, in [-127, 127]
        acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xs, wasm_i8x16_abs(a), acc);
#else
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a),  wasm_i16x8_extend_low_i8x16(b)));
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a), wasm_i16x8_extend_high_i8x16(b)));
#endif
    }
    return acc;
}
#define ROW_ACC_INIT v128_t acc = wasm_f32x4_splat(0.f)
#define ROW_ACC_ADD(w, x, s) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(block_dot((w), (x))), wasm_f32x4_splat(s)))
#define ROW_ACC_SUM (wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) + \
                     wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3))
#endif

// out[r] = sum_k W[r,k] * x[k] for rows r0..r1-1, weights in GGUF layout.
EXPORT(matmul_q8_0_gguf)
void matmul_q8_0_gguf(const block_q8_0 *W, const i8 *xq, const float *xs, float *out, u32 K, u32 r0, u32 r1) {
    u32 nb = K / 32;
    for (u32 r = r0; r < r1; r++) {
        const block_q8_0 *row = W + (unsigned long)r * nb;
        ROW_ACC_INIT;
        for (u32 b = 0; b < nb; b++) ROW_ACC_ADD(row[b].qs, xq + b * 32, bpl_fp16_to_f32(row[b].d) * xs[b]);
        out[r] = ROW_ACC_SUM;
    }
}

// Same computation over the Rows layout.
EXPORT(matmul_q8_0_rows)
void matmul_q8_0_rows(const u8 *W, const i8 *xq, const float *xs, float *out, u32 K, u32 r0, u32 r1) {
    u32 nb = K / 32, stride = K + nb * 2;
    for (u32 r = r0; r < r1; r++) {
        const i8 *q = (const i8 *)(W + (unsigned long)r * stride);
        const u16 *sc = (const u16 *)(W + (unsigned long)r * stride + K);
        ROW_ACC_INIT;
        for (u32 b = 0; b < nb; b++) ROW_ACC_ADD(q + b * 32, xq + b * 32, bpl_fp16_to_f32(sc[b]) * xs[b]);
        out[r] = ROW_ACC_SUM;
    }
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
    return (i32)block_dot(w, x);
#else
    v128_t v = block_dot(w, x);
    return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) +
           wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
#endif
}

// Initialised static data: with --shared-memory the linker emits passive segments that are copied
// once, so a second instance on the same memory must not reset this value.
static volatile u32 g_segment_probe = 0x5EED1234u;
EXPORT(segment_probe_addr) u32 segment_probe_addr(void) { return (u32)(unsigned long)&g_segment_probe; }
