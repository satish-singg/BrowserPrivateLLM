// q8_0.c - Q8_0 kernels and their checked API: wasm32-freestanding (no libc, no libm) and native C.
//
// Weight layouts (chosen per tensor when it is created)
//   GGUF   : each row is K/32 blocks of { fp16 d; int8 qs[32] } (34 bytes, ggml block_q8_0), as stored.
//   Rows   : each row is K int8 values followed by K/32 fp16 scales (the same bytes regrouped so the
//            int8 values are contiguous).
// Activations are quantised once per matmul to Q8_0 as ggml does: xq = K int8 in [-127, 127] and one
// scale per 32 values. ggml stores that scale as fp16, so xs holds the fp16-rounded scale decoded to
// f32, and the dot product is sum_b isum_b * (fp16(d_w) * fp16(d_x)), the order ggml uses.
//
// Two layers
//   Checked API (bpl_*)  : validates K, row ranges, tensor state and invariants, pointer alignment,
//                          that every buffer lies in the memory arena (arena.h), that buffers which must
//                          be disjoint do not overlap, and that quantised activations are in range. The
//                          engine and the JavaScript host call only these.
//   Kernels (matmul_*)   : unchecked fast paths with the preconditions below; benchmarks and the
//                          thread pool call them after the checked layer has validated the job.
//   Kernel preconditions : K a positive multiple of 32, r0 <= r1 <= rows, buffers inside memory and
//                          non-overlapping (they are declared restrict), weights from a READY tensor.
//
// Tensor lifecycle: bpl_tensor_init_q8_0 (INGESTING) -> bpl_tensor_ingest_q8_0 for each chunk of whole
// GGUF blocks, in file order -> READY after the last block. Any failure sets INVALID; matmul refuses any
// tensor that is not READY (or whose descriptor no longer holds its invariants), so a partly written
// tensor can never be used. A registry of live tensors refuses overlapping tensor memory.
//
// Variants (one source):
//   BPL_SCALAR     plain scalar code; chosen automatically for native builds and wasm builds without simd128
//   (default wasm) simd128: i16 widening + i32x4.dot_i16x8_s; exact for every int8 value incl. -128
//   BPL_RELAXED    relaxed SIMD: i32x4.relaxed_dot_i8x16_i7x16_add_s
//
// Relaxed SIMD safety: the instruction's intermediate i16 pair sums may saturate or wrap depending on
// the platform, and its 7-bit operand must be in [0, 127]. Operand a is the sign-adjusted activation,
// operand b is |weight|. With weights and activations in [-127, 127] a pair sum is at most
// 2 * 127 * 127 = 32258 < 32767, so results are exact and identical everywhere. Activations are
// clamped to +-127 by the quantiser; a tensor containing -128 weights is accepted (it is valid int8)
// but flagged, and the relaxed build refuses it with BPL_E_NEEDS_EXACT_BUILD so the host uses SIMD128;
// the checked matmul refuses activations of -128 in every build (the quantiser never produces them).
#include <stddef.h>
#include <stdint.h>
#include "fp16.h"
#include "status.h"
#include "arena.h"
#include "q8_0.h"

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
typedef uint64_t u64;

typedef struct __attribute__((packed)) { u16 d; i8 qs[32]; } block_q8_0;
_Static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

#define BPL_MAX_K (1u << 20)

static inline int bpl_valid_k(u32 K) { return K != 0 && (K % 32) == 0 && K <= BPL_MAX_K; }

// Block geometry of every tensor layout: Q8_0 (GGUF and Rows) has 34-byte blocks of 32 values; the
// k-quants (kquant.c), stored as in the file, have blocks of 256 values.
static inline int lay_q8(u32 l) { return l == BPL_LAYOUT_GGUF || l == BPL_LAYOUT_ROWS; }
static inline int lay_k(u32 l) { return l == BPL_LAYOUT_Q4_K || l == BPL_LAYOUT_Q5_K || l == BPL_LAYOUT_Q6_K; }
static inline u32 lay_qk(u32 l) { return lay_q8(l) ? 32 : 256; }
static inline u32 lay_bb(u32 l) {
    return lay_q8(l) ? 34 : l == BPL_LAYOUT_Q4_K ? 144 : l == BPL_LAYOUT_Q5_K ? 176 : l == BPL_LAYOUT_Q6_K ? 210 : 0;
}
static inline int lay_valid_k(u32 l, u32 K) { return (lay_q8(l) || lay_k(l)) && K != 0 && K % lay_qk(l) == 0 && K <= BPL_MAX_K; }
static inline u64 lay_bytes(u32 l, u32 rows, u32 K) { return (u64)rows * (K / lay_qk(l)) * lay_bb(l); }

// ---------------------------------------------------------------------------------------------
// Arena (declared in arena.h; defined once here).
static uintptr_t g_arena_base = 0;
static u64 g_arena_size = 0;
#if BPL_WASM
extern unsigned char __heap_base;
static inline u64 bpl_mem_size(void) { return (u64)__builtin_wasm_memory_size(0) * 65536u; }
EXPORT(bpl_arena_set)
int bpl_arena_set(const void *base, u64 size) {
    uintptr_t b = (uintptr_t)base;
    if (b < (uintptr_t)&__heap_base || size == 0 || size > 0x100000000ull - b) return BPL_E_BOUNDS;
    g_arena_base = b; g_arena_size = size;
    return BPL_OK;
}
int bpl_arena_ok(void) { return 1; }
int bpl_in_arena(const void *p, u64 len) {
    u64 lo = g_arena_size ? g_arena_base : (uintptr_t)&__heap_base;
    u64 hi = g_arena_size ? g_arena_base + g_arena_size : bpl_mem_size();
    if (hi > bpl_mem_size()) hi = bpl_mem_size();
    u64 a = (uintptr_t)p;
    if (a < lo || a > hi) return 0;
    return len <= hi - a;
}
#else
int bpl_arena_set(const void *base, u64 size) {
    if (!base || size == 0 || size > UINT64_MAX - (u64)(uintptr_t)base) return BPL_E_BOUNDS;
    g_arena_base = (uintptr_t)base; g_arena_size = size;
    return BPL_OK;
}
int bpl_arena_ok(void) { return g_arena_size != 0; }
int bpl_in_arena(const void *p, u64 len) {
    u64 a = (uintptr_t)p;
    if (a < g_arena_base) return 0;
    u64 off = a - g_arena_base;
    return off <= g_arena_size && len <= g_arena_size - off;
}
#endif

// Row stride of the Rows layout in bytes, or 0 if K is invalid.
EXPORT(rows_stride_q8_0) u32 rows_stride_q8_0(u32 K) { return bpl_valid_k(K) ? K + (K / 32) * 2 : 0; }

// ---------------------------------------------------------------------------------------------
// Activation quantisation. Every policy computes d = amax / 127 per 32-value block, stores the scale
// as fp16 (xs[b] = fp32(fp16(d))) and writes q = round(x * id) clamped to +-127. The policies are the
// three quantisers of the pinned ggml, which differ in id and in how ties round:
//   BPL_Q8_GGML_REF (0): id = 1 / d,      round half away from zero   (quantize_row_q8_0_ref)
//   BPL_Q8_GGML_X86 (1): id = 127 / amax, round half to even          (x86 AVX quantize_row_q8_0)
//   BPL_Q8_GGML_ARM (2): id = 1 / d,      round half to even          (ARM NEON quantize_row_q8_0)
// Parity runs use the policy of the machine that produced the reference (recorded in its summary).
// If id overflows (amax below about 1e-36) every q is 0; the fp16 scale is 0 there, so the block
// contributes nothing either way.
static inline float bpl_absf(float x) { return x < 0.f ? -x : x; }
static inline int bpl_is_finite(float x) { return x - x == 0.f; }   // false for Inf and NaN
// Exact round-half-away-from-zero (roundf semantics) without libm: v - trunc(v) is exact in float.
static inline i32 bpl_round_away(float v) {
    i32 i = (i32)v;
    float f = v - (float)i;
    if (f >= 0.5f) i++; else if (f <= -0.5f) i--;
    return i;
}
// Round half to even for |v| < 2^22: adding and removing 1.5 * 2^23 rounds in the FPU's default
// (nearest-even) mode, which WebAssembly fixes and native builds use; nothing here is contracted.
static inline i32 bpl_round_even(float v) {
    volatile float c = 12582912.f;
    return (i32)((v + c) - c);
}

static void quantize_x_q8_0_raw(const float *restrict x, u32 K, i8 *restrict xq, float *restrict xs, u32 policy) {
    for (u32 b = 0; b < K / 32; b++) {
        const float *xb = x + (size_t)b * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; j++) { float a = bpl_absf(xb[j]); if (a > amax) amax = a; }
        float d = amax / 127.f;
        float id = policy == BPL_Q8_GGML_X86 ? (amax != 0.f ? 127.f / amax : 0.f) : (d != 0.f ? 1.f / d : 0.f);
        xs[b] = bpl_fp16_to_f32(bpl_f32_to_fp16(d));
        int finite = bpl_is_finite(id);
        for (int j = 0; j < 32; j++) {
            i32 q = 0;
            if (finite) q = policy == BPL_Q8_GGML_REF ? bpl_round_away(xb[j] * id) : bpl_round_even(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xq[(size_t)b * 32 + j] = (i8)q;
        }
    }
}

// Checked: x and xs 4-byte aligned; x, xq, xs in the arena and pairwise disjoint; every x finite (an
// Inf/NaN activation means the model has already gone wrong); every block scale representable in
// fp16. Nothing is written on error.
EXPORT(bpl_quantize_x_q8_0)
i32 bpl_quantize_x_q8_0(const float *x, u32 K, i8 *xq, float *xs, u32 policy) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (!bpl_valid_k(K)) return BPL_E_BAD_K;
    if (policy > BPL_Q8_GGML_ARM) return BPL_E_RANGE;
    if (!bpl_aligned(x, 4) || !bpl_aligned(xs, 4)) return BPL_E_ALIGN;
    u64 nb = K / 32;
    if (!bpl_in_arena(x, (u64)K * 4) || !bpl_in_arena(xq, K) || !bpl_in_arena(xs, nb * 4)) return BPL_E_BOUNDS;
    if (bpl_overlap(x, (u64)K * 4, xq, K) || bpl_overlap(x, (u64)K * 4, xs, nb * 4) || bpl_overlap(xq, K, xs, nb * 4))
        return BPL_E_ALIAS;
    for (u32 k = 0; k < K; k++) if (!bpl_is_finite(x[k])) return BPL_E_NONFINITE_INPUT;
    for (u32 b = 0; b < nb; b++) {
        float amax = 0.f;
        for (int j = 0; j < 32; j++) { float a = bpl_absf(x[b * 32 + j]); if (a > amax) amax = a; }
        if (!bpl_fp16_is_finite(bpl_f32_to_fp16(amax / 127.f))) return BPL_E_SCALE_OVERFLOW;
    }
    quantize_x_q8_0_raw(x, K, xq, xs, policy);
    return BPL_OK;
}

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
// The loop bound is written as r1 - r >= 4 so it cannot overflow.
#define MATMUL_BODY(QPTR, DVAL)                                                                  \
    u32 r = r0;                                                                                  \
    for (; r1 - r >= 4; r += 4) {                                                                \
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

// Unchecked kernel, GGUF layout.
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

// Unchecked kernel, Rows layout.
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
// Tensors: descriptor, transactional ingestion, checked matmul.
#define BPL_TENSOR_MAGIC 0x544C5042u          /* "BPLT" */
// bpl_tensor, its states, layouts and flags are declared in q8_0.h.

EXPORT(bpl_tensor_sizeof) u32 bpl_tensor_sizeof(void) { return (u32)sizeof(bpl_tensor); }


// A descriptor that can be read safely: inside the arena, aligned, with our magic.
static int desc_ok(const bpl_tensor *t) {
    return bpl_aligned(t, _Alignof(bpl_tensor)) && bpl_in_arena(t, sizeof *t) && t->magic == BPL_TENSOR_MAGIC;
}
// Every invariant init established, re-checked before use, because the descriptor lives in ordinary
// (shared) memory that a host bug could overwrite.
static int desc_consistent(const bpl_tensor *t) {
    return lay_valid_k(t->layout, t->K) && t->rows != 0 &&
           t->bytes == lay_bytes(t->layout, t->rows, t->K) && t->blocks_total == (u64)t->rows * (t->K / lay_qk(t->layout)) &&
           t->blocks_done <= t->blocks_total && bpl_aligned(t->data, 2) && bpl_in_arena(t->data, t->bytes) &&
           !bpl_overlap(t, sizeof *t, t->data, t->bytes);
}
// Registry of live tensors (INGESTING or READY). Each entry is the authoritative record of what init
// established: descriptor address, data pointer, size, shape, layout, and the flags ingest found. The
// descriptor lives in ordinary (shared) memory; every checked use requires it to still match its
// entry, so an overwritten data pointer, shape, layout or cleared NEG128 flag is refused. Init also
// refuses a descriptor or data range that overlaps any live tensor's descriptor or data, and checks
// the descriptor before writing a single byte to it.
#define BPL_MAX_TENSORS 1024
typedef struct { const bpl_tensor *t; const u8 *data; u64 bytes; u32 rows, K, layout, flags; } bpl_reg_entry;
static bpl_reg_entry g_reg[BPL_MAX_TENSORS];
static u32 g_reg_n = 0;

static int bound(const bpl_tensor *t) {          // t matches its registry entry exactly
    if (t->slot >= g_reg_n) return 0;
    const bpl_reg_entry *e = &g_reg[t->slot];
    return e->t == t && e->data == t->data && e->bytes == t->bytes && e->rows == t->rows && e->K == t->K &&
           e->layout == t->layout && e->flags == t->flags;
}
static int reg_live(u32 i) {
    const bpl_tensor *t = g_reg[i].t;
    return t && desc_ok(t) && (t->state == BPL_T_INGESTING || t->state == BPL_T_READY) && t->slot == i && bound(t);
}
static int tensor_ready(const bpl_tensor *t) {
    return desc_ok(t) && t->state == BPL_T_READY && desc_consistent(t) && t->blocks_done == t->blocks_total && bound(t);
}

// For kquant.c: a READY tensor of this layout.
int bpl_tensor_ready_as(const bpl_tensor *t, u32 layout) { return bpl_arena_ok() && tensor_ready(t) && t->layout == layout; }

// Unknown or unreadable descriptors report UNALLOCATED and no flags; flags come from the registry.
EXPORT(bpl_tensor_state) u32 bpl_tensor_state(const bpl_tensor *t) {
    if (!bpl_arena_ok() || !desc_ok(t)) return BPL_T_UNALLOCATED;
    if (t->state == BPL_T_READY && !tensor_ready(t)) return BPL_T_INVALID;
    if (t->state == BPL_T_INGESTING && !(desc_consistent(t) && bound(t))) return BPL_T_INVALID;
    return t->state;
}
EXPORT(bpl_tensor_flags) u32 bpl_tensor_flags(const bpl_tensor *t) {
    return bpl_arena_ok() && desc_ok(t) && (t->state == BPL_T_READY || t->state == BPL_T_INGESTING) && bound(t) ? g_reg[t->slot].flags : 0;
}
EXPORT(bpl_tensor_bytes_needed)
u32 bpl_tensor_bytes_needed(u32 rows, u32 K) {   // 0 if invalid or above 4 GiB
    if (!bpl_valid_k(K) || rows == 0) return 0;
    u64 b = lay_bytes(BPL_LAYOUT_GGUF, rows, K);
    return b > 0xFFFFFFFFu ? 0 : (u32)b;
}
EXPORT(bpl_tensor_bytes_needed_k)
u32 bpl_tensor_bytes_needed_k(u32 rows, u32 K, u32 layout) {   // 0 if invalid or above 4 GiB
    if (!lay_k(layout) || !lay_valid_k(layout, K) || rows == 0) return 0;
    u64 b = lay_bytes(layout, rows, K);
    return b > 0xFFFFFFFFu ? 0 : (u32)b;
}

// Prepare a tensor of rows x K Q8_0 weights whose data will live at dst (capacity bytes available).
// t must be 8-byte aligned and dst 2-byte aligned (the Rows layout reads its scales as u16). If t
// overlaps another live tensor's descriptor or data, nothing is written and BPL_E_ALIAS is returned.
static i32 tensor_init(bpl_tensor *t, u8 *dst, u32 capacity, u32 rows, u32 K, u32 layout, int kq) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (!bpl_aligned(t, _Alignof(bpl_tensor))) return BPL_E_ALIGN;
    if (!bpl_in_arena(t, sizeof *t)) return BPL_E_BOUNDS;
    u32 own = BPL_MAX_TENSORS;                       // this descriptor's current live entry, if any
    for (u32 i = 0; i < g_reg_n; i++) {
        if (!reg_live(i)) continue;
        if (g_reg[i].t == t) { own = i; continue; }
        if (bpl_overlap(t, sizeof *t, g_reg[i].t, sizeof *t) || bpl_overlap(t, sizeof *t, g_reg[i].data, g_reg[i].bytes))
            return BPL_E_ALIAS;                      // checked before t is touched
    }
    if (own != BPL_MAX_TENSORS) g_reg[own].t = 0;   // re-init retires the old entry
    t->magic = BPL_TENSOR_MAGIC; t->state = BPL_T_INVALID; t->flags = 0; t->data = dst; t->slot = BPL_MAX_TENSORS; t->reserved = 0;
    t->rows = rows; t->K = K; t->layout = layout; t->blocks_done = 0; t->bytes = 0; t->blocks_total = 0;
    if (kq ? !(K != 0 && K % 256 == 0 && K <= BPL_MAX_K) : !bpl_valid_k(K)) return BPL_E_BAD_K;
    if (rows == 0 || !(kq ? lay_k(layout) : lay_q8(layout))) return BPL_E_RANGE;
    if (!bpl_aligned(dst, 2)) return BPL_E_ALIGN;
    u64 bytes = lay_bytes(layout, rows, K);   // identical for both Q8_0 layouts
    if (bytes > capacity || !bpl_in_arena(dst, bytes)) return BPL_E_BOUNDS;
    if (bpl_overlap(t, sizeof *t, dst, bytes)) return BPL_E_ALIAS;
    u32 slot = g_reg_n;
    for (u32 i = 0; i < g_reg_n; i++) {
        if (!reg_live(i)) { if (slot == g_reg_n) slot = i; continue; }
        if (bpl_overlap(dst, bytes, g_reg[i].data, g_reg[i].bytes) || bpl_overlap(dst, bytes, g_reg[i].t, sizeof *t))
            return BPL_E_ALIAS;
    }
    if (slot == BPL_MAX_TENSORS) return BPL_E_FULL;
    if (slot == g_reg_n) g_reg_n++;
    t->bytes = bytes; t->blocks_total = (u64)rows * (K / lay_qk(layout)); t->slot = slot;
    bpl_reg_entry e = { t, dst, bytes, rows, K, layout, 0 };
    g_reg[slot] = e;
    t->state = BPL_T_INGESTING;
    return BPL_OK;
}

EXPORT(bpl_tensor_init_q8_0)
i32 bpl_tensor_init_q8_0(bpl_tensor *t, u8 *dst, u32 capacity, u32 rows, u32 K, u32 layout) {
    return tensor_init(t, dst, capacity, rows, K, layout, 0);
}

// The same for a k-quant tensor (layout BPL_LAYOUT_Q4_K, Q5_K or Q6_K): K a multiple of 256, data
// stored as in the file.
EXPORT(bpl_tensor_init_k)
i32 bpl_tensor_init_k(bpl_tensor *t, u8 *dst, u32 capacity, u32 rows, u32 K, u32 layout) {
    return tensor_init(t, dst, capacity, rows, K, layout, 1);
}

// Mark a tensor unusable (e.g. the loader aborts a download, or its memory is about to be reused).
EXPORT(bpl_tensor_invalidate)
i32 bpl_tensor_invalidate(bpl_tensor *t) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (!desc_ok(t)) return BPL_E_STATE;
    if (t->slot < g_reg_n && g_reg[t->slot].t == t) g_reg[t->slot].t = 0;
    t->state = BPL_T_INVALID;
    return BPL_OK;
}

// Ingest the next chunk of GGUF Q8_0 blocks, in file order. nbytes must be a whole number of 34-byte
// blocks: the host keeps any partial block for the next chunk. The whole chunk is validated before
// anything is written, so a failed call leaves the destination unchanged; any error also makes the
// tensor INVALID. The tensor becomes READY when its last block has been ingested.
EXPORT(bpl_tensor_ingest_q8_0)
i32 bpl_tensor_ingest_q8_0(bpl_tensor *t, const u8 *src, u32 nbytes) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (!desc_ok(t) || t->state != BPL_T_INGESTING) return BPL_E_STATE;
    i32 err = BPL_OK;
    u64 nblocks = nbytes / 34;
    if (!desc_consistent(t) || !bound(t) || !lay_q8(t->layout)) err = BPL_E_STATE;
    else if (nbytes % 34 != 0) err = BPL_E_PARTIAL_BLOCK;
    else if (nblocks > t->blocks_total - t->blocks_done) err = BPL_E_OVERRUN;
    else if (!bpl_in_arena(src, nbytes)) err = BPL_E_BOUNDS;
    else if (bpl_overlap(src, nbytes, t->data, t->bytes) || bpl_overlap(src, nbytes, t, sizeof *t)) err = BPL_E_ALIAS;
    if (err) { t->state = BPL_T_INVALID; return err; }

    const block_q8_0 *in = (const block_q8_0 *)src;
    u32 flags = t->flags;
    for (u64 i = 0; i < nblocks; i++) {                 // pass 1: validate and collect flags
        u16 d = in[i].d;
        if (!bpl_fp16_is_finite(d)) { t->state = BPL_T_INVALID; return BPL_E_NONFINITE_SCALE; }
        if ((d & 0x8000u) && (d & 0x7fffu)) flags |= BPL_F_NEG_SCALE;
        if ((d & 0x7c00u) == 0 && (d & 0x3ffu)) flags |= BPL_F_SUBNORMAL_SCALE;
#ifdef BPL_SCALAR
        for (int j = 0; j < 32; j++) if (in[i].qs[j] == -128) flags |= BPL_F_NEG128;
#else
        v128_t lo = wasm_v128_load(in[i].qs), hi = wasm_v128_load(in[i].qs + 16), m128 = wasm_i8x16_splat(-128);
        if (wasm_v128_any_true(wasm_v128_or(wasm_i8x16_eq(lo, m128), wasm_i8x16_eq(hi, m128)))) flags |= BPL_F_NEG128;
#endif
    }
    u32 K = t->K, nb = K / 32;
    u64 stride = (u64)K + nb * 2, idx = t->blocks_done;
    for (u64 i = 0; i < nblocks; i++, idx++) {          // pass 2: copy into the layout
        u16 d = in[i].d;
        u8 *dq, *ds;                               // int8 values and the 2-byte scale
        if (t->layout == BPL_LAYOUT_GGUF) {
            ds = t->data + idx * 34; dq = ds + 2;
        } else {
            u64 r = idx / nb, b = idx % nb;
            dq = t->data + r * stride + b * 32;
            ds = t->data + r * stride + K + b * 2;
        }
        ds[0] = (u8)(d & 0xffu); ds[1] = (u8)(d >> 8);   // little-endian, as in the file
#ifdef BPL_SCALAR
        for (int j = 0; j < 32; j++) dq[j] = (u8)in[i].qs[j];
#else
        wasm_v128_store(dq, wasm_v128_load(in[i].qs));
        wasm_v128_store(dq + 16, wasm_v128_load(in[i].qs + 16));
#endif
    }
    t->flags = flags;
    g_reg[t->slot].flags = flags;
    t->blocks_done = idx;
    if (t->blocks_done == t->blocks_total) t->state = BPL_T_READY;
    return BPL_OK;
}

// Ingest the next chunk of whole k-quant blocks, in file order, for a tensor from bpl_tensor_init_k.
// The block scales (d, and dmin for Q4_K and Q5_K) must be finite fp16 values; the whole chunk is
// validated before anything is written; any error makes the tensor INVALID; READY after the last block.
EXPORT(bpl_tensor_ingest_k)
i32 bpl_tensor_ingest_k(bpl_tensor *t, const u8 *src, u32 nbytes) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (!desc_ok(t) || t->state != BPL_T_INGESTING) return BPL_E_STATE;
    i32 err = BPL_OK;
    u32 bb = lay_bb(t->layout);
    if (!desc_consistent(t) || !bound(t) || !lay_k(t->layout)) err = BPL_E_STATE;
    else if (nbytes % bb != 0) err = BPL_E_PARTIAL_BLOCK;
    else if (nbytes / bb > t->blocks_total - t->blocks_done) err = BPL_E_OVERRUN;
    else if (!bpl_in_arena(src, nbytes)) err = BPL_E_BOUNDS;
    else if (bpl_overlap(src, nbytes, t->data, t->bytes) || bpl_overlap(src, nbytes, t, sizeof *t)) err = BPL_E_ALIAS;
    if (err) { t->state = BPL_T_INVALID; return err; }
    u64 nblocks = nbytes / bb;
    for (u64 i = 0; i < nblocks; i++) {                 // pass 1: the scales
        const u8 *b = src + i * bb;
        u16 d = t->layout == BPL_LAYOUT_Q6_K ? (u16)(b[208] | (b[209] << 8)) : (u16)(b[0] | (b[1] << 8));
        u16 dm = t->layout == BPL_LAYOUT_Q6_K ? 0 : (u16)(b[2] | (b[3] << 8));
        if (!bpl_fp16_is_finite(d) || !bpl_fp16_is_finite(dm)) { t->state = BPL_T_INVALID; return BPL_E_NONFINITE_SCALE; }
    }
    u8 *dst = t->data + t->blocks_done * bb;            // pass 2: copy, as stored in the file
    for (u64 i = 0; i < nbytes; i++) dst[i] = src[i];
    t->blocks_done += nblocks;
    if (t->blocks_done == t->blocks_total) t->state = BPL_T_READY;
    return BPL_OK;
}

// Checked matmul: out[r] for r in [r0, r1). out points at element 0 of the full output vector, which
// must lie in the arena up to element r1 (checked before any pointer arithmetic); only out[r0..r1) is
// written. xq and xs must come from bpl_quantize_x_q8_0: an int8 of -128, or a scale that is negative,
// non-finite or not exactly an fp16 value, is refused. Every pair of buffers the kernel reads through
// restrict pointers is checked for overlap. Workers of one job must be given disjoint row ranges.
EXPORT(bpl_matmul_q8_0)
i32 bpl_matmul_q8_0(const bpl_tensor *t, const i8 *xq, const float *xs, float *out, u32 r0, u32 r1) {
    if (!bpl_arena_ok()) return BPL_E_ARENA;
    if (!tensor_ready(t) || !lay_q8(t->layout)) return BPL_E_STATE;
    if (r0 > r1 || r1 > t->rows) return BPL_E_RANGE;
    if (!bpl_aligned(xs, 4) || !bpl_aligned(out, 4)) return BPL_E_ALIGN;
    u32 K = t->K; u64 nb = K / 32;
    if (!bpl_in_arena(xq, K) || !bpl_in_arena(xs, nb * 4) || !bpl_in_arena(out, (u64)r1 * 4)) return BPL_E_BOUNDS;
    const void *o = (const u8 *)out + (u64)r0 * 4;     // in the arena: out[0..r1) was checked above
    u64 olen = (u64)(r1 - r0) * 4;
    const void *W = t->data; u64 wl = t->bytes;
    if (bpl_overlap(o, olen, W, wl) || bpl_overlap(o, olen, xq, K) || bpl_overlap(o, olen, xs, nb * 4) ||
        bpl_overlap(o, olen, t, sizeof *t) || bpl_overlap(xq, K, xs, nb * 4) ||
        bpl_overlap(W, wl, xq, K) || bpl_overlap(W, wl, xs, nb * 4) ||
        bpl_overlap(t, sizeof *t, xq, K) || bpl_overlap(t, sizeof *t, xs, nb * 4))
        return BPL_E_ALIAS;
    for (u32 k = 0; k < K; k++) if (xq[k] == -128) return BPL_E_BAD_ACTIVATION;
    for (u32 b = 0; b < nb; b++) {   // a scale the quantiser can produce: finite, >= 0, exactly an fp16 value
        float v = xs[b];
        if (!bpl_is_finite(v) || v < 0.f || bpl_fp16_to_f32(bpl_f32_to_fp16(v)) != v) return BPL_E_BAD_ACTIVATION;
    }
#ifdef BPL_RELAXED
    if (g_reg[t->slot].flags & BPL_F_NEG128) return BPL_E_NEEDS_EXACT_BUILD;
#endif
    if (r0 == r1) return BPL_OK;
    if (t->layout == BPL_LAYOUT_GGUF) matmul_q8_0_gguf((const block_q8_0 *)W, xq, xs, out, K, r0, r1);
    else matmul_q8_0_rows(t->data, xq, xs, out, K, r0, r1);
    return BPL_OK;
}

// ---------------------------------------------------------------------------------------------
// Test and capability hooks.
EXPORT(fp16_to_f32) float fp16_to_f32(u32 h) { return bpl_fp16_to_f32((u16)h); }
EXPORT(f32_to_fp16) u32 f32_to_fp16(float f) { return bpl_f32_to_fp16(f); }

// Relaxed-SIMD capability probe: an 8 x 128 Rows-layout matmul with scales 1.0 whose rows hit the
// extremes the kernels allow (all +-127, alternating signs, ramps, zeros), so every output is an
// exact integer below 2^24. The host reads the inputs through bpl_probe_w / bpl_probe_x, computes the
// integer answers itself and enables a relaxed build only if all eight outputs match exactly.
enum { PROBE_ROWS = 8, PROBE_K = 128, PROBE_STRIDE = PROBE_K + PROBE_K / 32 * 2 };
static u8 g_probe_w[PROBE_ROWS * PROBE_STRIDE] __attribute__((aligned(16)));
static i8 g_probe_x[PROBE_K] __attribute__((aligned(16)));
static float g_probe_xs[PROBE_K / 32];
static volatile u32 g_probe_seed = 0x9E3779B9u;   // read at run time so the probe cannot be constant-folded
EXPORT(bpl_probe_w) u32 bpl_probe_w(void) { return (u32)(uintptr_t)g_probe_w; }
EXPORT(bpl_probe_x) u32 bpl_probe_x(void) { return (u32)(uintptr_t)g_probe_x; }
EXPORT(bpl_probe_matmul)
void bpl_probe_matmul(float *out8) {
    u32 s = g_probe_seed;
    for (int j = 0; j < PROBE_K; j++) g_probe_x[j] = (i8)(j < 64 ? 127 : ((j & 1) ? 127 : -127));
    for (int r = 0; r < PROBE_ROWS; r++) {
        i8 *q = (i8 *)(g_probe_w + r * PROBE_STRIDE);
        u16 *sc = (u16 *)(g_probe_w + r * PROBE_STRIDE + PROBE_K);
        for (int j = 0; j < PROBE_K; j++) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            i8 v;
            switch (r) {
                case 0: v = 127; break;
                case 1: v = -127; break;
                case 2: v = (j & 1) ? -127 : 127; break;
                case 3: v = (i8)((j * 2) % 255 - 127); break;
                case 4: v = 0; break;
                case 5: v = (i8)((int)(s % 255u) - 127); break;
                case 6: v = j < 64 ? 127 : -127; break;
                default: v = (j & 1) ? 1 : -127; break;
            }
            q[j] = v;
        }
        for (int b = 0; b < PROBE_K / 32; b++) sc[b] = 0x3c00;    // 1.0
    }
    for (int b = 0; b < PROBE_K / 32; b++) g_probe_xs[b] = 1.0f;
    matmul_q8_0_rows(g_probe_w, g_probe_x, g_probe_xs, out8, PROBE_K, 0, PROBE_ROWS);
}

#if BPL_WASM
// Initialised static data: with --shared-memory the linker emits passive segments that are copied
// once, so a second instance on the same memory must not reset this value.
static volatile u32 g_segment_probe = 0x5EED1234u;
EXPORT(segment_probe_addr) u32 segment_probe_addr(void) { return (u32)(size_t)&g_segment_probe; }
#endif

// Uses 4 KiB of the linear-memory (shadow) stack, so the host can check that a worker's stack lives
// where it was placed and measure the high-water mark. Returns a checksum to keep the work.
EXPORT(bpl_stack_probe)
u32 bpl_stack_probe(void) {
    volatile u8 buf[4096];
    for (u32 i = 0; i < sizeof buf; i++) buf[i] = (u8)(i * 7u);
    u32 s = 0;
    for (u32 i = 0; i < sizeof buf; i++) s += buf[i];
    return s;
}
