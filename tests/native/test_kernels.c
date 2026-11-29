// Native build of the Q8_0 kernels (scalar path): contract tests for the checked API, chunked
// ingestion, float64 reference checks, and the parity fixture that tests/node/test_native_parity.mjs
// compares bit for bit with the WebAssembly builds.
//
// Usage: test_kernels_native <path-to-fixture.bin>
//
// Fixture format (all integers and floats little-endian, IEEE-754 binary32 for outputs):
//   "BPLP" u32 version=1 u32 ncases
//   per case: u32 N, u32 K, u32 seed, u32 r0, u32 r1, then (r1 - r0) f32 outputs for rows r0..r1-1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../../engine/kernels/q8_0.c"

static int failures = 0;
static void check(int ok, const char *label) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) failures++;
}
#define CHECKF(ok, ...) do { char _l[256]; snprintf(_l, sizeof _l, __VA_ARGS__); check((ok), _l); } while (0)

// ---- arena and bump allocator -----------------------------------------------------------------
static u8 *arena; static u64 arena_size, arena_used;
static void *alloc(u64 n) { u64 a = (arena_used + 63) & ~(u64)63; if (a + n > arena_size) { fprintf(stderr, "arena full\n"); exit(2); } arena_used = a + n; return arena + a; }
static void reset_arena(void) { arena_used = 0; }

// ---- generator shared with tests/node/common.mjs (makeCase) ----------------------------------
static u32 rs;
static u32 next_u32(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
// GGUF Q8_0 bytes for N x K weights plus K activations x. Scales: mostly positive normals, every
// 89th block negative, every 97th block subnormal. Weights: [-127, 127], with -128 in block 7 of
// every 1000 when allow_neg128. Activations: integers in [-10000, 10000] times 2^-10 (exact).
static void make_case(u32 N, u32 K, u32 seed, int allow_neg128, u8 *gguf, float *x) {
    rs = seed ? seed : 1;
    u64 nblocks = (u64)N * (K / 32);
    for (u64 i = 0; i < nblocks; i++) {
        u8 *b = gguf + i * 34;
        u32 d = 0x1000u + next_u32() % 0x1800u;
        if (i % 97 == 5) d = 0x0001u + next_u32() % 0x3ffu;
        if (i % 89 == 3) d |= 0x8000u;
        b[0] = (u8)(d & 0xff); b[1] = (u8)(d >> 8);
        for (int j = 0; j < 32; j += 4) {
            u32 v = next_u32();
            for (int k = 0; k < 4; k++) b[2 + j + k] = (u8)(i8)((int)(((v >> (8 * k)) & 0xffu) % 255u) - 127);
        }
        if (allow_neg128 && i % 1000 == 7) b[2] = 0x80;
    }
    for (u32 k = 0; k < K; k++) x[k] = (float)((int)(next_u32() % 20001u) - 10000) * (1.0f / 1024.0f);
}

static double ref_fp16(u32 h) {
    int s = (h & 0x8000u) ? -1 : 1, e = (h >> 10) & 31, m = h & 0x3ff;
    if (e == 31) return m ? NAN : s * INFINITY;
    if (e == 0) return s * ldexp((double)m, -24);
    return s * ldexp(1.0 + m / 1024.0, e - 15);
}

static void put_u32(FILE *f, u32 v) { u8 b[4] = { (u8)v, (u8)(v >> 8), (u8)(v >> 16), (u8)(v >> 24) }; fwrite(b, 1, 4, f); }
static void put_f32(FILE *f, float x) { u32 v; memcpy(&v, &x, 4); put_u32(f, v); }

// Ingest a whole GGUF tensor through transport chunks of `chunk` bytes, keeping partial blocks.
static i32 ingest_chunked(bpl_tensor *t, const u8 *src, u64 n, u32 chunk) {
    u8 *carry = alloc(34 + chunk); u32 have = 0;
    for (u64 off = 0; off < n;) {
        u32 take = (u32)((n - off) < chunk ? (n - off) : chunk);
        memcpy(carry + have, src + off, take); have += take; off += take;
        u32 whole = have - have % 34;
        if (whole) { i32 e = bpl_tensor_ingest_q8_0(t, carry, whole); if (e) return e; memmove(carry, carry + whole, have - whole); have -= whole; }
    }
    return have ? BPL_E_PARTIAL_BLOCK : BPL_OK;
}

static void contract_tests(void) {
    reset_arena();
    bpl_tensor *t = alloc(sizeof *t);
    u8 *dst = alloc(4096); u8 *src = alloc(4096);
    i8 *xq = alloc(64); float *xs = alloc(16); float *x = alloc(256); float *out = alloc(64);
    memset(src, 0, 4096);
    for (int i = 0; i < 4; i++) { src[i * 34] = 0x00; src[i * 34 + 1] = 0x3c; }   // scale 1.0

    check(bpl_tensor_init_q8_0(t, dst, 4096, 2, 0, BPL_LAYOUT_ROWS) == BPL_E_BAD_K, "init rejects K = 0");
    check(bpl_tensor_init_q8_0(t, dst, 4096, 2, 48, BPL_LAYOUT_ROWS) == BPL_E_BAD_K, "init rejects K not a multiple of 32");
    check(bpl_tensor_init_q8_0(t, dst, 4096, 0, 64, BPL_LAYOUT_ROWS) == BPL_E_RANGE, "init rejects rows = 0");
    check(bpl_tensor_init_q8_0(t, dst, 100, 2, 64, BPL_LAYOUT_ROWS) == BPL_E_BOUNDS, "init rejects capacity smaller than the tensor");
    check(bpl_tensor_init_q8_0(t, arena + arena_size - 10, 4096, 2, 64, BPL_LAYOUT_ROWS) == BPL_E_BOUNDS, "init rejects data outside the arena");
    check(bpl_tensor_init_q8_0(t, (u8 *)t, 4096, 2, 64, BPL_LAYOUT_ROWS) == BPL_E_ALIAS, "init rejects data overlapping the descriptor");
    check(bpl_tensor_state(t) == BPL_T_INVALID, "failed init leaves the tensor INVALID");
    check(rows_stride_q8_0(48) == 0 && rows_stride_q8_0(64) == 68, "rows_stride_q8_0 is 0 for invalid K");
    check(bpl_tensor_bytes_needed(0xFFFFFFFFu, 1u << 20) == 0, "bytes_needed reports 0 above 4 GiB instead of overflowing");

    // Ingest errors make the tensor INVALID and unusable.
    check(bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_ROWS) == BPL_OK, "init 2 x 64");
    check(bpl_tensor_ingest_q8_0(t, src, 33) == BPL_E_PARTIAL_BLOCK, "ingest rejects a partial block");
    check(bpl_tensor_state(t) == BPL_T_INVALID, "partial block leaves the tensor INVALID");
    check(bpl_tensor_ingest_q8_0(t, src, 34) == BPL_E_STATE, "ingest into an INVALID tensor is refused");
    bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_ROWS);
    check(bpl_tensor_ingest_q8_0(t, src, 34 * 5) == BPL_E_OVERRUN, "ingest rejects more blocks than the tensor holds");
    bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_ROWS);
    src[34] = 0x00; src[35] = 0x7c;                                                       // block 1 scale = +Inf
    check(bpl_tensor_ingest_q8_0(t, src, 34 * 4) == BPL_E_NONFINITE_SCALE, "ingest rejects an Inf scale");
    src[34] = 0x00; src[35] = 0x7e;                                                       // NaN
    bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_ROWS);
    check(bpl_tensor_ingest_q8_0(t, src, 34 * 4) == BPL_E_NONFINITE_SCALE, "ingest rejects a NaN scale");
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_STATE, "matmul refuses an INVALID tensor");
    src[34] = 0x00; src[35] = 0x3c;
    check(bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_ROWS) == BPL_OK && bpl_tensor_ingest_q8_0(t, src, 34 * 3) == BPL_OK,
          "ingest of 3 of 4 blocks succeeds");
    check(bpl_tensor_state(t) == BPL_T_INGESTING && bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_STATE,
          "a partly ingested tensor is not usable");
    check(bpl_tensor_ingest_q8_0(t, dst + 100, 34) == BPL_E_ALIAS, "ingest rejects a source overlapping the destination");

    // Flags: -128 weights, negative and subnormal scales are accepted and recorded.
    src[2 + 5] = (u8)0x80; src[34 * 2] = 0x00; src[34 * 2 + 1] = 0xbc; src[34 * 3] = 0x01; src[34 * 3 + 1] = 0x00;
    bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_ROWS);
    check(bpl_tensor_ingest_q8_0(t, src, 34 * 4) == BPL_OK && bpl_tensor_state(t) == BPL_T_READY, "ingest accepts -128, negative and subnormal scales");
    check(bpl_tensor_flags(t) == (BPL_F_NEG128 | BPL_F_NEG_SCALE | BPL_F_SUBNORMAL_SCALE), "flags record -128, negative scale and subnormal scale");
    check(bpl_tensor_ingest_q8_0(t, src, 34) == BPL_E_STATE, "ingest into a READY tensor is refused");

    // Matmul argument checks.
    for (int k = 0; k < 64; k++) x[k] = (float)(k - 32);
    check(bpl_quantize_x_q8_0(x, 64, xq, xs, BPL_Q8_GGML_REF) == BPL_OK, "quantize 64 finite activations");
    check(bpl_matmul_q8_0(t, xq, xs, out, 1, 0) == BPL_E_RANGE, "matmul rejects r0 > r1");
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 3) == BPL_E_RANGE, "matmul rejects r1 > rows");
    check(bpl_matmul_q8_0(t, xq, xs, (float *)dst, 0, 2) == BPL_E_ALIAS, "matmul rejects output overlapping the weights");
    check(bpl_matmul_q8_0(t, xq, (float *)(xq + 32), out, 0, 2) == BPL_E_ALIAS, "matmul rejects xq overlapping xs");
    check(bpl_matmul_q8_0(t, xq, xs, (float *)xq, 0, 2) == BPL_E_ALIAS, "matmul rejects output overlapping xq");
    check(bpl_matmul_q8_0(t, xq, xs, (float *)(arena + arena_size - 4), 0, 2) == BPL_E_BOUNDS, "matmul rejects output past the arena end");
    out[0] = out[1] = 12345.f;
    check(bpl_matmul_q8_0(t, xq, xs, out, 1, 1) == BPL_OK && out[0] == 12345.f && out[1] == 12345.f, "empty row range succeeds and writes nothing");
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_OK && isfinite(out[0]) && isfinite(out[1]), "matmul on a READY tensor succeeds");

    // Activation checks.
    x[10] = NAN; xq[0] = 99;
    check(bpl_quantize_x_q8_0(x, 64, xq, xs, BPL_Q8_GGML_REF) == BPL_E_NONFINITE_INPUT && xq[0] == 99, "quantize rejects NaN and leaves outputs untouched");
    x[10] = INFINITY;
    check(bpl_quantize_x_q8_0(x, 64, xq, xs, BPL_Q8_GGML_REF) == BPL_E_NONFINITE_INPUT, "quantize rejects Inf");
    x[10] = 0;
    check(bpl_quantize_x_q8_0(x, 64, (i8 *)x, xs, BPL_Q8_GGML_REF) == BPL_E_ALIAS, "quantize rejects xq overlapping x");
    check(bpl_quantize_x_q8_0(x, 63, xq, xs, BPL_Q8_GGML_REF) == BPL_E_BAD_K, "quantize rejects K not a multiple of 32");
    check(bpl_quantize_x_q8_0(x, 64, xq, xs, 3) == BPL_E_RANGE, "quantize rejects an unknown rounding policy");
    check(bpl_quantize_x_q8_0((float *)((u8 *)x + 2), 32, xq, xs, BPL_Q8_GGML_REF) == BPL_E_ALIGN, "quantize rejects a misaligned x");
    x[3] = 1e7f;
    check(bpl_quantize_x_q8_0(x, 64, xq, xs, BPL_Q8_GGML_REF) == BPL_E_SCALE_OVERFLOW, "quantize rejects a block whose scale overflows fp16");
    x[3] = 0;

    // Matmul: alignment, all restrict pairs, activation validation, base-pointer bounds.
    check(bpl_quantize_x_q8_0(x, 64, xq, xs, BPL_Q8_GGML_REF) == BPL_OK, "quantize again");
    check(bpl_matmul_q8_0((bpl_tensor *)((u8 *)t + 4), xq, xs, out, 0, 2) == BPL_E_STATE, "matmul rejects a misaligned descriptor");
    check(bpl_matmul_q8_0(t, xq, (float *)((u8 *)xs + 1), out, 0, 2) == BPL_E_ALIGN, "matmul rejects misaligned scales");
    check(bpl_matmul_q8_0(t, xq, xs, (float *)((u8 *)out + 2), 0, 2) == BPL_E_ALIGN, "matmul rejects a misaligned output");
    check(bpl_matmul_q8_0(t, (const i8 *)dst, xs, out, 0, 2) == BPL_E_ALIAS, "matmul rejects xq overlapping the weights");
    check(bpl_matmul_q8_0(t, xq, (const float *)(dst + 8), out, 0, 2) == BPL_E_ALIAS, "matmul rejects xs overlapping the weights");
    check(bpl_matmul_q8_0(t, (const i8 *)t, xs, out, 0, 2) == BPL_E_ALIAS, "matmul rejects xq overlapping the descriptor");
    check(bpl_matmul_q8_0(t, xq, xs, (float *)(arena - 4), 1, 2) == BPL_E_BOUNDS,
          "matmul checks the output base pointer before offsetting it (out outside, out + r0 inside)");
    i8 keep = xq[5]; xq[5] = -128;
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_BAD_ACTIVATION, "matmul rejects an activation of -128");
    xq[5] = keep; float ks = xs[1]; xs[1] = NAN;
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_BAD_ACTIVATION, "matmul rejects a NaN activation scale");
    xs[1] = -1.f;
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_BAD_ACTIVATION, "matmul rejects a negative activation scale");
    xs[1] = ks;

    // Descriptor invariants are re-checked on use.
    t->K = 96;
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_STATE && bpl_tensor_state(t) == BPL_T_INVALID,
          "a READY descriptor whose fields were overwritten is refused and reported INVALID");
    t->K = 64;
    check(bpl_tensor_state((bpl_tensor *)(arena - 4096)) == BPL_T_UNALLOCATED && bpl_tensor_invalidate((bpl_tensor *)(arena - 4096)) == BPL_E_STATE,
          "state and invalidate refuse a descriptor outside the arena");

    // A finite scale the quantiser cannot produce is refused too.
    xs[1] = 1e30f;
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_BAD_ACTIVATION, "matmul rejects an enormous finite activation scale");
    xs[1] = 1.0001f;
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_BAD_ACTIVATION, "matmul rejects a scale that is not exactly an fp16 value");
    xs[1] = ks;

    // Descriptor bound to its registry record: mutated data pointer, cleared flag, changed layout.
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_OK, "matmul works before the mutations");
    { u8 *keepd = t->data; t->data = dst + 1024;
      check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_STATE, "a READY descriptor whose data pointer was moved to another valid region is refused");
      t->data = keepd; }
    { u32 kf = t->flags; t->flags = 0;
      check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_STATE && bpl_tensor_flags(t) == 0,
            "a descriptor whose NEG128 flag was cleared is refused (flags are kept in the registry)");
      t->flags = kf; }
    { u32 kl = t->layout; t->layout = BPL_LAYOUT_GGUF;
      check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_E_STATE, "a descriptor whose layout was changed is refused");
      t->layout = kl; }
    check(bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_OK && bpl_tensor_flags(t) == (BPL_F_NEG128 | BPL_F_NEG_SCALE | BPL_F_SUBNORMAL_SCALE),
          "the restored descriptor works again and reports its registry flags");

    // A descriptor overlapping a live descriptor is refused before anything is written.
    { bpl_tensor *t2o = (bpl_tensor *)((u8 *)t + 8);
      u8 before[sizeof(bpl_tensor)]; memcpy(before, t, sizeof before);
      check(bpl_tensor_init_q8_0(t2o, dst + 2048, 2048, 1, 32, BPL_LAYOUT_GGUF) == BPL_E_ALIAS && memcmp(before, t, sizeof before) == 0
            && bpl_tensor_state(t) == BPL_T_READY && bpl_matmul_q8_0(t, xq, xs, out, 0, 2) == BPL_OK,
            "init on a descriptor overlapping a live one is refused without touching it; the live tensor still works"); }

    // Registry: live tensors cannot share memory.
    bpl_tensor *t2 = alloc(sizeof *t2);
    check(bpl_tensor_init_q8_0(t2, dst + 64, 4096, 2, 64, BPL_LAYOUT_GGUF) == BPL_E_ALIAS, "a second tensor overlapping a live tensor's data is refused");
    check(bpl_tensor_init_q8_0(t2, dst + 1024, 4096, 1, 32, BPL_LAYOUT_GGUF) == BPL_OK, "a second tensor in free memory is accepted");
    check(bpl_tensor_invalidate(t) == BPL_OK && bpl_tensor_init_q8_0(t2, dst, 4096, 2, 64, BPL_LAYOUT_GGUF) == BPL_OK,
          "after invalidation the memory can be reused");
    bpl_tensor_invalidate(t2);

    // A failed ingest leaves the destination untouched (whole chunk validated before any write).
    memset(dst, 0x5a, 4096);
    src[34 * 3] = 0x00; src[34 * 3 + 1] = 0x7c;                                                // block 3 scale = +Inf
    bpl_tensor_init_q8_0(t, dst, 4096, 2, 64, BPL_LAYOUT_GGUF);
    int untouched = bpl_tensor_ingest_q8_0(t, src, 34 * 4) == BPL_E_NONFINITE_SCALE;
    for (int i = 0; i < 4096; i++) if (dst[i] != 0x5a) untouched = 0;
    check(untouched, "an ingest that fails on block 4 has written nothing");
    bpl_tensor_invalidate(t);

    // Quantiser policies: scale stored as fp16; ties rounded away (ggml reference) or to even.
    for (int k = 0; k < 32; k++) x[k] = 0.f;
    x[0] = 127.f; x[1] = 0.5f; x[2] = 1.5f; x[3] = 2.5f; x[4] = -0.5f; x[5] = -2.5f;
    for (int k = 32; k < 64; k++) x[k] = 0.1f * (float)(k - 40);
    static const i8 away[6] = { 127, 1, 2, 3, -1, -3 }, even[6] = { 127, 0, 2, 2, 0, -2 };
    for (u32 pol = 0; pol < 3; pol++) {
        int pok = bpl_quantize_x_q8_0(x, 64, xq, xs, pol) == BPL_OK;
        for (int k = 0; k < 6; k++) pok &= xq[k] == (pol == BPL_Q8_GGML_REF ? away : even)[k];
        float amax = 0; for (int k = 32; k < 64; k++) amax = fmaxf(amax, fabsf(x[k]));
        pok &= xs[0] == 1.0f && xs[1] == bpl_fp16_to_f32(bpl_f32_to_fp16(amax / 127.f)) && xs[1] != amax / 127.f;
        float id = pol == BPL_Q8_GGML_X86 ? 127.f / amax : 1.f / (amax / 127.f);
        for (int k = 32; k < 64; k++) { float v = x[k] * id; i32 q = pol == BPL_Q8_GGML_REF ? (i32)roundf(v) : (i32)rintf(v); pok &= xq[k] == q; }
        CHECKF(pok, "quantiser policy %u: ties %s, fp16-rounded scale, id = %s", pol, pol == BPL_Q8_GGML_REF ? "away from zero" : "to even",
               pol == BPL_Q8_GGML_X86 ? "127 / amax" : "1 / d");
    }
}

// fp32 -> fp16 against the compiler's _Float16 conversion (round to nearest even): every fp16 value,
// both neighbours of every rounding midpoint, the overflow threshold, and 20 million random floats.
static void fp16_encode_tests(void) {
    long bad = 0, n = 0;
#define ENC_CHECK(fv) do { float _f = (fv); _Float16 _h = (_Float16)_f; u16 _w; memcpy(&_w, &_h, 2); u16 _g = bpl_f32_to_fp16(_f); \
        int _ok = (_w & 0x7c00u) == 0x7c00u && (_w & 0x3ffu) ? ((_g & 0x7c00u) == 0x7c00u && (_g & 0x3ffu)) : _g == _w; if (!_ok) bad++; n++; } while (0)
    for (u32 h = 0; h < 65536; h++) {
        float v = bpl_fp16_to_f32((u16)h), w = bpl_fp16_to_f32((u16)(h + 1));
        ENC_CHECK(v);
        if ((h & 0x7fffu) < 0x7bffu) {
            float mid = (float)(((double)v + (double)w) / 2);
            ENC_CHECK(mid); ENC_CHECK(nextafterf(mid, -INFINITY)); ENC_CHECK(nextafterf(mid, INFINITY));
        }
    }
    ENC_CHECK(65520.f); ENC_CHECK(nextafterf(65520.f, 0.f)); ENC_CHECK(-65520.f); ENC_CHECK(1e-8f); ENC_CHECK(2.98023224e-8f);
    rs = 777;
    for (int i = 0; i < 20000000; i++) { u32 u = next_u32(); float f; memcpy(&f, &u, 4); ENC_CHECK(f); }
    CHECKF(bad == 0, "f32_to_fp16 matches the compiler's round-to-nearest-even conversion on %ld inputs (%ld differ)", n, bad);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <fixture.bin>\n", argv[0]); return 2; }

    // Checked calls before an arena exists must refuse.
    { bpl_tensor t0; u8 buf[64]; check(bpl_tensor_init_q8_0(&t0, buf, 64, 1, 32, BPL_LAYOUT_ROWS) == BPL_E_ARENA, "checked calls refuse without an arena (native)"); }

    arena_size = (u64)768 << 20;                                   // 768 MiB
    arena = malloc(arena_size);
    if (!arena) { fprintf(stderr, "cannot allocate the test arena\n"); return 2; }
    check(bpl_arena_set(arena, arena_size) == BPL_OK, "arena set");

    // fp16: all 65,536 encodings.
    int bad = 0;
    for (u32 h = 0; h < 65536; h++) {
        float got = bpl_fp16_to_f32((u16)h);
        double want = ref_fp16(h);
        if (isnan(want) ? !isnan(got) : (got != (float)want || signbit(got) != signbit(want))) bad++;
    }
    check(bad == 0, "fp16_to_f32 exact on all 65,536 encodings");

    fp16_encode_tests();
    contract_tests();

    // ---- parity cases ----------------------------------------------------------------------
    static const struct { u32 N, K, seed; } cases[] = {
        { 1, 32, 11 }, { 4, 32, 12 }, { 5, 32, 13 }, { 1027, 1024, 14 }, { 512, 3072, 15 }, { 1536, 1024, 16 }, { 151936, 1024, 17 },
    };
    const u32 ncases = sizeof cases / sizeof cases[0];
    FILE *f = fopen(argv[1], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[1]); return 2; }
    fwrite("BPLP", 1, 4, f); put_u32(f, 1); put_u32(f, ncases);

    for (u32 c = 0; c < ncases; c++) {
        u32 N = cases[c].N, K = cases[c].K, nb = K / 32;
        reset_arena();
        u64 gbytes = (u64)N * nb * 34;
        u8 *gguf = alloc(gbytes); float *x = alloc((u64)K * 4);
        make_case(N, K, cases[c].seed, 1, gguf, x);
        bpl_tensor *tr = alloc(sizeof *tr), *tg = alloc(sizeof *tg);
        u8 *rows = alloc(gbytes), *ggl = alloc(gbytes);
        i8 *xq = alloc(K); float *xs = alloc((u64)nb * 4);
        float *o_rows = alloc((u64)N * 4), *o_gguf = alloc((u64)N * 4), *o_parts = alloc((u64)N * 4);

        int ok = bpl_tensor_init_q8_0(tr, rows, (u32)gbytes, N, K, BPL_LAYOUT_ROWS) == BPL_OK
              && ingest_chunked(tr, gguf, gbytes, 4093) == BPL_OK && bpl_tensor_state(tr) == BPL_T_READY
              && bpl_tensor_init_q8_0(tg, ggl, (u32)gbytes, N, K, BPL_LAYOUT_GGUF) == BPL_OK
              && bpl_tensor_ingest_q8_0(tg, gguf, (u32)gbytes) == BPL_OK
              && bpl_quantize_x_q8_0(x, K, xq, xs, BPL_Q8_GGML_REF) == BPL_OK
              && bpl_matmul_q8_0(tr, xq, xs, o_rows, 0, N) == BPL_OK
              && bpl_matmul_q8_0(tg, xq, xs, o_gguf, 0, N) == BPL_OK;
        CHECKF(ok, "case %ux%u: ingest (4,093-byte transport chunks), quantize and matmul succeed", N, K);
        CHECKF(memcmp(o_rows, o_gguf, (size_t)N * 4) == 0, "case %ux%u: Rows and GGUF layouts bit-identical", N, K);

        // Random partition into up to 3 pieces (as workers would) must equal the full call.
        u32 a = N > 2 ? 1 + next_u32() % (N - 1) : N / 2, b2 = N > 2 ? 1 + next_u32() % (N - 1) : N;
        u32 c1 = a < b2 ? a : b2, c2 = a < b2 ? b2 : a;
        int pok = bpl_matmul_q8_0(tr, xq, xs, o_parts, 0, c1) == BPL_OK && bpl_matmul_q8_0(tr, xq, xs, o_parts, c1, c2) == BPL_OK
               && bpl_matmul_q8_0(tr, xq, xs, o_parts, c2, N) == BPL_OK;
        CHECKF(pok && memcmp(o_parts, o_rows, (size_t)N * 4) == 0, "case %ux%u: random partition [0,%u) [%u,%u) [%u,%u) equals the full call", N, K, c1, c1, c2, c2, N);

        // float64 reference on every row, bounded by each row's sum of absolute terms.
        {
            double worst = 0;
            for (u32 r = 0; r < N; r++) {
                double s = 0, mag = 0;
                for (u32 bb = 0; bb < nb; bb++) {
                    const u8 *blk = gguf + ((u64)r * nb + bb) * 34;
                    double sc = ref_fp16((u32)blk[0] | ((u32)blk[1] << 8)) * xs[bb];
                    long dot = 0, adot = 0;
                    for (int j = 0; j < 32; j++) { long p = (long)(i8)blk[2 + j] * xq[bb * 32 + j]; dot += p; adot += labs(p); }
                    s += dot * sc; mag += adot * fabs(sc);
                }
                double e = fabs(s - o_rows[r]) / (1e-5 * mag + 1e-30);
                if (e > worst) worst = e;
            }
            CHECKF(worst <= 1.0, "case %ux%u: every row within 1e-5 of its sum of absolute terms (max scaled %.4f)", N, K, worst);
        }

        bpl_tensor_invalidate(tr); bpl_tensor_invalidate(tg);     // their memory is reused by the next case
        put_u32(f, N); put_u32(f, K); put_u32(f, cases[c].seed); put_u32(f, 0); put_u32(f, N);
        for (u32 r = 0; r < N; r++) put_f32(f, o_rows[r]);
    }
    int wrote = fclose(f) == 0;
    check(wrote, "parity fixture written (little-endian)");

    if (failures) { printf("test_kernels_native: %d check(s) FAILED\n", failures); return 1; }
    printf("test_kernels_native: all checks passed\n");
    return 0;
}
