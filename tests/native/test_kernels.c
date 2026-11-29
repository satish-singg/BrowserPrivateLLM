// Native build of the Q8_0 kernels (scalar path), checked against float64 references.
// Writes the matmul outputs of a deterministic matrix to build/native_parity.bin, which
// tests/node/test_native_parity.mjs compares bit for bit with the WebAssembly scalar build.
//
// Usage: test_kernels_native <path-to-output-bin>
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

// Same generator as tests/node/common.mjs rng(): xorshift32.
static u32 rs;
static u32 next_u32(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

// Deterministic parity fixture, mirrored in tests/node/test_native_parity.mjs.
enum { PN = 1027, PK = 1024 };            // 1027 rows: exercises the 4-row groups and the tail
static void make_fixture(block_q8_0 *W, i8 *xq, float *xs) {
    rs = 0xB5297A4Du;
    size_t nb = PK / 32;
    for (size_t i = 0; i < (size_t)PN * nb; i++) {
        W[i].d = (u16)(0x1000u + next_u32() % 0x1800u);          // positive normal fp16 scales
        for (int j = 0; j < 32; j++) W[i].qs[j] = (i8)((int)(next_u32() % 255u) - 127);
    }
    for (int k = 0; k < PK; k++) xq[k] = (i8)((int)(next_u32() % 255u) - 127);
    for (size_t b = 0; b < nb; b++) xs[b] = bpl_fp16_to_f32((u16)(0x2000u + next_u32() % 0x400u));
}

static double ref_fp16(u32 h) {
    int s = (h & 0x8000u) ? -1 : 1, e = (h >> 10) & 31, m = h & 0x3ff;
    if (e == 31) return m ? NAN : s * INFINITY;
    if (e == 0) return s * ldexp((double)m, -24);
    return s * ldexp(1.0 + m / 1024.0, e - 15);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <output.bin>\n", argv[0]); return 2; }

    // fp16: all 65,536 encodings.
    int bad = 0;
    for (u32 h = 0; h < 65536; h++) {
        float got = bpl_fp16_to_f32((u16)h);
        double want = ref_fp16(h);
        if (isnan(want) ? !isnan(got) : (got != (float)want || signbit(got) != signbit(want))) bad++;
    }
    check(bad == 0, "native fp16_to_f32 exact on all 65,536 encodings");

    // Repack validation.
    block_q8_0 one; u8 dst[64];
    memset(&one, 0, sizeof one); one.d = 0x3c00;
    check(repack_q8_0_rows(&one, dst, 1, 32) == 0, "native repack accepts a valid block");
    one.qs[20] = -128;
    check(repack_q8_0_rows(&one, dst, 1, 32) == -1, "native repack rejects a weight of -128");
    one.qs[20] = 0; one.d = 0x7e00;
    check(repack_q8_0_rows(&one, dst, 1, 32) == -2, "native repack rejects a NaN scale");
    one.d = 0x3c00;
    check(repack_q8_0_rows(&one, dst, 1, 48) == -3, "native repack rejects K not a multiple of 32");
    check(repack_q8_0_rows(&one, dst, 1, 0) == -3, "native repack rejects K = 0");

    // Matmul on the parity fixture, both layouts, against float64.
    size_t nb = PK / 32, stride = rows_stride_q8_0(PK);
    block_q8_0 *W = malloc((size_t)PN * nb * sizeof(block_q8_0));
    u8 *RW = malloc((size_t)PN * stride);
    i8 xq[PK]; float xs[PK / 32];
    float *og = malloc(PN * sizeof(float)), *orr = malloc(PN * sizeof(float));
    make_fixture(W, xq, xs);
    check(repack_q8_0_rows(W, RW, PN, PK) == 0, "native repack of the parity fixture");
    matmul_q8_0_gguf(W, xq, xs, og, PK, 0, PN);
    matmul_q8_0_rows(RW, xq, xs, orr, PK, 0, PN);
    double worst = 0;
    for (int r = 0; r < PN; r++) {
        double s = 0, mag = 0;
        for (size_t b = 0; b < nb; b++) {
            double sc = ref_fp16(W[(size_t)r * nb + b].d) * xs[b];
            long dot = 0, adot = 0;
            for (int j = 0; j < 32; j++) { long p = (long)W[(size_t)r * nb + b].qs[j] * xq[b * 32 + j]; dot += p; adot += labs(p); }
            s += dot * sc; mag += adot * fabs(sc);
        }
        double e = fabs(s - og[r]) / (1e-5 * mag + 1e-30);
        if (e > worst) worst = e;
    }
    char label[160];
    snprintf(label, sizeof label, "native matmul: all %d rows within 1e-5 of each row's magnitude (max scaled %.4f)", PN, worst);
    check(worst <= 1.0, label);
    check(memcmp(og, orr, PN * sizeof(float)) == 0, "native Rows layout bit-identical to GGUF layout");

    // Groups of four rows give the same result as one row at a time.
    float *one_by_one = malloc(PN * sizeof(float));
    for (u32 r = 0; r < PN; r++) matmul_q8_0_rows(RW, xq, xs, one_by_one, PK, r, r + 1);   // writes one_by_one[r]
    check(memcmp(one_by_one, orr, PN * sizeof(float)) == 0, "native: each row computed alone equals its value in a group of four");
    free(one_by_one);

    FILE *f = fopen(argv[1], "wb");
    int wrote = f && fwrite(og, sizeof(float), PN, f) == PN;
    if (f) fclose(f);
    check(wrote, "native parity outputs written");

    free(W); free(RW); free(og); free(orr);
    if (failures) { printf("test_kernels_native: %d check(s) FAILED\n", failures); return 1; }
    printf("test_kernels_native: all checks passed\n");
    return 0;
}
