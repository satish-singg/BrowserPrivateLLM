// test_tokenizer.c - native tests of engine/tokenizer (inputs from tools/reference/tok_vectors.py).
//   test_tokenizer fixture VOCAB.bin FIXTURE.bin LABEL   every case encodes to the oracle's ids, and the ids
//                                                         decode (streamed token by token) to the NFC text
//   test_tokenizer utf8 VECTORS.bin                      lossy streaming UTF-8 against Python's decoder
//   test_tokenizer cases VOCAB.bin CASES.inp CASES.out LABEL
//                                                         llama.cpp's vocabulary test format: each text of
//                                                         .inp (ended by "\n__ggml_vocab_test__\n") encodes
//                                                         (without special tokens) to the ids on the same
//                                                         line of .out (" id id ...")
//   test_tokenizer refuse VOCAB.bin REASON              bpl_tok_init refuses the vocabulary (BPL_E_VOCAB) and
//                                                         its reason contains REASON
// Exit code 0 only if every check passes.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../engine/kernels/status.h"
#include "../../engine/tokenizer/tokenizer.h"

static unsigned char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t) sz + 1);
    if (!b || fread(b, 1, (size_t) sz, f) != (size_t) sz) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    fclose(f);
    *n = (size_t) sz;
    return b;
}

typedef struct { const unsigned char *p, *end; const char *what; } reader;

static const unsigned char *take(reader *r, size_t n) {
    if ((size_t) (r->end - r->p) < n) { fprintf(stderr, "%s: truncated\n", r->what); exit(2); }
    const unsigned char *q = r->p; r->p += n; return q;
}
static uint32_t u32_(reader *r) { uint32_t x; memcpy(&x, take(r, 4), 4); return x; }

static void *aligned(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 8, n ? n : 8)) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(2); }
    return p;
}

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

// the vocabulary arrays of a BPLV file (its bytes in *buf, *n)
static void vocab_src(const char *path, bpl_vocab_src *vp, uint32_t *pre_out, unsigned char **buf, size_t *n_out) {
    size_t n; unsigned char *b = slurp(path, &n);
    reader r = {b, b + n, path};
    if (memcmp(take(&r, 4), "BPLV", 4) || u32_(&r) != 2) { fprintf(stderr, "%s: not a BPLV v2 file\n", path); exit(2); }
    bpl_vocab_src v;
    v.n_tokens = u32_(&r); v.n_merges = u32_(&r);
    *pre_out = u32_(&r);
    v.tok_off = aligned(4 * ((size_t) v.n_tokens + 1)); memcpy((void *) v.tok_off, take(&r, 4 * ((size_t) v.n_tokens + 1)), 4 * ((size_t) v.n_tokens + 1));
    v.tok_type = aligned(4 * (size_t) v.n_tokens); memcpy((void *) v.tok_type, take(&r, 4 * (size_t) v.n_tokens), 4 * (size_t) v.n_tokens);
    v.merge_off = aligned(4 * ((size_t) v.n_merges + 1)); memcpy((void *) v.merge_off, take(&r, 4 * ((size_t) v.n_merges + 1)), 4 * ((size_t) v.n_merges + 1));
    v.tok_text = take(&r, v.tok_off[v.n_tokens]);
    v.merge_text = take(&r, v.merge_off[v.n_merges]);
    *vp = v; *buf = b; *n_out = n;
}

static bpl_tok *load_vocab(const char *path) {
    bpl_vocab_src v;
    uint32_t pre;
    unsigned char *b;
    size_t n;
    vocab_src(path, &v, &pre, &b, &n);
    size_t mb = bpl_tok_mem_bytes(&v);
    if (!mb) { fprintf(stderr, "%s: malformed vocabulary\n", path); exit(1); }
    void *mem = aligned(mb);
    bpl_tok *t = NULL;
    double t0 = now();
    int rc = bpl_tok_init(mem, mb, &v, &t);
    if (rc != BPL_OK) { fprintf(stderr, "%s: bpl_tok_init failed (%d): %s\n", path, rc, bpl_tok_init_error()); exit(1); }
    if ((rc = bpl_tok_set_pre(t, (int) pre)) != BPL_OK) { fprintf(stderr, "%s: pre-tokenizer %u refused (%d)\n", path, pre, rc); exit(1); }
    // the tokenizer must not depend on the source arrays: wipe them
    memset((void *) v.tok_off, 0xAB, 4 * ((size_t) v.n_tokens + 1)); memset((void *) v.tok_type, 0xAB, 4 * (size_t) v.n_tokens);
    memset((void *) v.merge_off, 0xAB, 4 * ((size_t) v.n_merges + 1)); memset(b, 0xAB, n);
    printf("vocab %s: %u tokens, %u merges, %.1f MiB, init %.0f ms\n", path, v.n_tokens, v.n_merges, mb / 1048576.0, (now() - t0) * 1e3);
    return t;
}

// Decode ids by streaming each token's bytes through the UTF-8 assembler.
static size_t decode(const bpl_tok *t, const int32_t *ids, size_t n, unsigned char *out) {
    bpl_utf8_stream s = {{0}, 0};
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *b; size_t bn;
        if (bpl_tok_token_bytes(t, ids[i], &b, &bn) != BPL_OK) return (size_t) -1;
        o += bpl_utf8_stream_push(&s, b, bn, out + o);
    }
    return o + bpl_utf8_stream_finish(&s, out + o);
}

static int run_fixture(const char *vocab, const char *fixture, const char *label) {
    bpl_tok *t = load_vocab(vocab);
    size_t n; unsigned char *b = slurp(fixture, &n);
    reader r = {b, b + n, fixture};
    if (memcmp(take(&r, 4), "BPLT", 4) || u32_(&r) != 1) { fprintf(stderr, "%s: not a BPLT v1 file\n", fixture); return 2; }
    uint32_t cases = u32_(&r), pass = 0, dec_fail = 0, shown = 0;
    size_t bytes_total = 0, ids_total = 0;
    double t_enc = 0;
    for (uint32_t c = 0; c < cases; c++) {
        uint32_t ps = u32_(&r);
        uint32_t nl = u32_(&r); const char *name = (const char *) take(&r, nl);
        uint32_t tl = u32_(&r); const uint8_t *text = take(&r, tl);
        uint32_t ni = u32_(&r); int32_t *want = aligned(4 * (size_t) ni + 4); memcpy(want, take(&r, 4 * (size_t) ni), 4 * (size_t) ni);
        uint32_t fl = u32_(&r); const uint8_t *nfc = take(&r, fl);
        size_t sb = bpl_tok_scratch_bytes(tl), cap = bpl_tok_max_ids(tl), got_n = 0;
        void *scratch = aligned(sb);
        int32_t *got = aligned(4 * cap);
        double t0 = now();
        int rc = bpl_tok_encode(t, text, tl, (int) ps, got, cap, &got_n, scratch, sb);
        t_enc += now() - t0;
        bytes_total += tl; ids_total += got_n;
        int ok = rc == BPL_OK && got_n == ni && !memcmp(got, want, 4 * (size_t) ni);
        if (ok) pass++;
        else if (shown++ < 8) {
            printf("  FAIL %.*s (rc %d, %zu ids, want %u)\n    want:", (int) nl, name, rc, got_n, ni);
            for (uint32_t i = 0; i < ni && i < 24; i++) printf(" %d", want[i]);
            printf("\n    got: ");
            for (size_t i = 0; i < got_n && i < 24; i++) printf(" %d", got[i]);
            printf("\n");
        }
        if (rc == BPL_OK) {   // decoding the ids gives the NFC text back
            unsigned char *out = aligned(3 * (tl * 4 + 16) + 64);
            size_t on = decode(t, got, got_n, out);
            if (on != fl || memcmp(out, nfc, fl)) {
                if (dec_fail++ < 4) printf("  DECODE MISMATCH %.*s\n", (int) nl, name);
            }
            free(out);
            if (got_n > 1) {   // a too-small output buffer and too-small scratch are refused, not overrun
                size_t k = 0;
                if (bpl_tok_encode(t, text, tl, (int) ps, got, got_n - 1, &k, scratch, sb) != BPL_E_OUT_FULL) { printf("  OUT_FULL not reported for %.*s\n", (int) nl, name); dec_fail++; }
                if (bpl_tok_encode(t, text, tl, (int) ps, got, cap, &k, scratch, 16) != BPL_E_SCRATCH) { printf("  SCRATCH not reported for %.*s\n", (int) nl, name); dec_fail++; }
            }
        }
        free(scratch); free(got); free(want);
    }
    // NFC entry point and invalid UTF-8
    {
        const uint8_t bad[] = {'a', 0xC3, 0x28}; size_t k; int32_t ids[8]; uint64_t sc[64];
        if (bpl_tok_encode(t, bad, 3, 1, ids, 8, &k, sc, sizeof sc) != BPL_E_UTF8) { printf("  invalid UTF-8 not refused\n"); dec_fail++; }
        const uint8_t nfd[] = {'e', 0xCC, 0x81}; uint8_t o[16]; size_t on;
        if (bpl_tok_nfc(nfd, 3, o, &on, sc, sizeof sc) != BPL_OK || on != 2 || o[0] != 0xC3 || o[1] != 0xA9) { printf("  bpl_tok_nfc(e + U+0301) is not U+00E9\n"); dec_fail++; }
        // size limits: every size fits 32 bits at the limit; above it sizes are 0 and calls refuse
        size_t at = bpl_tok_scratch_bytes(BPL_TOK_MAX_LEN);
        if (!at || at > 0xFFFFFFFFu || bpl_tok_scratch_bytes(BPL_TOK_MAX_LEN + 1) != 0 || bpl_tok_max_ids(BPL_TOK_MAX_LEN + 1) != 0 ||
            bpl_tok_nfc_scratch_bytes(BPL_TOK_MAX_LEN + 1) != 0 || bpl_tok_encode(t, bad, BPL_TOK_MAX_LEN + 1, 1, ids, 8, &k, sc, sizeof sc) != BPL_E_RANGE ||
            bpl_tok_nfc(bad, BPL_TOK_MAX_LEN + 1, o, &on, sc, sizeof sc) != BPL_E_RANGE ||
            bpl_tok_encode(t, (const uint8_t *) "hello", 5, 1, ids, 8, &k, sc, bpl_tok_scratch_bytes(5) - 8) != BPL_E_SCRATCH) {
            printf("  size limits or scratch check wrong (scratch at the limit %zu)\n", at); dec_fail++;
        }
        if (bpl_tok_find_added(t, (const uint8_t *) "<|im_start|>", 12) < 0 && bpl_tok_find_added(t, (const uint8_t *) "<|endoftext|>", 13) < 0) { printf("  no added token found\n"); dec_fail++; }
    }
    printf("tokenizer fixture %s: %u / %u cases%s; encode %.1f MB/s (%zu bytes -> %zu ids)\n", label, pass, cases,
           dec_fail ? ", with decode or API failures" : ", every decode gives the NFC text back", bytes_total / t_enc / 1e6, bytes_total, ids_total);
    return pass == cases && !dec_fail ? 0 : 1;
}

static int run_utf8(const char *path) {
    size_t n; unsigned char *b = slurp(path, &n);
    reader r = {b, b + n, path};
    if (memcmp(take(&r, 4), "BPLU", 4) || u32_(&r) != 1) { fprintf(stderr, "%s: not a BPLU v1 file\n", path); return 2; }
    uint32_t cases = u32_(&r), pass = 0;
    for (uint32_t c = 0; c < cases; c++) {
        uint32_t il = u32_(&r); const uint8_t *in = take(&r, il);
        uint32_t ol = u32_(&r); const uint8_t *want = take(&r, ol);
        int ok = 1;
        for (uint32_t split = 0; split < 4 && ok; split++) {    // whole, byte by byte, and two other chunkings
            bpl_utf8_stream s = {{0}, 0};
            unsigned char out[3 * 64 + 16]; size_t o = 0, i = 0;
            uint32_t step = split == 0 ? il + 1 : split == 1 ? 1 : split + 1;
            while (i < il) { size_t k = il - i < step ? il - i : step; o += bpl_utf8_stream_push(&s, in + i, k, out + o); i += k; }
            o += bpl_utf8_stream_finish(&s, out + o);
            ok = o == ol && !memcmp(out, want, ol);
        }
        if (ok) pass++;
        else if (c < 10000) printf("  FAIL utf8 case %u\n", c);
    }
    printf("lossy UTF-8 streaming: %u / %u cases (4 chunkings each)\n", pass, cases);
    return pass == cases ? 0 : 1;
}

static int run_cases(const char *vocab, const char *inp, const char *outp, const char *label) {
    bpl_tok *t = load_vocab(vocab);
    size_t ni, no;
    char *a = (char *) slurp(inp, &ni), *b = (char *) slurp(outp, &no);
    a[ni] = 0; b[no] = 0;
    const char *sep = "\n__ggml_vocab_test__\n";
    char *pa = a, *pb = b, *line = malloc(1u << 20);
    unsigned cases = 0, pass = 0;
    if (!line) { fprintf(stderr, "out of memory\n"); return 2; }
    for (;;) {
        char *ea = strstr(pa, sep), *eb = strchr(pb, '\n');
        if (!ea || !eb) break;
        size_t tl = (size_t) (ea - pa), sb = bpl_tok_scratch_bytes(tl), cap = bpl_tok_max_ids(tl), got_n = 0, ll = 0;
        void *scratch = aligned(sb);
        int32_t *got = aligned(4 * cap + 4);
        int rc = bpl_tok_encode(t, (const uint8_t *) pa, tl, 0, got, cap, &got_n, scratch, sb);
        for (size_t i = 0; i < got_n && ll < (1u << 20) - 16; i++) ll += (size_t) snprintf(line + ll, (1u << 20) - ll, " %d", got[i]);
        size_t wl = (size_t) (eb - pb);
        int ok = rc == BPL_OK && wl == ll && !memcmp(pb, line, wl);
        cases++;
        if (ok) pass++;
        else printf("  FAIL case %u (rc %d) %.*s\n    want:%.*s\n    got: %.*s\n", cases, rc, (int) (tl > 40 ? 40 : tl), pa,
                    (int) (wl > 200 ? 200 : wl), pb, (int) (ll > 200 ? 200 : ll), line);
        free(scratch); free(got);
        pa = ea + strlen(sep); pb = eb + 1;
    }
    printf("tokenizer cases %s: %u / %u\n", label, pass, cases);
    return cases && pass == cases ? 0 : 1;
}

static int run_refuse(const char *path, const char *reason) {
    bpl_vocab_src v;
    uint32_t pre;
    unsigned char *b;
    size_t n;
    vocab_src(path, &v, &pre, &b, &n);
    size_t mb = bpl_tok_mem_bytes(&v);
    void *mem = aligned(mb ? mb : 8);
    bpl_tok *t = NULL;
    int rc = bpl_tok_init(mem, mb, &v, &t);
    int ok = rc == BPL_E_VOCAB && !t && strstr(bpl_tok_init_error(), reason);
    printf("%s  vocabulary %s refused: %d, \"%s\"\n", ok ? "PASS" : "FAIL", path, rc, bpl_tok_init_error());
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "fixture")) return run_fixture(argv[2], argv[3], argv[4]);
    if (argc == 3 && !strcmp(argv[1], "utf8")) return run_utf8(argv[2]);
    if (argc == 6 && !strcmp(argv[1], "cases")) return run_cases(argv[2], argv[3], argv[4], argv[5]);
    if (argc == 4 && !strcmp(argv[1], "refuse")) return run_refuse(argv[2], argv[3]);
    fprintf(stderr, "usage: test_tokenizer fixture VOCAB.bin FIXTURE.bin LABEL | utf8 VECTORS.bin | cases VOCAB.bin CASES.inp CASES.out LABEL\n");
    return 2;
}
