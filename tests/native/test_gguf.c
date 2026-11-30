// test_gguf.c - tests of engine/gguf.
//   test_gguf dump MODEL.gguf OUT.tsv   parse the header incrementally (4 KiB first, growing as the reader
//                                       asks) and write every key, array and tensor for
//                                       tools/reference/check_gguf_reader.py to compare with inventory.json
//   test_gguf fuzz MODEL.gguf           every header prefix, every truncated file size, and 20,000 random
//                                       corruptions of the header: no crash, and only the expected results
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../engine/gguf/gguf.h"
#include "../../engine/kernels/status.h"

static unsigned char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t) sz);
    if (!b || fread(b, 1, (size_t) sz, f) != (size_t) sz) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    fclose(f);
    *n = (size_t) sz;
    return b;
}

static void *mem_for(const uint8_t *h, uint64_t n, uint64_t *bytes) {
    *bytes = bpl_gguf_mem_bytes(h, n);
    void *m = NULL;
    if (posix_memalign(&m, 8, *bytes ? *bytes : 8)) exit(2);
    return m;
}

static uint64_t rd(const uint8_t *p, int n) { uint64_t x = 0; for (int i = n - 1; i >= 0; i--) x = (x << 8) | p[i]; return x; }

static void put_scalar(FILE *o, const uint8_t *p, uint32_t type) {
    switch (type) {
        case BPL_GGUF_U8: fprintf(o, "%u", p[0]); break;
        case BPL_GGUF_I8: fprintf(o, "%d", (int8_t) p[0]); break;
        case BPL_GGUF_U16: fprintf(o, "%u", (unsigned) rd(p, 2)); break;
        case BPL_GGUF_I16: fprintf(o, "%d", (int16_t) rd(p, 2)); break;
        case BPL_GGUF_U32: fprintf(o, "%u", (unsigned) rd(p, 4)); break;
        case BPL_GGUF_I32: fprintf(o, "%d", (int32_t) rd(p, 4)); break;
        case BPL_GGUF_U64: fprintf(o, "%llu", (unsigned long long) rd(p, 8)); break;
        case BPL_GGUF_I64: fprintf(o, "%lld", (long long) rd(p, 8)); break;
        case BPL_GGUF_BOOL: fprintf(o, "%u", p[0]); break;
        case BPL_GGUF_F32: { uint32_t b = (uint32_t) rd(p, 4); float f; memcpy(&f, &b, 4); fprintf(o, "%.9g", f); break; }
        case BPL_GGUF_F64: { uint64_t b = rd(p, 8); double d; memcpy(&d, &b, 8); fprintf(o, "%.17g", d); break; }
        case BPL_GGUF_STRING: { uint64_t n = rd(p, 8); for (uint64_t i = 0; i < n; i++) fprintf(o, "%02x", p[8 + i]); break; }
    }
}

static uint64_t scalar_size(const uint8_t *p, uint32_t type) {
    static const uint64_t sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return type == BPL_GGUF_STRING ? 8 + rd(p, 8) : sz[type];
}

static int dump(const char *path, const char *out) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    fseek(f, 0, SEEK_END); uint64_t size = (uint64_t) ftell(f); fseek(f, 0, SEEK_SET);
    uint64_t have = size < 4096 ? size : 4096, need = 0, mb = 0;
    uint8_t *h = malloc(have);
    if (fread(h, 1, have, f) != have) return 2;
    void *mem = mem_for(h, have, &mb);
    bpl_gguf g;
    int rc, reads = 1;
    while ((rc = bpl_gguf_parse(&g, h, have, size, mem, mb, &need)) == BPL_E_NEED_MORE) {
        if (need <= have || need > size) { fprintf(stderr, "reader asked for %llu bytes with %llu held\n", (unsigned long long) need, (unsigned long long) have); return 1; }
        h = realloc(h, need);
        if (fread(h + have, 1, need - have, f) != need - have) return 2;
        have = need; reads++;
    }
    fclose(f);
    if (rc != BPL_OK) { fprintf(stderr, "%s: %s (%d)\n", path, bpl_gguf_error(&g), rc); return 1; }
    FILE *o = fopen(out, "w");
    fprintf(o, "header\t%u\t%llu\t%llu\t%u\t%llu\n", g.version, (unsigned long long) g.n_tensors, (unsigned long long) g.n_kv, g.alignment, (unsigned long long) g.data_start);
    for (uint64_t k = 0; k < g.n_kv; k++) {
        const bpl_gguf_kv *e = &g.kv[k];
        if (e->type == BPL_GGUF_ARRAY) {
            fprintf(o, "arr\t%.*s\t%u\t%llu\t", (int) e->key_len, e->key, e->arr_type, (unsigned long long) e->arr_n);
            const uint8_t *p = h + e->val;
            for (uint64_t i = 0; i < e->arr_n; i++) {
                if (i) fputc(',', o);
                put_scalar(o, p, e->arr_type);
                p += scalar_size(p, e->arr_type);
            }
            fputc('\n', o);
        } else {
            fprintf(o, "kv\t%.*s\t%u\t", (int) e->key_len, e->key, e->type);
            put_scalar(o, h + e->val, e->type);
            fputc('\n', o);
        }
    }
    for (uint64_t k = 0; k < g.n_tensors; k++) {
        const bpl_gguf_tensor *t = &g.t[k];
        fprintf(o, "tensor\t%.*s\t%u\t", (int) t->name_len, t->name, t->type);
        for (uint32_t d = 0; d < t->n_dims; d++) fprintf(o, d ? ",%llu" : "%llu", (unsigned long long) t->ne[d]);
        fprintf(o, "\t%llu\t%llu\n", (unsigned long long) t->offset, (unsigned long long) t->bytes);
    }
    fclose(o);
    printf("gguf %s: %llu keys, %llu tensors, header %llu bytes read in %d step(s)\n", path, (unsigned long long) g.n_kv,
           (unsigned long long) g.n_tensors, (unsigned long long) have, reads);
    return 0;
}

static uint64_t rng = 88172645463325252ull;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static int fuzz(const char *path) {
    size_t n; uint8_t *b = slurp(path, &n);
    uint64_t mb = 0, need = 0;
    void *mem = mem_for(b, n, &mb);
    bpl_gguf g;
    if (bpl_gguf_parse(&g, b, n, n, mem, mb, &need) != BPL_OK) { fprintf(stderr, "%s does not parse: %s\n", path, bpl_gguf_error(&g)); return 1; }
    uint64_t hdr_end = g.data_start, data_end = 0;
    for (uint64_t k = 0; k < g.n_tensors; k++) if (g.t[k].offset + g.t[k].bytes > data_end) data_end = g.t[k].offset + g.t[k].bytes;
    int fails = 0;
    // 1. header prefixes of a complete file: NEED_MORE (asking for more than held) until the whole header is there
    for (uint64_t L = 0; L <= hdr_end + 64 && L <= n; L++) {
        int rc = bpl_gguf_parse(&g, b, L, n, mem, mb, &need);
        int ok = rc == BPL_OK || (rc == BPL_E_NEED_MORE && need > L && need <= n) || (L < 24 && rc == BPL_E_NEED_MORE);
        if (rc == BPL_OK && L < hdr_end - g.alignment) ok = 0;
        if (!ok && fails++ < 5) printf("  prefix %llu: rc %d (%s)\n", (unsigned long long) L, rc, bpl_gguf_error(&g));
    }
    // 2. truncated files: refused unless every tensor still fits
    for (uint64_t L = 0; L < n; L += (L < hdr_end + 256 ? 1 : 97)) {
        int rc = bpl_gguf_parse(&g, b, L, L, mem, mb, &need);
        int ok = (L >= data_end) ? rc == BPL_OK : rc == BPL_E_GGUF;
        if (!ok && fails++ < 10) printf("  truncated to %llu: rc %d (%s)\n", (unsigned long long) L, rc, bpl_gguf_error(&g));
    }
    // 3. random corruption of the header: any result but a crash; count what happened
    uint8_t *c = malloc(n);
    int okc = 0, bad = 0, more = 0, other = 0;
    for (int it = 0; it < 20000; it++) {
        memcpy(c, b, n);
        int flips = 1 + (int) (next() % 4);
        for (int k = 0; k < flips; k++) c[next() % hdr_end] ^= (uint8_t) (1u << (next() % 8));
        uint64_t mb2 = bpl_gguf_mem_bytes(c, n);
        if (!mb2) { bad++; continue; }
        void *m2 = NULL;
        if (mb2 > (1u << 30) || posix_memalign(&m2, 8, mb2)) { bad++; continue; }
        int rc = bpl_gguf_parse(&g, c, n, n, m2, mb2, &need);
        if (rc == BPL_OK) okc++; else if (rc == BPL_E_GGUF) bad++; else if (rc == BPL_E_NEED_MORE) more++; else other++;
        free(m2);
    }
    if (other) { printf("  %d corruptions returned an unexpected status\n", other); fails++; }
    printf("gguf fuzz %s: %llu prefixes and the truncations checked; 20000 corruptions: %d parsed, %d refused, %d need more%s\n",
           path, (unsigned long long) hdr_end + 65, okc, bad, more, fails ? " - FAILED" : "");
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "dump")) return dump(argv[2], argv[3]);
    if (argc == 3 && !strcmp(argv[1], "fuzz")) return fuzz(argv[2]);
    fprintf(stderr, "usage: test_gguf dump MODEL.gguf OUT.tsv | fuzz MODEL.gguf\n");
    return 2;
}
