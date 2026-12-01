// gguf.c - see gguf.h. Freestanding.
#include "gguf.h"
#include "../kernels/status.h"

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t i64;

#define MAX_COUNT (1ull << 20)        // keys and tensors
#define MAX_NAME 63                   // tensor names, as ggml (GGML_MAX_NAME - 1)
#define MAX_KEY 65535

static const u32 TYPE_SIZE[][2] = {   // ggml type -> {block size, bytes per block}, from gguf-py
    [0] = {1, 4}, [1] = {1, 2}, [2] = {32, 18}, [3] = {32, 20}, [6] = {32, 22}, [7] = {32, 24}, [8] = {32, 34},
    [9] = {32, 36}, [10] = {256, 84}, [11] = {256, 110}, [12] = {256, 144}, [13] = {256, 176}, [14] = {256, 210},
    [15] = {256, 292}, [16] = {256, 66}, [17] = {256, 74}, [18] = {256, 98}, [19] = {256, 50}, [20] = {32, 18},
    [21] = {256, 110}, [22] = {256, 82}, [23] = {256, 136}, [24] = {1, 1}, [25] = {1, 2}, [26] = {1, 4},
    [27] = {1, 8}, [28] = {1, 8}, [29] = {256, 56}, [30] = {1, 2}, [34] = {256, 54}, [35] = {256, 66},
    [39] = {32, 17}, [40] = {64, 36}, [41] = {128, 18}, [42] = {64, 18}, [43] = {1, 1},
};
#define N_TYPES (sizeof TYPE_SIZE / sizeof TYPE_SIZE[0])

void bpl_ggml_type_size(uint32_t type, uint32_t *block, uint32_t *bytes) {
    if (block) *block = type < N_TYPES ? TYPE_SIZE[type][0] : 0;
    if (bytes) *bytes = type < N_TYPES ? TYPE_SIZE[type][1] : 0;
}

static const u32 SCALAR_SIZE[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static u64 rd(const u8 *p, int n) {
    u64 x = 0;
    for (int i = n - 1; i >= 0; i--) x = (x << 8) | p[i];
    return x;
}

// a * b without overflow, in 32-bit halves (a 64-bit overflow test would need a 128-bit multiply,
// which freestanding WebAssembly has no library routine for)
static int mul_ok(u64 a, u64 b, u64 *r) {
    u64 ah = a >> 32, al = a & 0xFFFFFFFFu, bh = b >> 32, bl = b & 0xFFFFFFFFu;
    if (ah && bh) return 0;
    u64 mid = ah * bl + al * bh;                      // one of the two terms is 0
    if (mid >> 32) return 0;
    u64 lo = al * bl, res = lo + (mid << 32);
    if (res < lo) return 0;
    *r = res;
    return 1;
}

static u32 hash_name(const u8 *p, u32 n) {
    u32 h = 2166136261u;
    for (u32 i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h ^ (h >> 13);
}

static int bytes_eq(const u8 *a, const u8 *b, u64 n) {
    for (u64 i = 0; i < n; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

static u64 cstr_len(const char *s) {
    u64 n = 0;
    while (s[n]) n++;
    return n;
}

static u64 hash_cap(u64 n) {
    u64 c = 16;
    while (c < 2 * n) c <<= 1;
    return c;
}

static u64 align8(u64 x) { return (x + 7) & ~7ull; }

uint64_t bpl_gguf_mem_bytes(const uint8_t *hdr, uint64_t hdr_len) {
    if (hdr_len < 24 || !bytes_eq(hdr, (const u8 *) "GGUF", 4)) return 0;
    u32 v = (u32) rd(hdr + 4, 4);
    u64 nt = rd(hdr + 8, 8), nkv = rd(hdr + 16, 8);
    if ((v != 2 && v != 3) || nt > MAX_COUNT || nkv > MAX_COUNT) return 0;
    return align8(nkv * sizeof(bpl_gguf_kv)) + align8(nt * sizeof(bpl_gguf_tensor)) + align8(4 * nt) + 4 * (hash_cap(nkv + nt) + 8);
}

const char *bpl_gguf_error(const bpl_gguf *g) { return !g ? "no parser" : g->error ? g->error : "no error"; }

typedef struct { const u8 *p; u64 n, pos; int short_read; } cur;

static int need(cur *c, u64 k) {
    if (k > c->n - c->pos) { c->short_read = 1; return 0; }
    return 1;
}

// string: u64 length + bytes
static int read_str(cur *c, const u8 **s, u64 *len, u64 max) {
    if (!need(c, 8)) return 0;
    u64 n = rd(c->p + c->pos, 8);
    if (n > max) return -1;
    c->pos += 8;
    if (!need(c, n)) return 0;
    *s = c->p + c->pos; *len = n;
    c->pos += n;
    return 1;
}

#define FAIL(msg) do { g->error = (msg); return BPL_E_GGUF; } while (0)
#define SHORT() do { *needp = c.n < g->file_size ? (c.n * 2 > g->file_size ? g->file_size : (c.n * 2 < c.pos + 65536 ? c.pos + 65536 : c.n * 2)) : c.n; \
                     if (*needp > g->file_size) *needp = g->file_size; \
                     if (c.n >= g->file_size) FAIL("the header runs past the end of the file"); \
                     g->error = "the header continues past the bytes given"; return BPL_E_NEED_MORE; } while (0)

// Shared hash of key and tensor names: entries are (tag << 31) | (index + 1), 0 = empty.
// Returns 0 if the name is already present under this tag.
static int hash_add(bpl_gguf *g, u32 tag, const u8 *s, u32 n, u32 index) {
    u32 h = hash_name(s, n) ^ (tag * 0x9E3779B9u);
    for (u32 i = h & g->hash_mask;; i = (i + 1) & g->hash_mask) {
        u32 e = g->name_hash[i];
        if (!e) { g->name_hash[i] = (tag << 31) | (index + 1); return 1; }
        u32 is_t = e >> 31, k = (e & 0x7FFFFFFFu) - 1;
        if (is_t != tag) continue;
        const u8 *o = tag ? g->t[k].name : g->kv[k].key;
        u32 on = tag ? g->t[k].name_len : g->kv[k].key_len;
        if (on == n && bytes_eq(o, s, n)) return 0;
    }
}

static i64 hash_find(const bpl_gguf *g, u32 tag, const u8 *s, u32 n) {
    if (!g->name_hash) return -1;
    u32 h = hash_name(s, n) ^ (tag * 0x9E3779B9u);
    for (u32 i = h & g->hash_mask;; i = (i + 1) & g->hash_mask) {
        u32 e = g->name_hash[i];
        if (!e) return -1;
        u32 is_t = e >> 31, k = (e & 0x7FFFFFFFu) - 1;
        if (is_t != tag) continue;
        const u8 *o = tag ? g->t[k].name : g->kv[k].key;
        u32 on = tag ? g->t[k].name_len : g->kv[k].key_len;
        if (on == n && bytes_eq(o, s, n)) return (i64) k;
    }
}

// max-heap by data offset over ix[0..n)
static void sift(const bpl_gguf *g, u32 *ix, u64 r, u64 n) {
    for (;;) {
        u64 c = 2 * r + 1;
        if (c >= n) return;
        if (c + 1 < n && g->t[ix[c + 1]].offset > g->t[ix[c]].offset) c++;
        if (g->t[ix[c]].offset <= g->t[ix[r]].offset) return;
        u32 x = ix[c]; ix[c] = ix[r]; ix[r] = x;
        r = c;
    }
}

int bpl_gguf_parse(bpl_gguf *g, const uint8_t *hdr, uint64_t hdr_len, uint64_t file_size,
                   void *mem, uint64_t mem_bytes, uint64_t *needp) {
    u8 *gz = (u8 *) g;
    for (u64 i = 0; i < sizeof *g; i++) gz[i] = 0;
    g->hdr = hdr; g->hdr_len = hdr_len; g->file_size = file_size;
    *needp = 0;
    if (hdr_len > file_size) FAIL("more header bytes given than the file has");
    cur c = {hdr, hdr_len, 0, 0};
    if (!need(&c, 24)) SHORT();
    if (!bytes_eq(hdr, (const u8 *) "GGUF", 4)) FAIL("not a GGUF file (magic)");
    g->version = (u32) rd(hdr + 4, 4);
    if (g->version != 2 && g->version != 3) FAIL("unsupported GGUF version (2 and 3 are supported)");
    g->n_tensors = rd(hdr + 8, 8); g->n_kv = rd(hdr + 16, 8);
    if (g->n_tensors > MAX_COUNT || g->n_kv > MAX_COUNT) FAIL("tensor or key count above 2^20");
    u64 need_mem = bpl_gguf_mem_bytes(hdr, hdr_len);
    if (!mem || ((uintptr_t) mem & 7) || mem_bytes < need_mem) { g->error = "memory for the reader too small"; return BPL_E_SCRATCH; }
    u8 *m = (u8 *) mem;
    for (u64 i = 0; i < need_mem; i++) m[i] = 0;
    g->kv = (bpl_gguf_kv *) m;
    g->t = (bpl_gguf_tensor *) (m + align8(g->n_kv * sizeof(bpl_gguf_kv)));
    g->order = (u32 *) (m + align8(g->n_kv * sizeof(bpl_gguf_kv)) + align8(g->n_tensors * sizeof(bpl_gguf_tensor)));
    g->name_hash = g->order + (align8(4 * g->n_tensors) / 4);
    g->hash_mask = (u32) (hash_cap(g->n_kv + g->n_tensors) - 1);
    c.pos = 24;
    g->alignment = 32;

    for (u64 k = 0; k < g->n_kv; k++) {
        bpl_gguf_kv *e = &g->kv[k];
        const u8 *key; u64 kl;
        int r = read_str(&c, &key, &kl, MAX_KEY);
        if (r == 0) SHORT();
        if (r < 0 || kl == 0) FAIL("a key is empty or longer than 65535 bytes");
        e->key = key; e->key_len = (u32) kl;
        if (!need(&c, 4)) SHORT();
        e->type = (u32) rd(c.p + c.pos, 4); c.pos += 4;
        if (e->type > BPL_GGUF_F64) FAIL("unknown value type");
        if (e->type == BPL_GGUF_ARRAY) {
            if (!need(&c, 12)) SHORT();
            e->arr_type = (u32) rd(c.p + c.pos, 4); e->arr_n = rd(c.p + c.pos + 4, 8); c.pos += 12;
            if (e->arr_type > BPL_GGUF_F64) FAIL("unknown array element type");
            if (e->arr_type == BPL_GGUF_ARRAY) FAIL("nested arrays are not supported");
            if (e->arr_n > (1u << 24)) FAIL("an array has more than 16,777,216 elements");
            e->val = c.pos;
            if (e->arr_type == BPL_GGUF_STRING) {
                for (u64 i = 0; i < e->arr_n; i++) {
                    const u8 *s; u64 sl;
                    int rr = read_str(&c, &s, &sl, ~0ull);
                    if (rr == 0) SHORT();
                }
            } else {
                u64 b;
                if (!mul_ok(e->arr_n, SCALAR_SIZE[e->arr_type], &b)) FAIL("array size overflows");
                if (!need(&c, b)) SHORT();
                c.pos += b;
            }
        } else {
            e->val = c.pos;
            if (e->type == BPL_GGUF_STRING) {
                const u8 *s; u64 sl;
                if (!read_str(&c, &s, &sl, ~0ull)) SHORT();
            } else {
                if (!need(&c, SCALAR_SIZE[e->type])) SHORT();
                c.pos += SCALAR_SIZE[e->type];
            }
        }
        if (!hash_add(g, 0, key, (u32) kl, (u32) k)) FAIL("a key appears twice");
    }
    i64 ak = bpl_gguf_find_kv(g, "general.alignment");
    if (ak >= 0) {
        if (g->kv[ak].type != BPL_GGUF_U32) FAIL("general.alignment is not a UINT32");
        u32 a = (u32) rd(hdr + g->kv[ak].val, 4);
        if (a == 0 || (a & (a - 1))) FAIL("general.alignment is not a power of two");
        if (a > (1u << 20)) FAIL("general.alignment is above 1 MiB");
        g->alignment = a;
    }

    for (u64 k = 0; k < g->n_tensors; k++) {
        bpl_gguf_tensor *t = &g->t[k];
        const u8 *name; u64 nl;
        int r = read_str(&c, &name, &nl, MAX_NAME);
        if (r == 0) SHORT();
        if (r < 0 || nl == 0) FAIL("a tensor name is empty or longer than 63 bytes");
        t->name = name; t->name_len = (u32) nl;
        if (!need(&c, 4)) SHORT();
        t->n_dims = (u32) rd(c.p + c.pos, 4); c.pos += 4;
        if (t->n_dims < 1 || t->n_dims > 4) FAIL("a tensor has fewer than 1 or more than 4 dimensions");
        if (!need(&c, 8 * (u64) t->n_dims + 4 + 8)) SHORT();
        u64 elems = 1;
        for (u32 d = 0; d < 4; d++) {
            t->ne[d] = d < t->n_dims ? rd(c.p + c.pos + 8 * d, 8) : 1;
            if (t->ne[d] == 0 || t->ne[d] > (1ull << 62)) FAIL("a tensor dimension is 0 or too large");
            if (!mul_ok(elems, t->ne[d], &elems) || elems > (1ull << 62)) FAIL("a tensor's element count overflows");
        }
        c.pos += 8 * (u64) t->n_dims;
        t->type = (u32) rd(c.p + c.pos, 4); c.pos += 4;
        u64 rel = rd(c.p + c.pos, 8); c.pos += 8;
        u32 bs, ts;
        bpl_ggml_type_size(t->type, &bs, &ts);
        if (!bs) FAIL("a tensor has an unknown type");
        if (t->ne[0] % bs) FAIL("a tensor's row length is not a multiple of its type's block size");
        u64 rowb, b;
        if (!mul_ok(t->ne[0] / bs, ts, &rowb) || !mul_ok(rowb, elems / t->ne[0], &b)) FAIL("a tensor's byte size overflows");
        t->bytes = b;
        if (rel % g->alignment) FAIL("a tensor's data offset is not aligned");
        t->offset = rel;   // relative until the data section start is known
        if (!hash_add(g, 1, name, (u32) nl, (u32) k)) FAIL("a tensor name appears twice");
    }
    u64 ds = (c.pos + g->alignment - 1) / g->alignment * g->alignment;
    if (ds < c.pos || ds > file_size) FAIL("the data section starts past the end of the file");
    g->data_start = ds;
    for (u64 k = 0; k < g->n_tensors; k++) {
        bpl_gguf_tensor *t = &g->t[k];
        if (t->offset > file_size - ds || t->bytes > file_size - ds - t->offset) FAIL("a tensor's data extends past the end of the file");
        t->offset += ds;
    }
    // no two tensors overlap: heap-sort their indices by offset, then compare neighbours
    {
        u32 *ix = g->order;
        u64 n = g->n_tensors;
        for (u64 k = 0; k < n; k++) ix[k] = (u32) k;
        for (u64 end = n; end > 1;) {
            if (end == n) {                                   // build the heap once
                for (u64 r = n / 2; r-- > 0;) sift(g, ix, r, n);
            }
            u32 x = ix[0]; ix[0] = ix[end - 1]; ix[end - 1] = x;
            end--;
            sift(g, ix, 0, end);
        }
        for (u64 k = 1; k < n; k++)
            if (g->t[ix[k - 1]].offset + g->t[ix[k - 1]].bytes > g->t[ix[k]].offset) FAIL("two tensors' data overlap");
    }
    return BPL_OK;
}

int64_t bpl_gguf_find_kv(const bpl_gguf *g, const char *key) { return hash_find(g, 0, (const u8 *) key, (u32) cstr_len(key)); }
int64_t bpl_gguf_find_tensor(const bpl_gguf *g, const char *name) { return hash_find(g, 1, (const u8 *) name, (u32) cstr_len(name)); }

int bpl_gguf_get_u32(const bpl_gguf *g, const char *key, uint32_t *out) {
    i64 k = bpl_gguf_find_kv(g, key);
    if (k < 0) return BPL_E_RANGE;
    const bpl_gguf_kv *e = &g->kv[k];
    const u8 *p = g->hdr + e->val;
    u64 v; int neg = 0;
    switch (e->type) {
        case BPL_GGUF_U8: v = p[0]; break;
        case BPL_GGUF_U16: v = rd(p, 2); break;
        case BPL_GGUF_U32: v = rd(p, 4); break;
        case BPL_GGUF_U64: v = rd(p, 8); break;
        case BPL_GGUF_I8: v = (u64) (i64) (int8_t) p[0]; neg = (int8_t) p[0] < 0; break;
        case BPL_GGUF_I16: v = (u64) (i64) (int16_t) rd(p, 2); neg = (int16_t) rd(p, 2) < 0; break;
        case BPL_GGUF_I32: v = (u64) (i64) (int32_t) rd(p, 4); neg = (int32_t) rd(p, 4) < 0; break;
        case BPL_GGUF_I64: v = rd(p, 8); neg = (i64) v < 0; break;
        default: return BPL_E_GGUF;
    }
    if (neg || v > 0xFFFFFFFFull) return BPL_E_GGUF;
    *out = (u32) v;
    return BPL_OK;
}

int bpl_gguf_get_f32(const bpl_gguf *g, const char *key, float *out) {
    i64 k = bpl_gguf_find_kv(g, key);
    if (k < 0) return BPL_E_RANGE;
    const bpl_gguf_kv *e = &g->kv[k];
    const u8 *p = g->hdr + e->val;
    if (e->type == BPL_GGUF_F32) { u32 b = (u32) rd(p, 4); float f; u8 *fb = (u8 *) &f; for (int i = 0; i < 4; i++) fb[i] = (u8) (b >> (8 * i)); *out = f; return BPL_OK; }
    if (e->type == BPL_GGUF_F64) { u64 b = rd(p, 8); double d; u8 *db = (u8 *) &d; for (int i = 0; i < 8; i++) db[i] = (u8) (b >> (8 * i)); *out = (float) d; return BPL_OK; }
    return BPL_E_GGUF;
}

int bpl_gguf_get_str(const bpl_gguf *g, const char *key, const uint8_t **s, uint64_t *n) {
    i64 k = bpl_gguf_find_kv(g, key);
    if (k < 0) return BPL_E_RANGE;
    if (g->kv[k].type != BPL_GGUF_STRING) return BPL_E_GGUF;
    *n = rd(g->hdr + g->kv[k].val, 8);
    *s = g->hdr + g->kv[k].val + 8;
    return BPL_OK;
}

int bpl_gguf_str_array_bytes(const bpl_gguf *g, const char *key, uint64_t *n, uint64_t *bytes) {
    if (!g || !key || !n || !bytes) return BPL_E_RANGE;
    i64 k = bpl_gguf_find_kv(g, key);
    if (k < 0) return BPL_E_RANGE;
    const bpl_gguf_kv *e = &g->kv[k];
    if (e->type != BPL_GGUF_ARRAY || e->arr_type != BPL_GGUF_STRING) return BPL_E_GGUF;
    u64 pos = e->val, total = 0;
    for (u64 i = 0; i < e->arr_n; i++) {          // the parser checked every string lies in the header; checked anyway
        u64 l = rd(g->hdr + pos, 8);
        if (l > ~0ull - total || l > ~0ull - pos - 8) return BPL_E_GGUF;
        total += l; pos += 8 + l;
    }
    *n = e->arr_n; *bytes = total;
    return BPL_OK;
}

int bpl_gguf_str_array(const bpl_gguf *g, const char *key, uint8_t *text, uint64_t text_cap, uint32_t *off, uint64_t off_cap) {
    u64 n, bytes;
    int r = bpl_gguf_str_array_bytes(g, key, &n, &bytes);
    if (r) return r;
    if (bytes > 0xFFFFFFFFull) return BPL_E_GGUF;
    if ((bytes && !text) || !off) return BPL_E_RANGE;
    if (bytes > text_cap || n + 1 > off_cap) return BPL_E_OUT_FULL;      // nothing is written
    const bpl_gguf_kv *e = &g->kv[bpl_gguf_find_kv(g, key)];
    u64 pos = e->val; u32 o = 0;
    for (u64 i = 0; i < n; i++) {
        u64 l = rd(g->hdr + pos, 8);
        off[i] = o;
        for (u64 j = 0; j < l; j++) text[o + j] = g->hdr[pos + 8 + j];
        o += (u32) l; pos += 8 + l;
    }
    off[n] = o;
    return BPL_OK;
}

int bpl_gguf_i32_array(const bpl_gguf *g, const char *key, int32_t *out, uint64_t cap, uint64_t *n) {
    i64 k = bpl_gguf_find_kv(g, key);
    if (k < 0) return BPL_E_RANGE;
    const bpl_gguf_kv *e = &g->kv[k];
    if (e->type != BPL_GGUF_ARRAY || e->arr_type == BPL_GGUF_STRING || e->arr_type == BPL_GGUF_F32 || e->arr_type == BPL_GGUF_F64 || e->arr_type == BPL_GGUF_BOOL)
        return BPL_E_GGUF;
    if (e->arr_n > cap) return BPL_E_OUT_FULL;
    u32 sz = SCALAR_SIZE[e->arr_type];
    for (u64 i = 0; i < e->arr_n; i++) {
        const u8 *p = g->hdr + e->val + i * sz;
        i64 v;
        switch (e->arr_type) {
            case BPL_GGUF_U8: v = p[0]; break;
            case BPL_GGUF_I8: v = (int8_t) p[0]; break;
            case BPL_GGUF_U16: v = (i64) rd(p, 2); break;
            case BPL_GGUF_I16: v = (int16_t) rd(p, 2); break;
            case BPL_GGUF_U32: v = (i64) rd(p, 4); break;
            case BPL_GGUF_I32: v = (int32_t) rd(p, 4); break;
            default: v = (i64) rd(p, 8); if (e->arr_type == BPL_GGUF_U64 && rd(p, 8) > 0x7FFFFFFFull) return BPL_E_GGUF; break;
        }
        if (v < -2147483647 - 1 || v > 2147483647) return BPL_E_GGUF;
        out[i] = (int32_t) v;
    }
    *n = e->arr_n;
    return BPL_OK;
}
