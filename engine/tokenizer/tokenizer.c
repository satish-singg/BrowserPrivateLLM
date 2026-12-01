// tokenizer.c - see tokenizer.h. Freestanding: no libc, all memory from the caller.
#include "tokenizer.h"
#include "unicode_tables.h"
#include "../kernels/status.h"

typedef uint8_t u8;
typedef uint32_t u32;
typedef int32_t i32;
typedef uint64_t u64;

#define TOK_MAGIC 0x4B4F5442u  // "BTOK"

struct bpl_tok {
    u32 magic, n_tokens, n_merges, hash_mask, merge_mask, n_added;
    u32 pre;                 // BPL_TOK_PRE_QWEN2 (the default) or BPL_TOK_PRE_SMOLLM
    i32 byte_id[256];        // token of each single byte, or -1 for a byte the vocabulary lacks
    u32 added_first[257];    // added[] index range per first byte; within a byte, longest first
    u8 *raw;                 // bytes of every token, concatenated
    u32 *raw_off;            // n_tokens + 1
    i32 *type;               // n_tokens
    u32 *hash;               // id + 1 (0 = empty), keyed by (bytes, added?)
    u64 *merge_key;          // (left + 1) << 32 | right, 0 = empty
    u32 *merge_rank;
    i32 *merge_id;
    i32 *added;              // ids of the matchable added tokens
    u8 *tmp;                 // init only: parts of a merge
};

// ---------------------------------------------------------------- small helpers

static int mem_eq(const u8 *a, const u8 *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

static u64 align8u(u64 x) { return (x + 7) & ~(u64) 7; }

static u32 pow2_at_least(u64 x) {
    u32 c = 16;
    while (c < x) c <<= 1;
    return c;
}

static u32 hash_bytes(const u8 *p, size_t n, u32 seed) {
    u32 h = 2166136261u ^ seed;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h ^ (h >> 15);
}

static u32 hash_u64(u64 k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
    return (u32) k;
}

// Decode one well-formed UTF-8 character at p[0..n). Returns its length (1-4) and sets *cp, or 0.
static int utf8_next(const u8 *p, size_t n, u32 *cp) {
    u8 b = p[0];
    if (b < 0x80) { *cp = b; return 1; }
    int len; u32 c; u8 lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) { len = 2; c = b & 0x1F; }
    else if (b >= 0xE0 && b <= 0xEF) { len = 3; c = b & 0x0F; if (b == 0xE0) lo = 0xA0; if (b == 0xED) hi = 0x9F; }
    else if (b >= 0xF0 && b <= 0xF4) { len = 4; c = b & 0x07; if (b == 0xF0) lo = 0x90; if (b == 0xF4) hi = 0x8F; }
    else return 0;
    if ((size_t) len > n) return 0;
    for (int i = 1; i < len; i++) {
        u8 x = p[i];
        if (x < lo || x > hi) return 0;
        lo = 0x80; hi = 0xBF;
        c = (c << 6) | (x & 0x3F);
    }
    *cp = c;
    return len;
}

static int utf8_put(u32 c, u8 *o) {
    if (c < 0x80) { o[0] = (u8) c; return 1; }
    if (c < 0x800) { o[0] = (u8) (0xC0 | (c >> 6)); o[1] = (u8) (0x80 | (c & 0x3F)); return 2; }
    if (c < 0x10000) { o[0] = (u8) (0xE0 | (c >> 12)); o[1] = (u8) (0x80 | ((c >> 6) & 0x3F)); o[2] = (u8) (0x80 | (c & 0x3F)); return 3; }
    o[0] = (u8) (0xF0 | (c >> 18)); o[1] = (u8) (0x80 | ((c >> 12) & 0x3F));
    o[2] = (u8) (0x80 | ((c >> 6) & 0x3F)); o[3] = (u8) (0x80 | (c & 0x3F));
    return 4;
}

static int utf8_valid(const u8 *p, size_t n) {
    size_t i = 0; u32 c;
    while (i < n) {
        int l = utf8_next(p + i, n - i, &c);
        if (!l) return 0;
        i += (size_t) l;
    }
    return 1;
}

// ---------------------------------------------------------------- Unicode lookups

static u32 run_lookup(const u32 *first, const u32 *last, const u8 *val, u32 n, u32 c) {
    u32 lo = 0, hi = n;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (last[mid] < c) lo = mid + 1; else hi = mid;
    }
    return (lo < n && first[lo] <= c) ? val[lo] : 0;
}

#define N_CAT (sizeof bpl_ucat_first / sizeof bpl_ucat_first[0])
#define N_CCC (sizeof bpl_uccc_first / sizeof bpl_uccc_first[0])
#define N_DEC (sizeof bpl_udec_cp / sizeof bpl_udec_cp[0])
#define N_COMP (sizeof bpl_ucomp_key / sizeof bpl_ucomp_key[0])

static u32 ucls(u32 c) {
    if (c < 0x80) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return BPL_UCLS_LETTER;
        if (c >= '0' && c <= '9') return BPL_UCLS_NUMBER;
        if (c == ' ' || (c >= 0x09 && c <= 0x0D)) return BPL_UCLS_SPACE;
        return BPL_UCLS_OTHER;
    }
    return run_lookup(bpl_ucat_first, bpl_ucat_last, bpl_ucat_class, (u32) N_CAT, c);
}

static u32 uccc(u32 c) {
    return c < 0x300 ? 0 : run_lookup(bpl_uccc_first, bpl_uccc_last, bpl_uccc_class, (u32) N_CCC, c);
}

#define SBASE 0xAC00u
#define LBASE 0x1100u
#define VBASE 0x1161u
#define TBASE 0x11A7u
#define LCOUNT 19u
#define VCOUNT 21u
#define TCOUNT 28u
#define NCOUNT (VCOUNT * TCOUNT)
#define SCOUNT (LCOUNT * NCOUNT)

// Full canonical decomposition of c into out (at most BPL_MAX_DECOMP code points); returns the count.
static u32 decompose(u32 c, u32 *out) {
    if (c < 0xC0) { out[0] = c; return 1; }
    if (c >= SBASE && c < SBASE + SCOUNT) {
        u32 s = c - SBASE;
        out[0] = LBASE + s / NCOUNT; out[1] = VBASE + (s % NCOUNT) / TCOUNT;
        if (s % TCOUNT) { out[2] = TBASE + s % TCOUNT; return 3; }
        return 2;
    }
    u32 lo = 0, hi = (u32) N_DEC;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (bpl_udec_cp[mid] < c) lo = mid + 1; else hi = mid;
    }
    if (lo < N_DEC && bpl_udec_cp[lo] == c) {
        u32 ref = bpl_udec_ref[lo], n = ref & 7, off = ref >> 3;
        for (u32 i = 0; i < n; i++) out[i] = bpl_udec_pool[off + i];
        return n;
    }
    out[0] = c;
    return 1;
}

// Primary composite of (a, b), or 0.
static u32 compose(u32 a, u32 b) {
    if (a >= LBASE && a < LBASE + LCOUNT && b >= VBASE && b < VBASE + VCOUNT)
        return SBASE + ((a - LBASE) * VCOUNT + (b - VBASE)) * TCOUNT;
    if (a >= SBASE && a < SBASE + SCOUNT && (a - SBASE) % TCOUNT == 0 && b > TBASE && b < TBASE + TCOUNT)
        return a + (b - TBASE);
    u64 key = ((u64) a << 21) | b;
    u32 lo = 0, hi = (u32) N_COMP;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (bpl_ucomp_key[mid] < key) lo = mid + 1; else hi = mid;
    }
    return (lo < N_COMP && bpl_ucomp_key[lo] == key) ? bpl_ucomp_val[lo] : 0;
}

// Stable sort of c[0..n) by combining class (n >= 2); tmp holds n entries.
static void sort_by_ccc(u32 *c, u32 n, u32 *tmp) {
    if (n <= 32) {
        for (u32 i = 1; i < n; i++) {
            u32 x = c[i], k = uccc(x), j = i;
            while (j > 0 && uccc(c[j - 1]) > k) { c[j] = c[j - 1]; j--; }
            c[j] = x;
        }
        return;
    }
    for (u32 w = 1; w < n; w *= 2) {             // bottom-up merge sort
        for (u32 lo = 0; lo < n; lo += 2 * w) {
            u32 mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = mid, k = lo;
            while (i < mid && j < hi) tmp[k++] = uccc(c[j]) < uccc(c[i]) ? c[j++] : c[i++];
            while (i < mid) tmp[k++] = c[i++];
            while (j < hi) tmp[k++] = c[j++];
        }
        for (u32 i = 0; i < n; i++) c[i] = tmp[i];
    }
}

// NFC of well-formed UTF-8 p[0..n) into cps (capacity BPL_NFC_CP_PER_BYTE * n); tmp: same capacity.
static u32 nfc_cps(const u8 *p, size_t n, u32 *cps, u32 *tmp) {
    u32 m = 0, c;
    for (size_t i = 0; i < n;) {
        i += (size_t) utf8_next(p + i, n - i, &c);
        m += decompose(c, cps + m);
    }
    for (u32 i = 0; i < m;) {                     // canonical ordering
        if (uccc(cps[i]) == 0) { i++; continue; }
        u32 j = i;
        while (j < m && uccc(cps[j]) != 0) j++;
        if (j - i > 1) sort_by_ccc(cps + i, j - i, tmp);
        i = j;
    }
    u32 o = 0, last_cc = 0;                       // canonical composition
    i32 starter = -1;
    for (u32 i = 0; i < m; i++) {
        u32 x = cps[i], cc = uccc(x);
        if (starter >= 0 && (last_cc < cc || (last_cc == 0 && o - 1 == (u32) starter))) {
            u32 comp = compose(cps[starter], x);
            if (comp) { cps[starter] = comp; continue; }
        }
        if (cc == 0) starter = (i32) o;
        last_cc = cc;
        cps[o++] = x;
    }
    return o;
}

size_t bpl_tok_nfc_scratch_bytes(size_t n) { return n > BPL_TOK_MAX_LEN ? 0 : 2 * 4 * (BPL_NFC_CP_PER_BYTE * n + 4); }

int bpl_tok_nfc(const u8 *in, size_t n, u8 *out, size_t *out_n, void *scratch, size_t scratch_bytes) {
    if (n > BPL_TOK_MAX_LEN || !out || !out_n || (n && !in)) return BPL_E_RANGE;
    if (!utf8_valid(in, n)) return BPL_E_UTF8;
    if (((uintptr_t) scratch & 7) || scratch_bytes < bpl_tok_nfc_scratch_bytes(n)) return BPL_E_SCRATCH;
    u32 *cps = (u32 *) scratch, *tmp = cps + BPL_NFC_CP_PER_BYTE * n + 4;
    u32 m = nfc_cps(in, n, cps, tmp);
    size_t o = 0;
    for (u32 i = 0; i < m; i++) o += (size_t) utf8_put(cps[i], out + o);
    *out_n = o;
    return BPL_OK;
}

// ---------------------------------------------------------------- GPT-2 byte mapping

// Bytes 33-126, 161-172 and 174-255 stand for themselves; the other 68 bytes, in order, for 256-323.
static int byte_of_char(u32 c) {
    if ((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255)) return (int) c;
    if (c < 256 || c >= 256 + 68) return -1;
    u32 k = c - 256;                              // the 68 others: 0-32, 127-160, 173
    return k < 33 ? (int) k : k < 67 ? (int) (127 + k - 33) : 173;
}

// Mapped token text -> bytes. Returns the byte count, or -1 if the text is not in the mapping.
static i32 unmap(const u8 *p, size_t n, u8 *out) {
    i32 o = 0; u32 c;
    for (size_t i = 0; i < n;) {
        int l = utf8_next(p + i, n - i, &c);
        if (!l) return -1;
        int b = byte_of_char(c);
        if (b < 0) return -1;
        out[o++] = (u8) b;
        i += (size_t) l;
    }
    return o;
}

// ---------------------------------------------------------------- vocabulary tables

static int is_added_type(i32 ty) { return ty == BPL_TOK_CONTROL || ty == BPL_TOK_USER_DEFINED; }

static i32 tok_lookup(const bpl_tok *t, const u8 *p, size_t n, int added) {
    u32 h = hash_bytes(p, n, (u32) added);
    for (u32 i = h & t->hash_mask;; i = (i + 1) & t->hash_mask) {
        u32 e = t->hash[i];
        if (!e) return -1;
        i32 id = (i32) e - 1;
        if (is_added_type(t->type[id]) == added && t->raw_off[id + 1] - t->raw_off[id] == n && mem_eq(t->raw + t->raw_off[id], p, n)) return id;
    }
}

static i32 merge_slot(const bpl_tok *t, i32 a, i32 b) {
    if (a < 0 || b < 0) return -1;                      // a byte with no token merges with nothing
    u64 key = ((u64) (u32) (a + 1) << 32) | (u32) b;
    for (u32 i = hash_u64(key) & t->merge_mask;; i = (i + 1) & t->merge_mask) {
        if (t->merge_key[i] == key) return (i32) i;
        if (t->merge_key[i] == 0) return -1;
    }
}

// why the last bpl_tok_init refused its vocabulary (one thread at a time initialises)
static char g_why[120];

static int refuse(const char *msg, u32 at) {
    u32 o = 0;
    for (; *msg && o < sizeof g_why - 16; msg++) g_why[o++] = *msg;
    if (at != (u32) -1) {
        char d[12]; u32 nd = 0;
        do { d[nd++] = (char) ('0' + at % 10); at /= 10; } while (at);
        g_why[o++] = ' ';
        while (nd) g_why[o++] = d[--nd];
    }
    g_why[o] = 0;
    return BPL_E_VOCAB;
}

const char *bpl_tok_init_error(void) { return g_why; }

typedef struct { size_t raw, raw_off, type, hash, mkey, mrank, mid, added, tmp, total; u32 hcap, mcap, maxlen; } layout;

static int plan(const bpl_vocab_src *v, layout *L) {
    if (!v || v->n_tokens == 0 || v->n_tokens > (1u << 30) || v->n_merges > (1u << 30) || !v->tok_off || !v->tok_type || (v->n_merges && !v->merge_off))
        return 0;
    if (v->tok_off[0] != 0 || (v->n_merges && v->merge_off[0] != 0)) return 0;
    u32 maxlen = 0;
    for (u32 i = 0; i < v->n_tokens; i++) {
        if (v->tok_off[i + 1] < v->tok_off[i]) return 0;
        u32 l = v->tok_off[i + 1] - v->tok_off[i];
        if (l > maxlen) maxlen = l;
    }
    for (u32 i = 0; i < v->n_merges; i++)
        if (v->merge_off[i + 1] < v->merge_off[i]) return 0;
    // the token and merge texts are read through these pointers, even when every entry is empty
    if (!v->tok_text || (v->n_merges && !v->merge_text)) return 0;
    // the sizes are added up in 64 bits (each term is far below 2^40) and must then fit this target's size_t
    u64 n = v->n_tokens, o = align8u(sizeof(bpl_tok)), at[9];
    L->maxlen = maxlen;
    L->hcap = pow2_at_least(2 * n);
    L->mcap = pow2_at_least(2 * (u64) v->n_merges);
    at[0] = o; o = align8u(o + v->tok_off[n]);
    at[1] = o; o = align8u(o + 4 * (n + 1));
    at[2] = o; o = align8u(o + 4 * n);
    at[3] = o; o = align8u(o + 4 * (u64) L->hcap);
    at[4] = o; o = align8u(o + 8 * (u64) L->mcap);
    at[5] = o; o = align8u(o + 4 * (u64) L->mcap);
    at[6] = o; o = align8u(o + 4 * (u64) L->mcap);
    at[7] = o; o = align8u(o + 4 * n);
    at[8] = o; o = align8u(o + 2 * (u64) maxlen + 16);
    if (o > (u64) (size_t) -1) return 0;
    L->raw = (size_t) at[0]; L->raw_off = (size_t) at[1]; L->type = (size_t) at[2]; L->hash = (size_t) at[3];
    L->mkey = (size_t) at[4]; L->mrank = (size_t) at[5]; L->mid = (size_t) at[6]; L->added = (size_t) at[7];
    L->tmp = (size_t) at[8]; L->total = (size_t) o;
    return 1;
}

size_t bpl_tok_mem_bytes(const bpl_vocab_src *v) {
    layout L;
    return plan(v, &L) ? L.total : 0;
}

// order of the matchable added tokens: by first byte, then longest first, then by id (a total order)
static int added_before(const bpl_tok *t, i32 x, i32 y) {
    u8 fx = t->raw[t->raw_off[x]], fy = t->raw[t->raw_off[y]];
    u32 lx = t->raw_off[x + 1] - t->raw_off[x], ly = t->raw_off[y + 1] - t->raw_off[y];
    return fx != fy ? fx < fy : lx != ly ? lx > ly : x < y;
}

static void sift_added(const bpl_tok *t, i32 *a, u32 i, u32 n) {    // max-heap on added_before
    for (;;) {
        u32 c = 2 * i + 1;
        if (c >= n) return;
        if (c + 1 < n && added_before(t, a[c], a[c + 1])) c++;
        if (!added_before(t, a[i], a[c])) return;
        i32 x = a[i]; a[i] = a[c]; a[c] = x;
        i = c;
    }
}

static int is_pad_placeholder(const u8 *p, u32 n, u32 id) {
    // "[PAD" decimal(id) "]"
    u8 d[12]; u32 nd = 0, x = id;
    do { d[nd++] = (u8) ('0' + x % 10); x /= 10; } while (x);
    if (n != 5 + nd || !mem_eq(p, (const u8 *) "[PAD", 4) || p[n - 1] != ']') return 0;
    for (u32 i = 0; i < nd; i++)
        if (p[4 + i] != d[nd - 1 - i]) return 0;
    return 1;
}

int bpl_tok_init(void *mem, size_t mem_bytes, const bpl_vocab_src *v, bpl_tok **out) {
    g_why[0] = 0;
    if (!out) return BPL_E_RANGE;
    *out = 0;                                           // stays NULL on every failure
    if (!v) return BPL_E_RANGE;
    layout L;
    if (!plan(v, &L)) return refuse("malformed token or merge offsets, or too many tokens", (u32) -1);
    if (!mem || ((uintptr_t) mem & 7) || mem_bytes < L.total) return BPL_E_SCRATCH;
    u8 *base = (u8 *) mem;
    for (size_t i = 0; i < L.total; i++) base[i] = 0;
    bpl_tok *t = (bpl_tok *) base;
    t->n_tokens = v->n_tokens; t->n_merges = v->n_merges;
    t->hash_mask = L.hcap - 1; t->merge_mask = L.mcap - 1;
    t->raw = base + L.raw; t->raw_off = (u32 *) (base + L.raw_off); t->type = (i32 *) (base + L.type);
    t->hash = (u32 *) (base + L.hash); t->merge_key = (u64 *) (base + L.mkey); t->merge_rank = (u32 *) (base + L.mrank);
    t->merge_id = (i32 *) (base + L.mid); t->added = (i32 *) (base + L.added); t->tmp = base + L.tmp;

    // token bytes and the hash. As in llama.cpp, the vocabulary is taken as it is: an ordinary token whose
    // text is outside the byte mapping can never come out of encoding, so it keeps its text (for decoding)
    // and is left out of the lookup; a repeated token keeps the first id
    u32 o = 0;
    for (u32 id = 0; id < v->n_tokens; id++) {
        i32 ty = v->tok_type[id];
        if (ty < BPL_TOK_NORMAL || ty > BPL_TOK_BYTE) return refuse("token type out of range at token", id);
        // byte tokens (<0xHH>, the byte fallback of SentencePiece-style vocabularies) decode to their byte in
        // llama.cpp; a byte-level BPE vocabulary has none, and this tokenizer does not implement them
        if (ty == BPL_TOK_BYTE) return refuse("byte tokens (type 6, <0xHH>) are not supported, at token", id);
        t->type[id] = ty;
        const u8 *p = v->tok_text + v->tok_off[id];
        u32 n = v->tok_off[id + 1] - v->tok_off[id];
        t->raw_off[id] = o;
        int reachable = 1;
        if (is_added_type(ty)) {
            for (u32 i = 0; i < n; i++) t->raw[o + i] = p[i];
            o += n;
        } else {
            i32 r = unmap(p, n, t->raw + o);
            if (r < 0) {
                for (u32 i = 0; i < n; i++) t->raw[o + i] = p[i];
                o += n;
                reachable = 0;
            } else {
                o += (u32) r;
            }
        }
        u32 rn = o - t->raw_off[id];
        t->raw_off[id + 1] = o;
        if (!reachable) continue;
        // two tokens with the same text: llama.cpp refuses such a vocabulary, and so does this tokenizer
        if (tok_lookup(t, t->raw + t->raw_off[id], rn, is_added_type(ty)) >= 0) return refuse("two tokens have the same text; the second is token", id);
        u32 h = hash_bytes(t->raw + t->raw_off[id], rn, (u32) is_added_type(ty));
        u32 i = h & t->hash_mask;
        while (t->hash[i]) i = (i + 1) & t->hash_mask;
        t->hash[i] = id + 1;
    }
    // a vocabulary may lack some single bytes (StarCoder-style ones, SmolLM2's among them); such a byte takes
    // part in no merge and gives no token, as in llama.cpp and the Hugging Face tokenizer. Most bytes must be
    // there, or this is not a byte-level vocabulary.
    u32 missing = 0;
    for (u32 b = 0; b < 256; b++) {
        u8 one = (u8) b;
        t->byte_id[b] = tok_lookup(t, &one, 1, 0);
        if (t->byte_id[b] < 0) missing++;
    }
    if (missing > 128) return refuse("not a byte-level vocabulary: single bytes without a token:", missing);

    // matchable added tokens, grouped by first byte, longest first
    u32 na = 0;
    for (u32 id = 0; id < v->n_tokens; id++) {
        u32 n = t->raw_off[id + 1] - t->raw_off[id];
        if (is_added_type(t->type[id]) && n > 0 && !is_pad_placeholder(t->raw + t->raw_off[id], n, id)) t->added[na++] = (i32) id;
    }
    // heap sort by (first byte, length descending, id): n log n even for a vocabulary of many added tokens
    for (u32 i = na / 2; i-- > 0;) sift_added(t, t->added, i, na);
    for (u32 end = na; end > 1;) {
        end--;
        i32 x = t->added[0]; t->added[0] = t->added[end]; t->added[end] = x;
        sift_added(t, t->added, 0, end);
    }
    t->n_added = na;
    for (u32 b = 0, i = 0; b <= 256; b++) {
        while (i < na && t->raw[t->raw_off[t->added[i]]] < b) i++;
        t->added_first[b] = i;
    }

    // merges
    for (u32 r = 0; r < v->n_merges; r++) {
        const u8 *p = v->merge_text + v->merge_off[r];
        u32 n = v->merge_off[r + 1] - v->merge_off[r], sp = n, nsp = 0;
        for (u32 i = 0; i < n; i++)
            if (p[i] == ' ') { sp = i; nsp++; }
        if (nsp != 1 || sp == 0 || sp == n - 1 || sp > L.maxlen || n - sp - 1 > L.maxlen) return refuse("malformed merge (not two parts) at rank", r);
        // a merge that can never apply (a part or the result not a reachable token) is left out, and a
        // repeated merge keeps its first rank, as in llama.cpp
        i32 la = unmap(p, sp, t->tmp);
        if (la < 0) continue;
        i32 lb = unmap(p + sp + 1, n - sp - 1, t->tmp + la);
        if (lb < 0) continue;
        i32 a = tok_lookup(t, t->tmp, (size_t) la, 0), b = tok_lookup(t, t->tmp + la, (size_t) lb, 0);
        i32 c = tok_lookup(t, t->tmp, (size_t) (la + lb), 0);
        if (a < 0 || b < 0 || c < 0) continue;
        u64 key = ((u64) (u32) (a + 1) << 32) | (u32) b;
        u32 i = hash_u64(key) & t->merge_mask;
        int seen = 0;
        while (t->merge_key[i]) {
            if (t->merge_key[i] == key) { seen = 1; break; }
            i = (i + 1) & t->merge_mask;
        }
        if (seen) continue;
        t->merge_key[i] = key; t->merge_rank[i] = r; t->merge_id[i] = c;
    }
    t->magic = TOK_MAGIC;
    *out = t;
    return BPL_OK;
}

uint32_t bpl_tok_n_tokens(const bpl_tok *t) { return t->n_tokens; }

int bpl_tok_set_pre(bpl_tok *t, int pre) {
    if (!t || t->magic != TOK_MAGIC) return BPL_E_STATE;
    if (pre != BPL_TOK_PRE_QWEN2 && pre != BPL_TOK_PRE_SMOLLM) return BPL_E_RANGE;
    t->pre = (u32) pre;
    return BPL_OK;
}

int32_t bpl_tok_type(const bpl_tok *t, int32_t id) {
    return (id >= 0 && (u32) id < t->n_tokens) ? t->type[id] : 0;
}

int bpl_tok_token_bytes(const bpl_tok *t, int32_t id, const uint8_t **bytes, size_t *n) {
    if (id < 0 || (u32) id >= t->n_tokens) return BPL_E_RANGE;
    *bytes = t->raw + t->raw_off[id];
    *n = t->raw_off[id + 1] - t->raw_off[id];
    return BPL_OK;
}

int32_t bpl_tok_find_added(const bpl_tok *t, const uint8_t *text, size_t n) {
    return tok_lookup(t, text, n, 1);
}

// ---------------------------------------------------------------- encoding

typedef struct {
    i32 *ids; size_t cap, n;
    u8 *ws; size_t ws_bytes;     // scratch after the code point buffers
    int err;
} sink;

static void emit(sink *s, i32 id) {
    if (id < 0) return;                                 // a byte the vocabulary has no token for
    if (s->n >= s->cap) { s->err = BPL_E_OUT_FULL; return; }
    s->ids[s->n++] = id;
}

static void heap_push(u64 *h, u32 *n, u64 x) {
    u32 i = (*n)++;
    while (i > 0) {
        u32 p = (i - 1) / 2;
        if (h[p] <= x) break;
        h[i] = h[p]; i = p;
    }
    h[i] = x;
}

static u64 heap_pop(u64 *h, u32 *n) {
    u64 top = h[0], x = h[--(*n)];
    u32 i = 0;
    for (;;) {
        u32 c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && h[c + 1] < h[c]) c++;
        if (h[c] >= x) break;
        h[i] = h[c]; i = c;
    }
    if (*n) h[i] = x;
    return top;
}

// Byte-pair encoding of one piece's bytes p[0..n).
static void bpe(const bpl_tok *t, const u8 *p, u32 n, sink *s) {
    if (n == 1) { emit(s, t->byte_id[p[0]]); return; }
    size_t need = (size_t) n * 12 + (size_t) 3 * n * 8;
    if (need > s->ws_bytes) { s->err = BPL_E_SCRATCH; return; }
    u64 *heap = (u64 *) s->ws;
    i32 *id = (i32 *) (heap + 3 * (size_t) n), *nxt = id + n, *prv = nxt + n;
    u32 hn = 0;
    for (u32 i = 0; i < n; i++) { id[i] = t->byte_id[p[i]]; nxt[i] = i + 1 < n ? (i32) i + 1 : -1; prv[i] = (i32) i - 1; }
    for (u32 i = 0; i + 1 < n; i++) {
        i32 m = merge_slot(t, id[i], id[i + 1]);
        if (m >= 0) heap_push(heap, &hn, ((u64) t->merge_rank[m] << 32) | i);
    }
    while (hn) {
        u64 top = heap_pop(heap, &hn);
        u32 pos = (u32) top, rank = (u32) (top >> 32);
        if (id[pos] < 0 || nxt[pos] < 0) continue;
        i32 m = merge_slot(t, id[pos], id[nxt[pos]]);
        if (m < 0 || t->merge_rank[m] != rank) continue;   // stale: the pair changed since it was queued
        i32 r = nxt[pos];
        id[pos] = t->merge_id[m];
        nxt[pos] = nxt[r];
        if (nxt[r] >= 0) prv[nxt[r]] = (i32) pos;
        id[r] = -1;
        if (prv[pos] >= 0) {
            i32 q = prv[pos], mm = merge_slot(t, id[q], id[pos]);
            if (mm >= 0) heap_push(heap, &hn, ((u64) t->merge_rank[mm] << 32) | (u32) q);
        }
        if (nxt[pos] >= 0) {
            i32 mm = merge_slot(t, id[pos], id[nxt[pos]]);
            if (mm >= 0) heap_push(heap, &hn, ((u64) t->merge_rank[mm] << 32) | pos);
        }
    }
    for (i32 i = 0; i >= 0; i = nxt[i]) emit(s, id[i]);
}

#define IS_CRLF(c) ((c) == '\r' || (c) == '\n')

// End of the Qwen2 pre-tokenizer match starting at c[i] (always > i).
static u32 pretok_match(const u32 *c, u32 n, u32 i) {
    u32 x = c[i], k0 = ucls(x);
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)   (case folding also maps U+017F to s)
    if (x == '\'' && i + 1 < n) {
        u32 a = c[i + 1] | 0x20, b = i + 2 < n ? (c[i + 2] | 0x20) : 0;
        if (c[i + 1] == 0x17F || (c[i + 1] < 0x80 && (a == 's' || a == 't' || a == 'm' || a == 'd'))) return i + 2;
        if (c[i + 1] < 0x80 && i + 2 < n && c[i + 2] < 0x80 && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))) return i + 3;
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (k0 == BPL_UCLS_LETTER || (!IS_CRLF(x) && k0 != BPL_UCLS_NUMBER && i + 1 < n && ucls(c[i + 1]) == BPL_UCLS_LETTER)) {
        u32 j = k0 == BPL_UCLS_LETTER ? i : i + 1;
        while (j < n && ucls(c[j]) == BPL_UCLS_LETTER) j++;
        return j;
    }
    // \p{N}
    if (k0 == BPL_UCLS_NUMBER) return i + 1;
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    {
        u32 j = i;
        if (x == ' ' && i + 1 < n && ucls(c[i + 1]) == BPL_UCLS_OTHER) j = i + 1;
        if (ucls(c[j]) == BPL_UCLS_OTHER) {
            while (j < n && ucls(c[j]) == BPL_UCLS_OTHER) j++;
            while (j < n && IS_CRLF(c[j])) j++;
            return j;
        }
    }
    // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
    u32 j = i;
    while (j < n && ucls(c[j]) == BPL_UCLS_SPACE) j++;
    for (u32 k = j; k > i; k--)
        if (IS_CRLF(c[k - 1])) return k;
    if (j == n || j - i < 2) return j;
    return j - 1;
}

// End of the GPT-2 pre-tokenizer match starting at c[i] within c[0..n) (always > i), as the Hugging Face
// ByteLevel pre-tokenizer applies it (case-sensitive contractions; the trailing \s+ alternative too):
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
static u32 gpt2_match(const u32 *c, u32 n, u32 i) {
    u32 x = c[i];
    if (x == '\'' && i + 1 < n) {
        u32 a = c[i + 1], b = i + 2 < n ? c[i + 2] : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    const u32 cls[3] = {BPL_UCLS_LETTER, BPL_UCLS_NUMBER, BPL_UCLS_OTHER};     // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
    for (u32 k = 0; k < 3; k++) {
        u32 j = i;
        if (x == ' ' && i + 1 < n && ucls(c[i + 1]) == cls[k]) j = i + 1;
        if (ucls(c[j]) != cls[k]) continue;
        while (j < n && ucls(c[j]) == cls[k]) j++;
        return j;
    }
    u32 j = i;                                     // \s+(?!\S) | \s+
    while (j < n && ucls(c[j]) == BPL_UCLS_SPACE) j++;
    if (j == n || j - i < 2) return j;
    return j - 1;
}

// Pre-tokenize and BPE one segment of text between added tokens: Qwen2 (NFC, then the Qwen2 split) or
// SmolLM (no normaliser; every \p{N} character on its own, then the GPT-2 split inside each other run).
static void encode_segment(const bpl_tok *t, const u8 *p, size_t n, u32 *cps, u32 *tmp, sink *s) {
    if (n == 0) return;
    u32 m;
    if (t->pre == BPL_TOK_PRE_SMOLLM) {
        u32 c; m = 0;
        for (size_t i = 0; i < n;) { i += (size_t) utf8_next(p + i, n - i, &c); cps[m++] = c; }
    } else {
        m = nfc_cps(p, n, cps, tmp);
    }
    u8 *buf = (u8 *) tmp;           // the ordering buffer is free again: bytes of one piece
    size_t buf_cap = (size_t) 4 * (BPL_NFC_CP_PER_BYTE * n + 4);
    u32 run_end = 0;                // SmolLM: end of the current run without digits
    for (u32 i = 0; i < m && !s->err;) {
        u32 e;
        if (t->pre == BPL_TOK_PRE_SMOLLM) {
            if (ucls(cps[i]) == BPL_UCLS_NUMBER) e = i + 1;
            else {
                if (run_end <= i) { run_end = i; while (run_end < m && ucls(cps[run_end]) != BPL_UCLS_NUMBER) run_end++; }
                e = gpt2_match(cps, run_end, i);
            }
        } else {
            e = pretok_match(cps, m, i);
        }
        size_t b = 0;
        for (u32 k = i; k < e; k++) {
            if (b + 4 > buf_cap) { s->err = BPL_E_SCRATCH; return; }
            b += (size_t) utf8_put(cps[k], buf + b);
        }
        bpe(t, buf, (u32) b, s);
        i = e;
    }
}

// Sizes are computed in 64 bits for inputs of at most BPL_TOK_MAX_LEN bytes, so they fit a 32-bit size_t
// too (about 2 GiB of scratch at the limit); 0 means the input is too long.
size_t bpl_tok_scratch_bytes(size_t len) {
    if (len > BPL_TOK_MAX_LEN) return 0;
    u64 cp = (u64) BPL_NFC_CP_PER_BYTE * len + 4, piece = (u64) BPL_NFC_BYTE_RATIO * len + 4;
    u64 total = 2 * 4 * cp + piece * 12 + piece * 3 * 8 + 64;
    return total > (u64) (size_t) -1 ? 0 : (size_t) total;
}

size_t bpl_tok_max_ids(size_t len) { return len > BPL_TOK_MAX_LEN ? 0 : (size_t) BPL_NFC_BYTE_RATIO * len + 1; }

int bpl_tok_encode(const bpl_tok *t, const uint8_t *text, size_t len, int parse_special,
                   int32_t *ids, size_t cap, size_t *n_ids, void *scratch, size_t scratch_bytes) {
    if (!t || t->magic != TOK_MAGIC) return BPL_E_STATE;
    if (!n_ids) return BPL_E_RANGE;
    *n_ids = 0;
    if (len > BPL_TOK_MAX_LEN || (len && !text) || (cap && !ids) || !scratch) return BPL_E_RANGE;
    if (!utf8_valid(text, len)) return BPL_E_UTF8;
    size_t cpb = (size_t) 4 * (BPL_NFC_CP_PER_BYTE * len + 4);        // at most 2^27 + 16 at the limit
    if (((uintptr_t) scratch & 7) || scratch_bytes < bpl_tok_scratch_bytes(len)) return BPL_E_SCRATCH;
    sink s = {ids, cap, 0, (u8 *) scratch + 2 * cpb, scratch_bytes - 2 * cpb, 0};
    u32 *cps = (u32 *) scratch, *tmp = (u32 *) ((u8 *) scratch + cpb);
    size_t seg = 0;
    for (size_t pos = 0; pos < len && !s.err;) {
        u8 f = text[pos];
        i32 hit = -1; u32 hl = 0;
        for (u32 k = t->added_first[f]; k < t->added_first[f + 1]; k++) {
            i32 id = t->added[k];
            if (t->type[id] == BPL_TOK_CONTROL && !parse_special) continue;
            u32 l = t->raw_off[id + 1] - t->raw_off[id];
            if (pos + l <= len && mem_eq(text + pos, t->raw + t->raw_off[id], l)) { hit = id; hl = l; break; }
        }
        if (hit < 0) { pos++; continue; }
        encode_segment(t, text + seg, pos - seg, cps, tmp, &s);
        emit(&s, hit);
        pos += hl; seg = pos;
    }
    if (!s.err) encode_segment(t, text + seg, len - seg, cps, tmp, &s);
    if (s.err) return s.err;
    *n_ids = s.n;
    return BPL_OK;
}

// ---------------------------------------------------------------- streaming UTF-8 decoding

// Expected length of a sequence with this lead byte, or 0 if it cannot start one.
static u32 seq_len(u8 b) {
    if (b < 0x80) return 1;
    if (b >= 0xC2 && b <= 0xDF) return 2;
    if (b >= 0xE0 && b <= 0xEF) return 3;
    if (b >= 0xF0 && b <= 0xF4) return 4;
    return 0;
}

// Whether x may follow the prefix lead..(k bytes so far) as byte k (k >= 1).
static int cont_ok(u8 lead, u32 k, u8 x) {
    u8 lo = 0x80, hi = 0xBF;
    if (k == 1) {
        if (lead == 0xE0) lo = 0xA0;
        else if (lead == 0xED) hi = 0x9F;
        else if (lead == 0xF0) lo = 0x90;
        else if (lead == 0xF4) hi = 0x8F;
    }
    return x >= lo && x <= hi;
}

static size_t put_fffd(u8 *o) { o[0] = 0xEF; o[1] = 0xBF; o[2] = 0xBD; return 3; }

size_t bpl_utf8_stream_push(bpl_utf8_stream *s, const uint8_t *in, size_t n, uint8_t *out) {
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        u8 x = in[i];
        if (s->n_pend == 0) {
            u32 l = seq_len(x);
            if (l == 1) out[o++] = x;
            else if (l == 0) o += put_fffd(out + o);
            else { s->pend[0] = x; s->n_pend = 1; }
            i++;
            continue;
        }
        if (!cont_ok(s->pend[0], s->n_pend, x)) {      // the held prefix is a maximal subpart
            o += put_fffd(out + o);
            s->n_pend = 0;
            continue;                                   // x starts afresh
        }
        s->pend[s->n_pend++] = x;
        i++;
        if (s->n_pend == seq_len(s->pend[0])) {
            for (u32 k = 0; k < s->n_pend; k++) out[o++] = s->pend[k];
            s->n_pend = 0;
        }
    }
    return o;
}

size_t bpl_utf8_stream_finish(bpl_utf8_stream *s, uint8_t *out) {
    if (!s->n_pend) return 0;
    s->n_pend = 0;
    return put_fffd(out);
}
