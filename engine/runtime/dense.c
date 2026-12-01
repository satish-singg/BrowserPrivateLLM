// dense.c - see dense.h. Freestanding.
#include "dense.h"
#include "bpl_math.h"
#include "../kernels/fp16.h"
#include "../kernels/q8_0.h"
#include "../kernels/kquant.h"
#include "../kernels/pool.h"
#include "../kernels/status.h"

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t i32;
typedef int64_t i64;

#define DENSE_MAGIC 0x334E5751u   // "QWN3"
#define STAGE_BYTES (4u << 20)
#define PER_LAYER 11
enum { L_ATTN_NORM, L_Q, L_K, L_V, L_Q_NORM, L_K_NORM, L_O, L_FFN_NORM, L_GATE, L_UP, L_DOWN };
static const char *const LNAME[PER_LAYER] = {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm",
                                             "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"};
// Weight kinds: F32 vectors, and matrices in Q8_0 or a k-quant (whose kind is its tensor layout).
enum { K_F32 = 0, K_Q8 = 1, K_Q4K = BPL_LAYOUT_Q4_K, K_Q5K = BPL_LAYOUT_Q5_K, K_Q6K = BPL_LAYOUT_Q6_K };
static int kind_k(u32 kind) { return kind == K_Q4K || kind == K_Q5K || kind == K_Q6K; }
static u32 kind_block(u32 kind) { return kind == K_Q8 ? 34 : kind == K_Q4K ? 144 : kind == K_Q5K ? 176 : kind == K_Q6K ? 210 : 0; }
static u32 kind_bytes(u32 kind, u32 rows, u32 K) {
    return kind == K_Q8 ? bpl_tensor_bytes_needed(rows, K) : kind_k(kind) ? bpl_tensor_bytes_needed_k(rows, K, kind) : 4u * K;
}

typedef struct {
    u64 off, bytes, done;
    u32 kind, rows, K;       // matrices: rows x K; F32: K values
    bpl_tensor *t;           // matrix descriptor
    u8 *dst;
    char name[64];
} wt;

struct bpl_dense {
    u32 magic, n_w, stage_bytes, n_carry, carry_w, failed;   // failed: an ingest error made the model unusable
    u32 per_layer;                        // weights per layer: 11 with QK-Norm (Qwen3), 9 without (Llama)
    bpl_dense_hparams hp;
    bpl_dense_opts o;
    wt *w;
    u8 *stage;
    u8 carry[216];                        // a quantisation block split across two loading chunks
    u8 *kc, *vc;                          // KV cache: layer, position, kv head * head_dim
    float *x, *xin, *xn, *q, *k, *v, *att, *g, *u, *o_, *xs, *sc, *rc, *rs, *logit;
    int8_t *xq;
    float *xd;                            // Q8_K activation scales and block sums
    int16_t *bs;
    u8 *base; u64 total;                  // the whole model memory, which caller buffers must not overlap
};

// ---------------------------------------------------------------- small helpers

// The reason text of the last plan/create failure. Planning and creation run on one thread at a time
// (the coordinator in the browser; one test thread natively); the compute functions do not touch it.
static char g_why[192];

static u32 slen(const char *s) { u32 n = 0; while (s[n]) n++; return n; }
static void scat(char *d, u32 cap, const char *s) { u32 n = slen(d); while (*s && n + 1 < cap) d[n++] = *s++; d[n] = 0; }
static void sutoa(char *d, u32 cap, u64 v) { char t[24]; u32 n = 0; do { t[n++] = (char) ('0' + v % 10); v /= 10; } while (v); char r[24]; for (u32 i = 0; i < n; i++) r[i] = t[n - 1 - i]; r[n] = 0; scat(d, cap, r); }
static int why(const char **out, int rc, const char *a, const char *b, const char *c) {
    g_why[0] = 0;
    scat(g_why, sizeof g_why, a); if (b) scat(g_why, sizeof g_why, b); if (c) scat(g_why, sizeof g_why, c);
    if (out) *out = g_why;
    return rc;
}
static int streq(const u8 *a, u64 n, const char *b) { u64 i = 0; for (; i < n && b[i]; i++) if (a[i] != (u8) b[i]) return 0; return i == n && !b[i]; }
static void copy_bytes(void *d, const void *s, u64 n) { u8 *dd = (u8 *) d; const u8 *ss = (const u8 *) s; for (u64 i = 0; i < n; i++) dd[i] = ss[i]; }
static u64 up(u64 x, u64 a) { return (x + a - 1) / a * a; }

static void wname(char *d, int layer, const char *base) {
    d[0] = 0;
    if (layer >= 0) { scat(d, 64, "blk."); sutoa(d, 64, (u64) layer); scat(d, 64, "."); }
    scat(d, 64, base); scat(d, 64, ".weight");
}

// Metadata keys are "<architecture>.<suffix>" (qwen3.embedding_length, llama.embedding_length, ...).
static const char *arch_name(u32 arch) { return arch == BPL_DENSE_LLAMA ? "llama" : "qwen3"; }

static int kv_u32(const bpl_gguf *g, u32 arch, const char *suffix, u32 *out, int required, const char **w) {
    char k[96] = ""; scat(k, sizeof k, arch_name(arch)); scat(k, sizeof k, "."); scat(k, sizeof k, suffix);
    int rc = bpl_gguf_get_u32(g, k, out);
    if (rc == BPL_E_RANGE && !required) return BPL_OK;
    if (rc) return why(w, rc == BPL_E_RANGE ? BPL_E_UNSUPPORTED : BPL_E_GGUF, rc == BPL_E_RANGE ? "missing key " : "key of the wrong type: ", k, 0);
    return BPL_OK;
}

static int kv_f32(const bpl_gguf *g, u32 arch, const char *suffix, float *out, int required, const char **w) {
    char k[96] = ""; scat(k, sizeof k, arch_name(arch)); scat(k, sizeof k, "."); scat(k, sizeof k, suffix);
    int rc = bpl_gguf_get_f32(g, k, out);
    if (rc == BPL_E_RANGE && !required) return BPL_OK;
    if (rc) return why(w, rc == BPL_E_RANGE ? BPL_E_UNSUPPORTED : BPL_E_GGUF, rc == BPL_E_RANGE ? "missing key " : "key of the wrong type: ", k, 0);
    return BPL_OK;
}

// ---------------------------------------------------------------- planning

static int read_hparams(const bpl_gguf *g, bpl_dense_hparams *hp, const char **w) {
    const u8 *a; u64 an;
    if (bpl_gguf_get_str(g, "general.architecture", &a, &an)) return why(w, BPL_E_UNSUPPORTED, "missing key general.architecture", 0, 0);
    // the two families of dense transformer this runtime implements: Qwen3 (QK-Norm, NEOX RoPE) and Llama
    // (no QK-Norm, NORM RoPE: llama.cpp's converter permutes Q and K so that adjacent pairs rotate)
    if (streq(a, an, "qwen3")) { hp->arch = BPL_DENSE_QWEN3; hp->qk_norm = 1; hp->rope_norm = 0; }
    else if (streq(a, an, "llama")) { hp->arch = BPL_DENSE_LLAMA; hp->qk_norm = 0; hp->rope_norm = 1; }
    else return why(w, BPL_E_UNSUPPORTED, "the model's architecture is not qwen3 or llama (the families this runtime implements)", 0, 0);
    const u32 ar = hp->arch;
    int rc;
    u32 kl = 0, vl = 0, rd = 0;
    if ((rc = kv_u32(g, ar, "embedding_length", &hp->n_embd, 1, w)) || (rc = kv_u32(g, ar, "block_count", &hp->n_layer, 1, w)) ||
        (rc = kv_u32(g, ar, "attention.head_count", &hp->n_head, 1, w)) || (rc = kv_u32(g, ar, "attention.head_count_kv", &hp->n_head_kv, 1, w)) ||
        (rc = kv_u32(g, ar, "feed_forward_length", &hp->n_ff, 1, w)) || (rc = kv_u32(g, ar, "context_length", &hp->n_ctx_train, 1, w)) ||
        (rc = kv_u32(g, ar, "attention.key_length", &kl, 0, w)) || (rc = kv_u32(g, ar, "attention.value_length", &vl, 0, w)) ||
        (rc = kv_u32(g, ar, "rope.dimension_count", &rd, 0, w)) || (rc = kv_f32(g, ar, "attention.layer_norm_rms_epsilon", &hp->eps, 1, w)))
        return rc;
    hp->rope_base = 10000.0f;
    if ((rc = kv_f32(g, ar, "rope.freq_base", &hp->rope_base, 0, w))) return rc;
    // the shapes Qwen3 models use, with room to spare; anything larger is refused before any size is computed
    if (!hp->n_embd || hp->n_embd > 65536 || !hp->n_layer || hp->n_layer > 512 || !hp->n_head || hp->n_head > 1024 ||
        !hp->n_head_kv || hp->n_head_kv > hp->n_head || !hp->n_ff || hp->n_ff > (1u << 20) || !hp->n_ctx_train)
        return why(w, BPL_E_GGUF, "a model dimension is zero or outside the supported range", 0, 0);
    if (hp->n_head % hp->n_head_kv) return why(w, BPL_E_GGUF, "attention.head_count is not a multiple of attention.head_count_kv", 0, 0);
    // Qwen3's head size is not width / heads (128 against 64 for Qwen3-0.6B), so it must be stated; a Llama
    // file states it only when it differs from width / heads
    if (!kl && ar == BPL_DENSE_QWEN3) return why(w, BPL_E_UNSUPPORTED, "missing key qwen3.attention.key_length (the head size)", 0, 0);
    if (!kl) {
        if (hp->n_embd % hp->n_head) return why(w, BPL_E_UNSUPPORTED, "no head size (attention.key_length) and the width is not a multiple of the heads", 0, 0);
        kl = hp->n_embd / hp->n_head;
    }
    hp->head_dim = kl;
    if (vl && vl != hp->head_dim) return why(w, BPL_E_UNSUPPORTED, "attention.value_length differs from attention.key_length", 0, 0);
    if (rd && rd != hp->head_dim) return why(w, BPL_E_UNSUPPORTED, "rope.dimension_count differs from the head size (partial RoPE)", 0, 0);
    if (hp->head_dim % 2 || hp->head_dim > 1024) return why(w, BPL_E_UNSUPPORTED, "head size is odd or above 1024", 0, 0);
    if ((uint64_t) hp->n_head * hp->head_dim > 65536) return why(w, BPL_E_GGUF, "heads x head size above 65536", 0, 0);
    if (!(hp->eps > 0.0f && hp->eps < 1.0f) || !(hp->rope_base > 1.0f && hp->rope_base < 1e12f)) return why(w, BPL_E_GGUF, "RMSNorm epsilon or RoPE base out of range", 0, 0);
    const u8 *st; u64 sn;
    char sk[64] = ""; scat(sk, sizeof sk, arch_name(ar)); scat(sk, sizeof sk, ".rope.scaling.type");
    if (!bpl_gguf_get_str(g, sk, &st, &sn) && !streq(st, sn, "none"))
        return why(w, BPL_E_UNSUPPORTED, "RoPE scaling (", sk, ") is not implemented");
    if (bpl_gguf_find_tensor(g, "rope_freqs.weight") >= 0)
        return why(w, BPL_E_UNSUPPORTED, "RoPE frequency factors (rope_freqs.weight, as in Llama 3) are not implemented", 0, 0);
    return BPL_OK;
}

// One weight: find it, check type and shape. rows == 0 means a 1-D F32 vector of K values.
static int check_weight(const bpl_gguf *g, const char *name, u32 K, u32 rows, wt *out, const char **w) {
    i64 i = bpl_gguf_find_tensor(g, name);
    if (i < 0) return why(w, BPL_E_UNSUPPORTED, "missing tensor ", name, 0);
    const bpl_gguf_tensor *t = &g->t[i];
    if (rows == 0) {
        if (t->type != BPL_GGML_F32) return why(w, BPL_E_UNSUPPORTED, "tensor ", name, " is not F32");
        if (t->n_dims != 1 || t->ne[0] != K) return why(w, BPL_E_GGUF, "tensor ", name, " has the wrong shape");
    } else {
        if (t->type != BPL_GGML_Q8_0 && t->type != K_Q4K && t->type != K_Q5K && t->type != K_Q6K)
            return why(w, BPL_E_UNSUPPORTED, "tensor ", name, " is not Q8_0, Q4_K, Q5_K or Q6_K (the weight types this build supports)");
        if (t->n_dims != 2 || t->ne[0] != K || t->ne[1] != rows) return why(w, BPL_E_GGUF, "tensor ", name, " has the wrong shape");
        const u32 kind = t->type == BPL_GGML_Q8_0 ? K_Q8 : t->type;
        if (!kind_bytes(kind, rows, K) || kind_bytes(kind, rows, K) != t->bytes)
            return why(w, BPL_E_UNSUPPORTED, "tensor ", name, " is too large or its row length is not a multiple of its block size");
    }
    if (out) {
        out->off = t->offset; out->bytes = t->bytes; out->done = 0;
        out->kind = rows ? (t->type == BPL_GGML_Q8_0 ? K_Q8 : t->type) : K_F32; out->rows = rows ? rows : 1; out->K = K;
        out->name[0] = 0; scat(out->name, 64, name);
    }
    return BPL_OK;
}

static const char *const BIAS[] = {"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"};

// Fill ws[0 .. n_w) (or only count when ws is NULL) and check every weight.
static int collect(const bpl_gguf *g, const bpl_dense_hparams *hp, wt *ws, u32 *n_w, const char **w) {
    char nm[64];
    u32 D = hp->n_embd, Q = hp->n_head * hp->head_dim, KV = hp->n_head_kv * hp->head_dim, F = hp->n_ff, HD = hp->head_dim;
    i64 e = bpl_gguf_find_tensor(g, "token_embd.weight");
    if (e < 0) return why(w, BPL_E_UNSUPPORTED, "missing tensor token_embd.weight", 0, 0);
    if (g->t[e].n_dims != 2 || g->t[e].ne[0] != D || g->t[e].ne[1] > 0x7FFFFFFFull) return why(w, BPL_E_GGUF, "token_embd.weight has the wrong shape", 0, 0);
    u32 V = (u32) g->t[e].ne[1];
    int rc; u32 n = 0;
    if ((rc = check_weight(g, "token_embd.weight", D, V, ws ? &ws[n] : 0, w))) return rc;
    n++;
    if ((rc = check_weight(g, "output_norm.weight", D, 0, ws ? &ws[n] : 0, w))) return rc;
    n++;
    const u32 shape[PER_LAYER][2] = {{D, 0}, {D, Q}, {D, KV}, {D, KV}, {HD, 0}, {HD, 0}, {Q, D}, {D, 0}, {D, F}, {D, F}, {F, D}};
    for (u32 il = 0; il < hp->n_layer; il++) {
        for (u32 j = 0; j < PER_LAYER; j++) {
            wname(nm, (int) il, LNAME[j]);
            if (!hp->qk_norm && (j == L_Q_NORM || j == L_K_NORM)) {      // Llama: no QK-Norm, and none accepted
                if (bpl_gguf_find_tensor(g, nm) >= 0) return why(w, BPL_E_UNSUPPORTED, "tensor ", nm, " (QK-Norm) is not part of this Llama runtime");
                continue;
            }
            if ((rc = check_weight(g, nm, shape[j][0], shape[j][1], ws ? &ws[n] : 0, w))) return rc;
            n++;
        }
        for (u32 b = 0; b < 4; b++) {
            char bn[64] = "blk."; sutoa(bn, 64, il); scat(bn, 64, "."); scat(bn, 64, BIAS[b]);
            if (bpl_gguf_find_tensor(g, bn) >= 0) return why(w, BPL_E_UNSUPPORTED, "tensor ", bn, " (attention bias) is not implemented");
        }
    }
    int tied = bpl_gguf_find_tensor(g, "output.weight") < 0;
    if (!tied) {
        if ((rc = check_weight(g, "output.weight", D, V, ws ? &ws[n] : 0, w))) return rc;
        n++;
    }
    *n_w = n;
    return BPL_OK;
}

typedef struct { u64 w, desc, data, kc, vc, act, stage, total; u64 act_x, act_xin, act_xn, act_q, act_k, act_v, act_att, act_g, act_u, act_o, act_xs, act_sc, act_rc, act_rs, act_logit, act_xq, act_xd, act_bs; } lay;

#define LAYOUT_LIMIT (1ull << 40)   // every size and offset stays below 1 TiB, far below 2^64

// a * b, or LAYOUT_LIMIT when it would reach it (the plan is then refused)
static u64 mul_lim(u64 a, u64 b) { return (a && b > LAYOUT_LIMIT / a) ? LAYOUT_LIMIT : a * b; }

static int make_layout(const bpl_dense_hparams *hp, const bpl_dense_opts *o, const wt *ws, u32 n_w, lay *L, u64 *data_bytes) {
    u64 p = up(sizeof(struct bpl_dense), 64);
    L->w = p; p = up(p + (u64) n_w * sizeof(wt), 64);
    L->desc = p; p = up(p + (u64) n_w * sizeof(bpl_tensor), 64);
    L->data = p;
    u64 db = 0;
    for (u32 i = 0; i < n_w; i++) db += up(kind_bytes(ws[i].kind, ws[i].rows, ws[i].K), 64);
    *data_bytes = db;
    p = up(p + db, 64);
    u64 kvdim = (u64) hp->n_head_kv * hp->head_dim, es = o->kv_f16 ? 2 : 4;
    u64 kvb = mul_lim(mul_lim(mul_lim(hp->n_layer, o->n_ctx), kvdim), es);
    L->kc = p; p = up(p + kvb, 64);
    L->vc = p; p = up(p + kvb, 64);
    u64 B = o->n_batch, D = hp->n_embd, Q = (u64) hp->n_head * hp->head_dim, F = hp->n_ff;
    u64 maxk = D > Q ? D : Q; if (F > maxk) maxk = F;
    L->act = p;
    L->act_x = p; p = up(p + 4 * B * D, 64);
    L->act_xin = p; p = up(p + 4 * B * D, 64);
    L->act_xn = p; p = up(p + 4 * B * D, 64);
    L->act_q = p; p = up(p + 4 * B * Q, 64);
    L->act_k = p; p = up(p + 4 * B * kvdim, 64);
    L->act_v = p; p = up(p + 4 * B * kvdim, 64);
    L->act_att = p; p = up(p + 4 * B * Q, 64);
    L->act_g = p; p = up(p + 4 * B * F, 64);
    L->act_u = p; p = up(p + 4 * B * F, 64);
    L->act_o = p; p = up(p + 4 * B * D, 64);
    L->act_xs = p; p = up(p + 4 * B * (maxk / 32), 64);
    L->act_sc = p; p = up(p + 4 * (u64) BPL_POOL_MAX_THREADS * o->n_ctx, 64);       // attention scores, per thread
    L->act_rc = p; p = up(p + 4 * B * (hp->head_dim / 2), 64);
    L->act_rs = p; p = up(p + 4 * B * (hp->head_dim / 2), 64);
    L->act_logit = p; p = up(p + 4 * (u64) hp->n_vocab, 64);
    L->act_xq = p; p = up(p + B * maxk, 64);                    // every batch row's quantised activations
    L->act_xd = p; p = up(p + 4 * B * (maxk / 256 + 1), 64);
    L->act_bs = p; p = up(p + 2 * B * (maxk / 16 + 1), 64);
    L->stage = p; p = up(p + STAGE_BYTES, 64);
    L->total = p;
    return p < LAYOUT_LIMIT && db < LAYOUT_LIMIT && kvb < LAYOUT_LIMIT ? BPL_OK : BPL_E_RANGE;
}

static int check_opts(const bpl_dense_opts *o, const char **w) {
    if (!o || !o->n_ctx || !o->n_batch || o->n_batch > 4096 || o->n_ctx > (1u << 20) || o->kv_f16 > 1 || o->policy > BPL_Q8_GGML_ARM)
        return why(w, BPL_E_RANGE, "options out of range (n_ctx 1..2^20, n_batch 1..4096, kv_f16 0/1, policy 0..2)", 0, 0);
    return BPL_OK;
}

// Weight records while planning (up to 128 layers); create copies them into the model memory.
static wt g_plan_ws[2 + PER_LAYER * 128 + 1];

int bpl_dense_plan(const bpl_gguf *g, const bpl_dense_opts *o, uint64_t *bytes, const char **w) {
    bpl_dense_hparams hp = {0};
    int rc;
    if ((rc = check_opts(o, w)) || (rc = read_hparams(g, &hp, w))) return rc;
    if (hp.n_layer > 128) return why(w, BPL_E_UNSUPPORTED, "more than 128 layers", 0, 0);
    u32 n_w;
    if ((rc = collect(g, &hp, g_plan_ws, &n_w, w))) return rc;
    hp.n_vocab = g_plan_ws[0].rows;
    if (o->n_ctx > hp.n_ctx_train) return why(w, BPL_E_RANGE, "the context is longer than the model's trained context (", arch_name(hp.arch), ".context_length)");
    lay L; u64 db;
    if (make_layout(&hp, o, g_plan_ws, n_w, &L, &db)) return why(w, BPL_E_RANGE, "the model and context need more than 1 TiB of memory", 0, 0);
    *bytes = L.total;
    return BPL_OK;
}

int bpl_dense_create(void *mem, uint64_t bytes, const bpl_gguf *g, const bpl_dense_opts *o, bpl_dense **out, const char **w) {
    u64 need;
    int rc = bpl_dense_plan(g, o, &need, w);
    if (rc) return rc;
    if (!mem || ((uintptr_t) mem & 63) || bytes < need) return why(w, BPL_E_SCRATCH, "model memory too small or not 64-byte aligned", 0, 0);
    u8 *b = (u8 *) mem;
    bpl_dense *m = (bpl_dense *) b;
    bpl_dense_hparams hp = {0};
    read_hparams(g, &hp, w);
    u32 n_w;
    collect(g, &hp, g_plan_ws, &n_w, w);
    hp.n_vocab = g_plan_ws[0].rows;
    hp.tied = bpl_gguf_find_tensor(g, "output.weight") < 0;
    lay L; u64 db;
    make_layout(&hp, o, g_plan_ws, n_w, &L, &db);
    for (u64 i = 0; i < L.act; i++) b[i] = 0;            // header, records, descriptors, weights, cache
    m->magic = DENSE_MAGIC; m->n_w = n_w; m->hp = hp; m->o = *o;
    m->per_layer = hp.qk_norm ? PER_LAYER : PER_LAYER - 2;
    m->w = (wt *) (b + L.w);
    copy_bytes(m->w, g_plan_ws, (u64) n_w * sizeof(wt));
    u64 p = L.data;
    for (u32 i = 0; i < n_w; i++) {
        wt *x = &m->w[i];
        x->dst = b + p;
        if (x->kind != K_F32) {
            x->t = (bpl_tensor *) (b + L.desc + (u64) i * sizeof(bpl_tensor));
            u32 nb = kind_bytes(x->kind, x->rows, x->K);
            int r = x->kind == K_Q8 ? bpl_tensor_init_q8_0(x->t, x->dst, nb, x->rows, x->K, BPL_LAYOUT_GGUF)
                                    : bpl_tensor_init_k(x->t, x->dst, nb, x->rows, x->K, x->kind);
            if (r) {                                       // retire the tensors already registered
                for (u32 j = 0; j < i; j++) if (m->w[j].kind != K_F32) bpl_tensor_invalidate(m->w[j].t);
                m->magic = 0;
                return why(w, r, "cannot create tensor ", x->name, " (is the model memory inside the arena?)");
            }
            p += up(nb, 64);
        } else {
            p += up(4ull * x->K, 64);
        }
    }
    m->kc = b + L.kc; m->vc = b + L.vc;
    m->x = (float *) (b + L.act_x); m->xin = (float *) (b + L.act_xin); m->xn = (float *) (b + L.act_xn);
    m->q = (float *) (b + L.act_q); m->k = (float *) (b + L.act_k); m->v = (float *) (b + L.act_v);
    m->att = (float *) (b + L.act_att); m->g = (float *) (b + L.act_g); m->u = (float *) (b + L.act_u);
    m->o_ = (float *) (b + L.act_o); m->xs = (float *) (b + L.act_xs); m->sc = (float *) (b + L.act_sc);
    m->rc = (float *) (b + L.act_rc); m->rs = (float *) (b + L.act_rs); m->logit = (float *) (b + L.act_logit);
    m->xq = (int8_t *) (b + L.act_xq);
    m->xd = (float *) (b + L.act_xd); m->bs = (int16_t *) (b + L.act_bs);
    m->stage = b + L.stage; m->stage_bytes = STAGE_BYTES;
    m->base = b; m->total = L.total;
    *out = m;
    return BPL_OK;
}

static int model_ok(const bpl_dense *m) { return m && ((uintptr_t) m & 63) == 0 && m->magic == DENSE_MAGIC && m->w && m->n_w; }

const bpl_dense_hparams *bpl_dense_hp(const bpl_dense *m) { return model_ok(m) ? &m->hp : 0; }

void bpl_dense_destroy(bpl_dense *m) {
    if (!model_ok(m)) return;
    for (u32 i = 0; i < m->n_w; i++)
        if (m->w[i].kind != K_F32) bpl_tensor_invalidate(m->w[i].t);
    m->magic = 0;
}
uint32_t bpl_dense_n_weights(const bpl_dense *m) { return model_ok(m) ? m->n_w : 0; }
uint8_t *bpl_dense_stage(bpl_dense *m, uint32_t *bytes) {
    if (!model_ok(m)) { *bytes = 0; return 0; }
    *bytes = m->stage_bytes;
    return m->stage;
}

int bpl_dense_weight(const bpl_dense *m, uint32_t i, uint64_t *offset, uint64_t *bytes, const char **name) {
    if (!model_ok(m)) return BPL_E_STATE;
    if (i >= m->n_w) return BPL_E_RANGE;
    *offset = m->w[i].off; *bytes = m->w[i].bytes;
    if (name) *name = m->w[i].name;
    return BPL_OK;
}

static int finite_f32(float v) { union { float f; u32 u; } x = {v}; return ((x.u >> 23) & 0xFF) != 0xFF; }

// Any ingest error marks the whole model failed: it can never become ready (a new model must be created).
static int fail(bpl_dense *m, int rc) { m->failed = 1; return rc; }

int bpl_dense_ingest(bpl_dense *m, uint32_t i, uint32_t n) {
    if (!model_ok(m) || m->failed) return BPL_E_STATE;
    if (i >= m->n_w) return BPL_E_RANGE;
    wt *x = &m->w[i];
    if (n > m->stage_bytes || n > x->bytes - x->done) return fail(m, BPL_E_OVERRUN);
    if (m->n_carry && m->carry_w != i) return fail(m, BPL_E_STATE);      // finish one matrix before the next
    const u8 *src = m->stage;
    if (x->kind == K_F32) {
        copy_bytes(x->dst + x->done, src, n);
        x->done += n;
        if (x->done == x->bytes)
            for (u32 k = 0; k < x->K; k++) if (!finite_f32(((float *) x->dst)[k])) return fail(m, BPL_E_NONFINITE_INPUT);
        return BPL_OK;
    }
    const u32 bb = kind_block(x->kind);
    u32 left = n;
    if (m->n_carry) {
        u32 take = bb - m->n_carry < left ? bb - m->n_carry : left;
        copy_bytes(m->carry + m->n_carry, src, take);
        m->n_carry += take; src += take; left -= take;
        if (m->n_carry == bb) {
            m->n_carry = 0;
            int rc = x->kind == K_Q8 ? bpl_tensor_ingest_q8_0(x->t, m->carry, bb) : bpl_tensor_ingest_k(x->t, m->carry, bb);
            if (rc) return fail(m, rc);
        }
    }
    u32 whole = left / bb * bb;
    if (whole) {
        int rc = x->kind == K_Q8 ? bpl_tensor_ingest_q8_0(x->t, src, whole) : bpl_tensor_ingest_k(x->t, src, whole);
        if (rc) return fail(m, rc);
        src += whole; left -= whole;
    }
    if (left) { copy_bytes(m->carry, src, left); m->n_carry = left; m->carry_w = i; }
    x->done += n;
    return BPL_OK;
}

int bpl_dense_ready(const bpl_dense *m) {
    if (!model_ok(m) || m->failed) return 0;
    for (u32 i = 0; i < m->n_w; i++) {
        if (m->w[i].done != m->w[i].bytes) return 0;
        if (m->w[i].kind != K_F32 && bpl_tensor_state(m->w[i].t) != BPL_T_READY) return 0;
    }
    return m->n_carry == 0;
}

// ---------------------------------------------------------------- operations

// Weight j (an L_ index) of layer il. Without QK-Norm the two norm slots are absent, so the later weights of
// each layer sit two places earlier; L_Q_NORM and L_K_NORM are only asked for when the model has them.
static wt *W(bpl_dense *m, u32 il, u32 j) {
    const u32 k = m->hp.qk_norm || j < L_Q_NORM ? j : j - 2;
    return &m->w[2 + il * m->per_layer + k];
}
static wt *head(bpl_dense *m) { return m->hp.tied ? &m->w[0] : &m->w[m->n_w - 1]; }

// ggml rms_norm (+ fused mul): sum of float squares in double, mean = (float)(sum / n),
// scale = 1.0f / sqrtf(mean + eps), y = x * scale * w
static void rmsnorm(const float *x, const float *w, float *y, u32 n, float eps) {
    double sum = 0.0;
    for (u32 i = 0; i < n; i++) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / n);
    const float scale = 1.0f / bpl_sqrtf(mean + eps);
    for (u32 i = 0; i < n; i++) y[i] = x[i] * scale * w[i];
}

// out (rows x w->rows) = in (rows x w->K) times the weight. The activations are quantised as ggml does
// for the weight's type (Q8_0 for Q8_0 weights, Q8_K for k-quants), every row once, on this thread; then
// the weight's rows are shared out among the pool's threads, each computing its rows for every activation
// row. Each output is computed by one thread with the same code, so any number of threads gives the
// same bits.
typedef struct { bpl_dense *m; wt *w; u32 rows; float *out; } mm_job;

static int mm_task(void *c, u32 i0, u32 i1, u32 tid) {
    (void) tid;
    const mm_job *j = (const mm_job *) c;
    const wt *w = j->w;
    const u32 K = w->K;
    for (u32 r = 0; r < j->rows; r++) {
        float *o = j->out + (u64) r * w->rows;
        int8_t *xq = j->m->xq + (u64) r * K;
        int rc = w->kind == K_Q8 ? bpl_matmul_q8_0(w->t, xq, j->m->xs + (u64) r * (K / 32), o, i0, i1)
                                 : bpl_matmul_k(w->t, xq, j->m->xd + (u64) r * (K / 256), j->m->bs + (u64) r * (K / 16), o, i0, i1);
        if (rc) return rc;
    }
    return BPL_OK;
}

static int matmul(bpl_dense *m, wt *w, const float *in, u32 rows, float *out) {
    const u32 K = w->K;
    for (u32 r = 0; r < rows; r++) {
        const float *x = in + (u64) r * K;
        int8_t *xq = m->xq + (u64) r * K;
        int rc = w->kind == K_Q8 ? bpl_quantize_x_q8_0(x, K, xq, m->xs + (u64) r * (K / 32), m->o.policy)
                                 : bpl_quantize_x_q8_k(x, K, xq, m->xd + (u64) r * (K / 256), m->bs + (u64) r * (K / 16));
        if (rc) return rc;
    }
    // chunks of 16 rows or more, about eight per thread, so faster cores take more of them
    const u32 T = bpl_pool_threads();
    u32 grain = w->rows / (T * 8);
    grain = grain < 16 ? 16 : (grain + 15) / 16 * 16;
    mm_job j = {m, w, rows, out};
    return bpl_pool_run(mm_task, &j, w->rows, grain);
}

static void rope_tables(bpl_dense *m, u32 pos0, u32 n) {
    const u32 half = m->hp.head_dim / 2;
    const float theta_scale = bpl_powf_pos(m->hp.rope_base, -2.0f / (float) m->hp.head_dim);
    for (u32 r = 0; r < n; r++) {
        float theta = (float) (pos0 + r);
        for (u32 i = 0; i < half; i++) {
            double s, c;
            bpl_sincos_d((double) theta, &s, &c);
            m->rc[r * half + i] = (float) c;
            m->rs[r * half + i] = (float) s;
            theta *= theta_scale;
        }
    }
}

// Rotation of each head of row r, by the angle of frequency i: NEOX (Qwen3) rotates the pairs
// (i, i + head_dim / 2), NORM (Llama) the adjacent pairs (2i, 2i + 1).
static void rope_row(const bpl_dense *m, float *x, u32 heads, u32 r) {
    const u32 HD = m->hp.head_dim, half = HD / 2, a = m->hp.rope_norm ? 1 : half, st = m->hp.rope_norm ? 2 : 1;
    const float *c = m->rc + r * half, *s = m->rs + r * half;
    for (u32 h = 0; h < heads; h++) {
        float *v = x + h * HD;
        for (u32 i = 0; i < half; i++) {
            float *p0 = v + i * st, *p1 = p0 + a;
            const float x0 = *p0, x1 = *p1;
            *p0 = x0 * c[i] - x1 * s[i];
            *p1 = x0 * s[i] + x1 * c[i];
        }
    }
}

static float kv_get(const bpl_dense *m, const u8 *base, u64 idx) {
    return m->o.kv_f16 ? bpl_fp16_to_f32(((const uint16_t *) base)[idx]) : ((const float *) base)[idx];
}
static void kv_put(const bpl_dense *m, u8 *base, u64 idx, float v) {
    if (m->o.kv_f16) ((uint16_t *) base)[idx] = bpl_f32_to_fp16(v); else ((float *) base)[idx] = v;
}

// Attention of heads [h0, h1) for rows 0..n at positions pos0.., on the queries in m->q and the KV cache
// rows already written; each thread keeps its scores in its own part of m->sc.
typedef struct { bpl_dense *m; const u8 *kc, *vc; u32 n, pos0; } attn_job;

static int attn_task(void *c, u32 h0, u32 h1, u32 tid) {
    const attn_job *jb = (const attn_job *) c;
    const bpl_dense *m = jb->m;
    const u32 HD = m->hp.head_dim, NH = m->hp.n_head, NKV = m->hp.n_head_kv, grp = NH / NKV;
    const u32 Q = NH * HD, KVD = NKV * HD;
    float *sc = m->sc + (u64) tid * m->o.n_ctx;
    const float scale = 1.0f / bpl_sqrtf((float) HD);
    for (u32 r = 0; r < jb->n; r++) {
        const u32 p = jb->pos0 + r;
        const float *qr = m->q + (u64) r * Q;
        float *ar = m->att + (u64) r * Q;
        for (u32 h = h0; h < h1; h++) {
            const float *qh = qr + h * HD;
            const u32 kvh = h / grp;
            float mx = -1.0f / 0.0f;
            for (u32 j = 0; j <= p; j++) {                 // kq = K . q, then softmax(kq * scale)
                float s = 0.0f;
                const u64 kb = (u64) j * KVD + (u64) kvh * HD;
                for (u32 d = 0; d < HD; d++) s += kv_get(m, jb->kc, kb + d) * qh[d];
                s = s * scale;
                sc[j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (u32 j = 0; j <= p; j++) { float e = bpl_expf(sc[j] - mx); sc[j] = e; sum += (double) e; }
            const float inv = (float) (1.0 / sum);
            for (u32 j = 0; j <= p; j++) sc[j] *= inv;
            float *oh = ar + h * HD;
            for (u32 d = 0; d < HD; d++) {
                float acc = 0.0f;
                for (u32 j = 0; j <= p; j++) acc += kv_get(m, jb->vc, (u64) j * KVD + (u64) kvh * HD + d) * sc[j];
                oh[d] = acc;
            }
        }
    }
    return BPL_OK;
}

// Attention sub-layer on rows x[0..n) at positions pos0..: leaves the output projection's input in
// m->att and the contribution in out.
static int attn_block(bpl_dense *m, u32 il, const float *x, u32 n, u32 pos0, float *out) {
    const bpl_dense_hparams *hp = &m->hp;
    const u32 D = hp->n_embd, HD = hp->head_dim, NH = hp->n_head, NKV = hp->n_head_kv;
    const u32 Q = NH * HD, KVD = NKV * HD;
    if ((u64) pos0 + n > m->o.n_ctx || n == 0 || n > m->o.n_batch) return BPL_E_RANGE;
    const float *wn = (const float *) W(m, il, L_ATTN_NORM)->dst;
    for (u32 r = 0; r < n; r++) rmsnorm(x + (u64) r * D, wn, m->xn + (u64) r * D, D, hp->eps);
    int rc;
    if ((rc = matmul(m, W(m, il, L_Q), m->xn, n, m->q)) || (rc = matmul(m, W(m, il, L_K), m->xn, n, m->k)) ||
        (rc = matmul(m, W(m, il, L_V), m->xn, n, m->v)))
        return rc;
    const float *qn = hp->qk_norm ? (const float *) W(m, il, L_Q_NORM)->dst : 0;
    const float *kn = hp->qk_norm ? (const float *) W(m, il, L_K_NORM)->dst : 0;
    rope_tables(m, pos0, n);
    u8 *kc = m->kc + (u64) il * m->o.n_ctx * KVD * (m->o.kv_f16 ? 2 : 4);
    u8 *vc = m->vc + (u64) il * m->o.n_ctx * KVD * (m->o.kv_f16 ? 2 : 4);
    for (u32 r = 0; r < n; r++) {
        float *qr = m->q + (u64) r * Q, *kr = m->k + (u64) r * KVD, *vr = m->v + (u64) r * KVD;
        if (hp->qk_norm) {
            for (u32 h = 0; h < NH; h++) rmsnorm(qr + h * HD, qn, qr + h * HD, HD, hp->eps);
            for (u32 h = 0; h < NKV; h++) rmsnorm(kr + h * HD, kn, kr + h * HD, HD, hp->eps);
        }
        rope_row(m, qr, NH, r);
        rope_row(m, kr, NKV, r);
        u64 base = (u64) (pos0 + r) * KVD;
        for (u32 d = 0; d < KVD; d++) { kv_put(m, kc, base + d, kr[d]); kv_put(m, vc, base + d, vr[d]); }
    }
    attn_job j = {m, kc, vc, n, pos0};
    int rc2 = bpl_pool_run(attn_task, &j, NH, 1);           // the heads are shared out among the threads
    if (rc2) return rc2;
    return matmul(m, W(m, il, L_O), m->att, n, out);
}

// FFN sub-layer: leaves silu(gate) * up in m->g and the contribution in out.
static int ffn_block(bpl_dense *m, u32 il, const float *x, u32 n, float *out) {
    const u32 D = m->hp.n_embd, F = m->hp.n_ff;
    if (n > m->o.n_batch) return BPL_E_RANGE;
    const float *wn = (const float *) W(m, il, L_FFN_NORM)->dst;
    for (u32 r = 0; r < n; r++) rmsnorm(x + (u64) r * D, wn, m->xn + (u64) r * D, D, m->hp.eps);
    int rc;
    if ((rc = matmul(m, W(m, il, L_GATE), m->xn, n, m->g)) || (rc = matmul(m, W(m, il, L_UP), m->xn, n, m->u))) return rc;
    for (u64 i = 0; i < (u64) n * F; i++) {
        const float gv = m->g[i];
        m->g[i] = gv / (1.0f + bpl_expf(-gv)) * m->u[i];
    }
    return matmul(m, W(m, il, L_DOWN), m->g, n, out);
}

static int embed_rows(bpl_dense *m, const int32_t *tok, u32 n, float *out) {
    const wt *e = &m->w[0];
    const u32 D = m->hp.n_embd, nb = D / 32;
    for (u32 r = 0; r < n; r++) {
        if (tok[r] < 0 || (u32) tok[r] >= m->hp.n_vocab) return BPL_E_RANGE;
        if (e->kind != K_Q8) {               // through m->xq-free scratch inside the model memory, then copied
            int rc = bpl_dequant_row_k(e->t, (u32) tok[r], m->o_);
            if (rc) return rc;
            copy_bytes(out + (u64) r * D, m->o_, 4ull * D);
            continue;
        }
        const u8 *row = e->dst + (u64) tok[r] * nb * 34;
        for (u32 b = 0; b < nb; b++) {
            const float d = bpl_fp16_to_f32((uint16_t) (row[b * 34] | (row[b * 34 + 1] << 8)));
            for (u32 j = 0; j < 32; j++) out[(u64) r * D + b * 32 + j] = (float) (int8_t) row[b * 34 + 2 + j] * d;
        }
    }
    return BPL_OK;
}

static int head_row(bpl_dense *m, const float *xn_row, float *logits) {
    wt *h = head(m);
    int rc = matmul(m, h, xn_row, 1, m->logit);
    if (rc) return rc;
    copy_bytes(logits, m->logit, 4ull * h->rows);
    return BPL_OK;
}

static int usable(const bpl_dense *m) { return bpl_dense_ready(m); }

int bpl_dense_eval(bpl_dense *m, const int32_t *tokens, uint32_t n, uint32_t pos0, float *logits, int all_rows) {
    if (!usable(m)) return BPL_E_STATE;
    if (n == 0 || (u64) pos0 + n > m->o.n_ctx) return BPL_E_RANGE;
    const u32 D = m->hp.n_embd, V = m->hp.n_vocab;
    for (u32 c0 = 0; c0 < n; c0 += m->o.n_batch) {
        const u32 nb = n - c0 < m->o.n_batch ? n - c0 : m->o.n_batch;
        int rc = embed_rows(m, tokens + c0, nb, m->x);
        if (rc) return rc;
        for (u32 il = 0; il < m->hp.n_layer; il++) {
            if ((rc = attn_block(m, il, m->x, nb, pos0 + c0, m->o_))) return rc;
            for (u64 i = 0; i < (u64) nb * D; i++) m->x[i] = m->x[i] + m->o_[i];
            if ((rc = ffn_block(m, il, m->x, nb, m->o_))) return rc;
            for (u64 i = 0; i < (u64) nb * D; i++) m->x[i] = m->x[i] + m->o_[i];
        }
        if (!logits) continue;
        const float *on = (const float *) m->w[1].dst;
        for (u32 r = 0; r < nb; r++) {
            const int last = c0 + r == n - 1;
            if (!all_rows && !last) continue;
            rmsnorm(m->x + (u64) r * D, on, m->xn, D, m->hp.eps);
            if ((rc = head_row(m, m->xn, logits + (all_rows ? (u64) (c0 + r) * V : 0)))) return rc;
        }
    }
    return BPL_OK;
}

int32_t bpl_argmax(const float *x, uint32_t n) {
    u32 best = 0;
    for (u32 i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return (int32_t) best;
}

// ---------------------------------------------------------------- sub-layer entry points

// Caller buffers of the sub-layer functions: present, and outside the model's own memory (weights, KV
// cache, activations), so a wrong pointer can never overwrite the model. Row counts are bounded by
// n_batch where the internal activation buffers are used; their sizes are the caller's contract.
static int buf_ok(const bpl_dense *m, const void *p, u64 bytes) {
    const uintptr_t a = (uintptr_t) p, b0 = (uintptr_t) m->base;
    return p && a + bytes >= a && (a + bytes <= b0 || a >= b0 + m->total);
}

int bpl_dense_embed(bpl_dense *m, const int32_t *tokens, uint32_t n, float *out) {
    if (!usable(m)) return BPL_E_STATE;
    if (n == 0 || n > (1u << 20)) return BPL_E_RANGE;
    if (!buf_ok(m, tokens, 4ull * n) || !buf_ok(m, out, 4ull * n * m->hp.n_embd)) return BPL_E_BOUNDS;
    return embed_rows(m, tokens, n, out);
}

int bpl_dense_attention(bpl_dense *m, uint32_t il, const float *x, uint32_t n, uint32_t pos0, float *core, float *out) {
    if (!usable(m)) return BPL_E_STATE;
    if (il >= m->hp.n_layer || n == 0 || n > m->o.n_batch || (u64) pos0 + n > m->o.n_ctx) return BPL_E_RANGE;
    const u32 D = m->hp.n_embd, Q = m->hp.n_head * m->hp.head_dim;
    if (!buf_ok(m, x, 4ull * n * D) || !buf_ok(m, out, 4ull * n * D) || (core && !buf_ok(m, core, 4ull * n * Q))) return BPL_E_BOUNDS;
    copy_bytes(m->xin, x, 4ull * n * D);
    int rc = attn_block(m, il, m->xin, n, pos0, m->o_);
    if (rc) return rc;
    if (core) copy_bytes(core, m->att, 4ull * n * Q);
    copy_bytes(out, m->o_, 4ull * n * D);
    return BPL_OK;
}

int bpl_dense_ffn(bpl_dense *m, uint32_t il, const float *x, uint32_t n, float *core, float *out) {
    if (!usable(m)) return BPL_E_STATE;
    if (il >= m->hp.n_layer || n == 0 || n > m->o.n_batch) return BPL_E_RANGE;
    const u32 D = m->hp.n_embd;
    if (!buf_ok(m, x, 4ull * n * D) || !buf_ok(m, out, 4ull * n * D) || (core && !buf_ok(m, core, 4ull * n * m->hp.n_ff))) return BPL_E_BOUNDS;
    copy_bytes(m->xin, x, 4ull * n * D);
    int rc = ffn_block(m, il, m->xin, n, m->o_);
    if (rc) return rc;
    if (core) copy_bytes(core, m->g, 4ull * n * m->hp.n_ff);
    copy_bytes(out, m->o_, 4ull * n * D);
    return BPL_OK;
}

int bpl_dense_project(bpl_dense *m, uint32_t il, int which, const float *in, uint32_t n, float *out) {
    if (!usable(m)) return BPL_E_STATE;
    if (il >= m->hp.n_layer || n == 0 || n > m->o.n_batch || (which != 0 && which != 1)) return BPL_E_RANGE;
    wt *w = W(m, il, which ? L_DOWN : L_O);
    if (!buf_ok(m, in, 4ull * n * w->K) || !buf_ok(m, out, 4ull * n * m->hp.n_embd)) return BPL_E_BOUNDS;
    float *buf = which ? m->g : m->att;
    copy_bytes(buf, in, 4ull * n * w->K);
    int rc = matmul(m, w, buf, n, m->o_);
    if (rc) return rc;
    copy_bytes(out, m->o_, 4ull * n * m->hp.n_embd);
    return BPL_OK;
}

int bpl_dense_final_norm(bpl_dense *m, const float *x, uint32_t n, float *out) {
    if (!usable(m)) return BPL_E_STATE;
    const u32 D = m->hp.n_embd;
    if (n == 0 || n > (1u << 20)) return BPL_E_RANGE;
    if (!buf_ok(m, x, 4ull * n * D) || !buf_ok(m, out, 4ull * n * D)) return BPL_E_BOUNDS;
    for (u32 r = 0; r < n; r++) rmsnorm(x + (u64) r * D, (const float *) m->w[1].dst, out + (u64) r * D, D, m->hp.eps);
    return BPL_OK;
}

int bpl_dense_lm_head(bpl_dense *m, const float *xn, uint32_t n, float *logits) {
    if (!usable(m)) return BPL_E_STATE;
    const u32 D = m->hp.n_embd;
    if (n == 0 || n > (1u << 20)) return BPL_E_RANGE;
    if (!buf_ok(m, xn, 4ull * n * D) || !buf_ok(m, logits, 4ull * n * m->hp.n_vocab)) return BPL_E_BOUNDS;
    for (u32 r = 0; r < n; r++) {
        copy_bytes(m->xn, xn + (u64) r * D, 4ull * D);
        int rc = head_row(m, m->xn, logits + (u64) r * m->hp.n_vocab);
        if (rc) return rc;
    }
    return BPL_OK;
}
