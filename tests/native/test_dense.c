// test_dense.c - the Qwen3 runtime against llama.cpp's reference data (reference/<model id>/).
//   test_dense check    MODEL.gguf      exit 0 if the runtime supports the model, else 3 and the reason
//   test_dense robust   TINY.gguf       hostile metadata, a context above the trained one, a non-finite
//                                       weight or block scale, stale and invalid handles: all refused safely
//   test_dense layers   MODEL.gguf LAYERS.bin BATCH.bin POLICY
//       every sub-layer of the engine on llama.cpp's own input to it (layer-local), as
//       tools/reference/dense_layers.py does for the float64 reference; exit 1 outside the bounds
//   test_dense generate MODEL.gguf REF.bin POLICY KV(f32|f16) PREFILL(batch|single) OUT.json
//       teacher-forced logits on every row llama.cpp recorded, and free-running greedy decoding;
//       metrics written to OUT.json (gates in tools/reference/check_generate.py)
// POLICY: ggml_ref | x86 | arm (from the reference run's summary.json).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../engine/gguf/gguf.h"
#include "../../engine/kernels/q8_0.h"
#include "../../engine/kernels/status.h"
#include "../../engine/runtime/dense.h"

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static void die(const char *a, const char *b) { fprintf(stderr, "%s%s\n", a, b ? b : ""); exit(2); }
static void *amalloc(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, n ? n : 64)) die("out of memory", 0); return p; }

static unsigned char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open ", path);
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t) sz);
    if (!b || fread(b, 1, (size_t) sz, f) != (size_t) sz) die("cannot read ", path);
    fclose(f); *n = (size_t) sz;
    return b;
}

static int policy_of(const char *s) {
    if (!strcmp(s, "ggml_ref")) return BPL_Q8_GGML_REF;
    if (!strcmp(s, "x86")) return BPL_Q8_GGML_X86;
    if (!strcmp(s, "arm")) return BPL_Q8_GGML_ARM;
    die("unknown policy ", s); return 0;
}

// Load a model: GGUF header read incrementally, then every weight streamed through the staging buffer.
static bpl_dense *load(const char *path, bpl_dense_opts *o) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open ", path);
    fseek(f, 0, SEEK_END); uint64_t size = (uint64_t) ftell(f); fseek(f, 0, SEEK_SET);
    uint64_t have = size < (1u << 20) ? size : (1u << 20), need = 0, mb;
    uint8_t *h = malloc(have);
    if (fread(h, 1, have, f) != have) die("cannot read ", path);
    void *gm = amalloc(mb = bpl_gguf_mem_bytes(h, have));
    static bpl_gguf g;
    int rc;
    while ((rc = bpl_gguf_parse(&g, h, have, size, gm, mb, &need)) == BPL_E_NEED_MORE) {
        h = realloc(h, need);
        if (fread(h + have, 1, need - have, f) != need - have) die("cannot read ", path);
        have = need;
    }
    if (rc) die("GGUF: ", bpl_gguf_error(&g));
    uint64_t bytes; const char *why = 0;
    if ((rc = bpl_dense_plan(&g, o, &bytes, &why))) die("model: ", why);
    uint8_t *mem = amalloc(bytes);
    bpl_arena_set(mem, bytes);
    bpl_dense *m;
    if ((rc = bpl_dense_create(mem, bytes, &g, o, &m, &why))) die("model: ", why);
    double t0 = now();
    uint32_t sb; uint8_t *stage = bpl_dense_stage(m, &sb);
    uint64_t total = 0;
    for (uint32_t i = 0; i < bpl_dense_n_weights(m); i++) {
        uint64_t off, nb; const char *name;
        bpl_dense_weight(m, i, &off, &nb, &name);
        fseek(f, (long) off, SEEK_SET);
        for (uint64_t done = 0; done < nb;) {
            uint32_t k = nb - done < sb - 7 ? (uint32_t) (nb - done) : sb - 7;   // odd chunk sizes exercise carried blocks
            if (fread(stage, 1, k, f) != k) die("short read in ", name);
            if ((rc = bpl_dense_ingest(m, i, k))) { fprintf(stderr, "ingest %s failed (%d)\n", name, rc); exit(1); }
            done += k;
        }
        total += nb;
    }
    fclose(f);
    if (!bpl_dense_ready(m)) die("model not ready after ingesting every weight", 0);
    const bpl_dense_hparams *hp = bpl_dense_hp(m);
    fprintf(stderr, "loaded %s: %u layers, width %u, %u/%u heads of %u, FF %u, vocabulary %u, %s head; %.0f MiB of weights in %.1f s\n",
            path, hp->n_layer, hp->n_embd, hp->n_head, hp->n_head_kv, hp->head_dim, hp->n_ff, hp->n_vocab, hp->tied ? "tied" : "separate",
            total / 1048576.0, now() - t0);
    return m;
}

typedef struct { int32_t n_vocab, n_prompt, n_gen, n_full, topk, flags; int32_t *prompt, *gen, *top_ids; float *top_val, *full; int rows, full_rows; } bplr;

static bplr read_bplr(const char *path) {
    size_t n; unsigned char *b = slurp(path, &n);
    bplr r; uint32_t h[7];
    if (n < 32 || memcmp(b, "BPLR", 4)) die("not a BPLR file: ", path);
    memcpy(h, b + 4, 28);
    if (h[0] != 1) die("unsupported BPLR version: ", path);
    r.n_vocab = (int) h[1]; r.n_prompt = (int) h[2]; r.n_gen = (int) h[3]; r.n_full = (int) h[4]; r.topk = (int) h[5]; r.flags = (int) h[6];
    size_t o = 32;
    r.prompt = (int32_t *) (b + o); o += 4 * (size_t) r.n_prompt;
    r.gen = (int32_t *) (b + o); o += 4 * (size_t) r.n_gen;
    r.rows = r.n_prompt + r.n_gen - 1;
    r.top_ids = malloc(4 * (size_t) r.rows * r.topk); r.top_val = malloc(4 * (size_t) r.rows * r.topk);
    for (int i = 0; i < r.rows; i++) {
        memcpy(r.top_ids + (size_t) i * r.topk, b + o, 4 * (size_t) r.topk); o += 4 * (size_t) r.topk;
        memcpy(r.top_val + (size_t) i * r.topk, b + o, 4 * (size_t) r.topk); o += 4 * (size_t) r.topk;
    }
    r.full_rows = r.rows < r.n_prompt - 1 + r.n_full ? r.rows : r.n_prompt - 1 + r.n_full;
    r.full = (float *) (b + o); o += 4 * (size_t) r.full_rows * r.n_vocab;
    if (o != n) die("unexpected BPLR size: ", path);
    return r;
}

static double rel_row(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) { double d = (double) a[i] - b[i]; num += d * d; den += (double) b[i] * b[i]; }
    return sqrt(num) / (den > 1e-60 ? sqrt(den) : 1e-30);
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

typedef struct { const char *name; double max, median; int worst; int stage; } sub;

static sub compare(const char *name, int stage, const float *ours, const float *theirs, int n, size_t width) {
    double *e = malloc(sizeof(double) * (size_t) n);
    sub s = {name, 0, 0, 0, stage};
    for (int r = 0; r < n; r++) {
        e[r] = rel_row(ours + (size_t) r * width, theirs + (size_t) r * width, width);
        if (!(e[r] <= s.max)) { s.max = e[r]; s.worst = r; }
    }
    qsort(e, (size_t) n, sizeof(double), cmp_d);
    s.median = n % 2 ? e[n / 2] : 0.5 * (e[n / 2 - 1] + e[n / 2]);
    free(e);
    return s;
}

static int run_layers(const char *model, const char *layers, const char *batch, const char *pol) {
    size_t nb; unsigned char *b = slurp(layers, &nb);
    uint32_t h[6];
    if (nb < 28 || memcmp(b, "BPLL", 4)) die("not a layers file: ", layers);
    memcpy(h, b + 4, 24);
    if (h[0] != 3) die("layers format must be version 3: ", layers);
    const int n = (int) h[1]; const uint32_t D = h[2], L = h[3], NQ = h[4], NFF = h[5];
    const int32_t *tokens = (const int32_t *) (b + 28);
    size_t o = 28 + 4 * (size_t) n;
    float **kqv = malloc(sizeof(float *) * L), **aout = malloc(sizeof(float *) * L), **finp = malloc(sizeof(float *) * L),
          **swi = malloc(sizeof(float *) * L), **fout = malloc(sizeof(float *) * L), **lout = malloc(sizeof(float *) * L);
    for (uint32_t i = 0; i < L; i++) {
        float **dst[6] = {kqv, aout, finp, swi, fout, lout};
        uint32_t wd[6] = {NQ, D, D, NFF, D, D};
        for (int k = 0; k < 6; k++) { dst[k][i] = (float *) (b + o); o += 4 * (size_t) n * wd[k]; }
    }
    const float *rnorm = (const float *) (b + o); o += 4 * (size_t) n * D;
    if (o != nb) die("unexpected layers file size: ", layers);
    bplr ref = read_bplr(batch);
    if (ref.n_prompt != n || memcmp(ref.prompt, tokens, 4 * (size_t) n)) die("the layers and batch files used different prompts", 0);

    bpl_dense_opts opt = {(uint32_t) n, (uint32_t) n, 0, (uint32_t) policy_of(pol)};
    bpl_dense *m = load(model, &opt);
    const bpl_dense_hparams *hp = bpl_dense_hp(m);
    if (hp->n_embd != D || hp->n_layer != L || hp->n_head * hp->head_dim != NQ || hp->n_ff != NFF) die("the layers file does not match the model", 0);
    float *emb = malloc(4 * (size_t) n * D), *core = malloc(4 * (size_t) n * (NQ > NFF ? NQ : NFF)), *out = malloc(4 * (size_t) n * D);
    float *logits = malloc(4 * (size_t) n * hp->n_vocab);
    sub *subs = malloc(sizeof(sub) * (6 * L + 3));
    int ns = 0, rc;
    char (*names)[32] = malloc(32 * (6 * (size_t) L + 3));
    double t0 = now();
    if ((rc = bpl_dense_embed(m, tokens, (uint32_t) n, emb))) die("embed failed", 0);
    // the embedding is exact: our rows plus llama.cpp's attention output give llama.cpp's ffn_inp-0 bit for bit
    int emb_exact = 1;
    for (size_t i = 0; i < (size_t) n * D; i++) if (emb[i] + aout[0][i] != finp[0][i]) { emb_exact = 0; break; }
    for (uint32_t il = 0; il < L; il++) {
        const float *xin = il == 0 ? emb : lout[il - 1];
        if ((rc = bpl_dense_attention(m, il, xin, (uint32_t) n, 0, core, out))) die("attention failed", 0);
        snprintf(names[ns], 32, "attention-%u", il); subs[ns] = compare(names[ns], 0, out, aout[il], n, D); ns++;
        snprintf(names[ns], 32, "attention-core-%u", il); subs[ns] = compare(names[ns], 1, core, kqv[il], n, NQ); ns++;
        if ((rc = bpl_dense_project(m, il, 0, kqv[il], (uint32_t) n, out))) die("projection failed", 0);
        snprintf(names[ns], 32, "attention-proj-%u", il); subs[ns] = compare(names[ns], 1, out, aout[il], n, D); ns++;
        if ((rc = bpl_dense_ffn(m, il, finp[il], (uint32_t) n, core, out))) die("ffn failed", 0);
        snprintf(names[ns], 32, "ffn-%u", il); subs[ns] = compare(names[ns], 0, out, fout[il], n, D); ns++;
        snprintf(names[ns], 32, "ffn-core-%u", il); subs[ns] = compare(names[ns], 1, core, swi[il], n, NFF); ns++;
        if ((rc = bpl_dense_project(m, il, 1, swi[il], (uint32_t) n, out))) die("projection failed", 0);
        snprintf(names[ns], 32, "ffn-proj-%u", il); subs[ns] = compare(names[ns], 1, out, fout[il], n, D); ns++;
    }
    if ((rc = bpl_dense_final_norm(m, lout[L - 1], (uint32_t) n, out))) die("final norm failed", 0);
    subs[ns++] = compare("final_norm", 1, out, rnorm, n, D);
    if ((rc = bpl_dense_lm_head(m, rnorm, (uint32_t) n, logits))) die("LM head failed", 0);
    subs[ns++] = compare("lm_head", 1, logits, ref.full, n, hp->n_vocab);
    sub ws = {0}, wt = {0};
    double medmax = 0; const char *medname = "";
    for (int i = 0; i < ns; i++) {
        if (subs[i].stage) { if (subs[i].max >= wt.max) wt = subs[i]; }
        else {
            if (subs[i].max >= ws.max) ws = subs[i];
            if (subs[i].median > medmax) { medmax = subs[i].median; medname = subs[i].name; }
        }
    }
    int fail = !emb_exact || wt.max > 1e-4 || ws.max > 1e-2 || (n >= 8 && medmax > 1e-4);
    printf("engine layer-local: %d rows; sub-layers max %.2e (%s row %d), largest median %.1e (%s); stages max %.2e (%s row %d); embedding %s; %.1f s%s\n",
           n, ws.max, ws.name, ws.worst, medmax, medname, wt.max, wt.name, wt.worst, emb_exact ? "exact" : "NOT EXACT", now() - t0,
           fail ? " - FAILED" : "");
    return fail;
}

static double kl_row(const float *p_logits, const float *q_logits, int n) {   // KL(P || Q), softmax at T = 1
    double mp = -INFINITY, mq = -INFINITY, sp = 0, sq = 0, kl = 0;
    for (int i = 0; i < n; i++) { if (p_logits[i] > mp) mp = p_logits[i]; if (q_logits[i] > mq) mq = q_logits[i]; }
    for (int i = 0; i < n; i++) { sp += exp((double) p_logits[i] - mp); sq += exp((double) q_logits[i] - mq); }
    double lsp = log(sp), lsq = log(sq);
    for (int i = 0; i < n; i++) {
        double lp = (double) p_logits[i] - mp - lsp, lq = (double) q_logits[i] - mq - lsq;
        kl += exp(lp) * (lp - lq);
    }
    return kl;
}

static int run_generate(const char *model, const char *refp, const char *pol, const char *kv, const char *prefill, const char *outp) {
    bplr r = read_bplr(refp);
    const int single = !strcmp(prefill, "single");
    bpl_dense_opts opt = {(uint32_t) (r.n_prompt + r.n_gen + 8), single ? 1u : 64u, (uint32_t) !strcmp(kv, "f16"), (uint32_t) policy_of(pol)};
    bpl_dense *m = load(model, &opt);
    const int V = (int) bpl_dense_hp(m)->n_vocab;
    if (V != r.n_vocab) die("vocabulary size differs from the reference", 0);
    // teacher forcing: prompt + llama.cpp's generated tokens, logits on every row
    int32_t *seq = malloc(4 * (size_t) (r.rows + 1));
    memcpy(seq, r.prompt, 4 * (size_t) r.n_prompt);
    memcpy(seq + r.n_prompt, r.gen, 4 * (size_t) (r.n_gen > 0 ? r.n_gen - 1 : 0));
    float *lg = malloc(4 * (size_t) r.rows * V);
    double t0 = now();
    if (bpl_dense_eval(m, seq, (uint32_t) r.rows, 0, lg, 1)) die("eval failed", 0);
    double t_tf = now() - t0;
    if (getenv("BPL_DUMP_LOGITS")) { FILE *df = fopen(getenv("BPL_DUMP_LOGITS"), "wb"); fwrite(lg, 4, (size_t) r.rows * V, df); fclose(df); }
    uint64_t hash = 0xcbf29ce484222325ull;              // FNV-1a over every teacher-forced logit's bits
    for (size_t i = 0; i < (size_t) r.rows * V * 4; i++) hash = (hash ^ ((const unsigned char *) lg)[i]) * 1099511628211ull;
    FILE *o = fopen(outp, "w");
    fprintf(o, "{\"rows\": %d, \"n_prompt\": %d, \"n_gen\": %d, \"full_rows\": %d, \"logits_hash\": \"%016llx\", \"teacher_forced\": [",
            r.rows, r.n_prompt, r.n_gen, r.full_rows, (unsigned long long) hash);
    for (int i = 0; i < r.rows; i++) {
        const float *ours = lg + (size_t) i * V;
        int top = bpl_argmax(ours, (uint32_t) V);
        int lt = r.top_ids[(size_t) i * r.topk];
        double margin = r.topk > 1 ? (double) r.top_val[(size_t) i * r.topk] - r.top_val[(size_t) i * r.topk + 1] : 1e9;
        // llama_gap: llama.cpp's logit of its top-1 minus its logit of our top-1 (exact with full logits,
        // else from its top-k list, or at least its top-1 minus its k-th); ours_gap: the same gap in our logits
        double lgap = 0, ogap = (double) ours[top] - ours[lt];
        if (top != lt) {
            if (i < r.full_rows) lgap = (double) r.full[(size_t) i * V + lt] - r.full[(size_t) i * V + top];
            else {
                lgap = (double) r.top_val[(size_t) i * r.topk] - r.top_val[(size_t) i * r.topk + r.topk - 1];
                for (int k = 0; k < r.topk; k++)
                    if (r.top_ids[(size_t) i * r.topk + k] == top) lgap = (double) r.top_val[(size_t) i * r.topk] - r.top_val[(size_t) i * r.topk + k];
            }
        }
        fprintf(o, "%s{\"top1_ours\": %d, \"top1_llama\": %d, \"llama_margin\": %.6g, \"llama_gap\": %.6g, \"ours_gap\": %.6g",
                i ? ", " : "", top, lt, margin, lgap, ogap);
        if (i < r.full_rows) {
            const float *th = r.full + (size_t) i * V;
            double m1 = 0, m2 = 0;                       // noise level: sd over the vocabulary of ours - llama
            for (int k = 0; k < V; k++) { double dd = (double) ours[k] - th[k]; m1 += dd; m2 += dd * dd; }
            m1 /= V;
            fprintf(o, ", \"rel_l2\": %.6g, \"kl\": %.6g, \"noise_sd\": %.6g", rel_row(ours, th, (size_t) V), kl_row(th, ours, V), sqrt(m2 / V - m1 * m1));
        }
        fprintf(o, "}");
    }
    // free-running greedy decoding from the prompt (fresh cache: positions restart at 0)
    t0 = now();
    if (bpl_dense_eval(m, r.prompt, (uint32_t) r.n_prompt, 0, lg, 0)) die("eval failed", 0);
    int32_t *gen = malloc(4 * (size_t) (r.n_gen + 1));
    int agree = 0, diverged = 0;
    for (int i = 0; i < r.n_gen; i++) {
        gen[i] = bpl_argmax(lg, (uint32_t) V);
        if (!diverged && gen[i] == r.gen[i]) agree++; else diverged = 1;
        if (i + 1 < r.n_gen && bpl_dense_eval(m, &gen[i], 1, (uint32_t) (r.n_prompt + i), lg, 0)) die("eval failed", 0);
    }
    double t_gen = now() - t0;
    fprintf(o, "], \"greedy_agree_prefix\": %d, \"greedy\": [", agree);
    for (int i = 0; i < r.n_gen; i++) fprintf(o, "%s%d", i ? ", " : "", gen[i]);
    fprintf(o, "], \"llama_gen\": [");
    for (int i = 0; i < r.n_gen; i++) fprintf(o, "%s%d", i ? ", " : "", r.gen[i]);
    fprintf(o, "], \"seconds_teacher_forced\": %.2f, \"seconds_greedy\": %.2f}\n", t_tf, t_gen);
    fclose(o);
    fprintf(stderr, "%s: %d rows teacher-forced in %.1f s; greedy %d/%d tokens in %.1f s\n", refp, r.rows, t_tf, agree, r.n_gen, t_gen);
    return 0;
}

// Find a metadata key in a GGUF buffer and return the offset of its value (after the type), or 0. The
// callers read or write at most 16 bytes of the value, which must lie inside the buffer.
static size_t key_value(const unsigned char *b, size_t n, const char *key) {
    size_t kl = strlen(key);
    for (size_t i = 8; i + 8 + kl + 4 + 16 <= n; i++)
        if (!memcmp(b + i + 8, key, kl) && b[i] == (unsigned char) kl && !b[i + 1]) return i + 8 + kl + 4;
    return 0;
}

// Find a tensor's info in a GGUF buffer by name and return the offset of its type field, or 0. The whole
// tensor info (name, dimension count, dimensions, type, offset) must lie inside the buffer.
static size_t tensor_type_at(const unsigned char *b, size_t n, const char *name) {
    size_t nl = strlen(name);
    for (size_t i = 8; i + 8 + nl + 4 <= n; i++) {
        if (memcmp(b + i + 8, name, nl) || b[i] != (unsigned char) nl || b[i + 1]) continue;
        size_t p = i + 8 + nl;
        uint32_t nd; memcpy(&nd, b + p, 4);
        if (nd < 1 || nd > 4) continue;
        size_t type_at = p + 4 + 8 * (size_t) nd;
        if (type_at + 4 + 8 > n) continue;                   // type (u32) and data offset (u64) included
        return type_at;
    }
    return 0;
}

static int plan_rc(const unsigned char *h, size_t n, uint32_t n_ctx, const char **why) {
    uint64_t mb = bpl_gguf_mem_bytes(h, n), need, bytes;
    void *gm = amalloc(mb);
    bpl_gguf g;
    int rc = bpl_gguf_parse(&g, h, n, n, gm, mb, &need);
    if (rc) { *why = bpl_gguf_error(&g); free(gm); return rc; }
    bpl_dense_opts o = {n_ctx, 8, 0, 0};
    rc = bpl_dense_plan(&g, &o, &bytes, why);
    free(gm);
    return rc;
}

// Hardening of the runtime against hostile files and misuse, on the tiny model.
static int run_robust(const char *path) {
    size_t n; unsigned char *b = slurp(path, &n), *c = malloc(n);
    int fails = 0; const char *why = "";
    #define EXPECT(cond, what) do { int ok_ = (cond); printf("%s  %s\n", ok_ ? "PASS" : "FAIL", what); if (!ok_) fails++; } while (0)
    // the file's family: its metadata keys start with "qwen3." or "llama."
    const int qwen = key_value(b, n, "qwen3.embedding_length") != 0;
    const char *ar = qwen ? "qwen3" : "llama";
    char key[96], msg[160];
    #define KEY(s) (snprintf(key, sizeof key, "%s.%s", ar, s), key)
    size_t v = key_value(b, n, KEY("context_length"));
    uint32_t trained = 0;
    if (v) memcpy(&trained, b + v, 4);
    snprintf(msg, sizeof msg, "the tiny %s model plans at its trained context (%u)", ar, trained);
    EXPECT(trained && plan_rc(b, n, trained, &why) == BPL_OK, msg);
    EXPECT(plan_rc(b, n, trained + 1, &why) == BPL_E_RANGE, "a context above the trained one is refused");
    memcpy(c, b, n); v = key_value(c, n, KEY("embedding_length"));
    c[v] = 0xFF; c[v + 1] = 0xFF; c[v + 2] = 0xFF; c[v + 3] = 0x7F;
    EXPECT(v && plan_rc(c, n, 64, &why) == BPL_E_GGUF, "a width of 2^31 is refused before any size is computed");
    memcpy(c, b, n); v = key_value(c, n, KEY("attention.head_count_kv"));
    c[v] = 0; c[v + 1] = 0; c[v + 2] = 1; c[v + 3] = 0;
    EXPECT(v && plan_rc(c, n, 64, &why) == BPL_E_GGUF, "more KV heads than heads is refused");
    if (qwen) {
        memcpy(c, b, n); v = key_value(c, n, "qwen3.attention.key_length");
        if (v) c[v - 4 - strlen("qwen3.attention.key_length") + strlen("qwen3.")] = 'X';   // rename the key: the head size is then missing
        EXPECT(v && plan_rc(c, n, 64, &why) == BPL_E_UNSUPPORTED && strstr(why, "key_length"), "a missing head size (attention.key_length) is refused");
    } else {
        // a Llama file must not carry what this runtime leaves out: QK-Norm tensors, RoPE frequency factors
        // renamed in place, to names of the same length (the 2-D attn_output of layer 1 becomes a QK-Norm
        // tensor, found before the missing attn_output; token_embd becomes rope_freqs, checked first)
        memcpy(c, b, n); v = tensor_type_at(c, n, "blk.1.attn_output.weight");
        if (v) memcpy(c + v - 2 * 8 - 4 - 24, "blk.1.attn_q_norm.weight", 24);
        EXPECT(v && plan_rc(c, n, 64, &why) == BPL_E_UNSUPPORTED && strstr(why, "QK-Norm"), "a Llama file with a QK-Norm tensor is refused");
        memcpy(c, b, n); v = tensor_type_at(c, n, "token_embd.weight");
        if (v) memcpy(c + v - 2 * 8 - 4 - 17, "rope_freqs.weight", 17);
        EXPECT(v && plan_rc(c, n, 64, &why) == BPL_E_UNSUPPORTED && strstr(why, "rope_freqs"), "a Llama file with RoPE frequency factors (rope_freqs.weight) is refused");
    }
    // formats this runtime does not implement are refused when planning, before any memory is reserved
    memcpy(c, b, n); v = key_value(c, n, "general.architecture");
    if (v) memcpy(c + v + 8, "gemma", 5);
    EXPECT(v && plan_rc(c, n, 64, &why) == BPL_E_UNSUPPORTED, "another architecture (gemma) is refused when planning");
    memcpy(c, b, n); v = tensor_type_at(c, n, "output_norm.weight");
    if (v) { c[v] = 1; c[v + 1] = c[v + 2] = c[v + 3] = 0; }                    // F16
    EXPECT(v && plan_rc(c, n, 64, &why) != BPL_OK, "an F16 norm vector (only F32 is implemented) is refused when planning");
    const unsigned qtypes[] = {2, 23};                                              // Q4_0, IQ4_XS
    for (int k = 0; k < 2; k++) {
        memcpy(c, b, n); v = tensor_type_at(c, n, "blk.0.attn_q.weight");
        if (v) { c[v] = (unsigned char) qtypes[k]; c[v + 1] = c[v + 2] = c[v + 3] = 0; }
        char what2[120];
        snprintf(what2, sizeof what2, "a weight matrix of type %u (%s, not implemented) is refused", qtypes[k], k ? "IQ4_XS" : "Q4_0");
        EXPECT(v && plan_rc(c, n, 64, &why) != BPL_OK, what2);
    }

    // a non-finite F32 weight makes the model permanently unusable
    bpl_dense_opts o = {64, 8, 0, 0};
    uint64_t mb = bpl_gguf_mem_bytes(b, n), need, bytes;
    void *gm = amalloc(mb);
    bpl_gguf g;
    bpl_gguf_parse(&g, b, n, n, gm, mb, &need);
    bpl_dense_plan(&g, &o, &bytes, &why);
    uint8_t *mem = amalloc(bytes);
    bpl_arena_set(mem, bytes);
    bpl_dense *m;
    bpl_dense_create(mem, bytes, &g, &o, &m, &why);
    uint32_t sb; uint8_t *stage = bpl_dense_stage(m, &sb);
    int bad_rc = 0, after_rc = 0;
    for (uint32_t i = 0; i < bpl_dense_n_weights(m); i++) {
        uint64_t off, nbytes; const char *name;
        bpl_dense_weight(m, i, &off, &nbytes, &name);
        memcpy(stage, b + off, nbytes);
        if (!strcmp(name, "output_norm.weight")) { float inf = 1.0f / 0.0f; memcpy(stage + 8, &inf, 4); }
        int rc = bpl_dense_ingest(m, i, (uint32_t) nbytes);
        if (!strcmp(name, "output_norm.weight")) bad_rc = rc; else if (bad_rc && !after_rc) after_rc = rc;
    }
    EXPECT(bad_rc == BPL_E_NONFINITE_INPUT && after_rc == BPL_E_STATE && !bpl_dense_ready(m), "an Inf in an F32 weight fails the model; later ingests are refused and it never becomes ready");
    bpl_dense_destroy(m);

    // an Inf block scale in a weight matrix (whatever its type) is refused in the same way
    bpl_dense_create(mem, bytes, &g, &o, &m, &why);
    stage = bpl_dense_stage(m, &sb);
    const bpl_gguf_tensor *qt = &g.t[bpl_gguf_find_tensor(&g, "blk.0.attn_q.weight")];
    const size_t scale_at = qt->type == 14 ? 208 : 0;          // Q6_K keeps d at the end of its block
    int scale_rc = 0;
    for (uint32_t i = 0; i < bpl_dense_n_weights(m) && !scale_rc; i++) {
        uint64_t off, nbytes; const char *name;
        bpl_dense_weight(m, i, &off, &nbytes, &name);
        memcpy(stage, b + off, nbytes);
        if (!strcmp(name, "blk.0.attn_q.weight")) { stage[scale_at] = 0x00; stage[scale_at + 1] = 0x7C; }   // fp16 +Inf
        int rc = bpl_dense_ingest(m, i, (uint32_t) nbytes);
        if (!strcmp(name, "blk.0.attn_q.weight")) scale_rc = rc ? rc : -1;
    }
    char what[160];
    snprintf(what, sizeof what, "an Inf block scale in a weight matrix (type %u) is refused and the model never becomes ready", qt->type);
    EXPECT(scale_rc == BPL_E_NONFINITE_SCALE && !bpl_dense_ready(m), what);
    int32_t tok = 1; float lg[400];
    EXPECT(bpl_dense_eval(m, &tok, 1, 0, lg, 0) == BPL_E_STATE, "a failed model refuses eval");
    bpl_dense_destroy(m);
    EXPECT(!bpl_dense_ready(m) && bpl_dense_n_weights(m) == 0 && bpl_dense_hp(m) == NULL && bpl_dense_eval(m, &tok, 1, 0, lg, 0) == BPL_E_STATE &&
           bpl_dense_ingest(m, 0, 1) == BPL_E_STATE, "a destroyed handle fails safely in every call");
    EXPECT(!bpl_dense_ready((const bpl_dense *) (mem + 8)) && bpl_dense_n_weights((const bpl_dense *) (mem + 64)) == 0, "a pointer that is not a model fails safely");
    // the sub-layer functions refuse buffers inside the model's memory and out-of-range positions
    bpl_dense_create(mem, bytes, &g, &o, &m, &why);
    stage = bpl_dense_stage(m, &sb);
    for (uint32_t i = 0; i < bpl_dense_n_weights(m); i++) {
        uint64_t off, nbytes; const char *name;
        bpl_dense_weight(m, i, &off, &nbytes, &name);
        memcpy(stage, b + off, nbytes);
        bpl_dense_ingest(m, i, (uint32_t) nbytes);
    }
    const uint32_t D = bpl_dense_hp(m)->n_embd;
    float *xbuf = calloc((size_t) 8 * D, 4), *obuf = calloc((size_t) 8 * D, 4);
    EXPECT(bpl_dense_ready(m) && bpl_dense_attention(m, 0, xbuf, 1, 0, NULL, obuf) == BPL_OK, "the sub-layer functions work on ordinary buffers");
    EXPECT(bpl_dense_attention(m, 0, xbuf, 1, 0xFFFFFFFFu, NULL, obuf) == BPL_E_RANGE, "a position near 2^32 is refused (no wraparound)");
    EXPECT(bpl_dense_attention(m, 0, xbuf, 0, 0, NULL, obuf) == BPL_E_RANGE && bpl_dense_ffn(m, 0, xbuf, 9, NULL, obuf) == BPL_E_RANGE,
           "zero rows and more rows than n_batch are refused");
    EXPECT(bpl_dense_ffn(m, 0, xbuf, 1, NULL, (float *) (mem + 4096)) == BPL_E_BOUNDS &&
           bpl_dense_final_norm(m, xbuf, 1, (float *) (mem + bytes - 64)) == BPL_E_BOUNDS &&
           bpl_dense_embed(m, NULL, 1, obuf) == BPL_E_BOUNDS && bpl_dense_lm_head(m, xbuf, 1, NULL) == BPL_E_BOUNDS,
           "an output inside the model's memory, or a NULL buffer, is refused");
    free(xbuf); free(obuf);
    bpl_dense_destroy(m);

    // tensor registry slots are reclaimed: many more create/destroy cycles than the registry has slots
    int cycles_ok = 1;
    for (int k = 0; k < 120 && cycles_ok; k++) {
        cycles_ok = bpl_dense_create(mem, bytes, &g, &o, &m, &why) == BPL_OK;
        if (cycles_ok) bpl_dense_destroy(m);
    }
    EXPECT(cycles_ok, "120 model create/destroy cycles succeed: registry slots are reclaimed");
    printf("runtime robustness: %s\n", fails ? "FAILED" : "all checks passed");
    return fails ? 1 : 0;
}

// Whether the runtime supports this model: exit 0, or 3 with the reason on stdout.
static int run_check(const char *path) {
    size_t n; unsigned char *h = slurp(path, &n);
    uint64_t mb = bpl_gguf_mem_bytes(h, n), need, bytes;
    void *gm = amalloc(mb);
    static bpl_gguf g;
    if (bpl_gguf_parse(&g, h, n, n, gm, mb, &need)) { printf("%s\n", bpl_gguf_error(&g)); return 3; }
    bpl_dense_opts o = {64, 8, 0, 0};
    const char *why = 0;
    if (bpl_dense_plan(&g, &o, &bytes, &why)) { printf("%s\n", why); return 3; }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "check")) return run_check(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "robust")) return run_robust(argv[2]);
    if (argc == 6 && !strcmp(argv[1], "layers")) return run_layers(argv[2], argv[3], argv[4], argv[5]);
    if (argc == 8 && !strcmp(argv[1], "generate")) return run_generate(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    fprintf(stderr, "usage: test_dense layers MODEL LAYERS.bin BATCH.bin POLICY | generate MODEL REF.bin POLICY f32|f16 batch|single OUT.json\n");
    return 2;
}
