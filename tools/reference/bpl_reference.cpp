// bpl_reference - dumps reference data from the pinned llama.cpp for the engine's parity tests.
//
//   bpl_reference generate --model M.gguf --prompts P.tsv --out DIR [--steps 64] [--full 16] [--topk 20]
//                          [--threads 4] [--kv f32|f16] [--prefill batch|single]
//   bpl_reference tokenize --model M.gguf --in corpus.tsv --out tokens.tsv
//   bpl_reference info     --model M.gguf
//   bpl_reference kernels  --in cases.bin --out results.bin     (no model needed)
//   bpl_reference actquant --in rows.bin --out blocks.bin        (no model needed)
//   bpl_reference layers   --model M.gguf --prompts P.tsv --out DIR [--threads 4]
//   bpl_reference quantize --in F32.gguf --out Q.gguf --ftype q4_k_m
//   bpl_reference policy
// Input TSV lines (both modes): name <TAB> parse_special(0|1) <TAB> add_special(0|1|model) <TAB> hex(UTF-8 text)
//
// generate writes DIR/<name>.bin per prompt, little-endian:
//   char[4] "BPLR", u32 version=1, u32 n_vocab, u32 n_prompt, u32 n_gen, u32 n_full, u32 topk, u32 flags
//   i32 prompt_tokens[n_prompt], i32 gen_tokens[n_gen]
//   rows = n_prompt + n_gen - 1 logit rows: row i < n_prompt is the output at prompt position i (row
//   n_prompt-1 predicts gen_tokens[0]); row n_prompt-1+j predicts gen_tokens[j].
//   for each row: i32 topk_ids[topk], f32 topk_logits[topk]      (descending; ties by lower id)
//   f32 logits[n_full_rows][n_vocab] for rows [0, n_prompt - 1 + n_full) clipped to rows
// kernels runs the pinned ggml Q8_0 code directly. Input: "BPLK" u32 version=1 u32 ncases, per case
// u32 N, u32 K, N*K/32 GGUF Q8_0 blocks (34 bytes each), K f32 activations. Output: "BPLK" u32 1 u32
// ncases, per case the activations quantised by ggml's reference quantiser (K/32 blocks), by the CPU
// backend's quantiser (K/32 blocks), then N f32 dot products from the CPU backend's vec_dot.
// actquant: input "BPLA" u32 version=1 u32 n u32 K, then n*K f32. Output: the n rows converted by the CPU
// backend's from_float for Q8_0, then Q8_1, then (if K % 256 == 0) Q8_K, each as ggml's raw blocks.
//
// layers: prefill each prompt once (all positions, f32 KV cache) and write DIR/<name>.layers.bin with
// the f32 tensors llama.cpp computed. For every layer i: kqv_out-<i> (attention output before the output
// projection, n_q = heads x head size wide), attn_out-<i> (the output projection, the mul_mat node whose
// weight is blk.<i>.attn_output.weight), ffn_inp-<i> (residual after attention), ffn_swiglu-<i>
// (silu(gate) * up, n_ff wide), ffn_out-<i> (the FFN output) and l_out-<i> (residual after the FFN);
// then result_norm. Each sub-layer's own output is recorded so that it can be compared directly:
// recovering it as a difference of two residuals would lose its low bits wherever the residual holds
// large values. The inputs of the two projections let each projection be checked on llama.cpp's own
// input. (The layer-0 input is the token embedding row, an exact dequantisation.) Format: "BPLL"
// u32 version=3, u32 n_tokens, n_embd, n_layer, n_q, n_ff, i32 tokens[n_tokens], then per layer the six
// tensors above in that order, then result_norm; each tensor is n_tokens rows (token-major) of f32.
//
// quantize: llama_model_quantize with the named file type (used to make the tiny k-quant test model).
//
// info also reports which quantiser policy the CPU backend's Q8_0 activation quantiser follows
// (ggml_ref, x86 or arm, see engine/kernels/q8_0.c), found by comparing it with all three.
//
// Greedy decoding is argmax over the logits (lowest id on ties); generation stops after an end-of-
// generation token or after --steps tokens. flags: bit0 = KV cache f32, bit1 = single-token prefill.
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static void die(const std::string & m) { fprintf(stderr, "bpl_reference: %s\n", m.c_str()); exit(1); }

struct Line { std::string name; bool parse_special; int add_special; std::string text; };

static std::vector<Line> read_tsv(const std::string & path) {
    std::ifstream f(path);
    if (!f) die("cannot open " + path);
    std::vector<Line> out;
    std::string s;
    while (std::getline(f, s)) {
        if (s.empty()) continue;
        std::vector<std::string> c;
        std::stringstream ss(s);
        std::string p;
        while (std::getline(ss, p, '\t')) c.push_back(p);
        if (c.size() == 3) c.push_back("");
        if (c.size() != 4) die("bad line in " + path + ": " + s.substr(0, 80));
        Line l;
        l.name = c[0];
        l.parse_special = c[1] == "1";
        l.add_special = c[2] == "model" ? -1 : (c[2] == "1");
        if (c[3].size() % 2) die("odd hex length in " + path);
        for (size_t i = 0; i < c[3].size(); i += 2) l.text.push_back((char) strtol(c[3].substr(i, 2).c_str(), nullptr, 16));
        out.push_back(l);
    }
    return out;
}

static std::vector<llama_token> tokenize(const llama_vocab * v, const Line & l) {
    bool add = l.add_special < 0 ? llama_vocab_get_add_bos(v) || llama_vocab_get_add_eos(v) : l.add_special == 1;
    int n = -llama_tokenize(v, l.text.data(), (int32_t) l.text.size(), nullptr, 0, add, l.parse_special);
    if (n < 0) n = 0;
    std::vector<llama_token> t(n + 8);
    int m = llama_tokenize(v, l.text.data(), (int32_t) l.text.size(), t.data(), (int32_t) t.size(), add, l.parse_special);
    if (m < 0) die("tokenize failed for " + l.name);
    t.resize(m);
    return t;
}

static std::map<std::string, std::string> parse_args(int argc, char ** argv) {
    std::map<std::string, std::string> a;
    for (int i = 2; i < argc; i++) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0 || i + 1 >= argc) die("bad argument " + k);
        a[k.substr(2)] = argv[++i];
    }
    return a;
}

static std::string get(std::map<std::string, std::string> & a, const char * k, const char * def = nullptr) {
    auto it = a.find(k);
    if (it != a.end()) return it->second;
    if (!def) die(std::string("missing --") + k);
    return def;
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

// Plain CPU kernels (no weight repacking into extra buffer types) and tensor validation on load.
static int to_int(const std::string & v, const char * name, long lo, long hi) {
    char * end = nullptr;
    long x = strtol(v.c_str(), &end, 10);
    if (v.empty() || *end || x < lo || x > hi) die(std::string("--") + name + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got " + v);
    return (int) x;
}
static std::string one_of(const std::string & v, const char * name, std::initializer_list<const char *> ok) {
    for (auto o : ok) if (v == o) return v;
    die(std::string("--") + name + ": unknown value " + v);
    return v;
}
static void put(FILE * f, const void * p, size_t n, const std::string & what) {
    if (n && fwrite(p, 1, n, f) != n) die("write failed: " + what);
}

// Which of the three Q8_0 activation quantiser policies the CPU backend implements.
static float fp16_round(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }
static void policy_quant(const float * x, int K, int policy, std::vector<int8_t> & q, std::vector<float> & d) {
    for (int b = 0; b < K / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        float dd = amax / 127.f;
        float id = policy == 1 ? (amax != 0.f ? 127.f / amax : 0.f) : (dd != 0.f ? 1.f / dd : 0.f);
        d[b] = fp16_round(dd);
        for (int j = 0; j < 32; j++) {
            float v = x[b * 32 + j] * id;
            q[b * 32 + j] = (int8_t) (policy == 0 ? std::round(v) : std::nearbyint(v));
        }
    }
}
static const char * detect_policy() {
    const int K = 32 * 4096;
    std::vector<float> x(K);
    uint32_t s = 12345;
    for (int i = 0; i < K; i++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; x[i] = ((int) (s % 200001u) - 100000) * 1e-3f; }
    for (int j = 0; j < 32; j++) x[j] = j == 0 ? 127.f : (float) (j % 5) - 2.5f;   // exact ties
    std::vector<uint8_t> got((size_t) K / 32 * 34);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), got.data(), K);
    static const char * names[3] = {"ggml_ref", "x86", "arm"};
    for (int p = 0; p < 3; p++) {
        std::vector<int8_t> q(K); std::vector<float> d(K / 32);
        policy_quant(x.data(), K, p, q, d);
        bool same = true;
        for (int b = 0; b < K / 32 && same; b++) {
            uint16_t h; memcpy(&h, &got[(size_t) b * 34], 2);
            same = ggml_fp16_to_fp32(h) == d[b] && memcmp(&got[(size_t) b * 34 + 2], &q[(size_t) b * 32], 32) == 0;
        }
        if (same) return names[p];
    }
    return "unknown";
}

static llama_model * load_model(const std::string & path, bool vocab_only) {
    llama_model_params mp = llama_model_default_params();
    mp.use_extra_bufts = false;
    mp.check_tensors = !vocab_only;
    mp.vocab_only = vocab_only;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) die("cannot load " + path);
    return m;
}

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: bpl_reference generate|tokenize|info --model M ...");
    std::string mode = argv[1];
    auto a = parse_args(argc, argv);
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    ggml_cpu_init();
    if (mode == "kernels") {
        FILE * in = fopen(get(a, "in").c_str(), "rb");
        if (!in) die("cannot open " + get(a, "in"));
        auto rd = [&](void * p, size_t n) { if (n && fread(p, 1, n, in) != n) die("truncated kernels input"); };
        char mag[4]; uint32_t ver, nc; rd(mag, 4); rd(&ver, 4); rd(&nc, 4);
        if (memcmp(mag, "BPLK", 4) || ver != 1 || nc > 1000) die("bad kernels input header");
        FILE * out = fopen(get(a, "out").c_str(), "wb");
        if (!out) die("cannot write " + get(a, "out"));
        put(out, "BPLK", 4, "header"); put(out, &ver, 4, "header"); put(out, &nc, 4, "header");
        const auto * cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        const auto * ref = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (cpu->vec_dot_type != GGML_TYPE_Q8_0) die("unexpected vec_dot_type for Q8_0");
        for (uint32_t c = 0; c < nc; c++) {
            uint32_t N, K; rd(&N, 4); rd(&K, 4);
            if (K == 0 || K % 32 || K > (1u << 20) || N == 0 || (uint64_t) N * K > (1ull << 31)) die("bad case shape");
            std::vector<uint8_t> w((size_t) N * K / 32 * 34), xr((size_t) K / 32 * 34), xc((size_t) K / 32 * 34);
            std::vector<float> x(K), o(N);
            rd(w.data(), w.size()); rd(x.data(), (size_t) K * 4);
            ref->from_float_ref(x.data(), xr.data(), K);
            cpu->from_float(x.data(), xc.data(), K);
            for (uint32_t r = 0; r < N; r++) cpu->vec_dot((int) K, &o[r], 0, w.data() + (size_t) r * K / 32 * 34, 0, xc.data(), 0, 1);
            put(out, xr.data(), xr.size(), "ref"); put(out, xc.data(), xc.size(), "cpu"); put(out, o.data(), (size_t) N * 4, "dots");
        }
        fclose(in);
        if (fclose(out) != 0) die("closing kernels output failed");
        fprintf(stderr, "kernels: %u case(s), CPU quantiser policy %s\n", nc, detect_policy());
        return 0;
    }
    if (mode == "policy") { printf("%s\n", detect_policy()); return 0; }
    if (mode == "actquant") {
        FILE * in = fopen(get(a, "in").c_str(), "rb");
        if (!in) die("cannot open " + get(a, "in"));
        char mag[4]; uint32_t ver, n, K;
        if (fread(mag, 1, 4, in) != 4 || fread(&ver, 4, 1, in) != 1 || fread(&n, 4, 1, in) != 1 || fread(&K, 4, 1, in) != 1) die("truncated actquant input");
        if (memcmp(mag, "BPLA", 4) || ver != 1 || K == 0 || K % 32 || (uint64_t) n * K > (1ull << 28)) die("bad actquant input header");
        std::vector<float> x((size_t) n * K);
        if (fread(x.data(), 4, x.size(), in) != x.size()) die("truncated actquant input");
        fclose(in);
        FILE * out = fopen(get(a, "out").c_str(), "wb");
        if (!out) die("cannot write " + get(a, "out"));
        for (ggml_type ty : {GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K}) {
            if (ty == GGML_TYPE_Q8_K && K % 256) continue;
            const size_t row = ggml_row_size(ty, K);
            std::vector<uint8_t> b(row * n);
            for (uint32_t r = 0; r < n; r++) ggml_get_type_traits_cpu(ty)->from_float(x.data() + (size_t) r * K, b.data() + r * row, K);
            put(out, b.data(), b.size(), "actquant");
        }
        if (fclose(out) != 0) die("closing actquant output failed");
        return 0;
    }
    if (mode == "quantize") {
        static const std::map<std::string, llama_ftype> ft = {{"q4_k_m", LLAMA_FTYPE_MOSTLY_Q4_K_M}, {"q8_0", LLAMA_FTYPE_MOSTLY_Q8_0},
                                                              {"q4_0", LLAMA_FTYPE_MOSTLY_Q4_0}, {"q4_1", LLAMA_FTYPE_MOSTLY_Q4_1},
                                                              {"q5_1", LLAMA_FTYPE_MOSTLY_Q5_1}, {"q6_k", LLAMA_FTYPE_MOSTLY_Q6_K}};
        auto it = ft.find(get(a, "ftype"));
        if (it == ft.end()) die("unknown --ftype " + get(a, "ftype"));
        llama_model_quantize_params qp = llama_model_quantize_default_params();
        qp.ftype = it->second;
        qp.nthread = 1;
        if (llama_model_quantize(get(a, "in").c_str(), get(a, "out").c_str(), &qp) != 0) die("llama_model_quantize failed");
        return 0;
    }
    llama_model * model = load_model(get(a, "model"), mode == "tokenize");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (mode == "info") {
        char buf[512];
        llama_model_desc(model, buf, sizeof buf);
        printf("q8_0_activation_policy\t%s\n", detect_policy());
        printf("desc\t%s\nn_vocab\t%d\nn_embd\t%d\nadd_bos\t%d\nadd_eos\t%d\neos\t%d\nsystem\t%s\n", buf, n_vocab, llama_model_n_embd(model),
               (int) llama_vocab_get_add_bos(vocab), (int) llama_vocab_get_add_eos(vocab), llama_vocab_eos(vocab), llama_print_system_info());
    } else if (mode == "layers") {
        auto lines = read_tsv(get(a, "prompts"));
        const std::string dir = get(a, "out");
        const int threads = to_int(get(a, "threads", "4"), "threads", 1, 512);
        const int n_layer = llama_model_n_layer(model), n_embd = llama_model_n_embd(model);
        for (auto & l : lines) {
            auto prompt = tokenize(vocab, l);
            if (prompt.empty()) die("prompt " + l.name + " has no tokens");
            struct Cap { std::map<std::string, std::vector<float>> t; int n_tok, n_embd, n_q = 0, n_ff = 0; } cap{{}, (int) prompt.size(), n_embd};
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = (uint32_t) (prompt.size() + 16);
            cp.n_batch = cp.n_ubatch = (uint32_t) prompt.size();
            cp.n_threads = cp.n_threads_batch = threads;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            cp.type_k = cp.type_v = GGML_TYPE_F32;
            cp.no_perf = true;
            cp.cb_eval_user_data = &cap;
            cp.cb_eval = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
                const char * name = ggml_get_name(t);
                std::string key;
                if (!strcmp(name, "result_norm") || !strncmp(name, "ffn_inp-", 8) || !strncmp(name, "ffn_out-", 8) || !strncmp(name, "l_out-", 6) ||
                    !strncmp(name, "kqv_out-", 8) || !strncmp(name, "ffn_swiglu-", 11)) {
                    key = name;
                } else if (t->op == GGML_OP_MUL_MAT && t->src[0]) {
                    int il = -1, used = 0;
                    const char * w = ggml_get_name(t->src[0]);
                    if (sscanf(w, "blk.%d.attn_output.weight%n", &il, &used) == 1 && used > 0 && w[used] == 0) key = "attn_out-" + std::to_string(il);
                }
                if (ask) return !key.empty();
                if (key.empty()) return true;
                auto * c = (Cap *) ud;
                int * wide = !key.compare(0, 8, "kqv_out-") ? &c->n_q : !key.compare(0, 11, "ffn_swiglu-") ? &c->n_ff : nullptr;
                if (wide && *wide == 0) *wide = (int) t->ne[0];
                const int width = wide ? *wide : c->n_embd;
                if (t->type != GGML_TYPE_F32 || t->ne[0] != width || t->ne[1] != c->n_tok || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t))
                    die("unexpected shape, type or layout for " + key);
                if (c->t.count(key)) die("llama.cpp produced " + key + " twice");
                std::vector<float> v((size_t) width * c->n_tok);
                ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
                c->t[key] = std::move(v);
                return true;
            };
            llama_context * ctx = llama_init_from_model(model, cp);
            if (!ctx) die("cannot create context for " + l.name);
            llama_batch b = llama_batch_init((int32_t) prompt.size(), 0, 1);
            for (size_t i = 0; i < prompt.size(); i++) { b.token[i] = prompt[i]; b.pos[i] = (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            b.n_tokens = (int32_t) prompt.size();
            if (llama_decode(ctx, b)) die("decode failed");
            llama_batch_free(b);
            llama_free(ctx);
            std::vector<std::string> order;
            for (int i = 0; i < n_layer; i++)
                for (const char * k : {"kqv_out-", "attn_out-", "ffn_inp-", "ffn_swiglu-", "ffn_out-", "l_out-"}) order.push_back(k + std::to_string(i));
            order.push_back("result_norm");
            const std::string what = l.name + ".layers.bin";
            FILE * f = fopen((dir + "/" + what).c_str(), "wb");
            if (!f) die("cannot write in " + dir);
            uint32_t hdr[6] = {3, (uint32_t) prompt.size(), (uint32_t) n_embd, (uint32_t) n_layer, (uint32_t) cap.n_q, (uint32_t) cap.n_ff};
            put(f, "BPLL", 4, what); put(f, hdr, 24, what); put(f, prompt.data(), 4 * prompt.size(), what);
            for (auto & nm : order) {
                auto it = cap.t.find(nm);
                if (it == cap.t.end()) die("llama.cpp did not produce tensor " + nm);
                put(f, it->second.data(), 4 * it->second.size(), what);
            }
            if (fclose(f) != 0) die("closing " + what + " failed");
            fprintf(stderr, "%s: %zu tokens, %zu tensors\n", l.name.c_str(), prompt.size(), order.size());
        }
    } else if (mode == "tokenize") {
        auto lines = read_tsv(get(a, "in"));
        std::ofstream out(get(a, "out"));
        if (!out) die("cannot write " + get(a, "out"));
        for (auto & l : lines) {
            auto t = tokenize(vocab, l);
            out << l.name << '\t';
            for (size_t i = 0; i < t.size(); i++) out << (i ? "," : "") << t[i];
            out << '\n';
        }
        out.close();
        if (!out) die("writing " + get(a, "out") + " failed");
        fprintf(stderr, "tokenized %zu strings\n", lines.size());
    } else if (mode == "generate") {
        auto lines = read_tsv(get(a, "prompts"));
        const std::string dir = get(a, "out");
        const int steps = to_int(get(a, "steps", "64"), "steps", 1, 4096), n_full = to_int(get(a, "full", "16"), "full", 0, 4096);
        const int topk = to_int(get(a, "topk", "20"), "topk", 1, n_vocab), threads = to_int(get(a, "threads", "4"), "threads", 1, 512);
        const bool kv32 = one_of(get(a, "kv", "f32"), "kv", {"f32", "f16"}) == "f32";
        const bool single = one_of(get(a, "prefill", "batch"), "prefill", {"batch", "single"}) == "single";
        for (auto & l : lines) {
            auto prompt = tokenize(vocab, l);
            if (prompt.empty()) die("prompt " + l.name + " has no tokens");
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = (uint32_t) (prompt.size() + steps + 16);
            cp.n_batch = cp.n_ubatch = (uint32_t) std::max<size_t>(prompt.size(), 1);
            cp.n_threads = cp.n_threads_batch = threads;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            cp.type_k = cp.type_v = kv32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
            cp.no_perf = true;
            llama_context * ctx = llama_init_from_model(model, cp);
            if (!ctx) die("cannot create context for " + l.name);

            std::vector<std::vector<float>> rows;
            auto take = [&](int idx) { const float * p = llama_get_logits_ith(ctx, idx); rows.emplace_back(p, p + n_vocab); };
            if (single) {
                for (size_t i = 0; i < prompt.size(); i++) {
                    llama_batch b = llama_batch_get_one(&prompt[i], 1);
                    if (llama_decode(ctx, b)) die("decode failed");
                    take(-1);
                }
            } else {
                llama_batch b = llama_batch_init((int32_t) prompt.size(), 0, 1);
                for (size_t i = 0; i < prompt.size(); i++) {
                    b.token[i] = prompt[i]; b.pos[i] = (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
                }
                b.n_tokens = (int32_t) prompt.size();
                if (llama_decode(ctx, b)) die("decode failed");
                for (size_t i = 0; i < prompt.size(); i++) take((int) i);
                llama_batch_free(b);
            }
            std::vector<llama_token> gen;
            for (int s = 0; s < steps; s++) {
                const auto & r = rows.back();
                llama_token best = (llama_token) (std::max_element(r.begin(), r.end()) - r.begin());  // first maximum
                gen.push_back(best);
                if (llama_vocab_is_eog(vocab, best) || s + 1 == steps) break;
                llama_batch b = llama_batch_get_one(&gen.back(), 1);
                if (llama_decode(ctx, b)) die("decode failed");
                take(-1);
            }
            llama_free(ctx);

            const uint32_t nrows = (uint32_t) rows.size();
            const uint32_t nfull_rows = std::min<uint32_t>(nrows, (uint32_t) (prompt.size() - 1 + n_full));
            FILE * f = fopen((dir + "/" + l.name + ".bin").c_str(), "wb");
            if (!f) die("cannot write in " + dir);
            uint32_t hdr[7] = {1, (uint32_t) n_vocab, (uint32_t) prompt.size(), (uint32_t) gen.size(), (uint32_t) n_full, (uint32_t) topk,
                               (kv32 ? 1u : 0u) | (single ? 2u : 0u)};
            const std::string what = l.name + ".bin";
            put(f, "BPLR", 4, what);
            put(f, hdr, 28, what);
            put(f, prompt.data(), 4 * prompt.size(), what);
            put(f, gen.data(), 4 * gen.size(), what);
            std::vector<int32_t> idx(n_vocab);
            for (auto & r : rows) {
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                                  [&](int x, int y) { return r[x] > r[y] || (r[x] == r[y] && x < y); });
                std::vector<float> v(topk);
                for (int k = 0; k < topk; k++) v[k] = r[idx[k]];
                put(f, idx.data(), 4 * (size_t) topk, what);
                put(f, v.data(), 4 * (size_t) topk, what);
            }
            for (uint32_t i = 0; i < nfull_rows; i++) put(f, rows[i].data(), 4 * (size_t) n_vocab, what);
            if (fclose(f) != 0) die("closing " + what + " failed");
            fprintf(stderr, "%s: %zu prompt tokens, %zu generated, %u full logit rows\n", l.name.c_str(), prompt.size(), gen.size(), nfull_rows);
        }
    } else {
        die("unknown mode " + mode);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
