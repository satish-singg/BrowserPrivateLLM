// bpl_reference - dumps reference data from the pinned llama.cpp for the engine's parity tests.
//
//   bpl_reference generate --model M.gguf --prompts P.tsv --out DIR [--steps 64] [--full 16] [--topk 20]
//                          [--threads 4] [--kv f32|f16] [--prefill batch|single]
//   bpl_reference tokenize --model M.gguf --in corpus.tsv --out tokens.tsv
//   bpl_reference info     --model M.gguf
//
// Input TSV lines (both modes): name <TAB> parse_special(0|1) <TAB> add_special(0|1|model) <TAB> hex(UTF-8 text)
//
// generate writes DIR/<name>.bin per prompt, little-endian:
//   char[4] "BPLR", u32 version=1, u32 n_vocab, u32 n_prompt, u32 n_gen, u32 n_full, u32 topk, u32 flags
//   i32 prompt_tokens[n_prompt], i32 gen_tokens[n_gen]
//   rows = n_prompt + n_gen - 1 logit rows: row i < n_prompt is the output at prompt position i (row
//   n_prompt-1 predicts gen_tokens[0]); row n_prompt-1+j predicts gen_tokens[j].
//   for each row: i32 topk_ids[topk], f32 topk_logits[topk]      (descending; ties by lower id)
//   f32 logits[n_full_rows][n_vocab] for rows [0, n_prompt - 1 + n_full) clipped to rows
// Greedy decoding is argmax over the logits (lowest id on ties); generation stops after an end-of-
// generation token or after --steps tokens. flags: bit0 = KV cache f32, bit1 = single-token prefill.
#include "llama.h"

#include <algorithm>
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
    llama_model * model = load_model(get(a, "model"), mode == "tokenize");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (mode == "info") {
        char buf[512];
        llama_model_desc(model, buf, sizeof buf);
        printf("desc\t%s\nn_vocab\t%d\nn_embd\t%d\nadd_bos\t%d\nadd_eos\t%d\neos\t%d\nsystem\t%s\n", buf, n_vocab, llama_model_n_embd(model),
               (int) llama_vocab_get_add_bos(vocab), (int) llama_vocab_get_add_eos(vocab), llama_vocab_eos(vocab), llama_print_system_info());
    } else if (mode == "tokenize") {
        auto lines = read_tsv(get(a, "in"));
        std::ofstream out(get(a, "out"));
        for (auto & l : lines) {
            auto t = tokenize(vocab, l);
            out << l.name << '\t';
            for (size_t i = 0; i < t.size(); i++) out << (i ? "," : "") << t[i];
            out << '\n';
        }
        fprintf(stderr, "tokenized %zu strings\n", lines.size());
    } else if (mode == "generate") {
        auto lines = read_tsv(get(a, "prompts"));
        const std::string dir = get(a, "out");
        const int steps = std::stoi(get(a, "steps", "64")), n_full = std::stoi(get(a, "full", "16"));
        const int topk = std::min(std::stoi(get(a, "topk", "20")), n_vocab), threads = std::stoi(get(a, "threads", "4"));
        const bool kv32 = get(a, "kv", "f32") == "f32", single = get(a, "prefill", "batch") == "single";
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
            fwrite("BPLR", 1, 4, f);
            fwrite(hdr, 4, 7, f);
            fwrite(prompt.data(), 4, prompt.size(), f);
            fwrite(gen.data(), 4, gen.size(), f);
            std::vector<int32_t> idx(n_vocab);
            for (auto & r : rows) {
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                                  [&](int x, int y) { return r[x] > r[y] || (r[x] == r[y] && x < y); });
                std::vector<float> v(topk);
                for (int k = 0; k < topk; k++) v[k] = r[idx[k]];
                fwrite(idx.data(), 4, topk, f);
                fwrite(v.data(), 4, topk, f);
            }
            for (uint32_t i = 0; i < nfull_rows; i++) fwrite(rows[i].data(), 4, n_vocab, f);
            fclose(f);
            fprintf(stderr, "%s: %zu prompt tokens, %zu generated, %u full logit rows\n", l.name.c_str(), prompt.size(), gen.size(), nfull_rows);
        }
    } else {
        die("unknown mode " + mode);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
