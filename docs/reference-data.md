# Reference data

Phase 2 produces everything the engine is tested against, from pinned inputs, on a machine that can reach Hugging Face and GitHub. Nothing needs sudo.

## Pinned inputs

- **Models**: `config/models.json`. Each entry has an id, role, family, licence, provenance and its files, each pinned by Hugging Face repository, commit, path, size and SHA-256; a file without a SHA-256 pin is refused. Entries with `"enabled": false` (the embedding models) are fetched only with `--include-disabled` or `--only`. A model quantised locally rather than downloaded must say so in its `provenance` field together with the tool, commit and command that made it.
- **llama.cpp**: repository and commit in `config/models.json` (`e18d1b21505423004e48b85403e3c699407e97c1`), fetched by commit into `.tools/llama.cpp-e18d1b215054/` and checked to be that commit.
- **Python packages**: versions in `config/models.json` (`tokenizers` 0.23.3, numpy 2.x, and gguf-py's dependencies), installed into `.venv/`.
- **Prompts**: `config/reference_prompts.json`: six prompts (three chat prompts in the non-thinking Qwen3 template, including Hindi; three raw continuations, one of a single word), 64 greedy steps, full logits for 16 rows, top 20 for every row.

## Running it

```bash
bash scripts/00_setup.sh
bash scripts/01_fetch_models.sh
bash scripts/02_build_reference.sh
```

**Fetching.** `01_fetch_models.sh` downloads from `https://huggingface.co/<repo>/resolve/<commit>/<path>` with Range resumption and verifies size and SHA-256 before a file is renamed into place; a mismatch keeps the bytes as `<file>.bad` and prints the actual hash. Redirects must stay on HTTPS. `HF_TOKEN`, if set, is sent only to the endpoint's own origin and removed from any redirect that leaves it (the pinned models are public and need no token); `HF_ENDPOINT` overrides the host. A resumed response must carry a `Content-Range` that starts where the partial file ends; truncated responses, ignored Range requests and wrong `Content-Range` headers share a budget of 32 attempts per file per run, and network errors get 8 retries with backoff, after which the script stops with a message and a re-run resumes. `<file>.verified` records the hash with the file's size and modification time, and a file that changed since is hashed again. `models/<id>/manifest.json` is rebuilt on every run: URL, the host that served the bytes, number of redirects, size, hash and time. A file that Hugging Face keeps in git rather than Git LFS (such as `tokenizer.json`) has no published SHA-256; it is pinned by its git object id instead (`git_oid`: SHA-1 of `blob <size>\0` and its bytes, the id Hugging Face lists), verified the same way.

**Building and running.** `02_build_reference.sh` builds `bpl_reference` with the system C/C++ compiler, or with the pinned Zig when there is none (`BPL_USE_ZIG=1` forces it); CMake and Ninja come from the system or from pip. llama.cpp is built static, CPU only, OpenMP off, with no network code, and models are loaded without weight repacking. The script first runs the whole pipeline offline on three synthetic tiny models (`make_tiny_model.py`): Qwen3 in Q8_0; Qwen3 of width 256 written in F32 and quantised by llama.cpp's own quantiser to Q4_K_M (Q4_K and Q6_K tensors, so the Q8_K activation path is covered); and SmolLM2's layout (`tiny-smollm`: Llama architecture, no QK-Norm, NORM RoPE, the `smollm` pre-tokenizer with a matching Hugging Face `tokenizer.json`) in Q8_0. Chat prompts use each family's template (`config/reference_prompts.json`: Qwen3's with an empty reasoning block, SmolLM2's with its default system message); Qwen3's runs keep the same step keys whatever other families are added. Then it runs on each enabled chat model. Every model and tokenizer file is hashed again and must match its pin before it is used.

**Resumption.** Each step writes a manifest to `reference/<id>/steps/<step>.json` with the hashes of its inputs (model, prompts, upstream outputs) and its parameters (thread count, quantiser policy), of the scripts that produce it (always including `build_reference.py` itself) and the `bpl_reference` binary, and of every output file. A step is skipped only when that key is unchanged and every recorded output still exists with its recorded hash; changing a script, deleting an output or editing one makes the step run again.

**Gates.** A failed gate ([testing.md](testing.md)) is recorded, the remaining steps still run, and the script ends with status 1 and the list of failures (also in `summary.json`). Failed steps are not recorded as done, so they run again next time.

## Outputs

```text
reference/<model id>/
  inventory.json        GGUF version, every metadata key (arrays: length, first items, SHA-256), every tensor
                        (type, shape in ggml order, offset, bytes), bytes per type, tied head, loader problems
  prompts.tsv           the prompts as bpl_reference input
  batch/<prompt>.bin    llama.cpp greedy run: whole-prompt prefill, f32 KV cache, flash attention off,
                        no weight repacking (the main reference)
  single/<prompt>.bin   first prompt with one-token-at-a-time prefill
  kv_f16/<prompt>.bin   first prompt with an f16 KV cache
  deq/<prompt>.npy      float64 forward pass (Qwen3 or Llama, dense_model.py) on the dequantized weights: f32 logits for every row
  deq/<prompt>_q8emu.npy  the same with llama.cpp's activation quantisation emulated before every matmul
  deq/<prompt>.json     both passes against llama.cpp (reported): relative L2, KL, cosine, max difference
                        over std, greedy agreement, top-5 overlap, worst row and its token
  deq/<first>_kv_f16.*  the same for the f16 KV cache run, with K (after RoPE) and V rounded to fp16 in both
                        float64 passes, as an f16 cache stores them
  layers/<prompt>.layers.bin  llama.cpp's output of every attention and FFN sub-layer, the inputs of their
                        last matmuls, the residual stream after each, and the final norm, for the prompt
                        positions ("BPLL" format version 3, see bpl_reference.cpp)
  layers/<prompt>.json  the layer-local comparison per sub-layer and stage, with and without activation
                        quantisation, and the quantisation flips behind each sub-layer's worst row
  steps/<step>.json     step manifests (inputs, scripts, outputs and their hashes)
  chat_template.jinja   the file's tokenizer.chat_template (fetched models), for the app's template test
  summary.json          model SHA-256, llama.cpp commit, bpl_reference SHA-256, the CPU backend's Q8_0
                        activation quantiser policy, machine and ggml CPU features, package versions,
                        prompt and generated tokens and text, every metric, tokenizer counts, failures
reference/tokenizer/<tokenizer id>/
  corpus.tsv            2,213 strings (categories in tools/reference/tokenizer_corpus.py)
  corpus_nfc.tsv        the same strings NFC-normalised
  hf.tsv                Hugging Face tokenizer ids (the oracle)
  llama_<model id>.tsv, llama_nfc_<model id>.tsv   llama.cpp tokenizer ids for both corpora
  fixture.jsonl         {"name", "parse_special", "text", "ids"} per string: the engine's tokenizer test
  report_<model id>.json  disagreements with the oracle: explained by NFC or unexplained, by category
```

The **quantiser policy** in `summary.json` (`ggml_ref`, `x86` or `arm`, see [kernels.md](kernels.md)) is found by comparing the CPU backend's Q8_0 activation quantiser with all three policies on 131,072 values including exact ties. Engine parity runs quantise activations with that policy, so the integer inputs to every matmul match llama.cpp's exactly.

`bpl_reference actquant` runs the CPU backend's Q8_0, Q8_1 and Q8_K activation quantisers on given rows (`tests/reference/test_act_emulation.py` uses it), `bpl_reference layers` records every sub-layer's output, the input of its last matmul and the residual stream after it, and `bpl_reference quantize` calls llama.cpp's quantiser (used for the tiny k-quant model). `bpl_reference kernels --in cases.bin --out results.bin` runs the pinned ggml Q8_0 code directly, without a model: both of ggml's activation quantisers and the CPU backend's `vec_dot` on given weights and activations. `tests/node/test_ggml_parity.mjs` uses it.

### BPLR format (`*.bin`)

Little-endian. `"BPLR"`, then u32 version (1), n_vocab, n_prompt, n_gen, n_full, topk, flags (bit 0: f32 KV cache; bit 1: single-token prefill); i32 prompt tokens; i32 generated tokens. There are `n_prompt + n_gen - 1` logit rows: row i < n_prompt is the output at prompt position i, and row `n_prompt - 1 + j` predicts generated token j. For each row: topk i32 ids and topk f32 logits, in descending order with ties broken by lower id. Then f32 full logits for rows `0 .. n_prompt - 2 + n_full`, clipped to the row count. `tools/reference/refbin.py` reads it. `bpl_reference` checks every option's range (steps, full rows, top-k, threads, KV type, prefill mode) and every write.

Greedy decoding takes the first maximum (lowest id on ties) and stops after an end-of-generation token or 64 tokens.

### Tokenizer corpus

English prose, contractions and case, numbers, whitespace runs, punctuation, code, eleven scripts (Han, Hiragana, Katakana, Hangul, Devanagari, Tamil, Arabic, Hebrew, Cyrillic, Greek, Thai) and real sentences in them, emoji including skin tones, ZWJ sequences, flags and keycaps, NFC and NFD forms of the same text, zero-width and bidirectional controls, special-token text both parsed and as plain text, the chat template, URLs and paths, mixed-language lines, random code points, and eight long inputs of 5,000 to 60,000 characters. `parse_special = 1` means special-token text becomes the special token; `0` means it is tokenized as ordinary text (Hugging Face `encode_special_tokens = True`). No special tokens are added: chat formatting is spelled out in the text.

### Embedding models

The embedding entries stay disabled until the retrieval phase. Their reference run must establish from the oracle tokenizer whether the input sequence ends with `<|endoftext|>` (id 151643), since the tokenizer configuration names `<|im_end|>` as end-of-sequence token and `<|endoftext|>` as padding without an explicit add-EOS setting.
