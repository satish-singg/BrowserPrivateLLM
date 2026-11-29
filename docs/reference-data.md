# Reference data

Phase 2 produces everything the engine is tested against, from pinned inputs, on a machine that can reach Hugging Face and GitHub. Nothing needs sudo.

## Pinned inputs

- **Models**: `config/models.json`. Each entry has an id, role, family, licence, provenance and its files, each pinned by Hugging Face repository, commit, path, size and SHA-256. Entries with `"enabled": false` (the embedding models) are fetched only with `--include-disabled` or `--only`. A model quantised locally rather than downloaded must say so in its `provenance` field together with the tool, commit and command that made it.
- **llama.cpp**: repository and commit in `config/models.json` (`e18d1b21505423004e48b85403e3c699407e97c1`), fetched by commit into `.tools/llama.cpp-e18d1b215054/`.
- **Python packages**: versions in `config/models.json` (`tokenizers` 0.23.3, numpy 2.x, and gguf-py's dependencies), installed into `.venv/`.
- **Prompts**: `config/reference_prompts.json`: six prompts (three chat prompts in the non-thinking Qwen3 template, including Hindi; three raw continuations, one of a single word), 64 greedy steps, full logits for 16 rows, top 20 for every row.

## Running it

```bash
bash scripts/00_setup.sh
bash scripts/01_fetch_models.sh
bash scripts/02_build_reference.sh
```

`01_fetch_models.sh` downloads from `https://huggingface.co/<repo>/resolve/<commit>/<path>` with Range resumption and verifies size and SHA-256 before a file is renamed into place; a mismatch keeps the bytes as `<file>.bad` and prints the actual hash. `HF_ENDPOINT` overrides the host; `HF_TOKEN` is sent if set (the pinned models are public). `models/<id>/manifest.json` records the URL, the host that served the bytes after redirects, size, hash and time.

`02_build_reference.sh` builds `bpl_reference` with the system C/C++ compiler, or with the pinned Zig when there is none (`BPL_USE_ZIG=1` forces it); CMake and Ninja come from the system or from pip. llama.cpp is built static, CPU only, OpenMP off, with no network code. The script first runs the whole pipeline offline on a synthetic tiny Qwen3 model (`make_tiny_qwen3.py`), then on each enabled chat model. Every step is stamped with the hashes of its inputs and skipped when they are unchanged.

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
  deq/<prompt>.npy      float64 Qwen3 forward pass on the dequantized weights: f32 logits for every row
  deq/<prompt>.json     cosine, max difference over logit std, greedy agreement, top-5 overlap vs llama.cpp
  summary.json          llama.cpp commit, bpl_reference SHA-256, machine and ggml CPU features, package
                        versions, prompt and generated tokens and text, every metric
reference/tokenizer/<tokenizer id>/
  corpus.tsv            2,213 strings (categories in tools/reference/tokenizer_corpus.py)
  hf.tsv                Hugging Face tokenizer ids (the oracle)
  llama_<model id>.tsv  llama.cpp tokenizer ids
  fixture.jsonl         {"name", "parse_special", "text", "ids"} per string: the engine's tokenizer test
  report_<model id>.json  where llama.cpp disagrees with the oracle, by category, with examples
```

### BPLR format (`*.bin`)

Little-endian. `"BPLR"`, then u32 version (1), n_vocab, n_prompt, n_gen, n_full, topk, flags (bit 0: f32 KV cache; bit 1: single-token prefill); i32 prompt tokens; i32 generated tokens. There are `n_prompt + n_gen - 1` logit rows: row i < n_prompt is the output at prompt position i, and row `n_prompt - 1 + j` predicts generated token j. For each row: topk i32 ids and topk f32 logits, in descending order with ties broken by lower id. Then f32 full logits for rows `0 .. n_prompt - 2 + n_full`, clipped to the row count. `tools/reference/refbin.py` reads it.

Greedy decoding takes the first maximum (lowest id on ties) and stops after an end-of-generation token or 64 tokens.

### Tokenizer corpus

English prose, contractions and case, numbers, whitespace runs, punctuation, code, eleven scripts (Han, Hiragana, Katakana, Hangul, Devanagari, Tamil, Arabic, Hebrew, Cyrillic, Greek, Thai) and real sentences in them, emoji including skin tones, ZWJ sequences, flags and keycaps, NFC and NFD forms of the same text, zero-width and bidirectional controls, special-token text both parsed and as plain text, the chat template, URLs and paths, mixed-language lines, random code points, and eight long inputs of 5,000 to 60,000 characters. `parse_special = 1` means special-token text becomes the special token; `0` means it is tokenized as ordinary text (Hugging Face `encode_special_tokens = True`). No special tokens are added: chat formatting is spelled out in the text.

### Embedding models

The embedding entries stay disabled until the retrieval phase. Their reference run must establish from the oracle tokenizer whether the input sequence ends with `<|endoftext|>` (id 151643), since the tokenizer configuration names `<|im_end|>` as end-of-sequence token and `<|endoftext|>` as padding without an explicit add-EOS setting.
