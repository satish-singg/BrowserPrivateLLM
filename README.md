# BrowsePrivateLLM

**Try it: [quantum-rishi.in](https://quantum-rishi.in)** (a desktop browser with about 2 GB of free memory; the model downloads once, 378 or 610 MiB).

By [Satish Kumar Singh](https://www.linkedin.com/in/satishsing).

A from-scratch CPU inference engine for GGUF language models, compiled to WebAssembly, that runs in a browser tab with no server, no GPU and no API key. The goals are numerical parity with llama.cpp that anyone can check, privacy controls the browser enforces rather than promises, and local document retrieval with the same engine.

The first target model is Qwen3-0.6B. The kernels are C (`wasm_simd128.h` intrinsics) built by `zig cc` for `wasm32-freestanding` with no libc and no libm; the same source also builds natively for parity tests.

## Current state

- **Q8_0 kernel package.** Numerics that follow ggml exactly where ggml is exact: activations quantised with fp16 scales by any of the three quantisers in the pinned ggml, checked against ggml's own code. A checked API over unchecked fast kernels: every call validates bounds, alignment, overlap of every pair of buffers, activation values and the tensor descriptor, and only runs on tensors that were fully and correctly ingested. Scalar, SIMD128 and relaxed-SIMD builds, single-threaded and on shared memory, plus a native build. A persistent worker pool with validated partitions, cancellation while a job runs, failure detection and guarded per-worker stacks.
- **Reference pipeline.** Pinned model files, a pinned llama.cpp build with a dump tool, an independent float64 model (Qwen3 or Llama) on the dequantized weights checked against llama.cpp sub-layer by sub-layer, a GGUF inventory and a 2,213-string tokenizer corpus with Hugging Face oracle ids. Every step is recorded with the hashes of its inputs, scripts and outputs. It runs offline on a synthetic tiny Qwen3 model and, on a machine that reaches Hugging Face, on the real models.

- **Tokenizer.** Qwen2 / Qwen3 and SmolLM byte-level BPE in freestanding C, native and as a 67 KB WebAssembly module: added tokens, NFC (Qwen) and each pre-tokenizer exactly as the Hugging Face tokenizer applies them (Unicode tables generated from the versions it uses and checked against it on every code point), streaming UTF-8 decoding. It matches the Hugging Face ids on all 2,213 strings of the Qwen3 fixture.

- **Native engine.** A validated GGUF reader and a dense transformer runtime (Qwen3 and Llama / SmolLM2 families) in freestanding C, following llama.cpp's arithmetic order; on Qwen3-0.6B Q8_0 every operation matches llama.cpp to within 4.2e-6 given the same input, the embedding is bit-exact, and the whole model lands as close to llama.cpp as an independent float64 implementation does, with the same greedy tokens wherever llama.cpp's choice is not a near-tie.

- **WebAssembly engine.** The whole engine as one 115 KB module with a plain JavaScript host; in Node the scalar build reproduces the native engine bit for bit and the SIMD build passes the same gates against llama.cpp.

- **Browser app.** A chat page that downloads Qwen3-0.6B (Q4_K_M or Q8_0), Qwen3-1.7B (Q4_K_M), SmolLM2-135M / 360M (Q8_0) or SmolLM2-1.7B (Q4_K_M) once into the browser's private storage (resumable, SHA-256 checked) or reads a GGUF file you pick, and runs it in the tab with the WebAssembly engine ([docs/app.md](docs/app.md)). It runs the engine on several threads (at most 4) where the page is cross-origin isolated and the device has more than one core. Every push runs the tests in GitHub Actions (`.github/workflows/test.yml`); when they pass on `main`, the site is published at https://quantum-rishi.in on Cloudflare Pages (`.github/workflows/deploy.yml`).

The phases are in [docs/roadmap.md](docs/roadmap.md).

## Quick start

Needs Python 3. `00_setup.sh` installs the pinned Zig and, when the machine has no Node.js 22 or newer, Node.js 22 LTS into `.tools/node/` (verified against nodejs.org's published SHA-256). Works on Linux and macOS laptops, rented machines, Kaggle and Colab; nothing needs sudo.

```bash
git clone https://github.com/satish-singg/BrowserPrivateLLM.git
cd BrowserPrivateLLM
bash scripts/00_setup.sh            # pinned Zig 0.17.1 into .venv/ (or .tools/zig/)
bash scripts/05_test_node.sh        # builds every kernel variant and runs the kernel tests
bash scripts/07_bench.sh            # benchmarks, saved to benchmarks/results/
```

The chat app in your browser (Chrome, Edge or Firefox on the same computer):

```bash
bash scripts/09_serve_app.sh        # then open http://127.0.0.1:8080/app/
```

Reference data, on a machine that can reach huggingface.co:

```bash
bash scripts/01_fetch_models.sh     # pinned GGUF and tokenizer files into models/, SHA-256 verified
bash scripts/02_build_reference.sh  # pinned llama.cpp build, then reference/ for every enabled model
bash scripts/06_test_tokenizer.sh   # tokenizer tests, including each fetched model's own vocabulary
bash scripts/08_test_model.sh       # GGUF reader and runtime against llama.cpp, every fetched model
```

The tokenizer and model tests also run without the models, on the tiny test models (`02_build_reference.sh --tiny-only` provides what they need).

Every script finds the project root from its own location, writes its log to `logs/`, is safe to re-run, resumes where it stopped and says when all its work is already finished.

## Layout

```text
BrowserPrivateLLM/
├── engine/kernels/        q8_0.c, fp16.h, status.h, arena.h (one source, five WebAssembly builds + native)
├── engine/tokenizer/      tokenizer.c, tokenizer.h, unicode_tables.h (generated)
├── engine/gguf/           gguf.c, gguf.h
├── engine/runtime/        dense.c, dense.h (Qwen3 and Llama families), bpl_math.h
├── app/                   the browser app: index.html, main.mjs, worker.mjs, engine.mjs (host of the WebAssembly
│                          engine, shared with the tests), chat.mjs, sha256.mjs, models.mjs
├── tests/native/          test_kernels.c, test_arena_tu.c, test_tokenizer.c, test_gguf.c, test_dense.c
├── tests/node/            common.mjs, pool.mjs, pool_worker.mjs, test_*.mjs, bench_q8_0.mjs
├── tests/browser/         test_app.py (the app in headless Chrome)
├── tests/reference/       test_fetch_models.py, test_act_emulation.py
├── tests/tokenizer/       qwen3_fixture.jsonl.gz (from the real-model reference run), qwen3_overlay.json
├── tools/reference/       fetch_models.py, bpl_reference.cpp + CMakeLists.txt, build_reference.py, dense_model.py,
│                          dense_layers.py, dense_numpy.py, ggml_emul.py, gguf_inventory.py, tokenizer_corpus.py,
│                          tok_vectors.py, check_gguf_reader.py, check_generate.py, make_tiny_model.py, refbin.py
├── tools/unicode/         gen_unicode_tables.py
├── tools/serve_app.py     local static server for the app
├── config/                models.json (pinned files), reference_prompts.json
├── .github/workflows/     test.yml
├── scripts/               lib.sh and the numbered scripts below
├── benchmarks/results/    saved benchmark runs (text and JSON)
├── docs/                  see below
├── models/                downloaded model files (git-ignored)
├── reference/             generated reference data (git-ignored)
├── build/                 .wasm files and build/reference/ (git-ignored)
└── logs/                  script logs (git-ignored)
```

| Script | What it does |
| --- | --- |
| `00_setup.sh` | Installs the pinned Zig inside the project, and Node.js 22 LTS into `.tools/node/` if no Node.js 22+ is present |
| `01_fetch_models.sh` | Downloads the enabled entries of `config/models.json` with HTTP Range resumption; verifies size and SHA-256; `--only ID,...` and `--include-disabled` |
| `02_build_reference.sh` | Fetches llama.cpp at the pinned commit, builds `bpl_reference` (system compiler or Zig), runs the tiny-model check, then produces `reference/` for each model; `--models ID,...`, `--threads N`, `--tiny-only` |
| `03_build_engine.sh` | Builds the five WebAssembly kernel variants, `tokenizer.wasm` and the whole engine (`engine_scalar.wasm`, `engine_simd.wasm`, and the threaded `engine_simd_mt.wasm`) into `build/`, with the exact compiler command next to each file; rebuilds only when sources, flags or the compiler change |
| `04_test_native.sh` | Builds and runs the native kernel tests, including a host in a separate translation unit; writes the fixture for the native-vs-WebAssembly parity test |
| `05_test_node.sh` | Native tests, then parity, fp16, Q8_0 and thread tests in Node.js, the Q8_0 parity test against the pinned ggml (when `build/reference/` exists), then the offline fetcher test; exits non-zero on any failure |
| `06_test_tokenizer.sh` | Tokenizer tests natively and as WebAssembly: Unicode tables against the oracle, lossy UTF-8, the committed Qwen3 fixture, the tiny model's fixture, and every fetched model on its own vocabulary |
| `07_bench.sh` | Kernel benchmark on every Qwen3-0.6B tensor shape (synthetic, and real tensors when the model is present) and 1-8 workers on a 272 MiB matrix; whole-model prompt and decode tokens/s with 1, 2, 4, ... threads on every fetched model (`--engine` or `--kernels` for one part) |
| `08_test_model.sh` | GGUF reader against `inventory.json` (and fuzzed on the tiny models); the runtime layer-local and whole-model against llama.cpp for every model with reference data, natively and as WebAssembly; `--models ID,...` |
| `09_serve_app.sh` | Builds the engine if needed and serves the app at `http://127.0.0.1:8080/app/` (`--port N`); says so if it is already being served |
| `10_test_app.sh` | The app's logic in Node, then the whole app in headless Chrome with the tiny model; `--online` adds the real Hugging Face downloads under the site's Content-Security-Policy |
| `11_build_site.sh` | Assembles the static site published at https://quantum-rishi.in in `build/site/` (`--serve N` previews it with a plain static server) |

## Documentation

- [docs/architecture.md](docs/architecture.md): engine, model runtimes, loading, job dispatch, threads, memory budget
- [docs/kernels.md](docs/kernels.md): checked API, tensor lifecycle, layouts, builds and their numerical guarantees
- [docs/tokenizer.md](docs/tokenizer.md): encoding steps, the Unicode data and its versions, memory, decoding
- [docs/runtime.md](docs/runtime.md): the GGUF reader's validation and the dense runtime's operations
- [docs/app.md](docs/app.md): the browser app, where the model is stored, and how a conversation is run
- [docs/testing.md](docs/testing.md): every correctness gate, tolerance types and the benchmark method
- [docs/reference-data.md](docs/reference-data.md): what phase 2 produces, file formats, how to run it
- [docs/privacy.md](docs/privacy.md): what the app enforces, what it only observes, storage encryption, documents
- [docs/models.md](docs/models.md): the model families after Qwen3-0.6B and what each needs
- [docs/roadmap.md](docs/roadmap.md): the build phases and the gate that closes each one
