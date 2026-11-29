# BrowsePrivateLLM

A from-scratch CPU inference engine for GGUF language models, compiled to WebAssembly, that runs in a browser tab with no server, no GPU and no API key. The goals are numerical parity with llama.cpp that anyone can check, privacy controls the browser enforces rather than promises, and local document retrieval with the same engine.

The first target model is Qwen3-0.6B. The kernels are C (`wasm_simd128.h` intrinsics) built by `zig cc` for `wasm32-freestanding` with no libc and no libm; the same source also builds natively for parity tests.

## Current state

- **Q8_0 kernel package.** Numerics that follow ggml exactly where ggml is exact: activations quantised with fp16 scales by any of the three quantisers in the pinned ggml, checked against ggml's own code. A checked API over unchecked fast kernels: every call validates bounds, alignment, overlap of every pair of buffers, activation values and the tensor descriptor, and only runs on tensors that were fully and correctly ingested. Scalar, SIMD128 and relaxed-SIMD builds, single-threaded and on shared memory, plus a native build. A persistent worker pool with validated partitions, cancellation while a job runs, failure detection and guarded per-worker stacks.
- **Reference pipeline.** Pinned model files, a pinned llama.cpp build with a dump tool, an independent float64 Qwen3 on the dequantized weights checked against llama.cpp sub-layer by sub-layer, a GGUF inventory and a 2,213-string tokenizer corpus with Hugging Face oracle ids. Every step is recorded with the hashes of its inputs, scripts and outputs. It runs offline on a synthetic tiny Qwen3 model and, on a machine that reaches Hugging Face, on the real models.

No model runs end to end yet: the tokenizer, GGUF reader, forward pass and browser app are the next phases. Every push runs the tests in GitHub Actions (`.github/workflows/test.yml`).

The phases are in [docs/roadmap.md](docs/roadmap.md).

## Quick start

Needs Python 3. `00_setup.sh` installs the pinned Zig and, when the machine has no Node.js 18 or newer, Node.js 22 LTS into `.tools/node/` (verified against nodejs.org's published SHA-256). Works on Linux and macOS laptops, rented machines, Kaggle and Colab; nothing needs sudo.

```bash
git clone https://github.com/satish-singg/BrowserPrivateLLM.git
cd BrowserPrivateLLM
bash scripts/00_setup.sh            # pinned Zig 0.17.1 into .venv/ (or .tools/zig/)
bash scripts/05_test_node.sh        # builds every variant and runs every correctness test
bash scripts/07_bench.sh            # benchmarks, saved to benchmarks/results/
```

Reference data, on a machine that can reach huggingface.co:

```bash
bash scripts/01_fetch_models.sh     # pinned GGUF and tokenizer files into models/, SHA-256 verified
bash scripts/02_build_reference.sh  # pinned llama.cpp build, then reference/ for every enabled model
```

Every script finds the project root from its own location, writes its log to `logs/`, is safe to re-run, resumes where it stopped and says when all its work is already finished.

## Layout

```text
BrowserPrivateLLM/
├── engine/kernels/        q8_0.c, fp16.h, status.h, arena.h (one source, five WebAssembly builds + native)
├── tests/native/          test_kernels.c, test_arena_tu.c
├── tests/node/            common.mjs, pool.mjs, pool_worker.mjs, test_*.mjs, bench_q8_0.mjs
├── tests/reference/       test_fetch_models.py
├── tools/reference/       fetch_models.py, bpl_reference.cpp + CMakeLists.txt, build_reference.py,
│                          qwen3_numpy.py, gguf_inventory.py, tokenizer_corpus.py, make_tiny_qwen3.py, refbin.py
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
| `00_setup.sh` | Installs the pinned Zig inside the project, and Node.js 22 LTS into `.tools/node/` if no Node.js 18+ is present |
| `01_fetch_models.sh` | Downloads the enabled entries of `config/models.json` with HTTP Range resumption; verifies size and SHA-256; `--only ID,...` and `--include-disabled` |
| `02_build_reference.sh` | Fetches llama.cpp at the pinned commit, builds `bpl_reference` (system compiler or Zig), runs the tiny-model check, then produces `reference/` for each model; `--models ID,...`, `--threads N`, `--tiny-only` |
| `03_build_engine.sh` | Builds the five WebAssembly variants into `build/`, with the exact compiler command next to each file; rebuilds only when sources, flags or the compiler change |
| `04_test_native.sh` | Builds and runs the native kernel tests, including a host in a separate translation unit; writes the fixture for the native-vs-WebAssembly parity test |
| `05_test_node.sh` | Native tests, then parity, fp16, Q8_0 and thread tests in Node.js, the Q8_0 parity test against the pinned ggml (when `build/reference/` exists), then the offline fetcher test; exits non-zero on any failure |
| `07_bench.sh` | Single-thread benchmark on every Qwen3-0.6B tensor shape (synthetic, and real tensors when the model is present), then 1-8 workers on a 272 MiB matrix |

## Documentation

- [docs/architecture.md](docs/architecture.md): engine, model runtimes, loading, job dispatch, threads, memory budget
- [docs/kernels.md](docs/kernels.md): checked API, tensor lifecycle, layouts, builds and their numerical guarantees
- [docs/testing.md](docs/testing.md): every correctness gate, tolerance types and the benchmark method
- [docs/reference-data.md](docs/reference-data.md): what phase 2 produces, file formats, how to run it
- [docs/privacy.md](docs/privacy.md): what the app enforces, what it only observes, storage encryption, documents
- [docs/models.md](docs/models.md): the model families after Qwen3-0.6B and what each needs
- [docs/roadmap.md](docs/roadmap.md): the build phases and the gate that closes each one
