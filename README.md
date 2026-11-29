# BrowsePrivateLLM

A from-scratch CPU inference engine for GGUF language models, compiled to WebAssembly, that runs in a browser tab with no server, no GPU and no API key. The goals are independently verifiable numerical parity with llama.cpp, browser-level privacy controls, and local document retrieval with the same engine.

The first target model is Qwen3-0.6B. The engine is Zig with the hot kernels in C (`wasm_simd128.h` intrinsics) built by `zig cc`, targeting `wasm32-freestanding` with no libc.

## Current state

The repository contains the Q8_0 kernel package: activation quantisation, GGUF Q8_0 repacking with validation, and matrix-vector kernels in scalar, SIMD128 and relaxed-SIMD builds, single-threaded and on shared memory with Web-Worker-style threads, plus a native build of the same source. Every kernel is tested on every output element against a float64 reference, the WebAssembly scalar build is bit-identical to the native build, and the threaded builds are bit-identical at 1, 2, 4 and 8 workers. The full forward pass, tokenizer, GGUF reader and browser app follow the phases in [docs/roadmap.md](docs/roadmap.md).

## Quick start

Needs Python 3 (for the pinned Zig toolchain) and Node.js 18 or newer. Works on Linux, macOS, Kaggle and Colab.

```bash
git clone https://github.com/satish-singg/BrowserPrivateLLM.git
cd BrowserPrivateLLM
bash scripts/00_setup.sh      # installs Zig 0.17.1 into .venv/ (or .tools/zig/)
bash scripts/05_test_node.sh  # builds all variants, runs every correctness test
bash scripts/07_bench.sh      # steady-state benchmarks, saved to benchmarks/results/
```

Every script finds the project root from its own location, writes its log to `logs/`, is safe to re-run, and says when its work is already done.

## Layout

```text
BrowserPrivateLLM/
├── engine/kernels/       fp16.h, q8_0.c (one source, five builds)
├── tests/native/         test_kernels.c (native build of the kernels)
├── tests/node/           common.mjs, test_native_parity.mjs, test_fp16.mjs, test_q8_0.mjs, test_threads.mjs, bench_q8_0.mjs
├── scripts/              lib.sh, 00_setup.sh, 03_build_engine.sh, 04_test_native.sh, 05_test_node.sh, 07_bench.sh
├── benchmarks/results/   saved benchmark runs
├── docs/                 architecture.md, kernels.md, testing.md, roadmap.md, models.md
├── build/                generated .wasm files (git-ignored)
└── logs/                 script logs (git-ignored)
```

| Script | What it does |
| --- | --- |
| `00_setup.sh` | Installs the pinned Zig 0.17.1 inside the project (pip, or the ziglang.org tarball) and checks Node.js |
| `03_build_engine.sh` | Builds the five WebAssembly variants into `build/`; rebuilds only when sources, flags or the compiler version change |
| `04_test_native.sh` | Builds the kernels for the host CPU and runs the native tests; writes the fixture output for the native-vs-WebAssembly parity test |
| `05_test_node.sh` | Runs the native tests, then the parity, fp16, Q8_0 and thread tests in Node.js; exits non-zero on any failure |
| `07_bench.sh` | Single-thread benchmarks on 6.4 MiB and 272 MiB matrices, then 1-8 workers; saves a timestamped result file |

## Documentation

- [docs/architecture.md](docs/architecture.md): how the engine, workers, memory and browser app fit together
- [docs/kernels.md](docs/kernels.md): weight layouts, builds, exports and the numerical guarantees of each kernel
- [docs/testing.md](docs/testing.md): every correctness gate and how benchmarks are measured
- [docs/roadmap.md](docs/roadmap.md): the build phases and the test that closes each one
- [docs/models.md](docs/models.md): which open models follow Qwen3-0.6B, and what each needs from the engine
