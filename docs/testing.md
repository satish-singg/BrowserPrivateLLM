# Testing

Every comparison uses a reference with the same weights, so quantisation error is reported separately and never counted against the engine. Gates are checked on every output element, never on a sample.

## Kernel tests (`scripts/04_test_native.sh`, `scripts/05_test_node.sh`)

| Test | Reference | Gate |
| --- | --- | --- |
| `test_kernels.c` (native) | float64 reference in C | fp16 exhaustive; repack validation incl. K checks; every row of a 1,027 x 1,024 matrix within the per-row bound; each row alone equals its value in a group of four |
| `test_native_parity.mjs` | Native build output on the same deterministic matrix | WebAssembly scalar build bit-identical to native, both layouts |
| `test_fp16.mjs` | Independent JavaScript decoder | All 65,536 binary16 encodings exact in every build (NaN checked as NaN; signed zero checked) |
| `test_q8_0.mjs`: activation quantiser | JavaScript port of ggml `quantize_row_q8_0` | Identical int8 values and f32 scales, including exact .5 rounding boundaries; all values in [-127, 127] |
| `test_q8_0.mjs`: matmul | float64 dot products of the same quantised values | Every row: `|ref - got| <= 1e-5 * mag`, where `mag` is the row's sum of absolute term values |
| `test_q8_0.mjs`: layouts | GGUF-layout output of the same build | Rows-layout output bit-identical; each row computed alone bit-identical to its value in a group of four |
| `test_q8_0.mjs`: special rows | - | All-zero row gives exactly 0; subnormal-scale and near-maximum-scale rows pass the matmul gate |
| `test_q8_0.mjs`: repack validation | - | -128 rejected in either half of a block; Inf and NaN scales rejected; K = 0 or not a multiple of 32 rejected; subnormal and -0 scales accepted |
| `test_q8_0.mjs`: relaxed probe | Exact integer answer | `probe_block_dot() == -20906` in every build |
| `test_threads.mjs` | Single-thread output on the same memory | All outputs bit-identical at 1, 2, 4 and 8 workers, both layouts, SIMD128 and relaxed builds |
| `test_threads.mjs`: instantiation | - | Initialised static data not reset by later instances; per-worker stack canaries intact |

Shapes: 1,536 x 1,024 and 512 x 3,072 for the matmul tests (the two Qwen3-0.6B row lengths), 8,192 x 1,024 for the thread tests.

The per-row bound follows how float rounding error actually grows: with the sum of absolute terms as the scale, a row of large values cannot loosen the bound for a row of small ones.

## Model-level gates (later phases)

| What is checked | Reference | Gate |
| --- | --- | --- |
| GGUF reader | llama.cpp `gguf-py` on the same file | Identical tensor names, types, shapes and offsets |
| Tokenizer | Hugging Face tokenizer | Identical IDs on at least 2,000 strings: code, Hindi, Cyrillic, emoji, odd whitespace, special tokens, the chat template |
| Full model, exact path | llama.cpp CPU, same GGUF | 64/64 greedy tokens on 20 prompts, and the scale-sensitive gates: relative L2 error of the logits <= 1e-3 and KL divergence of the softmax <= 1e-3 (cosine and argmax alone cannot see a wrong logit scale) |
| Full model, fast path | Same | Relative L2 and KL reported; token agreement reported |
| KV cache | The same prompt recomputed without the cache, K/V rounded to fp16 the same way | Max relative error <= 1e-5 |
| Batched prefill | Token-by-token prefill | Max relative error <= 1e-5 and 64/64 greedy tokens |
| Threads | 1 thread | Bit-identical |
| Embeddings | sentence-transformers, same model | Cosine >= 0.999 per vector; same top-5 ranking on a fixed retrieval set |
| Quantisation error | PyTorch BF16 | Reported, never gated |

Robustness tests cover truncated and malformed GGUF files, wrong shapes, unsupported tensor types, out-of-range metadata, prompts longer than the context and interrupted downloads: each must fail with a clear message.

## Benchmarks (`scripts/07_bench.sh`)

- Single thread, steady state (warm-up excluded), every build and both layouts, on a 6.4 MiB matrix (cache-resident) and a 272 MiB matrix (streams from DRAM). The repack rate is reported alongside, since the Rows layout must pay for its one-time repack.
- Threads: 1, 2, 4 and 8 persistent workers on the 272 MiB matrix; worker spawn and instantiation are timed separately from steady-state throughput; barrier round-trip time is measured with a one-row-per-worker job.
- Each run records the date, Node.js version, CPU model, logical CPU count and Zig version, and is saved under `benchmarks/results/`.
