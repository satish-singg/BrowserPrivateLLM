# Roadmap

Each phase closes when its gate passes ([testing.md](testing.md)); there are no dates. Qwen3-0.6B Q8_0 runs natively and is verified against llama.cpp (phase 4); the next milestone is the same model chatting in the browser (phases 5 and 6), before the smaller Q4_K_M file (phase 7).

## Phases

1. **Kernel package (done).** Q8_0 numerics matching ggml: fp16 activation scales and the three ggml quantiser policies, verified against the pinned ggml's own quantisers and `vec_dot`. Checked API over unchecked kernels: arena bounds, alignment, every `restrict` pair, activation validation, descriptor re-validation, a registry of live tensors, transactional block-aware ingest; scalar, SIMD128 and relaxed builds plus native; the relaxed probe; persistent worker pool with validated partitions, tiles with a heartbeat, cancellation while running, failure detection and guarded stacks. Gate: `05_test_node.sh` and the CI workflow.
2. **Reference data (done).** `01_fetch_models.sh` and `02_build_reference.sh` on a machine that reaches Hugging Face (the JioPC): pinned Qwen3-0.6B Q8_0 and Q4_K_M, llama.cpp runs, float64 dequantized reference, GGUF inventories, tokenizer fixture ([reference-data.md](reference-data.md)). The self-checks pass on both Qwen3-0.6B files, including the layer-local cross-check. Gate: the pipeline's self-checks pass on both Qwen3-0.6B files.
3. **Tokenizer (done).** Byte-level BPE with the exact Qwen2 pre-tokenizer split and character classes, NFC normalisation as the oracle applies it, added-token matching with and without special parsing, streaming decoding of partial UTF-8 across tokens; freestanding C, native and WebAssembly ([tokenizer.md](tokenizer.md)). Gate: `06_test_tokenizer.sh` passes on Qwen3-0.6B's own GGUF vocabulary (Q8_0 and Q4_K_M): 2,213 / 2,213 natively and as WebAssembly.
4. **Native Qwen3-0.6B Q8_0, verified (done).** GGUF reader with full validation, matched against `inventory.json` and fuzzed; the Qwen3 `ModelRuntime` (RMSNorm, QK-Norm, NEOX RoPE, grouped-query attention, SwiGLU, tied head, f32 and fp16 KV cache) following llama.cpp's arithmetic order; `prefill` and `step` through one `eval`; greedy argmax; freestanding math ([runtime.md](runtime.md)). Gate: `08_test_model.sh` passes on Qwen3-0.6B Q8_0: layer-local bounds on every prompt, and on every prompt and variant (batch, single-token prefill bit-identical to batched, fp16 KV) median relative L2 and KL within the bounds scaled by the float64 reference, teacher-forced top-1 equal except within a row's own rounding noise, greedy equal or diverging only at such a row.
5. **WebAssembly, SIMD and threads for the whole model.** The phase 4 engine as WebAssembly in Node (single-threaded scalar and SIMD128 builds pass, the scalar one bit-identical to native; threads, SIMD for the non-matmul operations and batched prefill tiles are next): scalar bit-identical to native; SIMD128 for RMSNorm, softmax, RoPE, SiLU and attention; the worker pool driving every job; batched prefill in tiles of 8-16 tokens. Gate: all phase 4 gates in every build; bit-identical across 1, 2, 4, 8 workers; prefill at least 2x faster than token by token.
6. **Browser app.** (Working with the single-threaded engine: download into OPFS with resume and SHA-256, load from storage or a picked file, streaming chat with the Qwen3 template, thinking toggle, Stop, KV reuse across turns, attached text files, a selectable context; [app.md](app.md).) Coordinator worker; resumable chunked download into OPFS with incremental SHA-256; `navigator.storage.estimate()` and `persist()` with clear messages for quota, eviction and interrupted writes; build selection by running the probes; the privacy model of [privacy.md](privacy.md); streaming chat with the Qwen3 template, thinking toggle, stop button and KV kept across turns. Gate: works offline after reload in Chrome and Firefox; Safari runs the SIMD128 build; the ledger shows no requests after the model is stored.
7. **Q4_K_M.** Q4_K, Q5_K and Q6_K, plus Q5_0, Q5_1 and Q4_0 for the fallback tensors; Q8_K activation quantisation with per-block sums. Q4_K and Q5_K subtract `min * block_sum(x)` per sub-block; Q6_K stores q + 32, so subtract `32 * block_sum(x)`. Gate: the phase 4 gates on the Q4_K_M file, natively and in every WebAssembly build.
8. **In-browser self-test and benchmark page.** A subset of the phase 2 fixtures shipped with the app; results shown and exportable as JSON, never uploaded.
9. **Ask your files.** Text from .txt, .md and code, then PDF text through PDF.js in an isolated worker; chunks of 300-500 tokens with overlap; Qwen3-Embedding-0.6B and optionally the reranker ([models.md](models.md)). Each index stores its configuration (model hash, tokenizer hash, instruction version, chunking version, vector precision, normalisation) and is rebuilt when any of them changes. Gate: embedding parity; retrieval recall, page-citation correctness and refusal on unanswerable questions over a fixed question set.
10. **Saved prompt state and encrypted history.** KV snapshots with manifests and AES-GCM storage encryption as in [privacy.md](privacy.md).
11. **More models.** In the order of [models.md](models.md); each joins the app only after passing the same gates.
12. **Optional.** A Pyodide Python sandbox.

## Sizes and memory (MiB)

| File | Size |
| --- | --- |
| Qwen3-0.6B Q8_0 (Unsloth) | 609.8 |
| Qwen3-0.6B Q4_K_M (Unsloth) | 378.3 |
| Qwen3-Embedding-0.6B Q8_0 (official) | 609.5 |
| Qwen3-Embedding-0.6B f16 (official) | 1,142.1 |

The fp16 KV cache of Qwen3-0.6B holds 57,344 values per token (112 KiB): 112 MiB at 1,024 tokens, 224 MiB at 2,048, 448 MiB at 4,096. With both models at Q4_K_M and a 2,048-token context the desktop budget is about 1.0 GiB of the 4 GiB wasm32 limit. The default context is 2,048 tokens, raised to 4,096 once memory is measured in the browser. iOS Safari gives pages far less memory and is not a supported target; it is revisited only after desktop measurements exist.

## Speed expectations

Decode reads every weight and the KV cache once per token. On a dual-channel DDR4-3200 laptop (51.2 GB/s peak, typically 30-40 GB/s achievable natively), Qwen3-0.6B Q4_K_M at a 2,048-token context reads about 600 MiB per token, so 20-25 GB/s of effective WebAssembly throughput would give roughly 30-40 tokens per second. This is an estimate until the phase 8 benchmark runs on the machine in question; `07_bench.sh` reports nominal weight-stream throughput of the kernels today.
