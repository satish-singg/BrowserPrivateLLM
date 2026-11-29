# Roadmap

Each phase closes when its tests pass ([testing.md](testing.md)); there are no dates. Phase 1 is the kernel package in this repository.

## Phases

1. **Q8_0 kernels (done).** Activation quantiser, GGUF repack with validation, scalar / SIMD128 / relaxed matmul with four-row grouping, a native build of the same source, shared-memory threads with the generation-counter barrier. Gate: the native and Node test suites.
2. **Reference data.** `01_fetch_models.sh` and `02_build_reference.sh` on the JioPC, which reaches Hugging Face and needs no sudo (llama.cpp is built with CMake from pip and `zig cc` as the compiler), reading the model list from `config/models.json`: Qwen3-0.6B GGUF (Q8_0, Q4_K_M), llama.cpp CPU outputs (tokens, logits) for 20 fixed prompts, Hugging Face token IDs for 2,000 strings, sentence-transformers embeddings for a retrieval set, SHA-256 of every file. llm.asm as a second reference needs AVX2, FMA and F16C.
3. **Native scalar engine on GGUF Q8_0.** GGUF reader with full validation; metadata-driven model configuration (no Qwen3 constants in code); tied-embedding aliasing; the Qwen3 forward pass (RMSNorm, QK-Norm, NeoX RoPE, grouped-query attention, SwiGLU, residuals, fp16 KV cache); greedy sampling. The tokenizer implements the Qwen2 pre-tokenizer exactly, which needs compressed Unicode general-category tables (letters, marks, numbers) so that scripts such as Devanagari split as the reference does. Gate: tokenizer 2,000/2,000; reader matches gguf-py; full-model gates against llama.cpp.
4. **Same engine as WebAssembly in Node.** Gate: bit-identical to the native build.
5. **SIMD128 and threads for the whole forward pass.** RMSNorm, softmax, RoPE, SiLU, attention, `expf`; the barrier from phase 1 driving every matmul. Gate: all parity gates; bit-identical across 1, 2, 4, 8 workers.
6. **Browser shell and privacy.** Coordinator worker; resumable chunked download into OPFS with incremental SHA-256; load from disk; `navigator.storage.estimate()` and `persist()` with explicit messages for quota, eviction and interrupted writes; capability checks that run the operation, not just detect the API; the privacy model in [architecture.md](architecture.md); streaming chat with the Qwen3 template, thinking toggle, stop button and KV kept across turns. Gate: works offline after reload in Chrome and Firefox; Safari runs the SIMD128 build; the ledger shows no requests after the model is stored.
7. **In-browser self-test and benchmark page.** The phase 2 fixtures shipped with the app; results shown and exportable as JSON, never uploaded.
8. **Q4_K_M.** Kernels for Q4_K, Q5_K and Q6_K blocks plus any other type the chosen file contains; Q8_K activation quantisation with per-block sums. Corrections: Q4_K and Q5_K subtract `min * block_sum(x)` per sub-block; Q6_K values 0..63 represent q - 32, so subtract `32 * block_sum(x)`. Relaxed-SIMD path with the stored non-negative values as the 7-bit operand. Gate: greedy and scale-sensitive parity with llama.cpp on the same Q4_K_M file.
9. **Batched prefill.** Prompt tokens through each matmul in tiles of 8-16. Gate: max relative error <= 1e-5 against token-by-token prefill, 64/64 greedy tokens, at least 2x prefill speed.
10. **Ask your files.** Text from .txt, .md and code, then PDF text through a local PDF.js worker; chunks of 300-500 tokens with overlap; Qwen3-Embedding-0.6B: queries as `Instruct: {task}\nQuery:{query}`, documents with no instruction, last-token pooling on the final real token, L2 normalisation; whether the sequence ends in `<|endoftext|>` (ID 151643) is matched to the reference tokenizer by the parity test. Each index stores its configuration (model hash, tokenizer hash, instruction version, chunking version, vector precision, normalisation) and is rebuilt when any of them changes. Gate: embedding parity; retrieval recall, page-citation correctness and refusal on unanswerable questions over a fixed question set.
11. **Saved prompt state, encrypted history, other models.** KV snapshots keyed by engine version, model hash, configuration, tokenizer, positions and cache precision; when history encryption is on, snapshots are encrypted with the same key or not saved. AES-GCM with a fresh random 96-bit nonce per record and versioned PBKDF2 parameters. Other models (for example BHARAT-GPT) run through the metadata-driven configuration and pass the same parity gates.
12. **More models.** Families in the order of [models.md](models.md); each model joins the app only after it passes the same reference gates.
13. **Optional.** A Pyodide Python sandbox.

## Sizes and memory (MiB throughout)

| File | Size |
| --- | --- |
| Qwen3-0.6B Q8_0 (Unsloth) | 609.8 MiB |
| Qwen3-0.6B Q4_K_M (Unsloth) | 378.3 MiB |
| Qwen3-Embedding-0.6B Q8_0 (official; the official repository ships only Q8_0 and f16) | 609.5 MiB |
| Qwen3-Embedding-0.6B Q4_K_M | made locally with llama.cpp's `llama-quantize` in `02_build_reference.sh` |

The fp16 KV cache of Qwen3-0.6B holds 57,344 values per token (112 KiB): 112 MiB at 1,024 tokens, 224 MiB at 2,048, 448 MiB at 4,096. With both models at Q4_K_M and a 2,048-token context, the desktop budget is about 1.0 GiB of the 4 GiB wasm32 limit. The default context is 2,048 tokens, then 4,096 once memory is measured. iOS Safari reliably gives pages far less memory than this, so iOS is experimental until it is measured on devices.

## Speed expectations

Decode reads every weight and the whole KV cache once per token. On a dual-channel DDR4-3200 laptop (51.2 GB/s peak, typically 30-40 GB/s achievable natively), Qwen3-0.6B Q4_K_M at a 2,048-token context reads about 600 MiB per token, so 20-25 GB/s of effective WebAssembly bandwidth gives roughly 30-40 tok/s. These are estimates until `07_bench.sh` and the phase 7 benchmark run on the machine in question.
