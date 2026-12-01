# Architecture

This is the design the engine is built towards. **Status:** the app runs the whole model in the coordinator worker with the engine's own thread pool (`engine/kernels/pool.c`): the threaded SIMD128 build where the page is cross-origin isolated and the device has more than one core, otherwise a single-threaded SIMD128 or scalar build ([app.md](app.md)). Not built yet: jobs that cover several tensors, prefill tiles, a start-up benchmark for the thread count and the relaxed-SIMD choice ([roadmap.md](roadmap.md)). The kernel package also has a JavaScript worker pool with a job control block, validated partitions and cancellation (`tests/node/pool.mjs`, tested by `05_test_node.sh`); the engine's pool below is the one the app runs.

One small WebAssembly module is instantiated once per worker over a single shared memory. The page never computes: a coordinator worker runs the model, compute workers split each job, and the page draws the chat.

```text
Page (main thread)            chat UI, streams tokens, privacy ledger
   |  prompt / tokens / cancel
Coordinator worker            GGUF reader, tokenizer, ModelRuntime, sampling, job dispatch
   |  jobs (generation counter + atomic wait/notify)
Compute workers 1..N          row ranges of one or more tensors per job; attention heads
   \__________ all share one WebAssembly.Memory (wasm32, at most 4 GiB) __________/
     stacks + guards | static data | job control | activations | KV cache | weights (read-only)
OPFS                          model files, document index, saved state
```

## Model runtimes

Each architecture family is served by a `ModelRuntime` implementing one interface. The dense transformer families share one: `engine/runtime/dense.c` implements Qwen3 and Llama (SmolLM2) today, switching on the family where they differ ([runtime.md](runtime.md)); Qwen2 is to join it, and hybrid architectures get runtimes of their own:

```text
plan(config)                    -> tensor list, memory plan, job graph for one layer
prefill(tokens[], pos0)         -> logits of the last position (optionally all positions)
step(token, pos)                -> logits
reset(), snapshot(), restore()  KV cache state
```

`prefill` and `step` are separate entry points from the start: prefill processes many tokens per weight read and step processes one, and the two share kernels, cache layout and tests (single-token prefill must equal `step`).

The runtime is chosen by `general.architecture`, because llama.cpp chooses the RoPE variant in code by architecture (`qwen3` and `qwen2`: NEOX; `llama`: NORM) and no GGUF key stores it. Within a runtime, optional features are detected from which tensors exist, as llama.cpp does: QK-Norm from `attn_q_norm.weight` / `attn_k_norm.weight`, Q/K/V bias from `attn_q.bias` and friends, a separate LM head from `output.weight` (absent means tied to `token_embd.weight`), and Llama 3 frequency scaling from the `rope_freqs.weight` tensor. Sizes come from metadata: layer count, width, head and KV head counts, head size (`attention.key_length`; 128 for Qwen3-0.6B, which is not width / heads), feed-forward width, RMSNorm epsilon, RoPE base, context length. An unknown architecture or a missing required tensor is refused with a message naming it.

## Loading a model

The GGUF reader lives in the engine, so native tests and the browser run the same code.

- **Validation.** GGUF versions 2 and 3; every count, length, offset and size is checked with overflow-safe arithmetic before use; strings and arrays must lie inside the header; tensor data offsets must be aligned to `general.alignment` (default 32), inside the file and non-overlapping; each tensor's byte size must match its type and shape, and its first dimension must be a multiple of the type's block size. The reference pipeline's `inventory.json` lists exactly these facts for each model, so the reader is tested against it.
- **Types.** Every tensor's type is read from the file. A Q4_K_M file mixes types: llama.cpp falls back from Q4_K to Q5_0, Q5_K to Q5_1 and Q6_K to Q8_0 for tensors whose row length is not a multiple of 256, so small models also need those kernels. A runtime lists the types it supports and refuses others.
- **Streaming ingest.** The coordinator reads the header and tensor table, plans memory, then streams each tensor's bytes from OPFS in chunks of a few MiB into the tensor's destination through `bpl_tensor_ingest_q8_0` (and its counterparts for other types). Ingest is transactional and block-aware: a tensor becomes usable only after its last block is validated, and any error leaves it INVALID. The whole file is never held in one JavaScript buffer.
- **Tied weights.** Tying is a property of the runtime, not a parser rule: a runtime that supports a tied head (Qwen3 0.6B and 1.7B, Llama 3.2 1B, SmolLM2) uses the `token_embd.weight` tensor itself as the LM head when `output.weight` is absent, whatever its type, with no copy; a runtime that expects a separate head (DeepSeek-R1-Distill-Qwen-1.5B) refuses a file without one as incomplete. A tensor is ingested once even when several roles reference it, and invalidating it invalidates every role.

## Memory budget

The plan is computed before any tensor is ingested, from metadata alone, and the load is refused if it does not fit. The 4 GiB figure is the wasm32 address-space ceiling, not memory a browser promises: the loader grows memory in steps and handles each failure explicitly (initial allocation, `memory.grow`, worker instantiation, OPFS quota), and on mobile a tab can be killed over its budget without any failure being reported, which is why mobile devices are not a target until measured.

| Item | Lifetime | Qwen3-0.6B (Q8_0, 2,048 tokens) |
| --- | --- | --- |
| Weights | Whole session, read-only | 609.8 MiB |
| KV cache | Session; size = layers x 2 x KV heads x head size x context x element size | 224 MiB at fp16, 448 MiB at f32 |
| Activations | One layer at a time, reused across layers: residual, normed input, Q/K/V, attention scores for one head block, gate/up, quantised activation | under 2 MiB per token for step; scales with tile size for prefill |
| LM head output | Per step | 151,936 x 4 B = 594 KiB for full logits |
| Helper stacks | Session | 1 MiB per helper thread (7 MiB at 8 threads) |
| Load staging | During load only | one transport chunk (a few MiB) plus one partial block; the GGUF file is never held whole, and both layouts are written straight into the tensor's final place, so peak memory while loading is the plan above plus the staging chunk |

The LM head is the largest single matmul (151,936 rows). Greedy decoding needs only the argmax, so each worker reduces its row range to a (best value, index) pair and the coordinator combines them; sampling with temperature computes logits in row chunks and keeps a running maximum and sum for the softmax. Full logits are materialised only for tests and when the caller asks.

## Jobs and dispatch

A task is a function over a range of items (output rows of one weight matrix, or attention heads) with a grain. For a matmul the coordinator quantises the activation rows once, then the threads take chunks of output rows from a shared atomic counter until none are left; the grain is the row count divided by 8 x threads, rounded up to a multiple of 16 and at least 16, so a slow thread holds up at most a small chunk. Attention takes one query head at a time, each thread with its own score buffer. Every output row and head is computed by exactly one thread with the same code as on one thread, so the logits are bit-identical for any thread count, and a task smaller than its grain runs on the coordinator alone. Norms, RoPE, SiLU and the residual stay on the coordinator. A layer takes one barrier per weight matrix and one for attention; dispatching Q, K and V, and gate and up, as one job of several parts (they are separate GGUF tensors, possibly of different types, and are never concatenated) is the next step.

## Threads and the barrier

`app/engine.mjs` starts threads - 1 helper workers (`app/engine_thread.mjs`). Each instantiates the same module on the shared memory, sets its stack pointer to its own 1 MiB stack from the engine's allocator, and runs `bpl_thread_loop`, which never returns. Browsers forbid `Atomics.wait` on the main thread, so the coordinator is itself a worker; the helpers are its nested workers.

- **Barrier.** The coordinator publishes the task (function, context, count, grain), sets `busy = T - 1`, increments a generation counter and notifies it. Each helper waits on the generation in a loop that re-checks it after every wake-up (after 4,096 plain loads first, as work often follows within microseconds), takes chunks, then decrements `busy`; the one that brings it to zero notifies. The coordinator takes chunks too, then waits on `busy` in one-second slices.
- **Failure.** Every finished chunk moves a shared progress counter. The coordinator waits in slices of 100 ms; if `busy` has not reached zero and progress has not moved for the stall time (5 s), the task fails with `BPL_E_THREADS` and the pool drops to one thread; `engine.mjs` then terminates every helper (so none can return to a finished task) and runs the same evaluation again on one thread, which rewrites the same KV cache rows and gives the right logits. While the coordinator is inside an evaluation it cannot see a worker's error event, so the stall time is what bounds the pause.
- **Start-up.** Tasks use threads 0..T-1, so the pool counts only the gap-free run of helpers 1..k that have entered their loop. `engine.mjs` waits until all have, until the next helper in line reports an error or exits (its run cannot grow), or for 10 s, then uses 1 + k threads and stops the other helpers.
- **Thread count.** Both cores on a 2-core device, otherwise `navigator.hardwareConcurrency` - 1 so the browser keeps a core, at most 4: decoding is limited by memory bandwidth, and on an 8-core machine 4 threads were as fast as 8 or faster for every model.
- **Shared memory.** It needs cross-origin isolation (COOP and COEP). Browsers refuse to decode text from a view of shared memory, so `engine.mjs` copies the bytes first.
- **Measuring.** `07_bench.sh --engine` reports prompt and decode tokens/s with 1, 2, 4, ... threads on every fetched model. On the JioPC (8 logical CPUs, Node.js), decode tokens/s:

  | Model | 1 thread | 2 | 4 | 8 |
  | --- | --- | --- | --- | --- |
  | Qwen3-0.6B Q8_0 | 5.6 | 9.7 | 14.7 | 15.0 |
  | Qwen3-0.6B Q4_K_M | 5.5 | 9.6 | 15.0 | 12.9 |
  | SmolLM2-135M Q8_0 | 20.9 | 31.6 | 41.2 | 36.4 |
  | SmolLM2-360M Q8_0 | 9.6 | 15.6 | 22.2 | 21.2 |

## Builds selected at run time

| Build | Used when |
| --- | --- |
| SIMD128, threads (`engine_simd_mt.wasm`) | The page is cross-origin isolated and the device has more than one core |
| SIMD128, single thread (`engine_simd.wasm`) | Otherwise, or when the threaded engine cannot start |
| Relaxed SIMD | Kernel package only for now: to be chosen when it validates, `bpl_probe_matmul` returns the exact results, and a start-up benchmark (warm-up, several windows, a 10 % margin) shows it faster ([kernels.md](kernels.md)) |
| Scalar | WebAssembly SIMD is unavailable; also the correctness baseline |
| Native | Parity tests and profiling outside the browser |

Cross-origin isolation needs COOP and COEP headers on the document. On hosts that cannot set headers, a service worker (coi-serviceworker style) adds them and reloads the page; it cannot apply to the very first load before it is installed, and it is not a substitute for headers set by the server. The app reports whether isolation is active and which build runs.

The privacy model is in [privacy.md](privacy.md).
