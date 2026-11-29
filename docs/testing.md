# Testing

Every comparison uses a reference with the same weights, so quantisation error is never counted against the engine. Gates are checked on every output element, never on a sample, and each gate states which kind of tolerance it uses. `05_test_node.sh` runs everything below except the real-model reference run; `.github/workflows/test.yml` runs it on every push, plus the reference pipeline on the synthetic tiny model.

## Tolerance types

| Type | Used for | Meaning |
| --- | --- | --- |
| Exact | Integer paths, quantised activations, layouts, thread splits, native vs WebAssembly scalar, tokenizer ids | Bit-identical output |
| Per-row term bound | Float sums (matmul) | `|ref - got| <= 1e-5 * sum_j |term_j|` per output row, with `ref` in float64 (or ggml's own result): a row of large values cannot loosen the bound for a row of small ones, and a row whose terms cancel exactly is held to the same absolute scale as its terms |
| Relative to row magnitude | SIMD vs scalar float sums | `|a - b| <= 1e-5 * max_j |out_j|` over the row's outputs |
| Scale-sensitive logits | Full model | Relative L2 error of the logit vector and KL divergence of the softmax per position, plus greedy token agreement; cosine is reported only as a supplement, because it cannot see a wrong logit scale |
| Reported, not gated | Quantisation error against an unquantised model | Shown so it is visible, never a pass/fail |

## Kernel tests

| Test | Reference | Gate |
| --- | --- | --- |
| `test_kernels.c`: contract | Expected status codes | Over 60 checks: no call works before an arena is set; init, ingest, quantize and matmul refuse bad K, ranges, unknown policies, out-of-arena, misaligned and overlapping buffers (every `restrict` pair, including weights against activations), an output base pointer outside the arena even when `out + r0` is inside, wrong states, partial blocks, overruns, Inf and NaN, activation -128 and bad scales, fp16 scale overflow; a descriptor overwritten after READY is refused; overlapping live tensors are refused and invalidation frees the memory; a failed ingest leaves the destination byte-for-byte unchanged; flags set for -128 weights, negative and subnormal scales; empty ranges write nothing |
| `test_kernels.c`: fp16 | Independent decoder; the compiler's `_Float16` conversion | Decoder exact on all 65,536 encodings; encoder identical on every fp16 value, both neighbours of every rounding midpoint, the overflow threshold and 20 million random floats |
| `test_kernels.c`: quantiser policies | Hand-computed ties and the C library's `roundf` / `rintf` | Each policy's ties, `id` formula and fp16-rounded scale |
| `test_kernels.c`: matmul | float64 dot products of the same quantised values | Per-row term bound on every row of 1x32, 4x32, 5x32, 1,027x1,024, 512x3,072, 1,536x1,024 and the 151,936x1,024 LM head; ingest in 4,093-byte transport chunks with carried partial blocks; GGUF and Rows layouts bit-identical; a random three-way row split equal to the full call |
| `test_arena_tu.c` | - | Host and kernels in separate translation units: the arena the host sets is the one the kernels check |
| `test_native_parity.mjs` | Native output (`build/native_parity.bin`) | WebAssembly scalar bit-identical on every case; SIMD and relaxed within 1e-5 of row magnitude; relaxed refuses tensors with -128 weights |
| `test_fp16.mjs` | JavaScript decoder | All encodings exact in every build |
| `test_q8_0.mjs`: quantiser | JavaScript ports of the three ggml quantisers | Identical int8 values and fp16-rounded scales for every policy, including .5 boundaries |
| `test_q8_0.mjs`: matmul | float64 | Per-row term bound on every row; layouts bit-identical; four-row grouping equals single rows; the relaxed probe exact in every build |
| `test_q8_0.mjs`: arena | - | Out-of-memory pointers refused and accepted after `memory.grow`; a pointer near 4 GiB refused; memory below `__heap_base` (stack, static data) refused; the arena can be narrowed but not widened below `__heap_base` |
| `test_ggml_parity.mjs` | The pinned ggml itself (`bpl_reference kernels`) | `GGML_REF` identical to `quantize_row_q8_0_ref`, and the detected CPU policy identical to the CPU backend's quantiser (int8 values and fp16 scales), on Gaussian, wide-range, tiny and large activations with exact ties; our matmul within the per-row term bound of ggml's `vec_dot`, with bit-identical rows counted |
| `test_threads.mjs` | Single-thread output on the same memory | Bit-identical at 1, 2, 4 and 8 workers with even, random and mostly-empty partitions (3 rows over up to 8 workers); partitions that skip rows, overrun, have the wrong length or go backwards refused before anything runs; cancellation before a job writes nothing; cancellation from another thread stops a running job at a tile boundary and the next job is correct; a checked error in a worker fails the job; memory growth during a job; injected failures before start, mid-job, silent exit and hang all fail cleanly (a stopped heartbeat, not a fixed job time, detects the last two) and a new pool then works; an output inside the worker-stack region refused; stacks used in their own regions with guard zones intact; static data not reset by later instances |
| `test_fetch_models.py` | Local HTTP servers | Interrupted downloads resume; verified files skipped; a later modification of a verified file detected and the file downloaded again; a wrong pin reported with the actual hash and the bytes quarantined; servers that always truncate, ignore Range or send a wrong Content-Range fail after a bounded number of attempts; the bearer token reaches the endpoint but not a cross-origin redirect; the manifest is rebuilt completely |

The thread tests run in Node.js workers. A smaller suite in real browsers (Chrome, Firefox, Safari) under cross-origin isolation joins with the browser app.

## Reference data checks (`02_build_reference.sh`)

[reference-data.md](reference-data.md) describes the files. While producing them the pipeline checks itself, and any failed gate makes the script exit with status 1 after all other steps have run:

- **Two independent implementations agree.** `qwen3_numpy.py` (written from the architecture, sharing no code with llama.cpp) runs two float64 passes over the same tokens. The *emulated* pass quantises the input of every matmul exactly as llama.cpp's CPU backend does for that weight type (Q8_0 blocks of 32 with fp16 scales and the detected rounding policy; Q8_K blocks of 256 for k-quants; fp16 for F16 weights), so both sides compute the same quantised arithmetic and must agree closely: relative L2 `||z_llama - z_ref|| / ||z_ref||` <= 0.05, `KL(P_ref || P_llama)` <= 0.02 at temperature 1, cosine >= 0.998, greedy agreement >= 95 %, on every stored full-logit row. A failure means one implementation is wrong (on the tiny model, NORM instead of NEOX RoPE fails it). The *exact* pass uses float64 activations throughout; its distance to llama.cpp is the error caused by quantising activations, which is reported, not gated, because on real models outlier activations at the first positions make it large. On the tiny model the emulated pass agrees to a relative L2 of about 1e-7 and the exact pass to about 0.015. Any non-finite logit or metric fails.
- **The GGUF inventory** finds no unsupported version, bad alignment, duplicate name, misaligned, out-of-file, overlapping or wrongly sized tensor.
- **The tokenizer comparison.** The Hugging Face tokenizer is the oracle: it is the tokenizer the model was trained with. A string on which llama.cpp disagrees is explained when llama.cpp gives the oracle's ids for the NFC-normalised text (the Hugging Face tokenizer normalises to NFC, llama.cpp does not); any other disagreement fails the gate. On the tiny model all 28 disagreements are NFD and random code-point inputs, all explained by NFC. The engine follows the oracle, NFC included.

## Engine gates (later phases)

| What | Reference | Gate |
| --- | --- | --- |
| GGUF reader | `inventory.json` from gguf-py | Identical metadata, tensor names, types, shapes, offsets and sizes; malformed and truncated files refused with a clear message |
| Tokenizer | `fixture.jsonl` (Hugging Face ids) | 2,213 / 2,213 exact, both with and without special-token parsing |
| Q8-activation path (production) | llama.cpp `batch/*.bin`, same GGUF, f32 KV cache, quantiser policy from `summary.json` | 64/64 greedy tokens on every prompt; on every stored full-logit row relative L2 <= 1e-3 and `KL(P_llama || P_engine)` <= 1e-3 at temperature 1 |
| fp32-activation path | `deq/*.npy` (float64 on dequantized weights) | Same scale-sensitive gates against an unquantised reference |
| Q8-activation path, exact arithmetic | `deq/*_q8emu.npy` (float64 with llama.cpp's activation quantisation) | Same gates; separates kernel accumulation error from activation quantisation |
| Prefill | `single/*.bin` and the engine's own `step` | Single-token prefill equals `step` exactly; batched prefill within the scale-sensitive gates and 64/64 tokens |
| KV cache precision | `kv_f16/*.bin` | An fp16 cache is compared with llama.cpp's fp16-cache run, an f32 cache with the f32 runs |
| Threads | 1 thread | Bit-identical |
| Embeddings | Reference pipeline for the embedding model | Cosine >= 0.999 per vector; same top-5 ranking on a fixed retrieval set |
| Incremental SHA-256 (browser) | Known vectors and an independent implementation | 0 bytes, 1 byte, 63, 64 and 65 bytes, several hundred MiB in random chunk sizes, and a write interrupted and resumed |

The engine implements its own `exp`, `sqrt`, `tanh` and friends in freestanding C, so native and WebAssembly scalar builds stay bit-identical through the whole forward pass and no gate depends on the platform libm.

## Benchmarks (`07_bench.sh`)

- **Metric.** Nominal weight-stream throughput: tensor bytes divided by measured time, in GB/s (10^9 bytes). It is not a DRAM bandwidth measurement: caches, prefetching and four-row reuse all affect it, and the same matrix and input are reused, which flatters cache behaviour compared with a full forward pass. It is a kernel comparison, not a tokens-per-second prediction.
- **Single thread.** Every build and both layouts on each Qwen3-0.6B tensor shape (2,048x1,024, 1,024x1,024, 1,024x2,048, 3,072x1,024, 1,024x3,072, 151,936x1,024) with synthetic weights, and again on the real Qwen3-0.6B Q8_0 tensors of layer 0 and the token embedding when the model and its inventory are present. Three warm-up calls, then 20 observations of at least 50 ms each; median, p10, p90, min and max. Ingest time of each layout (kernel-level copy and validation only, not the browser's download-to-ready path) and the Rows break-even in tokens per shape; in the JSON, `break_even_tokens` is `null` with `rows_layout_pays_off: false` and a `reason` when Rows is never faster.
- **Threads.** 1, 2, 4 and 8 persistent workers on a 272 MiB matrix; spawn and instantiation timed separately; barrier round trip from a mostly-empty 3-row job. Worker counts above the machine's logical CPUs are labelled oversubscribed: they test scheduling, and scaling to 8 workers needs a machine with at least 8 physical cores.
- **Recorded with every run.** Date, OS and kernel version, architecture, Node.js and V8 versions, CPU model, reported MHz, logical CPUs and physical cores, the SHA-256 and exact compiler command (with the compiler's own SHA-256) of every build, the weight source (synthetic seed, or model id and file SHA-256), warm-up and observation counts. Results are saved as text and JSON under `benchmarks/results/`; a single run is one observation of one machine, not a definitive figure.
