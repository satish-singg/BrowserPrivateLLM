# Testing

Every comparison uses a reference with the same weights, so quantisation error is never counted against the engine. Gates are checked on every output element, never on a sample, and each gate states which kind of tolerance it uses.

## Tolerance types

| Type | Used for | Meaning |
| --- | --- | --- |
| Exact | Integer paths, layouts, thread splits, native vs WebAssembly scalar, tokenizer ids | Bit-identical output |
| Per-row term bound | Float sums (matmul) | `|ref - got| <= c * sum_j |term_j|` per output row, with `ref` in float64: a row of large values cannot loosen the bound for a row of small ones |
| Relative to row magnitude | SIMD vs scalar float sums | `|a - b| <= 1e-5 * max_j |out_j|` over the row's outputs |
| Scale-sensitive logits | Full model | Relative L2 error of the logit vector and KL divergence of the softmax per position, plus greedy token agreement; cosine and argmax alone cannot see a wrong logit scale |
| Reported, not gated | Quantisation error against an unquantised model | Shown so it is visible, never a pass/fail |

## Kernel tests (`04_test_native.sh`, `05_test_node.sh`)

| Test | Reference | Gate |
| --- | --- | --- |
| `test_kernels.c`: contract | Expected status codes | About 40 checks: no call works before an arena is set; init, ingest, quantize and matmul refuse bad K, ranges, out-of-arena and overlapping buffers, wrong states, partial blocks, overruns, Inf and NaN; flags set for -128 weights, negative and subnormal scales; empty ranges write nothing |
| `test_kernels.c`: fp16 | Independent decoder | All 65,536 encodings |
| `test_kernels.c`: matmul | float64 dot products of the same quantised values | Per-row term bound on shapes 1x32, 4x32, 5x32, 1,027x1,024, 512x3,072, 1,536x1,024 and 151,936x1,024; ingest in 4,093-byte transport chunks with carried partial blocks; GGUF and Rows layouts bit-identical; a random three-way row split equal to the full call |
| `test_native_parity.mjs` | Native output (`build/native_parity.bin`) | WebAssembly scalar bit-identical on every case; SIMD and relaxed within 1e-5 of row magnitude; relaxed refuses tensors with -128 weights |
| `test_fp16.mjs` | JavaScript decoder | All encodings exact in every build |
| `test_q8_0.mjs`: quantiser | JavaScript port of ggml `quantize_row_q8_0` | Identical int8 values and scales, including .5 rounding boundaries |
| `test_q8_0.mjs`: matmul | float64 | Per-row term bound on every row; layouts bit-identical; four-row grouping equals single rows; the relaxed probe exact in every build |
| `test_q8_0.mjs`: bounds | - | Out-of-memory pointers refused, accepted after `memory.grow`; a pointer near 4 GiB refused |
| `test_threads.mjs` | Single-thread output on the same memory | Bit-identical at 1, 2, 4 and 8 workers with even and random splits; cancel writes nothing; a checked error in a worker fails the job; memory growth during a job; injected failures before start, mid-job, silent exit and hang all fail cleanly and a new pool then works; stacks used in their own regions with guard zones intact; static data not reset by later instances |
| `test_fetch_models.py` | Local HTTP server | Interrupted downloads resume with Range; verified files are skipped; a wrong pin is reported with the actual hash and the bytes are quarantined |

## Reference data checks (`02_build_reference.sh`)

[reference-data.md](reference-data.md) describes the files. While producing them the pipeline checks itself:

- **Two independent implementations agree.** llama.cpp's CPU output and the float64 forward pass in `qwen3_numpy.py` (written from the architecture, sharing no code with llama.cpp) must have a row cosine of at least 0.99 and at least 90 % greedy agreement on every prompt. These bounds catch a wrong RoPE variant, head layout, norm or tied-head choice (on the tiny model, NORM instead of NEOX RoPE drops the cosine to about 0.87); they are not the engine's gates.
- **The GGUF inventory** finds no misaligned, out-of-file, overlapping or wrongly sized tensor.
- **The tokenizer comparison** reports every string on which llama.cpp's tokenizer disagrees with the Hugging Face oracle. The oracle defines the expected ids, because it is the tokenizer the model was trained with. On the tiny model the disagreements are NFD and random code-point inputs: the Hugging Face tokenizer applies NFC normalisation, llama.cpp does not. The engine follows the oracle.

## Engine gates (later phases)

| What | Reference | Gate |
| --- | --- | --- |
| GGUF reader | `inventory.json` from gguf-py | Identical metadata, tensor names, types, shapes, offsets and sizes; malformed and truncated files refused with a clear message |
| Tokenizer | `fixture.jsonl` (Hugging Face ids) | 2,213 / 2,213 exact, both with and without special-token parsing |
| Q8-activation path (production) | llama.cpp `batch/*.bin`, same GGUF, f32 KV cache | 64/64 greedy tokens on every prompt; on the stored full-logit rows relative L2 <= 1e-3 and KL <= 1e-3. llama.cpp quantises activations to Q8_0 on CPU, so this path is compared with it, not with a float reference |
| fp32-activation path | `deq/*.npy` (float64 on dequantized weights) | Same scale-sensitive gates; compares an unquantised-activation path with an unquantised reference |
| Prefill | `single/*.bin` and the engine's own `step` | Single-token prefill equals `step` exactly; batched prefill within the scale-sensitive gates and 64/64 tokens |
| KV cache precision | `kv_f16/*.bin` | An fp16 cache is compared with llama.cpp's fp16-cache run, an f32 cache with the f32 runs |
| Threads | 1 thread | Bit-identical |
| Embeddings | Reference pipeline for the embedding model | Cosine >= 0.999 per vector; same top-5 ranking on a fixed retrieval set |

The engine implements its own `exp`, `sqrt`, `tanh` and friends in freestanding C, so native and WebAssembly scalar builds stay bit-identical through the whole forward pass and no gate depends on the platform libm.

## Benchmarks (`07_bench.sh`)

- **Metric.** Nominal weight-stream throughput: tensor bytes divided by measured time, in GB/s (10^9 bytes). It is not a DRAM bandwidth measurement: caches, prefetching and four-row reuse all affect it, and the small Qwen3 tensors are partly cache-resident.
- **Single thread.** Every build and both layouts on each Qwen3-0.6B tensor shape (2,048x1,024, 1,024x1,024, 1,024x2,048, 3,072x1,024, 1,024x3,072, 151,936x1,024). Three warm-up calls, then 20 observations of at least 50 ms each; median, p10, p90, min and max are reported. Ingest time of each layout and the Rows break-even in tokens are reported per shape.
- **Threads.** 1, 2, 4 and 8 persistent workers on a 272 MiB matrix; spawn and instantiation timed separately; barrier round trip from a one-row-per-worker job. Worker counts above the machine's logical CPUs are labelled oversubscribed.
- **Recorded with every run.** Date, OS and kernel version, architecture, Node.js and V8 versions, CPU model, reported MHz, logical CPUs and physical cores, the SHA-256 and exact compiler command of every build, seed, warm-up and observation counts. Results are saved as text and JSON under `benchmarks/results/`.
