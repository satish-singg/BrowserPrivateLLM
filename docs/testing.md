# Testing

Every comparison uses a reference with the same weights, so quantisation error is never counted against the engine. Gates are checked on every output element, never on a sample, and each gate states which kind of tolerance it uses. `05_test_node.sh` runs the kernel tests, `06_test_tokenizer.sh` the tokenizer tests, `08_test_model.sh` the GGUF reader and model tests (native and WebAssembly) and `10_test_app.sh` the browser app; `.github/workflows/test.yml` runs all four on every push, plus the reference pipeline on the synthetic tiny model. The real-model reference run is done by hand.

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
| `test_kernels.c`: contract | Expected status codes | Over 70 checks: no call works before an arena is set; init, ingest, quantize and matmul refuse bad K, ranges, unknown policies, out-of-arena, misaligned and overlapping buffers (every `restrict` pair, including weights against activations), an output base pointer outside the arena even when `out + r0` is inside, wrong states, partial blocks, overruns, Inf and NaN, activation -128 and bad scales, fp16 scale overflow; a descriptor overwritten after READY is refused, including a data pointer moved to another valid region, a cleared NEG128 flag and a changed layout; a descriptor overlapping a live descriptor is refused without touching it, and the live tensor still works; overlapping live tensors are refused and invalidation frees the memory; activation scales that are huge or not exactly fp16 values are refused; a failed ingest leaves the destination byte-for-byte unchanged; flags set for -128 weights, negative and subnormal scales; empty ranges write nothing |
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
| `test_threads.mjs` | Single-thread output on the same memory | Bit-identical at 1, 2, 4 and 8 workers with even, random and mostly-empty partitions (3 rows over up to 8 workers); partitions that skip rows, overrun, have the wrong length or go backwards refused before anything runs; cancellation before a job writes nothing; cancellation from another thread stops a running job at a tile boundary and the next job is correct; a cancel request for a finished job changes neither its result nor the next job; tile sizes of 0, -1, 1.5, NaN and Infinity are refused; a checked error in a worker fails the job; memory growth during a job; injected failures before start, mid-job, silent exit and hang all fail cleanly (a stopped heartbeat, not a fixed job time, detects the last two) and a new pool then works; an output inside the worker-stack region refused; stacks used in their own regions with guard zones intact; static data not reset by later instances |
| `test_fetch_models.py` | Local HTTP servers | Interrupted downloads resume; verified files skipped; a later modification of a verified file detected and the file downloaded again; a wrong pin reported with the actual hash and the bytes quarantined; servers that always truncate, ignore Range or send a wrong or incomplete Content-Range fail after a bounded number of attempts; the bearer token reaches the endpoint but not a cross-origin redirect; the manifest is rebuilt completely |

The thread tests run in Node.js workers. A smaller suite in real browsers (Chrome, Firefox, Safari) under cross-origin isolation joins with the browser app.

## Reference data checks (`02_build_reference.sh`)

[reference-data.md](reference-data.md) describes the files. While producing them the pipeline checks itself, and any failed gate makes the script exit with status 1 after all other steps have run:

- **Layer-local cross-check (gated).** `qwen3_layers.py` compares llama.cpp with an independent float64 Qwen3 (`qwen3_model.py`, written from the architecture, sharing no code with llama.cpp) one sub-layer at a time. `bpl_reference layers` records, for every layer, llama.cpp's input of the attention output projection (`kqv_out`), the attention output (`attn_out`), the residual after attention (`ffn_inp`), the input of `ffn_down` (`ffn_swiglu`), the FFN output (`ffn_out`) and the residual after the FFN (`l_out`). Each of our sub-layers is computed from llama.cpp's own input to it, with llama.cpp's activation quantisation emulated (`ggml_emul.py`) and ggml's float32 RMSNorm reproduced exactly, and compared with llama.cpp's own output of that sub-layer, per token row (`||ours - llama|| / ||llama||`); the final norm and the LM head are compared the same way. Because every sub-layer starts from llama.cpp's input, rounding differences cannot accumulate, and a mistake in any operation shows in the sub-layer that contains it.
  - **Stages.** Each attention and FFN sub-layer is also split at its last matmul: the core (up to `kqv_out` or `ffn_swiglu`) and the projection run on llama.cpp's own projection input. Every stage starts from activations that quantise bit-identically to llama.cpp's, so a stage differs only by float32-versus-float64 arithmetic.
  - **Flips.** A whole sub-layer carries one effect the stages do not: its projection input is float64 here and float32 in llama.cpp, and a last-bit difference can cross a quantisation boundary, changing one element's integer code by one step or a block's fp16 scale (Q8_0) by one step, which scales the whole block by about 1e-3. The report counts these code and scale flips for the worst row of each sub-layer, so every large row is accounted for.
  - **Sub-layer outputs are recorded, not subtracted.** The residual of Qwen3's first token holds values in the thousands, where float32 values are about 1e-3 apart, so a sub-layer output recovered as `l_out - ffn_inp` would carry that spacing as error. Before comparing, the script checks that llama.cpp's float32 residual adds reproduce bit for bit from the recorded tensors (`ffn_inp-i = attn_out-i + l_out-(i-1)`, `l_out-i = ffn_out-i + ffn_inp-i`), which shows that the recorded outputs are the ones llama.cpp added.
  - **Gate:** every row of every stage at most 1e-4; every row of every whole sub-layer at most 0.01, and, for sub-layers with at least 8 rows, the median over the rows at most 1e-4. A 0.1 % error in RoPE gives a median of 3.4e-3 and fails both.
  - **Measured:** on the tiny models every stage agrees to at most 7e-7, and every whole sub-layer to about 1e-7 except one row at 3e-4, which is one fp16 scale flip. On real Qwen3-0.6B (Q8_0 and Q4_K_M, all six prompts) every stage agrees to at most 2.5e-6; whole sub-layers have medians of about 1.6e-7, and every row above that (up to 2.7e-3) is accounted for by one code flip, with one scale flip in one case. The same comparison without activation quantisation (1e-2 to 2e-1) is reported.

- **Whole-model passes (reported).** `qwen3_numpy.py` runs the whole model twice, exactly (float64 activations: the fp32-path reference) and with the activation quantisation emulated, and reports relative L2, KL, cosine, max difference and greedy agreement against llama.cpp on every stored row. These are not gated: over 28 layers, a float64-versus-float32 rounding difference flips individual quantised activations and the flips grow, so a whole-model distance cannot separate an implementation error from that growth (on real Qwen3-0.6B the emulated pass differs from llama.cpp by a relative L2 of 0.03 to 0.13). Non-finite values fail.
- **The GGUF inventory** finds no unsupported version, bad alignment, duplicate name, misaligned, out-of-file, overlapping or wrongly sized tensor.
- **The tokenizer comparison.** The Hugging Face tokenizer is the oracle: it is the tokenizer the model was trained with. A string on which llama.cpp disagrees is explained when llama.cpp gives the oracle's ids for the NFC-normalised text (the Hugging Face tokenizer normalises to NFC, llama.cpp does not); any other disagreement fails the gate. On the tiny model all 28 disagreements are NFD and random code-point inputs, all explained by NFC. The engine follows the oracle, NFC included.

## Tokenizer tests (`06_test_tokenizer.sh`)

Each fixture runs natively and as WebAssembly (`build/tokenizer.wasm`, `tests/node/test_tokenizer_wasm.mjs`); [tokenizer.md](tokenizer.md) describes the tokenizer.

| Test | Reference | Gate |
| --- | --- | --- |
| Unicode tables | The oracle's own character classes and NFC normaliser | The generator agrees with the oracle on every code point and 1.13 million NFC cases, and its output equals the committed `unicode_tables.h` |
| Lossy UTF-8 streaming | Python's `errors="replace"` decoding | 4,008 byte strings, most ill-formed, identical when fed whole, byte by byte and in two other chunkings |
| Qwen3 fixture, committed | `tests/tokenizer/qwen3_fixture.jsonl.gz`: the 2,213 strings with the Hugging Face ids, from the real-model reference run | 2,213 / 2,213 ids exact, with and without special-token parsing, on llama.cpp's Qwen2 vocabulary with Qwen3's `<think>` and `</think>` laid over it (`tests/tokenizer/qwen3_overlay.json`; Qwen3 shares Qwen2's BPE tokens and merges); every case decodes, streamed token by token, to the oracle's NFC of the text; too little output space and scratch are refused; invalid UTF-8 is refused |
| Tiny model | `reference/tokenizer/tiny-qwen3/fixture.jsonl` | The same gates on the tiny model's own vocabulary |
| **Fetched models (phase 3 gate)** | `reference/tokenizer/<tokenizer id>/fixture.jsonl` | The same gates on each fetched chat model's own GGUF vocabulary (Qwen3-0.6B Q8_0 and Q4_K_M) |

## Engine tests (`08_test_model.sh`)

[runtime.md](runtime.md) describes the GGUF reader and the Qwen3 runtime. Each model with reference data is tested; models the runtime does not support yet are reported and skipped.

| Test | Reference | Gate |
| --- | --- | --- |
| GGUF reader | `inventory.json` (gguf-py) | Every key's type and value, every array's length and content hash, every tensor's type, shape, absolute offset and size identical; the header read incrementally from 4 KiB as the reader asks for more |
| GGUF reader fuzz (tiny models) | - | Every header prefix gives "need more" until the header is complete; every truncated file is refused unless all tensors still fit; 20,000 random corruptions of the header are parsed or refused, never anything else; built with undefined-behaviour traps |
| Layer-local | `layers/*.layers.bin` | Every engine sub-layer on llama.cpp's own input, as the float64 cross-check does: every stage (attention and FFN cores, both projections on llama.cpp's projection input, final norm, LM head) within 1e-4 per row; whole sub-layers within 0.01 per row and, with at least 8 rows, a median within 1e-4; the embedding bit-exact (our rows plus llama.cpp's attention output reproduce its `ffn_inp-0`) |
| Whole model, per prompt | `batch/*.bin`, scaled by `deq/*.json` | Teacher-forced (prompt plus llama.cpp's tokens), over the rows with stored logits: median relative L2 at most max(1e-3, 2 x the float64 reference's on the same prompt), and the largest `KL(P_llama || P_engine)` at most max(1e-3, 10 x the reference's largest). Top-1 equal to llama.cpp's on every row unless the disagreement is within that row's rounding noise: llama.cpp's gap between the two tokens plus the engine's is at most 4 x sqrt(2) x sd, where sd is the standard deviation over the vocabulary of (engine - llama.cpp) on that row. Free-running greedy decoding equal to llama.cpp's, or diverging only at such a row |
| Single-token prefill | `single/*.bin` | The same gates with the prompt fed one token at a time, and the logits bit-identical to the engine's batched run (llama.cpp's own Q8_0 single-token and batched prefill are identical too) |
| fp16 KV cache | `kv_f16/*.bin` | The same gates with an fp16 cache, against llama.cpp's fp16-cache run |
| WebAssembly engine, scalar | The native engine's run of each prompt | `build/engine_scalar.wasm` driven by `app/engine.mjs` in Node (header read incrementally, weights streamed through the staging buffer): teacher-forced logits bit-identical to the native engine on every prompt, and the whole-model gates |
| WebAssembly engine, SIMD128 | `layers/`, `batch/`, `single/`, `kv_f16/` | `build/engine_simd.wasm`: the layer-local bounds and the whole-model gates on every prompt, single-token prefill and the fp16 cache |
| Tokenizer in the engine | `prompts.tsv` and the reference run's prompt tokens | Each prompt's text, tokenized in WebAssembly from the GGUF's own vocabulary, gives exactly the tokens llama.cpp ran |

**Why the whole-model gates are scaled.** Over 28 layers, a last-bit difference in a float32 sum now and then flips a quantised activation, and the flip grows through the following layers. Any implementation that does not repeat llama.cpp's float32 summation order exactly therefore ends up a prompt-dependent distance from it, even when every operation agrees (which the layer-local check establishes, in every build). The float64 reference, which shares no code with the engine, measures that distance on each prompt. The median relative L2 is stable (the engine, scalar or SIMD, measures 0.87 to 1.1 times the reference), so it carries the tight gate; the largest KL comes from a single row and moves by a factor of two with the order of additions inside the matmul kernel alone (scalar against SIMD on the same prompt), so it is a gross-error gate; and whether a top-1 disagreement is rounding is decided on each row from that row's own noise, not from a fixed margin. llama.cpp is not bit-stable across its own paths either: its fp16-KV run differs from its f32 run by up to 1.4 logits, and for Q4_K_M its single-token prefill differs from its batched prefill by up to 2.3. Integration errors (positions, the KV cache, batching, decoding) move the logits far beyond any of these bounds.

Measured on the tiny Q8_0 model: stages within 3.4e-7, sub-layers within 1.2e-7 apart from the one row with an fp16 scale flip (3e-4), embedding exact; greedy 64 / 64 and teacher-forced top-1 on every row of every prompt and variant; KL at most 2.4e-5.

Measured on Qwen3-0.6B Q8_0 (JioPC, x86 policy): GGUF reader identical to the inventory for both files; layer-local stages within 4.2e-6 on all six prompts, sub-layer medians 3e-7, embedding exact. Whole model: KL 7.6e-4 to 2.2e-2 against the reference's 5.8e-4 to 1.3e-2 on the same prompts (ratio 0.7 to 2.2, so the largest is at 0.72 of its bound), median relative L2 2.0e-2 to 2.7e-2 against the reference's 1.9e-2 to 2.7e-2; teacher-forced top-1 on every row except five disagreements within their rows' rounding noise; greedy equal to llama.cpp's full output on five prompts, and on `raw_story` a divergence at token 8 where llama.cpp's top two are 0.039 apart; single-token prefill bit-identical to batched; the fp16 KV cache within the same bounds.

## App tests (`10_test_app.sh`)

[app.md](app.md) describes the app.

| Test | Reference | Gate |
| --- | --- | --- |
| SHA-256 | Node's crypto | Identical on 15 sizes around every padding case, fed whole and in odd chunks |
| Chat template | The model's own Jinja template (llama.cpp's `Qwen-Qwen3-0.6B.jinja`, rendered by jinja2) | Identical text on chats with and without a system message, earlier reasoned turns, non-Latin text, thinking on and off; control tokens are separate parts, so typed `<|im_start|>` stays text |
| Sampling | - | Greedy and top-k 1 equal argmax; draws follow the tempered probabilities (within 2 %); top-p keeps the smallest nucleus |
| The app in headless Chrome | The tiny model | The engine starts (SIMD128); a download cut off after a third resumes with a Range request and is verified by SHA-256; the model loads from the browser's storage; two greedy turns complete, the second reusing the KV cache; the model is still stored after a reload and can be deleted; a picked file loads and chats; no page or console errors |

## Engine gates (later phases)

| What | Reference | Gate |
| --- | --- | --- |
| fp32-activation path | `deq/*.npy` (float64 on dequantized weights) | Scale-sensitive gates against an unquantised reference |
| WebAssembly builds | The native engine | Scalar bit-identical to native; SIMD within the per-row term bound; bit-identical across 1, 2, 4 and 8 workers |

## Benchmarks (`07_bench.sh`)

- **Metric.** Nominal weight-stream throughput: tensor bytes divided by measured time, in GB/s (10^9 bytes). It is not a DRAM bandwidth measurement: caches, prefetching and four-row reuse all affect it, and the same matrix and input are reused, which flatters cache behaviour compared with a full forward pass. It is a kernel comparison, not a tokens-per-second prediction.
- **Single thread.** Every build and both layouts on each Qwen3-0.6B tensor shape (2,048x1,024, 1,024x1,024, 1,024x2,048, 3,072x1,024, 1,024x3,072, 151,936x1,024) with synthetic weights, and again on the real Qwen3-0.6B Q8_0 tensors of layer 0 and the token embedding when the model and its inventory are present. Three warm-up calls, then 20 observations of at least 50 ms each; median, p10, p90, min and max. Ingest time of each layout (kernel-level copy and validation only, not the browser's download-to-ready path) and the Rows break-even in tokens per shape; in the JSON, `break_even_tokens` is `null` with `rows_layout_pays_off: false` and a `reason` when Rows is never faster.
- **Threads.** 1, 2, 4 and 8 persistent workers on a 272 MiB matrix; spawn and instantiation timed separately; barrier round trip from a mostly-empty 3-row job. Worker counts above the machine's logical CPUs are labelled oversubscribed: they test scheduling, and scaling to 8 workers needs a machine with at least 8 physical cores.
- **Recorded with every run.** Date, OS and kernel version, architecture, Node.js and V8 versions, CPU model, reported MHz, logical CPUs and physical cores, the SHA-256 and exact compiler command (with the compiler's own SHA-256) of every build, the weight source (synthetic seed, or model id and file SHA-256), warm-up and observation counts. Results are saved as text and JSON under `benchmarks/results/`; a single run is one observation of one machine, not a definitive figure.
