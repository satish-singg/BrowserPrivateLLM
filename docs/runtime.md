# GGUF reader and dense transformer runtime

Both are freestanding C like the kernels and the tokenizer (no libc, no libm, all memory from the caller), so native tests and the browser run the same code.

## GGUF reader (`engine/gguf/`)

`bpl_gguf_parse` reads the header from bytes the caller holds and never needs the tensor data. Given too few bytes it returns `BPL_E_NEED_MORE` with the size it needs, so a host can read 4 KiB, then more, without knowing the header size in advance (the native tests do exactly this). It validates, with overflow-safe arithmetic:

- GGUF version 2 or 3, little-endian; at most 2^20 keys and tensors;
- every key, string and array inside the header; known value types; no nested arrays; no repeated key or tensor name (hashed, so large tables stay fast);
- `general.alignment` a power of two (default 32);
- every tensor: 1 to 4 dimensions of at least one element, a name of 1 to 63 bytes, a known type, a first dimension that is a multiple of the type's block size, a byte size computed from type and shape, data aligned, inside the file and not overlapping any other tensor (sorted by offset).

A failure returns `BPL_E_GGUF` and `bpl_gguf_error()` names it. Typed accessors read integers, floats and strings, and string and integer arrays in the form the tokenizer takes.

## Dense transformer runtime (`engine/runtime/dense.c`)

One runtime serves two families, chosen by the file's `general.architecture`:

| | Qwen3 (`qwen3`) | Llama (`llama`, as SmolLM2) |
| --- | --- | --- |
| Metadata keys | `qwen3.*` | `llama.*` |
| Head size | `attention.key_length`, required (Qwen3's head size is not width / heads) | `attention.key_length` when stated, else width / heads |
| QK-Norm | RMSNorm over each query and key head, with `attn_q_norm` / `attn_k_norm` | None; a QK-Norm tensor in the file is refused |
| RoPE | NEOX: pairs `(i, i + head_size / 2)` | NORM: adjacent pairs `(2i, 2i + 1)` (llama.cpp's converter permutes Q and K for it); RoPE frequency factors (`rope_freqs.weight`, Llama 3) are refused |

Everything else is shared: RMSNorm, grouped-query attention, SwiGLU, a tied or separate LM head, no biases. `bpl_dense_hp` reports the family (`arch`, `qk_norm`, `rope_norm`) with the hyperparameters.

`bpl_dense_plan` checks the model before any memory is allocated: a family above; the hyperparameters (width, layers, heads, KV heads, head size, feed-forward width, RMSNorm epsilon, RoPE base), each bounded before any size is computed (width up to 65,536, up to 512 layers and 1,024 heads, KV heads at most the heads, heads x head size up to 65,536, feed-forward width up to 2^20); a context no longer than the trained one (`context_length`, else `BPL_E_RANGE`); no RoPE scaling and no partial RoPE; every weight present with the right shape and a supported type; no attention biases. Anything else is refused with `BPL_E_UNSUPPORTED` and a message that names the key, tensor or type. Sizes and offsets are computed in 64 bits and the plan is refused (`BPL_E_RANGE`) above 1 TiB. It returns the size of one memory region holding the weights, the KV cache (float32 or fp16), the activations for `n_batch` rows and a 4 MiB staging buffer. Weight matrices may be Q8_0, Q4_K, Q5_K or Q6_K, each matrix in its own type (a Q4_K_M file mixes Q4_K and Q6_K); norm vectors are F32. Each matmul quantises its input as ggml does for that weight type: Q8_0 activations for Q8_0 weights, Q8_K for the k-quants ([kernels.md](kernels.md#k-quants)). the LM head is `output.weight` when present and `token_embd.weight` otherwise.

Loading streams each weight's file bytes through the staging buffer into `bpl_dense_ingest`. Chunks may end anywhere: a partial block of any type is carried to the next chunk. Matrices go through the checked, transactional kernel ingest; F32 vectors must be finite. Any ingest error marks the model failed: it never becomes ready, and later ingests and evaluations are refused (`BPL_E_STATE`); a new model must be created. Every function checks that its handle is a live model, so a destroyed or invalid handle fails safely instead of touching memory. The sub-layer functions (embed, attention, ffn, project, final_norm, lm_head, used by the layer-local tests) also refuse NULL buffers and any buffer that overlaps the model's own memory, zero rows, more rows than `n_batch` where internal buffers are used, and positions whose end would pass the context (computed in 64 bits). A failed `create` retires the tensors it had registered, so registry slots are never lost. Planning and creation keep their reason text in one static buffer, so they run on one thread at a time; the compute functions do not use it.

`bpl_dense_eval` runs any number of tokens, `n_batch` at a time, extending the KV cache, and returns the logits of the last row or of every row. Each operation follows the arithmetic of the pinned llama.cpp CPU backend where the order matters:

| Operation | As in ggml |
| --- | --- |
| Embedding | Q8_0 row dequantised as `q * fp16(d)` in float32 (bit-exact, checked) |
| RMSNorm (+ weight) | Squares in float32 summed in double, `mean = (float)(sum / n)`, `scale = 1.0f / sqrtf(mean + eps)`, `y = x * scale * w` |
| Matmul | Activations quantised to Q8_0 by the selected ggml policy, then the checked Q8_0 kernel |
| QK-Norm (Qwen3) | The same RMSNorm over each head with the head-size weight |
| RoPE | `theta_scale = powf(base, -2.0f / head_size)`; per position `theta = pos`, multiplied by `theta_scale` in float32 for each pair; pairs `(i, i + head_size / 2)` (NEOX, Qwen3) or `(2i, 2i + 1)` (NORM, Llama) |
| Attention | Scores `K . q` in float32, times `1 / sqrtf(head_size)`; softmax with `expf(s - max)`, the sum in double, scaled by `(float)(1 / sum)`; grouped-query heads `h / (heads / kv_heads)` |
| fp16 KV cache | K and V rounded to fp16 when stored; queries and probabilities stay float32 (ggml's F16 dot type is F32) |
| SwiGLU | `g / (1.0f + expf(-g)) * u` |

`bpl_math.h` provides `expf`, `powf`, `sin` and `cos` evaluated in double and rounded to float: `expf` is within one unit in the last place of glibc on 20 million random inputs, and `pow(1e6, -2/128)` is bit-identical.

Single sub-layers are exposed too (`bpl_dense_attention`, `_ffn`, `_project`, `_final_norm`, `_lm_head`, `_embed`), so the tests can run each one on llama.cpp's own input.

## WebAssembly host (`app/engine.mjs`)

`03_build_engine.sh` links the kernels, the GGUF reader, the runtime and the tokenizer into one module: `build/engine_scalar.wasm`, `build/engine_simd.wasm` (about 115 KB), and `build/engine_simd_mt.wasm`, the SIMD128 build on an imported shared memory with the thread pool (`engine/kernels/pool.c`). Matrix products split their output rows, and attention its heads, over the threads; each row and head is computed by one thread with the same code as on one thread, so the logits do not depend on the thread count ([architecture.md](architecture.md#threads-and-the-barrier)). `app/engine.mjs` drives it with no Node or browser APIs, so the tests and the browser app share it: a bump allocator above `__heap_base` that grows memory and names the size when the browser refuses; `loadModel(source, opts)` reads the header in growing pieces from any `{ size, read(offset, length) }` source and streams each weight through the staging buffer; `eval(tokens, pos0, allRows)`; `initTokenizer()` builds the tokenizer from the GGUF's own vocabulary and sets its pre-tokenizer from `tokenizer.ggml.pre` (`qwen2` or `smollm`; any other is refused), with `encode()` and a streaming `decoder()`. `encode()` hands long text (an attached file) to the tokenizer in pieces of about 64 KiB and never more than 256 KiB, so its scratch (about 124 bytes per byte of text) stays bounded; `encodeCuts` cuts only where both pre-tokenizers already end a piece and nothing joins across (after a line break followed by other than whitespace, or before a space between printable ASCII and an ASCII letter, and only where no added token of the vocabulary spans such a place), so the ids are those of the whole text; a run of 256 KiB with no such place is cut at a character boundary. The memory check before loading counts the tokenizer (estimated from its GGUF arrays, before it is built), the model, one such piece, and 128 MiB outside the engine. `hp.arch` names the family and `pre` the pre-tokenizer, from which the app picks the chat format. `Engine.create(wasm, { threads, spawn })` with the threaded build creates the shared memory and starts threads - 1 helpers through `spawn` (each runs `app/engine_thread.mjs`); `engine.threads` is how many run, and `dispose()` stops them. If a helper stops responding (`stallMs`, 5 s by default), `eval` stops all of them and gives its result on one thread.

## Tests

`scripts/08_test_model.sh` runs every check in [testing.md](testing.md#engine-tests-08_test_modelsh) on the tiny models (Qwen3 and SmolLM2 layouts) and on every fetched model.
