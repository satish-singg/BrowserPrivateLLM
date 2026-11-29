# Architecture

One small WebAssembly module is instantiated once per worker over a single shared memory. The page never computes: a coordinator worker runs the forward pass, compute workers split every matmul, and the page only draws the chat.

```text
Page (main thread)            chat UI, streams tokens, picks the build
   |  prompt / tokens
Coordinator worker            tokenizer, sampling, forward loop, GGUF loading
   |  jobs (generation counter + atomic wait/notify)
Compute workers 1..N          a slice of rows per matmul, heads in attention
   \___________ all share one WebAssembly.Memory (wasm32, at most 4 GiB) ___________/
                stack(s) | static data | scratch | KV cache (fp16) | weights (read-only)
OPFS                          GGUF files, document index, saved state
```

## Loading a model

The GGUF reader lives in the engine, so native tests and the browser run the same code. The coordinator reads the first few MiB of the file (metadata, tokenizer, tensor table) into wasm memory and calls the reader, which checks every tensor's type, shape, offset and alignment and rejects unsupported or malformed files with a clear message. Tensor data then streams from OPFS in 4-8 MiB chunks into a staging area and is moved to its final place, so peak memory stays close to the model size; the whole file is never held in one JavaScript buffer. During that move Q8_0 tensors are repacked into the Rows layout ([kernels.md](kernels.md)); on a 272 MiB matrix both layouts read at about the same speed on one thread, while with two to eight workers the Rows layout is 10-40% faster; the repack runs at about 1.6 GB/s.

Every tensor type is read from the file. A Q4_K_M model mixes Q4_K, Q5_K, Q6_K, Q8_0, F16 and F32 tensors depending on the converter, so each needs a kernel or a load-time conversion. Qwen3-0.6B ties its LM head to the token embedding: when `output.weight` is absent the reader aliases it to `token_embd.weight`, whatever that tensor's type.

The model configuration is read from GGUF metadata, not hard-coded: layer count, widths, head count, KV head count, head dimension (128 for Qwen3-0.6B, not width / heads), QK-Norm present or not, tied or separate LM head, RoPE type and base, vocabulary and special tokens.

## Threads and the barrier

Per matmul, the coordinator writes the job into a control block in shared memory, sets `done = T`, increments a generation counter and notifies it. Each worker waits on the generation counter in a loop that re-checks the value after every wake-up (a wait can return early), computes its rows, and atomically decrements `done`; the worker that brings it to zero notifies the coordinator. The coordinator spins for at most 200 microseconds, then waits on `done` in a re-checking loop with a timeout. Browsers forbid `Atomics.wait` on the main thread, so the coordinator is itself a worker.

With fused Q/K/V and gate+up matmuls a token needs about five barriers per layer, roughly 140 for Qwen3-0.6B plus the LM head, so barrier cost matters: `07_bench.sh` reports it. The default worker count is chosen by a start-up benchmark, capped at 8, rather than taken blindly from `navigator.hardwareConcurrency`.

## Builds selected at run time

| Build | Used when |
| --- | --- |
| Scalar, single thread | Any browser; the correctness baseline |
| SIMD128, single thread | The page is not cross-origin isolated |
| SIMD128, threads | Default |
| Relaxed SIMD, threads | The relaxed probe returns the exact answer and a start-up benchmark shows it is faster |
| Native x86-64 / ARM64 | Parity tests and profiling outside the browser |

## Browser privacy model

What is enforced, and where:

| Component | What it does | Limit |
| --- | --- | --- |
| CSP `connect-src` | Restricts fetch, XHR, WebSocket, EventSource and beacons to the listed origins | Fixed when the document or worker loads; does not cover DNS prefetch, preconnect or WebRTC |
| `Connection-Allowlist` | Network-level allowlist for all outbound connections of a context | Shipped in one browser engine so far; a response header, so fixed at load and never changed by script; blocks redirects unless `redirects=allow` is set |
| Service worker | Answers or refuses every request it intercepts; holds the "offline" switch after the model is stored | Sees only requests in its scope |
| `PerformanceObserver` | Reports resource timing entries | One per context: each worker runs its own and relays entries to the page |
| Network ledger | Shows the request activity observed by the above | An observation, not a universal audit |

Both headers are served on the document and on every worker and service-worker script, because each context follows its own response headers. The allowlist names only the app's own origin and the model host, with `redirects=allow` because model hosts redirect to storage URLs. After the model is stored, the service worker refuses all network requests until the user turns the switch off. One service worker handles everything (the COOP/COEP shim on hosts that cannot set headers, the offline switch and request counting), because a scope has only one active service worker. Hosts that cannot set headers cannot set CSP or `Connection-Allowlist` either, so the app reports which protections are active.

Model files are hashed with an incremental SHA-256 as each chunk streams to OPFS (`SubtleCrypto.digest` cannot stream), and compared with the published hash before first use.
