# Kernels

All kernels live in `engine/kernels/q8_0.c` with `fp16.h`, `status.h` and `arena.h`. One source compiles to five WebAssembly builds and a native build for the host CPU.

## Two layers

| Layer | Functions | Who calls it |
| --- | --- | --- |
| Checked API | `bpl_*` | The engine and the JavaScript host. Validates every argument, returns a status code, never writes outside the arena |
| Kernels | `matmul_q8_0_gguf`, `matmul_q8_0_rows` | The checked layer and the thread pool, after a job is validated; benchmarks |

Kernel preconditions: K a positive multiple of 32 and at most 2^20, `r0 <= r1 <= rows`, buffers inside memory and non-overlapping (declared `restrict`), weights from a READY tensor. The checked layer establishes all of them.

### Status codes (`status.h`)

| Code | Name | Meaning |
| --- | --- | --- |
| 0 | `BPL_OK` | Success |
| -2 | `BPL_E_NONFINITE_SCALE` | A block scale is Inf or NaN |
| -3 | `BPL_E_BAD_K` | K is zero, not a multiple of 32, or above 2^20 |
| -4 | `BPL_E_NONFINITE_INPUT` | An activation is Inf or NaN |
| -5 | `BPL_E_RANGE` | Row range outside the tensor, `r0 > r1`, or zero rows |
| -6 | `BPL_E_BOUNDS` | A buffer lies partly or wholly outside the memory arena |
| -7 | `BPL_E_ALIAS` | Two buffers that must be disjoint overlap |
| -8 | `BPL_E_STATE` | The tensor is not in the state the call needs |
| -9 | `BPL_E_PARTIAL_BLOCK` | An ingest chunk is not a whole number of blocks |
| -10 | `BPL_E_NEEDS_EXACT_BUILD` | The tensor holds -128 weights, which the relaxed build cannot run |
| -11 | `BPL_E_OVERRUN` | An ingest chunk goes past the end of the tensor |
| -12 | `BPL_E_ARENA` | No arena configured (native builds) |

### Memory arena (`arena.h`)

In WebAssembly the arena is `[0, memory size)`, read with `memory.size` at every call, so a `memory.grow` by another thread is seen immediately. Native builds set it with `bpl_arena_set(base, size)`; checked calls fail with `BPL_E_ARENA` until they do. Range checks are written so that no addition can overflow: a pointer near the top of the address space with a large length is refused, not wrapped.

## Tensors

A `bpl_tensor` descriptor (`bpl_tensor_sizeof()` bytes, in wasm memory) records magic, state, layout, flags, rows, K, total bytes and ingest progress.

```text
bpl_tensor_init_q8_0(t, dst, capacity, rows, K, layout)   -> INGESTING
bpl_tensor_ingest_q8_0(t, src, nbytes)   (repeat, in file order, whole 34-byte blocks)
                                          -> READY after the last block
any error                                 -> INVALID (permanent; init again to reuse)
bpl_matmul_q8_0(t, xq, xs, out, r0, r1)   only on READY
```

- `bpl_tensor_bytes_needed(rows, K)` gives the destination size (0 if it would exceed 4 GiB).
- Ingest is transactional per call: a chunk is validated completely before any of it counts, and a chunk that is not a whole number of blocks, runs past the end of the tensor, or contains an Inf or NaN scale makes the tensor INVALID. The host carries a partial block from one transport chunk to the next, so download chunk sizes need not be multiples of 34.
- Flags record what ingest saw: `NEG128` (a weight equals -128), `NEG_SCALE` (a negative scale), `SUBNORMAL_SCALE`. All three are valid GGUF and computed exactly as llama.cpp does; the flags exist for diagnostics and for the relaxed-build rule below.
- `bpl_tensor_invalidate(t)` marks a tensor unusable, for example when its memory is reused.

## Weight layouts

| Layout | Bytes per row (K weights) | Notes |
| --- | --- | --- |
| GGUF (1) | K/32 blocks of `{ fp16 d; int8 qs[32] }` | As stored; ingest is a validated copy. The default |
| Rows (2) | K int8 values, then K/32 fp16 scales | Same bytes regrouped so the int8 values are contiguous; `rows_stride_q8_0(K)` gives the stride |

The layout is chosen per tensor at init. `07_bench.sh` reports, for each Qwen3-0.6B tensor shape, the extra ingest time of the Rows layout and the number of tokens after which it pays for itself; on one thread the Rows layout is not consistently faster, so the engine uses Rows only for tensors where the measured break-even is reached within a session. Both layouts give bit-identical results.

## Activation quantisation

`bpl_quantize_x_q8_0(x, K, xq, xs)` quantises one activation vector per matmul exactly as ggml's `quantize_row_q8_0`: per 32-value block `d = amax / 127`, `q = round(x / d)` with round-half-away-from-zero computed exactly without libm, clamped to [-127, 127]; `xs` holds the f32 scales. It refuses Inf and NaN inputs, out-of-arena buffers and overlap between `x`, `xq` and `xs`.

## Matmul

`bpl_matmul_q8_0` computes output rows `r0..r1-1` of one tensor into `out[r0..r1-1]`. The kernels process four rows at a time, preparing each activation block once (in the SIMD128 build: loaded and widened to 16 bits) and reusing it for the four rows; remaining rows run one at a time. Every row follows the same operation sequence either way, so a row's result never depends on its grouping or on how rows are split between workers. Offsets are computed in `size_t`.

## Builds

| Build | Flags | Inner loop |
| --- | --- | --- |
| `q8_0_scalar` | `-DBPL_SCALAR` | Scalar int32 multiply-add |
| `q8_0_simd` | `-msimd128` | `i16x8.extend_*_i8x16_s` + `i32x4.dot_i16x8_s`; exact for every int8 value |
| `q8_0_relaxed` | `-msimd128 -mrelaxed-simd -DBPL_RELAXED` | `i32x4.relaxed_dot_i8x16_i7x16_add_s` |
| `q8_0_simd_mt` | SIMD128 + shared memory | as `q8_0_simd` |
| `q8_0_relaxed_mt` | relaxed + shared memory | as `q8_0_relaxed` |

Common flags: `--target=wasm32-freestanding -O3 -nostdlib -std=c11 -Wall -Wextra -Werror -ffp-contract=off -mbulk-memory`, maximum memory 4,294,901,760 bytes (65,535 pages), exports `__heap_base` and `__data_end`. Single-thread builds export their memory; shared builds import a shared memory and export `__stack_pointer`. `03_build_engine.sh` writes the exact command of each build to `build/<name>.wasm.flags`.

The native build compiles the same file for the host CPU, which selects the scalar path. `-ffp-contract=off` everywhere stops the compiler fusing multiply and add into FMA, which WebAssembly does not have, so the native and WebAssembly scalar builds are bit-identical. The engine uses its own freestanding math functions rather than the platform libm, so that rule also holds once the forward pass needs `exp`, `sqrt` and friends.

## Relaxed SIMD

`i32x4.relaxed_dot_i8x16_i7x16_add_s(a, b, c)` treats `a` as signed and `b` as 7-bit; its intermediate 16-bit pair sums may saturate on some platforms and wrap on others. The kernel passes `a = sign(w) * x` and `b = |w|`. With weights and activations in [-127, 127] every pair sum is at most 2 x 127 x 127 = 32,258 < 32,767, so results are exact and identical on every platform. Activations are clamped to +-127 by the quantiser; a tensor flagged `NEG128` is refused by the relaxed build with `BPL_E_NEEDS_EXACT_BUILD`, and the host runs it on SIMD128 instead.

The app chooses a build by running it, never by browser name:

1. `WebAssembly.validate` on the relaxed build.
2. `bpl_probe_matmul(out)` computes 8 rows of 128 adversarial values (all at +-127, mixed signs, at the pair-sum limit) whose exact integer results are known (`bpl_probe_w()`, `bpl_probe_x()` give the inputs); any difference disables the build.
3. A start-up benchmark against SIMD128 decides. On V8 for x86-64 the relaxed build is currently slower than SIMD128 (see `benchmarks/results/`), so it is used only where it measures faster.

## fp16 decoding

`bpl_fp16_to_f32` decodes every binary16 encoding: signed zero, subnormals exactly as m x 2^-24 with the sign kept, normals, infinities and NaN with its payload. `fp16_to_f32(h)` exports it for tests.

## Memory layout and threads

The stack is placed first, below `__data_end`, so an overflow of the first instance's stack runs below address 0 and traps. Static data follows; the heap starts at `__heap_base`.

In shared builds the data segments are passive and the start function initialises them once, guarded by an atomic flag, so later instances on the same memory do not reset them (`segment_probe_addr()` lets tests check this). Each worker gets its own 256 KiB stack region above `__heap_base`, with a 4 KiB guard zone filled with a known pattern on each side; the host sets `__stack_pointer` before any call. `bpl_stack_probe()` uses 4 KiB of stack so tests can verify that each worker's stack is where it was placed. The kernels use no thread-local storage.

## Exports

| Export | Purpose |
| --- | --- |
| `bpl_tensor_sizeof()`, `bpl_tensor_bytes_needed(rows, K)` | Descriptor and destination sizes |
| `bpl_tensor_init_q8_0(t, dst, capacity, rows, K, layout)` | Start a tensor |
| `bpl_tensor_ingest_q8_0(t, src, nbytes)` | Add whole GGUF blocks |
| `bpl_tensor_state(t)`, `bpl_tensor_flags(t)`, `bpl_tensor_invalidate(t)` | Lifecycle |
| `bpl_quantize_x_q8_0(x, K, xq, xs)` | Checked activation quantisation |
| `bpl_matmul_q8_0(t, xq, xs, out, r0, r1)` | Checked matmul |
| `rows_stride_q8_0(K)` | Rows-layout stride, 0 for an invalid K |
| `matmul_q8_0_gguf(W, xq, xs, out, K, r0, r1)`, `matmul_q8_0_rows(...)` | Unchecked kernels |
| `bpl_probe_w()`, `bpl_probe_x()`, `bpl_probe_matmul(out)` | Relaxed-SIMD probe |
| `fp16_to_f32(h)`, `segment_probe_addr()`, `bpl_stack_probe()` | Test hooks |
