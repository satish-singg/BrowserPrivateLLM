# Kernels

All kernels live in `engine/kernels/q8_0.c` with `fp16.h`, `status.h` and `arena.h`. One source compiles to five WebAssembly builds and a native build for the host CPU.

## Two layers

| Layer | Functions | Who calls it |
| --- | --- | --- |
| Checked API | `bpl_*` | The engine and the JavaScript host. Validates every argument, returns a status code, writes nothing on error |
| Kernels | `matmul_q8_0_gguf`, `matmul_q8_0_rows` | The checked layer after a call is validated; benchmarks and the relaxed probe |

Kernel preconditions: K a positive multiple of 32 and at most 2^20, `r0 <= r1 <= rows`, buffers inside memory and pairwise non-overlapping (declared `restrict`), weights from a READY tensor, activations from the quantiser. The checked layer establishes every one of them before it calls a kernel.

### Status codes (`status.h`)

| Code | Name | Meaning |
| --- | --- | --- |
| 0 | `BPL_OK` | Success |
| -2 | `BPL_E_NONFINITE_SCALE` | A weight block scale is Inf or NaN |
| -3 | `BPL_E_BAD_K` | K is zero, not a multiple of 32, or above 2^20 |
| -4 | `BPL_E_NONFINITE_INPUT` | An activation is Inf or NaN |
| -5 | `BPL_E_RANGE` | Row range outside the tensor, `r0 > r1`, zero rows, or an unknown option |
| -6 | `BPL_E_BOUNDS` | A buffer lies partly or wholly outside the memory arena |
| -7 | `BPL_E_ALIAS` | Two buffers that must be disjoint overlap, or a tensor would overlap a live tensor |
| -8 | `BPL_E_STATE` | The tensor is not in the state the call needs, or its descriptor no longer holds its invariants |
| -9 | `BPL_E_PARTIAL_BLOCK` | An ingest chunk is not a whole number of blocks |
| -10 | `BPL_E_NEEDS_EXACT_BUILD` | The tensor holds -128 weights, which the relaxed build cannot run |
| -11 | `BPL_E_OVERRUN` | An ingest chunk goes past the end of the tensor |
| -12 | `BPL_E_ARENA` | No arena configured (native builds) |
| -13 | `BPL_E_ALIGN` | A pointer is not aligned for the type it holds |
| -14 | `BPL_E_BAD_ACTIVATION` | Quantised activations that the quantiser cannot have produced: an int8 of -128, or a scale that is negative, Inf, NaN or not exactly an fp16 value |
| -15 | `BPL_E_SCALE_OVERFLOW` | An activation block's scale does not fit in fp16 (\|x\| above about 8.3 million) |
| -16 | `BPL_E_FULL` | The live-tensor registry (1,024 tensors) is full |
| -17 | `BPL_E_UTF8` | Text is not well-formed UTF-8 (tokenizer) |
| -18 | `BPL_E_VOCAB` | The tokenizer vocabulary or merges are malformed or inconsistent |
| -19 | `BPL_E_SCRATCH` | The scratch memory given to the tokenizer is too small |
| -20 | `BPL_E_OUT_FULL` | The tokenizer's output buffer is too small |
| -21 | `BPL_E_GGUF` | The GGUF file is malformed; the reader names the reason |
| -22 | `BPL_E_NEED_MORE` | The GGUF header continues past the bytes given; the reader says how many it needs |
| -23 | `BPL_E_UNSUPPORTED` | The model needs an architecture, tensor type or feature the engine does not implement |

### Memory arena (`arena.h`)

Every buffer a checked call touches must lie in the arena. The arena state is defined once, in `q8_0.c`; `arena.h` only declares `bpl_arena_set`, `bpl_arena_ok` and `bpl_in_arena`, so a host in another translation unit sets the same state the kernels read (a native test links a separate host file to check this).

- **WebAssembly.** By default the arena is `[__heap_base, memory size)`, which excludes the stack and static data. `bpl_arena_set(base, size)` narrows it (`base >= __heap_base`); the pool uses this to exclude its control block and worker stacks, which sit right after `__heap_base`. The upper end is clamped to the memory size at every check, so a `memory.grow` by another thread is seen immediately.
- **Native.** No arena until the host calls `bpl_arena_set`; checked calls return `BPL_E_ARENA` until then.

Range checks never add before comparing: an offset is checked against the arena first and the length against what remains, so a pointer near the top of the address space with a large length is refused, not wrapped. The arena proves that memory exists, not who owns it: tensors are protected from each other by the registry below, and scratch buffers by the engine's allocator.

### Alignment

`bpl_tensor` descriptors must be 8-byte aligned, f32 buffers (`x`, `xs`, `out`) 4-byte aligned and tensor data 2-byte aligned (the Rows layout reads its fp16 scales as `u16`; the GGUF layout reads them bytewise). Misaligned pointers are refused with `BPL_E_ALIGN` (a misaligned descriptor with `BPL_E_STATE`). `xq` and source chunks have no alignment requirement.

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
- **Ingest is transactional per call.** The whole chunk is validated (block count, bounds, overlap, every scale finite) before any byte is written, so a failed call leaves the destination unchanged; it also makes the tensor INVALID. A chunk that is not a whole number of blocks or runs past the end of the tensor is refused. The host carries a partial block from one transport chunk to the next, so download chunk sizes need not be multiples of 34.
- **Flags** record what ingest saw: `NEG128` (a weight equals -128), `NEG_SCALE` (a negative scale), `SUBNORMAL_SCALE`. All three are valid GGUF and computed exactly as llama.cpp does; the flags exist for diagnostics and for the relaxed-build rule below.
- **Registry.** Every live tensor (INGESTING or READY) has a registry entry, kept in the module's static data, that is the authoritative record of what init and ingest established: descriptor address, data pointer, byte size, rows, K, layout and the flags ingest found. The descriptor stores the index of its entry. `bpl_tensor_init_q8_0` first checks that the new descriptor does not overlap any live descriptor or tensor data, before writing a single byte to it, and then that the destination does not overlap any live descriptor or data. `bpl_tensor_invalidate(t)` retires the entry so the memory can be reused.
- **Descriptor checks on every use.** The descriptor lives in ordinary shared memory, so every checked call re-validates it: in the arena, aligned, magic, state, a valid layout and K, non-zero rows, byte size and block counts consistent with the shape, data aligned, in the arena and disjoint from the descriptor, and every field equal to its registry entry. A descriptor whose data pointer was moved (even to another valid region), whose shape or layout changed, or whose `NEG128` flag was cleared is refused and reported as INVALID by `bpl_tensor_state`; `bpl_tensor_flags` and the relaxed-build rule read the flags from the registry, not from the descriptor.
- `bpl_tensor_state`, `bpl_tensor_flags` and `bpl_tensor_invalidate` validate the descriptor pointer too: an unreadable descriptor reports UNALLOCATED and no flags, and cannot be invalidated (`BPL_E_STATE`).

## Weight layouts

| Layout | Bytes per row (K weights) | Notes |
| --- | --- | --- |
| GGUF (1) | K/32 blocks of `{ fp16 d; int8 qs[32] }` | As stored; ingest is a validated copy. The default |
| Rows (2) | K int8 values, then K/32 fp16 scales | Same bytes regrouped so the int8 values are contiguous; `rows_stride_q8_0(K)` gives the stride (0 for an invalid K) |

The layout is chosen per tensor at init. `07_bench.sh` reports, for each tensor shape (and for the real Qwen3-0.6B tensors when the model is present), the extra ingest time of the Rows layout and the number of tokens after which it pays for itself; on one thread it is not consistently faster, so the engine uses Rows only for tensors where the measured break-even is reached within a session. Both layouts give bit-identical results.

## Activation quantisation

`bpl_quantize_x_q8_0(x, K, xq, xs, policy)` quantises one activation vector per matmul as ggml does. For every 32-value block it computes `d = amax / 127`, **stores the scale as fp16** (`xs[b] = fp32(fp16(d))`, as ggml's `block_q8_0` does), and writes `q = round(x * id)` clamped to [-127, 127]. The pinned ggml has three quantisers that differ in `id` and in how ties round, and `policy` selects which one to reproduce:

| Policy | ggml function | `id` | Ties |
| --- | --- | --- | --- |
| 0 `GGML_REF` | `quantize_row_q8_0_ref` (generic, and every non-SIMD build) | `1 / d` | Away from zero (`roundf`) |
| 1 `GGML_X86` | x86 AVX `quantize_row_q8_0` | `127 / amax` | To even (`_mm256_round_ps`) |
| 2 `GGML_ARM` | ARM NEON `quantize_row_q8_0` | `1 / d` | To even (`vcvtnq_s32_f32`) |

Parity runs use the policy of the machine that produced the reference: `bpl_reference` detects it by comparing the CPU backend's quantiser with all three and records it as `q8_0_activation_policy` in each `summary.json`. Both roundings are exact without libm. If `id` overflows (amax below about 10^-36) every q is 0; the fp16 scale is 0 there, so the block contributes nothing either way.

The call refuses Inf and NaN inputs, a block whose scale overflows fp16 (`BPL_E_SCALE_OVERFLOW`), misaligned or out-of-arena buffers, overlap between `x`, `xq` and `xs`, and an unknown policy; nothing is written on error. `f32_to_fp16` (round to nearest even, subnormals, overflow to Inf) is exported for tests.

## Matmul

`bpl_matmul_q8_0(t, xq, xs, out, r0, r1)` computes output rows `r0..r1-1` of one tensor into `out[r0..r1-1]`. `out` points at element 0 of the whole output vector, and `out[0..r1)` must lie in the arena; this is checked on the integer address before any pointer arithmetic. Every pair of buffers the kernel reads through `restrict` pointers is checked for overlap: output against weights, `xq`, `xs` and the descriptor; `xq` against `xs`; weights and descriptor against `xq` and `xs`. Activations are checked too: an int8 of -128, or a scale that is negative, Inf, NaN or not exactly an fp16 value (such as 1e30 or 1.0001), is refused with `BPL_E_BAD_ACTIVATION`, in every build (the quantiser only produces finite, non-negative fp16 values).

The dot product follows ggml's order: `sum_b isum_b * (fp16(d_w) * fp16(d_x))`, with each block's integer sum exact. The kernels process four rows at a time, preparing each activation block once (in the SIMD128 build: loaded and widened to 16 bits) and reusing it for the four rows; remaining rows run one at a time. Every row follows the same operation sequence either way, so a row's result never depends on its grouping or on how rows are split between workers. Offsets are computed in `size_t`.

## Builds

| Build | Flags | Inner loop |
| --- | --- | --- |
| `q8_0_scalar` | `-DBPL_SCALAR` | Scalar int32 multiply-add |
| `q8_0_simd` | `-msimd128` | `i16x8.extend_*_i8x16_s` + `i32x4.dot_i16x8_s`; exact for every int8 value |
| `q8_0_relaxed` | `-msimd128 -mrelaxed-simd -DBPL_RELAXED` | `i32x4.relaxed_dot_i8x16_i7x16_add_s` |
| `q8_0_simd_mt` | SIMD128 + shared memory | as `q8_0_simd` |
| `q8_0_relaxed_mt` | relaxed + shared memory | as `q8_0_relaxed` |

Common flags: `--target=wasm32-freestanding -O3 -nostdlib -std=c11 -Wall -Wextra -Werror -ffp-contract=off -mbulk-memory`, maximum memory 4,294,901,760 bytes (65,535 pages), exports `__heap_base` and `__data_end`. Single-thread builds export their memory; shared builds import a shared memory and export `__stack_pointer`. `03_build_engine.sh` writes the exact command of each build, with the SHA-256 of the Zig compiler binary, to `build/<name>.wasm.flags`, and rebuilds when any kernel source or header, a flag or the compiler changes.

The native build compiles the same file for the host CPU, which selects the scalar path. `-ffp-contract=off` everywhere stops the compiler fusing multiply and add into FMA, which WebAssembly does not have, so the native and WebAssembly scalar builds are bit-identical. The engine uses its own freestanding math functions rather than the platform libm, so that rule also holds once the forward pass needs `exp`, `sqrt` and friends.

## Relaxed SIMD

`i32x4.relaxed_dot_i8x16_i7x16_add_s(a, b, c)` treats `a` as signed and `b` as 7-bit; its intermediate 16-bit pair sums may saturate on some platforms and wrap on others. The kernel passes `a = sign(w) * x` and `b = |w|`. With weights and activations in [-127, 127] every pair sum is at most 2 x 127 x 127 = 32,258 < 32,767, so results are exact and identical on every platform. The range is enforced on the checked path, not assumed: activations of -128 are refused by the checked matmul in every build, and a tensor flagged `NEG128` is refused by the relaxed build with `BPL_E_NEEDS_EXACT_BUILD`, so the host runs it on SIMD128.

The app chooses a build by running it, never by browser name:

1. `WebAssembly.validate` on the relaxed build.
2. `bpl_probe_matmul(out)` computes 8 rows of 128 adversarial values (all at +-127, mixed signs, at the pair-sum limit) whose exact integer results are known (`bpl_probe_w()`, `bpl_probe_x()` give the inputs); any difference disables the build.
3. A start-up benchmark against SIMD128: warm-up calls, then several measurement windows, and relaxed is chosen only if its median beats SIMD128 by a margin (10 %). The choice is kept for the whole model session. On V8 for x86-64 the relaxed build is currently slower than SIMD128 (see `benchmarks/results/`).

## fp16 conversion

`bpl_fp16_to_f32` decodes every binary16 encoding: signed zero, subnormals exactly as m x 2^-24 with the sign kept, normals, infinities and NaN with its payload. `bpl_f32_to_fp16` encodes with round to nearest, ties to even, including results that become subnormal and overflow to infinity; the native test compares it with the compiler's `_Float16` conversion on every fp16 value, both neighbours of every rounding midpoint and 20 million random floats.

## Memory layout and threads

The stack is placed first, below `__data_end`, so an overflow of the first instance's stack runs below address 0 and traps. Static data (including the tensor registry) follows; the heap starts at `__heap_base`.

In shared builds the data segments are passive and the start function initialises them once, guarded by an atomic flag, so later instances on the same memory do not reset them (`segment_probe_addr()` lets tests check this). Each worker gets its own 256 KiB stack region above `__heap_base`, with a 4 KiB guard zone filled with a known pattern before and after each stack; the host sets `__stack_pointer` before any call and excludes the whole region from the arena. `bpl_stack_probe()` uses 4 KiB of stack so tests can verify that each worker's stack is where it was placed and measure its high-water mark. The kernels use no thread-local storage.

## Exports

| Export | Purpose |
| --- | --- |
| `bpl_arena_set(base, size)` | Narrow (WebAssembly) or set (native) the arena |
| `bpl_tensor_sizeof()`, `bpl_tensor_bytes_needed(rows, K)` | Descriptor and destination sizes |
| `bpl_tensor_init_q8_0(t, dst, capacity, rows, K, layout)` | Start a tensor |
| `bpl_tensor_ingest_q8_0(t, src, nbytes)` | Add whole GGUF blocks |
| `bpl_tensor_state(t)`, `bpl_tensor_flags(t)`, `bpl_tensor_invalidate(t)` | Lifecycle |
| `bpl_quantize_x_q8_0(x, K, xq, xs, policy)` | Checked activation quantisation |
| `bpl_matmul_q8_0(t, xq, xs, out, r0, r1)` | Checked matmul |
| `rows_stride_q8_0(K)` | Rows-layout stride |
| `matmul_q8_0_gguf(W, xq, xs, out, K, r0, r1)`, `matmul_q8_0_rows(...)` | Unchecked kernels |
| `bpl_probe_w()`, `bpl_probe_x()`, `bpl_probe_matmul(out)` | Relaxed-SIMD probe |
| `fp16_to_f32(h)`, `f32_to_fp16(f)`, `segment_probe_addr()`, `bpl_stack_probe()` | Test hooks |
