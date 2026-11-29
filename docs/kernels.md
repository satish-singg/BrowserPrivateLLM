# Kernels

All kernels live in `engine/kernels/q8_0.c` (with `fp16.h`) and compile from one source to five WebAssembly builds and a native build for the host CPU.

## Weight layouts

| Layout | Bytes per row (K weights) | Where it is used |
| --- | --- | --- |
| GGUF Q8_0 | K/32 blocks of `{ fp16 d; int8 qs[32] }` = 34 bytes per block | As stored in the file |
| Rows | K int8 values, then K/32 fp16 scales (K + K/16 bytes) | Runtime layout in wasm memory |

The Rows layout holds the same bytes regrouped so each row's int8 values are contiguous. For K = 1024 and K = 3072 (Qwen3-0.6B) the row strides are 1,088 and 3,264 bytes, both multiples of 64.

`repack_q8_0_rows(src, dst, rows, K)` converts GGUF to Rows and validates every block:

| Return | Meaning |
| --- | --- |
| 0 | Success |
| -1 | A weight equals -128 (ggml's quantiser never produces it; the kernels rely on |w| <= 127) |
| -2 | A block scale is Inf or NaN |
| -3 | K is zero or not a multiple of 32 |

Subnormal and signed-zero scales are accepted. In SIMD builds the repack copies 16 bytes at a time and checks for -128 with `i8x16.eq` + `v128.any_true`.

## Activation quantisation

`quantize_x_q8_0(x, K, xq, xs)` quantises one activation vector per matmul, exactly as ggml's `quantize_row_q8_0`: per 32-value block, `d = amax / 127`, `q = roundf(x / d)` (round half away from zero, computed exactly without libm), clamped to [-127, 127]. `xs` holds the f32 scales.

## Matmul structure

Both matmuls compute four rows at a time: each activation block is prepared once (loaded, and in the SIMD128 build widened to 16 bits) and reused for the four weight rows, and the remaining rows run one at a time. Every row goes through the same sequence of operations either way, so a row's result does not depend on whether it was computed alone or in a group. All pointer arguments are `restrict`; the kernels require non-overlapping buffers, `r0 <= r1`, and K a positive multiple of 32 (guaranteed by `repack_q8_0_rows`). Offsets are computed in `size_t`.

## Builds

| Build | Flags | Inner loop |
| --- | --- | --- |
| `q8_0_scalar` | `-DBPL_SCALAR` | Scalar int32 multiply-add |
| `q8_0_simd` | `-msimd128` | `i16x8.extend_*_i8x16_s` + `i32x4.dot_i16x8_s` |
| `q8_0_relaxed` | `-msimd128 -mrelaxed-simd -DBPL_RELAXED` | `i32x4.relaxed_dot_i8x16_i7x16_add_s` |
| `q8_0_simd_mt` | SIMD128 + shared memory | as `q8_0_simd` |
| `q8_0_relaxed_mt` | relaxed + shared memory | as `q8_0_relaxed` |

The native build (`scripts/04_test_native.sh`) compiles the same file for the host CPU with `-ffp-contract=off`, which forces the scalar path and stops the compiler fusing multiply and add into FMA, an instruction WebAssembly does not have; the native and WebAssembly scalar builds then give bit-identical outputs. Exports and the shared-memory probe exist only in WebAssembly builds.

Common WebAssembly flags: `--target=wasm32-freestanding -O3 -nostdlib -mbulk-memory`, exports `__heap_base` and `__data_end`, maximum memory 4,294,901,760 bytes (65,535 pages). Single-thread builds export their own memory; shared builds import a shared memory and export `__stack_pointer`. `-mbulk-memory` lets the compiler lower block copies and fills to `memory.copy` / `memory.fill`, so no `memset` or `memcpy` symbol is needed.

## Relaxed SIMD: guaranteed range

`i32x4.relaxed_dot_i8x16_i7x16_add_s(a, b, c)` treats `a` as signed and `b` as 7-bit. Its intermediate 16-bit pair sums may saturate on some platforms and wrap on others. The kernel passes `a = sign(w) * x` and `b = |w|`, with both weights and activations in [-127, 127], so every pair sum is at most 2 x 127 x 127 = 32,258, below 32,767. Results are therefore exact and identical on every platform, which is why the loader rejects -128 weights and the quantiser clamps to +-127.

`probe_block_dot()` computes a fixed 32-value dot product inside that range. The app compares it with the exact integer answer (-20,906) before it enables a relaxed build, so a browser that computes the instruction wrongly falls back to SIMD128. Speed is measured separately.

## fp16 decoding

`bpl_fp16_to_f32` decodes every binary16 encoding: signed zero, subnormals (computed exactly as m x 2^-24), normals, infinities and NaN (payload kept). `fp16_to_f32(h)` exports it for tests.

## Memory layout and threads

The linker places a 1 MiB stack first, at addresses below `__data_end`, so an overflow of instance 0's stack runs below address 0 and traps. Static data follows; the heap starts at `__heap_base`.

In shared builds the data segments are passive and the module's start function initialises them once, guarded by an atomic flag, so later instances on the same memory do not reset them. Each worker instance gets its own stack region, allocated by the host above `__heap_base`, by setting the exported `__stack_pointer` before any call. The kernels use no thread-local storage; if TLS is added, each worker must also call `__wasm_init_tls` with its own TLS block.

## Exports

| Export | Purpose |
| --- | --- |
| `quantize_x_q8_0(x, K, xq, xs)` | Activation quantisation |
| `repack_q8_0_rows(src, dst, rows, K) -> status` | GGUF to Rows with validation |
| `rows_stride_q8_0(K) -> bytes` | Row stride of the Rows layout |
| `matmul_q8_0_gguf(W, xq, xs, out, K, r0, r1)` | Rows r0..r1-1, GGUF layout |
| `matmul_q8_0_rows(W, xq, xs, out, K, r0, r1)` | Rows r0..r1-1, Rows layout |
| `fp16_to_f32(h)` | fp16 decoder (tests) |
| `probe_block_dot()` | Relaxed-SIMD correctness probe |
| `segment_probe_addr()` | Address of an initialised static, for the passive-segment test |
