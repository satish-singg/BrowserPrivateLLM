#!/usr/bin/env bash
# 03_build_engine.sh - builds every WebAssembly variant of the kernels, the tokenizer module and the whole
# engine (kernels, GGUF reader, Qwen3 runtime, tokenizer; scalar and SIMD128) into build/.
# A build is redone when its source files, its flags or the compiler version change
# (each output has a .stamp file holding a hash of all three). Safe to re-run.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 03_build_engine
ZIG="$(bpl_zig)"
ZIG_VER="$($ZIG version)"
ZIG_EXE="$($ZIG env | sed -n 's/.*\.zig_exe = "\(.*\)",/\1/p')"
ZIG_SHA="$(bpl_sha256 "$ZIG_EXE")"   # identity of the compiler binary, recorded with every build
mkdir -p "$BPL_BUILD"

KDIR="$BPL_ROOT/engine/kernels"
SRC_HASH="$(cat "$BPL_ROOT"/engine/*/*.c "$BPL_ROOT"/engine/*/*.h | bpl_sha256 | cut -c1-16)"   # every engine source and header
TOK_EXPORTS=""
for f in bpl_tok_mem_bytes bpl_tok_init bpl_tok_init_error bpl_tok_set_pre bpl_tok_n_tokens bpl_tok_type bpl_tok_token_bytes bpl_tok_find_added \
         bpl_tok_scratch_bytes bpl_tok_max_ids bpl_tok_encode bpl_tok_nfc_scratch_bytes bpl_tok_nfc \
         bpl_utf8_stream_push bpl_utf8_stream_finish; do TOK_EXPORTS+=" -Wl,--export=$f"; done
ENGINE_EXPORTS="$TOK_EXPORTS"
for f in bpl_gguf_mem_bytes bpl_gguf_parse bpl_gguf_error bpl_gguf_get_u32 bpl_gguf_get_str bpl_gguf_str_array_bytes bpl_gguf_str_array bpl_gguf_i32_array \
         bpl_dense_plan bpl_dense_create bpl_dense_destroy bpl_dense_hp bpl_dense_n_weights bpl_dense_weight bpl_dense_stage \
         bpl_dense_ingest bpl_dense_ready bpl_dense_eval bpl_argmax bpl_dense_embed bpl_dense_attention bpl_dense_ffn \
         bpl_dense_project bpl_dense_final_norm bpl_dense_lm_head \
         bpl_pool_set_threads bpl_pool_threads bpl_pool_ready bpl_pool_supported bpl_pool_set_stall_ms bpl_pool_test_hang bpl_thread_loop; do ENGINE_EXPORTS+=" -Wl,--export=$f"; done
ENGINE_SRC="engine/kernels/q8_0.c engine/kernels/kquant.c engine/kernels/pool.c engine/gguf/gguf.c engine/runtime/dense.c engine/tokenizer/tokenizer.c"

COMMON="--target=wasm32-freestanding -O3 -nostdlib -std=c11 -Wall -Wextra -Werror -ffp-contract=off -mbulk-memory -Wl,--no-entry -Wl,--strip-all -Wl,--max-memory=4294901760 -Wl,--export=__heap_base -Wl,--export=__data_end"
SINGLE="-Wl,--export-memory -Wl,--initial-memory=67108864"
SHARED="-matomics -Wl,--import-memory -Wl,--shared-memory -Wl,--export=__stack_pointer"

# The linker places the 1 MiB stack first (addresses below __data_end), so an overflow of the
# instance stack runs below address 0 and traps instead of corrupting data.
# name | variant flags | memory flags | source
BUILDS=(
  "q8_0_scalar|-DBPL_SCALAR|$SINGLE|engine/kernels/q8_0.c"
  "q8_0_simd|-msimd128|$SINGLE|engine/kernels/q8_0.c"
  "q8_0_relaxed|-msimd128 -mrelaxed-simd -DBPL_RELAXED|$SINGLE|engine/kernels/q8_0.c"
  "q8_0_simd_mt|-msimd128|$SHARED|engine/kernels/q8_0.c"
  "q8_0_relaxed_mt|-msimd128 -mrelaxed-simd -DBPL_RELAXED|$SHARED|engine/kernels/q8_0.c"
  "tokenizer|$TOK_EXPORTS|$SINGLE|engine/tokenizer/tokenizer.c"
  "engine_scalar|-DBPL_SCALAR $ENGINE_EXPORTS|$SINGLE|$ENGINE_SRC"
  "engine_simd|-msimd128 $ENGINE_EXPORTS|$SINGLE|$ENGINE_SRC"
  "engine_simd_mt|-msimd128 $ENGINE_EXPORTS|$SHARED|$ENGINE_SRC"
)

built=0
for entry in "${BUILDS[@]}"; do
  IFS='|' read -r name vflags mflags src <<< "$entry"
  out="$BPL_BUILD/$name.wasm"
  stamp="$(printf '%s %s\n%s\n%s %s %s %s\n' "$ZIG_VER" "$ZIG_SHA" "$SRC_HASH" "$COMMON" "$vflags" "$mflags" "$src" | bpl_sha256 | cut -c1-16)"
  printf 'zig %s (sha256 %s) cc %s %s %s %s\n' "$ZIG_VER" "$ZIG_SHA" "$COMMON" "$vflags" "$mflags" "$src" > "$out.flags.new"
  if [[ -f "$out" && -f "$out.stamp" && "$(cat "$out.stamp")" == "$stamp" ]]; then
    mv "$out.flags.new" "$out.flags"
    echo "[03_build_engine] up to date: $name.wasm"
    continue
  fi
  # shellcheck disable=SC2086
  srcs=(); for f in $src; do srcs+=("$BPL_ROOT/$f"); done
  $ZIG cc $COMMON $vflags $mflags "${srcs[@]}" -o "$out"
  echo "$stamp" > "$out.stamp"
  mv "$out.flags.new" "$out.flags"
  echo "[03_build_engine] built: $name.wasm ($(wc -c < "$out") bytes, zig $ZIG_VER)"
  built=$((built + 1))
done

if (( built == 0 )); then echo "[03_build_engine] All builds were already up to date."; else echo "[03_build_engine] Finished: $built build(s) written to $BPL_BUILD"; fi
