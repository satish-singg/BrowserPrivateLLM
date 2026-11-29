#!/usr/bin/env bash
# 03_build_engine.sh - builds every WebAssembly variant of the kernels into build/.
# A build is redone when its source files, its flags or the compiler version change
# (each output has a .stamp file holding a hash of all three). Safe to re-run.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 03_build_engine
ZIG="$(bpl_zig)"
ZIG_VER="$($ZIG version)"
ZIG_EXE="$($ZIG env | sed -n 's/.*\.zig_exe = "\(.*\)",/\1/p')"
ZIG_SHA="$(sha256sum "$ZIG_EXE" | cut -c1-64)"   # identity of the compiler binary, recorded with every build
mkdir -p "$BPL_BUILD"

KDIR="$BPL_ROOT/engine/kernels"
SRC_HASH="$(cat "$KDIR"/q8_0.c "$KDIR"/fp16.h "$KDIR"/status.h "$KDIR"/arena.h | sha256sum | cut -c1-16)"

COMMON="--target=wasm32-freestanding -O3 -nostdlib -std=c11 -Wall -Wextra -Werror -ffp-contract=off -mbulk-memory -Wl,--no-entry -Wl,--strip-all -Wl,--max-memory=4294901760 -Wl,--export=__heap_base -Wl,--export=__data_end"
SINGLE="-Wl,--export-memory -Wl,--initial-memory=67108864"
SHARED="-matomics -Wl,--import-memory -Wl,--shared-memory -Wl,--export=__stack_pointer"

# The linker places the 1 MiB stack first (addresses below __data_end), so an overflow of the
# instance stack runs below address 0 and traps instead of corrupting data.
# name | variant flags | memory flags
BUILDS=(
  "q8_0_scalar|-DBPL_SCALAR|$SINGLE"
  "q8_0_simd|-msimd128|$SINGLE"
  "q8_0_relaxed|-msimd128 -mrelaxed-simd -DBPL_RELAXED|$SINGLE"
  "q8_0_simd_mt|-msimd128|$SHARED"
  "q8_0_relaxed_mt|-msimd128 -mrelaxed-simd -DBPL_RELAXED|$SHARED"
)

built=0
for entry in "${BUILDS[@]}"; do
  IFS='|' read -r name vflags mflags <<< "$entry"
  out="$BPL_BUILD/$name.wasm"
  stamp="$(printf '%s\n%s\n%s %s %s\n' "$ZIG_VER" "$SRC_HASH" "$COMMON" "$vflags" "$mflags" | sha256sum | cut -c1-16)"
  printf 'zig %s (sha256 %s) cc %s %s %s engine/kernels/q8_0.c\n' "$ZIG_VER" "$ZIG_SHA" "$COMMON" "$vflags" "$mflags" > "$out.flags.new"
  if [[ -f "$out" && -f "$out.stamp" && "$(cat "$out.stamp")" == "$stamp" ]]; then
    mv "$out.flags.new" "$out.flags"
    echo "[03_build_engine] up to date: $name.wasm"
    continue
  fi
  # shellcheck disable=SC2086
  $ZIG cc $COMMON $vflags $mflags "$KDIR/q8_0.c" -o "$out"
  echo "$stamp" > "$out.stamp"
  mv "$out.flags.new" "$out.flags"
  echo "[03_build_engine] built: $name.wasm ($(wc -c < "$out") bytes, zig $ZIG_VER)"
  built=$((built + 1))
done

if (( built == 0 )); then echo "[03_build_engine] All builds were already up to date."; else echo "[03_build_engine] Finished: $built build(s) written to $BPL_BUILD"; fi
