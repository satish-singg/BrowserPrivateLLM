#!/usr/bin/env bash
# 04_test_native.sh - builds the kernels for this machine's CPU (scalar path) with the pinned
# Zig toolchain, runs the native tests, and writes build/native_parity.bin for the Node parity test.
# Rebuilds only when the sources or the compiler change. Exits non-zero if any check fails.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 04_test_native
ZIG="$(bpl_zig)"
mkdir -p "$BPL_BUILD"

EXE="$BPL_BUILD/test_kernels_native"
SRC="$BPL_ROOT/tests/native/test_kernels.c"
FLAGS="-O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -lm"   # no FMA fusion: WebAssembly has none
STAMP="$(cat "$SRC" "$BPL_ROOT"/engine/kernels/q8_0.c "$BPL_ROOT"/engine/kernels/fp16.h | sha256sum | cut -c1-16)-$($ZIG version)-$(echo "$FLAGS" | sha256sum | cut -c1-8)"
if [[ -x "$EXE" && -f "$EXE.stamp" && "$(cat "$EXE.stamp")" == "$STAMP" ]]; then
  echo "[04_test_native] up to date: test_kernels_native"
else
  # shellcheck disable=SC2086
  $ZIG cc $FLAGS "$SRC" -o "$EXE"
  echo "$STAMP" > "$EXE.stamp"
  echo "[04_test_native] built: test_kernels_native ($(uname -m))"
fi

"$EXE" "$BPL_BUILD/native_parity.bin"
echo "[04_test_native] All native tests passed."
