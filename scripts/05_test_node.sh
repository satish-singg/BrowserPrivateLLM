#!/usr/bin/env bash
# 05_test_node.sh - runs the correctness tests on the WebAssembly builds in Node.js, plus the offline
# test of the model fetcher.
# Builds first if anything is out of date, and runs the native tests (04) for the parity check. Exits non-zero if any check fails.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 05_test_node
bpl_need_node
bash "$BPL_ROOT/scripts/03_build_engine.sh"
bash "$BPL_ROOT/scripts/04_test_native.sh"

T="$BPL_ROOT/tests/node"
echo "--- native vs WebAssembly scalar";       node "$T/test_native_parity.mjs"
echo "--- fp16 conversion (exhaustive)";        node "$T/test_fp16.mjs"
echo "--- Q8_0 tensor API, quantiser and matmul";   node "$T/test_q8_0.mjs"
echo "--- threads (SIMD128 build)";             BPL_BUILD=q8_0_simd_mt node "$T/test_threads.mjs"
if node -e "process.exit(WebAssembly.validate(require('fs').readFileSync('$BPL_BUILD/q8_0_relaxed_mt.wasm')) ? 0 : 1)"; then
  echo "--- threads (relaxed-SIMD build)";       BPL_BUILD=q8_0_relaxed_mt node "$T/test_threads.mjs"
else
  echo "--- threads (relaxed-SIMD build): skipped, not supported by this Node.js"
fi
echo "--- Q8_0 quantiser and matmul against the pinned ggml"; node "$T/test_ggml_parity.mjs"
echo "--- model fetcher (offline, local server)"; python3 "$BPL_ROOT/tests/reference/test_fetch_models.py"
echo "[05_test_node] All tests passed."
