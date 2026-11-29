#!/usr/bin/env bash
# 07_bench.sh - kernel benchmarks in Node.js; results saved under benchmarks/results/ as text and JSON.
# Single thread on every Qwen3-0.6B tensor shape (median of >= 20 observations, per-tensor repack
# break-even), on synthetic weights and, when the model and its reference inventory exist, on the real
# Qwen3-0.6B Q8_0 tensors; then 1-8 persistent workers on a 272 MiB matrix. Needs about 2 GB of free RAM.
# Each run writes new timestamped files; earlier results are kept.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 07_bench
bpl_need_node
bash "$BPL_ROOT/scripts/03_build_engine.sh"

OUT_DIR="$BPL_ROOT/benchmarks/results"; mkdir -p "$OUT_DIR"
STEM="$OUT_DIR/kernels_$(date +%Y%m%d_%H%M%S)_$(hostname -s 2>/dev/null || echo host)"
{
  echo "zig: $($(bpl_zig) version)"
  BPL_BENCH_JSON="$STEM.json" node "$BPL_ROOT/tests/node/bench_q8_0.mjs"
  if [[ -f "$BPL_ROOT/reference/qwen3-0.6b-q8_0/inventory.json" && -f "$BPL_ROOT/models/qwen3-0.6b-q8_0/Qwen3-0.6B-Q8_0.gguf" ]]; then
    echo; echo "--- real Qwen3-0.6B Q8_0 tensors"
    BPL_BENCH_MODEL=qwen3-0.6b-q8_0 BPL_BENCH_JSON="${STEM}_qwen3.json" node "$BPL_ROOT/tests/node/bench_q8_0.mjs"
  else
    echo; echo "(real-tensor benchmark skipped: run 01_fetch_models.sh and 02_build_reference.sh first)"
  fi
  echo
  BPL_BIG=1 BPL_BUILD=q8_0_simd_mt node "$BPL_ROOT/tests/node/test_threads.mjs" | grep -vE '^PASS'
} | tee "$STEM.txt"
echo "[07_bench] Results saved to $STEM.txt and $STEM.json"
