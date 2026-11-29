#!/usr/bin/env bash
# 07_bench.sh - kernel benchmarks in Node.js; results saved under benchmarks/results/ as text and JSON.
# Single thread on every Qwen3-0.6B tensor shape (median of >= 20 observations, per-tensor repack
# break-even), then 1-8 persistent workers on a 272 MiB matrix. Needs about 2 GB of free RAM.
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
  echo
  BPL_BIG=1 BPL_BUILD=q8_0_simd_mt node "$BPL_ROOT/tests/node/test_threads.mjs" | grep -vE '^PASS'
} | tee "$STEM.txt"
echo "[07_bench] Results saved to $STEM.txt and $STEM.json"
