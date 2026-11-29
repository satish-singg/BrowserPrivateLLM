#!/usr/bin/env bash
# 07_bench.sh - steady-state kernel benchmarks in Node.js; results saved under benchmarks/results/.
# Single thread on a 6.4 MiB and a 272 MiB matrix, then 1-8 workers on the 272 MiB matrix.
# Needs about 2 GB of free RAM. Each run writes a new timestamped result file.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 07_bench
bpl_need_node
bash "$BPL_ROOT/scripts/03_build_engine.sh"

OUT_DIR="$BPL_ROOT/benchmarks/results"; mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/kernels_$(date +%Y%m%d_%H%M%S)_$(hostname -s 2>/dev/null || echo host).txt"
{
  echo "date: $(date -Iseconds)"
  echo "node: $(node -v)"
  echo "cpu: $(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' || sysctl -n machdep.cpu.brand_string 2>/dev/null)"
  echo "logical cpus: $(node -p 'require("os").cpus().length')"
  echo "zig: $($(bpl_zig) version)"
  echo
  node "$BPL_ROOT/tests/node/bench_q8_0.mjs"
  echo
  BPL_BIG=1 BPL_BUILD=q8_0_simd_mt node "$BPL_ROOT/tests/node/test_threads.mjs"
} | tee "$OUT"
echo "[07_bench] Results saved to $OUT"
