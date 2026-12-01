#!/usr/bin/env bash
# 07_bench.sh - benchmarks in Node.js; results saved under benchmarks/results/ as text and JSON.
#   * kernels: single thread on every Qwen3-0.6B tensor shape (median of >= 20 observations, per-tensor
#     repack break-even), on synthetic weights and, when the model and its reference inventory exist, on the
#     real Qwen3-0.6B Q8_0 tensors; then 1-8 persistent workers on a 272 MiB matrix (about 2 GB of free RAM);
#   * whole models (the engine as the app runs it): prompt and decode tokens/s with 1 thread and with 2, 4,
#     ... threads, on every fetched chat model (scripts/01_fetch_models.sh).
# Each run writes new timestamped files; earlier results are kept.
#   bash scripts/07_bench.sh                 both
#   bash scripts/07_bench.sh --engine        whole models only
#   bash scripts/07_bench.sh --kernels       kernels only
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 07_bench
bpl_need_node
WHAT=all
case "${1:-}" in
  --engine) WHAT=engine ;;
  --kernels) WHAT=kernels ;;
  "") ;;
  *) echo "usage: bash scripts/07_bench.sh [--engine | --kernels]"; exit 2 ;;
esac
bash "$BPL_ROOT/scripts/03_build_engine.sh"

OUT_DIR="$BPL_ROOT/benchmarks/results"; mkdir -p "$OUT_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)_$(hostname -s 2>/dev/null || echo host)"
if [[ "$WHAT" != engine ]]; then
  STEM="$OUT_DIR/kernels_$STAMP"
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
  echo "[07_bench] Kernel results saved to $STEM.txt and $STEM.json"
fi

if [[ "$WHAT" != kernels ]]; then
  mapfile -t GGUFS < <(python3 - "$BPL_ROOT" <<'EOF'
import json, os, sys
root = sys.argv[1]
for m in json.load(open(os.path.join(root, "config/models.json")))["models"]:
    p = os.path.join(root, "models", m["id"], m["files"][0]["path"])
    if m.get("enabled") and m.get("role") == "chat" and os.path.isfile(p):
        print(p)
EOF
)
  if [[ ${#GGUFS[@]} -eq 0 ]]; then
    echo "[07_bench] whole-model benchmark skipped: no chat model fetched (run scripts/01_fetch_models.sh)"
  else
    STEM="$OUT_DIR/engine_$STAMP"
    BPL_BENCH_JSON="$STEM.json" node "$BPL_ROOT/tests/node/bench_engine.mjs" "${GGUFS[@]}" | tee "$STEM.txt"
    echo "[07_bench] Whole-model results saved to $STEM.txt and $STEM.json"
  fi
fi
echo "[07_bench] All benchmarks finished."
