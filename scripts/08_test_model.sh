#!/usr/bin/env bash
# 08_test_model.sh - tests the native engine (GGUF reader and Qwen3 runtime) against the reference data of
# every model that scripts/02_build_reference.sh has produced: the tiny models always, and Qwen3-0.6B when
# it has been fetched and its reference run is done.
#   * GGUF reader: every key, array and tensor identical to inventory.json; the tiny files also fuzzed
#     (every header prefix and truncation, 20,000 corrupted headers) with undefined-behaviour traps on;
#   * runtime robustness on the tiny model: hostile metadata, a context above the trained one, formats the
#     runtime does not implement (another architecture, F16 vectors, Q4_0 and IQ matrices), a non-finite
#     weight, stale and invalid handles;
#   * engine load lifecycle on the tiny models (app/engine.mjs, both WebAssembly builds): loads that fail at
#     any stage leave the engine as before and leak nothing, then the same engine loads and evaluates;
#   * the threaded engine on the tiny models (engine_simd_mt.wasm): 2, 3 and 4 threads bit-identical to one,
#     helpers that never start, fail to spawn or die leave a working engine with the right logits;
#   * layer-local: every engine sub-layer on llama.cpp's own input, per prompt (the strict check);
#   * the same runs on the WebAssembly engine (app/engine.mjs in Node): the scalar build bit-identical to
#     the native engine, the SIMD build layer-local and whole-model within the gates, the threaded build
#     (4 threads) bit-identical to the single-thread SIMD build on every run;
#   * whole model: teacher-forced logits on every recorded row and free-running greedy decoding, per
#     prompt, plus single-token prefill (bit-identical to batched) and the fp16 KV cache on the first
#     prompt; the logit gates are scaled by the float64 reference's distance from llama.cpp (deq/).
# Models the runtime does not support yet are reported and skipped (Q4_K_M is phase 7).
# Resumable: a step whose binary and inputs are unchanged is not run again (its saved result is shown).
#   bash scripts/08_test_model.sh
#   bash scripts/08_test_model.sh --models qwen3-0.6b-q8_0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 08_test_model
ONLY=""
while (($#)); do
  case "$1" in
    --models) ONLY="$2"; shift 2 ;;
    *) echo "[08_test_model] unknown argument $1"; exit 1 ;;
  esac
done
ZIG="$(bpl_zig)"
bpl_need_node
bash "$BPL_ROOT/scripts/03_build_engine.sh" | tail -1   # the WebAssembly engine builds
ZIG_EXE="$($ZIG env | sed -n 's/.*\.zig_exe = "\(.*\)",/\1/p')"
PY="$BPL_VENV/bin/python"
LLAMA_SHA="$(python3 -c "import json; print(json.load(open('$BPL_ROOT/config/models.json'))['llama_cpp']['commit'])")"
LLAMA_DIR="$BPL_TOOLS/llama.cpp-${LLAMA_SHA:0:12}"
if [[ ! -x "$PY" ]] || ! "$PY" -c "import numpy" 2>/dev/null || [[ ! -f "$LLAMA_DIR/.bpl_complete" ]]; then
  echo "[08_test_model] needs the Python packages, llama.cpp and the reference data from: bash $BPL_ROOT/scripts/02_build_reference.sh"
  exit 1
fi
OUT="$BPL_BUILD/model"; mkdir -p "$OUT/results"
E="$BPL_ROOT/engine"

# build NAME "FLAGS" SOURCES...: rebuild when the sources, the flags or the compiler change
build() {
  local name="$1" flags="$2"; shift 2
  local stamp; stamp="$(cat "$@" "$E"/kernels/*.h "$E"/gguf/*.h "$E"/runtime/*.h | bpl_sha256 | cut -c1-16)-$($ZIG version)-$(bpl_sha256 "$ZIG_EXE" | cut -c1-16)-$(echo "$flags" | bpl_sha256 | cut -c1-8)"
  if [[ -x "$OUT/$name" && "$(cat "$OUT/$name.stamp" 2>/dev/null)" == "$stamp" ]]; then echo "[08_test_model] up to date: $name"; return; fi
  # shellcheck disable=SC2086
  $ZIG cc $flags "$@" -lm -o "$OUT/$name"
  echo "$stamp" > "$OUT/$name.stamp"
  echo "[08_test_model] built: $name"
}
COMMON="-std=c11 -Wall -Wextra -Werror -ffp-contract=off -D_POSIX_C_SOURCE=200809L"
build test_gguf "-O1 -g $COMMON -fsanitize=undefined -fsanitize-trap=undefined" "$BPL_ROOT/tests/native/test_gguf.c" "$E/gguf/gguf.c"
build test_dense "-O3 -march=native $COMMON" "$BPL_ROOT/tests/native/test_dense.c" "$E/runtime/dense.c" "$E/gguf/gguf.c" "$E/kernels/q8_0.c" "$E/kernels/kquant.c" "$E/kernels/pool.c"

FAILED=0
# step ID TITLE INPUT_FILES... -- COMMAND...: run COMMAND (its last output line is the result) unless the
# binaries and the inputs are unchanged since it last passed
step() {
  local id="$1" title="$2"; shift 2
  local inputs=() x
  while [[ "$1" != "--" ]]; do inputs+=("$1"); shift; done; shift
  local key; key="$( { cat "$OUT/test_gguf.stamp" "$OUT/test_dense.stamp"; echo "$*"; for x in "${inputs[@]}"; do bpl_sha256 "$x"; done; } | bpl_sha256)"
  local res="$OUT/results/$id"
  mkdir -p "$(dirname "$res")"
  if [[ -f "$res.ok" && "$(cat "$res.key" 2>/dev/null)" == "$key" ]]; then
    echo "  $title (done before): $(cat "$res.ok")"; return
  fi
  rm -f "$res.ok"
  if "$@" > "$res.out" 2> "$res.err"; then
    tail -1 "$res.out" > "$res.ok"; echo "$key" > "$res.key"
    echo "  $title: $(cat "$res.ok")"
  else
    echo "  $title: FAILED"; tail -5 "$res.out"; tail -5 "$res.err"; FAILED=$((FAILED + 1))
  fi
}

# the models: the tiny ones from reference/, then every enabled chat model from config/models.json
MODELS=()
while IFS='|' read -r mid gguf; do MODELS+=("$mid|$gguf"); done < <(python3 - "$BPL_ROOT" "$ONLY" <<'EOF'
import json, os, sys
root, only = sys.argv[1], [x for x in sys.argv[2].split(",") if x]
out = [(t, os.path.join(root, "reference", t, t + ".gguf")) for t in ("tiny-qwen3", "tiny-qwen3-k", "tiny-smollm")]
for m in json.load(open(os.path.join(root, "config/models.json")))["models"]:
    if m.get("enabled") and m.get("role") == "chat":
        out.append((m["id"], os.path.join(root, "models", m["id"], m["files"][0]["path"])))
for mid, path in out:
    if not only or mid in only:
        print(f"{mid}|{path}")
EOF
)

for entry in "${MODELS[@]}"; do
  IFS='|' read -r mid gguf <<< "$entry"
  ref="$BPL_ROOT/reference/$mid"
  if [[ ! -f "$gguf" || ! -f "$ref/summary.json" ]]; then
    echo "[08_test_model] $mid: model file or reference data not present; skipped"; continue
  fi
  echo "[08_test_model] $mid"
  policy="$(python3 -c "import json; print(json.load(open('$ref/summary.json'))['q8_0_activation_policy'])")"
  step "$mid/gguf" "GGUF reader vs inventory" "$gguf" "$ref/inventory.json" -- \
    bash -c "'$OUT/test_gguf' dump '$gguf' '$OUT/results/$mid/gguf.tsv' && '$PY' '$BPL_ROOT/tools/reference/check_gguf_reader.py' '$LLAMA_DIR' '$OUT/results/$mid/gguf.tsv' '$ref/inventory.json'"
  if [[ "$mid" == tiny-* ]]; then
    step "$mid/fuzz" "GGUF reader fuzz" "$gguf" -- "$OUT/test_gguf" fuzz "$gguf"
  fi
  if [[ "$mid" == tiny-* ]]; then
    step "$mid/robust" "runtime robustness" "$gguf" -- "$OUT/test_dense" robust "$gguf"
    for b in scalar simd; do
      step "$mid/lifecycle_$b" "engine load lifecycle ($b)" "$gguf" "$BPL_BUILD/engine_$b.wasm" "$BPL_ROOT/app/engine.mjs" "$BPL_ROOT/tests/node/test_engine_lifecycle.mjs" -- \
        node "$BPL_ROOT/tests/node/test_engine_lifecycle.mjs" "$BPL_BUILD/engine_$b.wasm" "$gguf"
    done
    step "$mid/threads" "threaded engine lifecycle (2-4 threads, failing helpers)" "$gguf" "$BPL_BUILD/engine_simd.wasm" "$BPL_BUILD/engine_simd_mt.wasm" \
      "$BPL_ROOT/app/engine.mjs" "$BPL_ROOT/app/engine_thread.mjs" "$BPL_ROOT/tests/node/test_engine_threads.mjs" -- \
      node "$BPL_ROOT/tests/node/test_engine_threads.mjs" "$BPL_BUILD" "$gguf"
  fi
  if ! reason="$("$OUT/test_dense" check "$gguf")"; then
    echo "  runtime: not supported yet ($reason); skipped"; continue
  fi
  names=(); while IFS=$'\t' read -r name _; do names+=("$name"); done < "$ref/prompts.tsv"
  for p in "${names[@]}"; do
    step "$mid/layers_$p" "layer-local $p" "$gguf" "$ref/layers/$p.layers.bin" "$ref/batch/$p.bin" -- \
      "$OUT/test_dense" layers "$gguf" "$ref/layers/$p.layers.bin" "$ref/batch/$p.bin" "$policy"
  done
  # the float64 reference for a variant: the fp16 KV cache run has its own (K and V rounded to fp16)
  deq_for() { if [[ "$1" == kv_f16 && -f "$ref/deq/${2}_kv_f16.json" ]]; then echo "$ref/deq/${2}_kv_f16.json"; else echo "$ref/deq/$2.json"; fi; }
  run_gen() {   # VARIANT_DIR PROMPT KV PREFILL LABEL [EXTRA_CHECK_ARGS...]
    local v="$1" p="$2" kv="$3" pre="$4" label="$5"; shift 5
    local j="$OUT/results/$mid/gen_${v}_$p.json" deq; deq="$(deq_for "$v" "$p")"
    step "$mid/gen_${v}_$p" "$label" "$gguf" "$ref/$v/$p.bin" "$deq" "$@" -- \
      bash -c "'$OUT/test_dense' generate '$gguf' '$ref/$v/$p.bin' '$policy' $kv $pre '$j' && '$PY' '$BPL_ROOT/tools/reference/check_generate.py' '$j' '$deq' ${*:+--same-as '$*' 'batched prefill'}"
  }
  for p in "${names[@]}"; do run_gen batch "$p" f32 batch "whole model $p"; done
  first="${names[0]}"
  [[ -f "$ref/single/$first.bin" ]] && run_gen single "$first" f32 single "single-token prefill $first" "$OUT/results/$mid/gen_batch_$first.json"
  [[ -f "$ref/kv_f16/$first.bin" ]] && run_gen kv_f16 "$first" f16 batch "fp16 KV cache $first"
  # the whole engine as WebAssembly: the scalar build bit-identical to native, the SIMD build within the gates
  run_wasm() {   # BUILD VARIANT_DIR PROMPT KV PREFILL LABEL [THREADS]
    local b="$1" v="$2" p="$3" kv="$4" pre="$5" label="$6" th="${7:-1}"
    local j="$OUT/results/$mid/wasm_${b}_${v}_$p.json" deq nat="$OUT/results/$mid/gen_${v}_$p.json"
    deq="$(deq_for "$v" "$p")"
    local same=""; [[ "$b" == scalar ]] && same="--same-as '$nat' 'the native engine'"
    # the threaded build: bit-identical to the single-thread SIMD build on the same run
    [[ "$b" == simd_mt ]] && { nat="$OUT/results/$mid/wasm_simd_${v}_$p.json"; same="--same-as '$nat' 'the single-thread SIMD build'"; }
    step "$mid/wasm_${b}_${v}_$p" "$label" "$gguf" "$ref/$v/$p.bin" "$deq" "$nat" "$BPL_BUILD/engine_$b.wasm" "$BPL_ROOT/app/engine.mjs" \
      "$BPL_ROOT/app/engine_thread.mjs" "$BPL_ROOT/tests/node/test_engine_wasm.mjs" -- \
      bash -c "BPL_THREADS=$th node '$BPL_ROOT/tests/node/test_engine_wasm.mjs' $b '$gguf' '$ref/$v/$p.bin' '$policy' $kv $pre '$j' && '$PY' '$BPL_ROOT/tools/reference/check_generate.py' '$j' '$deq' $same"
  }
  for p in "${names[@]}"; do run_wasm scalar batch "$p" f32 batch "WebAssembly scalar $p"; done
  for p in "${names[@]}"; do
    step "$mid/wasm_simd_layers_$p" "WebAssembly SIMD layer-local $p" "$gguf" "$ref/layers/$p.layers.bin" "$ref/batch/$p.bin" \
      "$BPL_BUILD/engine_simd.wasm" "$BPL_ROOT/app/engine.mjs" "$BPL_ROOT/tests/node/test_engine_wasm_layers.mjs" -- \
      node "$BPL_ROOT/tests/node/test_engine_wasm_layers.mjs" simd "$gguf" "$ref/layers/$p.layers.bin" "$ref/batch/$p.bin" "$policy"
  done
  for p in "${names[@]}"; do run_wasm simd batch "$p" f32 batch "WebAssembly SIMD $p"; done
  [[ -f "$ref/single/$first.bin" ]] && run_wasm simd single "$first" f32 single "WebAssembly SIMD single-token prefill $first"
  [[ -f "$ref/kv_f16/$first.bin" ]] && run_wasm simd kv_f16 "$first" f16 batch "WebAssembly SIMD fp16 KV cache $first"
  # the threaded build (4 threads: the coordinator and 3 helper threads) on the same runs
  for p in "${names[@]}"; do run_wasm simd_mt batch "$p" f32 batch "WebAssembly SIMD, 4 threads, $p" 4; done
  [[ -f "$ref/single/$first.bin" ]] && run_wasm simd_mt single "$first" f32 single "WebAssembly SIMD, 4 threads, single-token prefill $first" 4
  [[ -f "$ref/kv_f16/$first.bin" ]] && run_wasm simd_mt kv_f16 "$first" f16 batch "WebAssembly SIMD, 4 threads, fp16 KV cache $first" 4
done

if (( FAILED )); then echo "[08_test_model] $FAILED step(s) FAILED"; exit 1; fi
echo "[08_test_model] All model tests passed."
