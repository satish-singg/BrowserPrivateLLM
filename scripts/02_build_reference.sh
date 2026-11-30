#!/usr/bin/env bash
# 02_build_reference.sh - builds the pinned llama.cpp with the bpl_reference dump tool and produces the
# reference data the engine is tested against (reference/<model id>/ and reference/tokenizer/).
# Runs without sudo: Python packages go into .venv/, llama.cpp into .tools/, the build into build/reference/.
# Uses the system C/C++ compiler when there is one, otherwise the pinned Zig (BPL_USE_ZIG=1 forces Zig).
# Always runs the offline tiny-model check first; then every enabled chat model in config/models.json,
# or the ones given with --models. Fetch the models first with scripts/01_fetch_models.sh.
#   bash scripts/02_build_reference.sh
#   bash scripts/02_build_reference.sh --models qwen3-0.6b-q8_0 --threads 8
#   bash scripts/02_build_reference.sh --tiny-only
# Resumable: finished steps are skipped, and the script says when all work is already finished.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 02_build_reference

MODELS_ARGS=(); TINY_ONLY=0
while (($#)); do
  case "$1" in
    --tiny-only) TINY_ONLY=1; shift ;;
    --models|--threads) MODELS_ARGS+=("$1" "$2"); shift 2 ;;
    *) echo "[02_build_reference] unknown argument $1"; exit 1 ;;
  esac
done

cfg() { python3 -c "import json,sys; c=json.load(open('$BPL_ROOT/config/models.json')); print(eval(sys.argv[1]))" "$1"; }
LLAMA_SHA="$(cfg 'c["llama_cpp"]["commit"]')"
LLAMA_REPO="$(cfg 'c["llama_cpp"]["repo"]')"
LLAMA_DIR="$BPL_TOOLS/llama.cpp-${LLAMA_SHA:0:12}"
REF_BUILD="$BPL_BUILD/reference"

# 1. Python environment
[[ -x "$BPL_VENV/bin/python" ]] || python3 -m venv "$BPL_VENV"
PY="$BPL_VENV/bin/python"
PIP_SPECS="$(cfg '" ".join((k + v if v[0] in "<>=!" else k + "==" + v) for k, v in c["python"].items())')"
if "$PY" -c "import numpy, yaml, tqdm, requests, tokenizers, jinja2; assert tokenizers.__version__ == '$(cfg 'c["python"]["tokenizers"]')'" 2>/dev/null; then
  echo "[02_build_reference] Python packages already installed."
else
  echo "[02_build_reference] Installing Python packages: $PIP_SPECS"
  # shellcheck disable=SC2086
  "$BPL_VENV/bin/pip" install -q $PIP_SPECS
fi

# 2. llama.cpp at the pinned commit
if [[ -f "$LLAMA_DIR/.bpl_complete" ]]; then
  echo "[02_build_reference] llama.cpp $LLAMA_SHA already present."
else
  rm -rf "$LLAMA_DIR" "$LLAMA_DIR.tmp"; mkdir -p "$LLAMA_DIR.tmp"
  if command -v git >/dev/null; then
    echo "[02_build_reference] Fetching llama.cpp $LLAMA_SHA with git"
    git -C "$LLAMA_DIR.tmp" init -q
    git -C "$LLAMA_DIR.tmp" fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_SHA"
    git -C "$LLAMA_DIR.tmp" checkout -q FETCH_HEAD
    [[ "$(git -C "$LLAMA_DIR.tmp" rev-parse HEAD)" == "$LLAMA_SHA" ]] || { echo "[02_build_reference] checkout is not $LLAMA_SHA"; exit 1; }
  else
    echo "[02_build_reference] Fetching llama.cpp $LLAMA_SHA as a tarball (git not found)"
    python3 - "$LLAMA_REPO/archive/$LLAMA_SHA.tar.gz" "$LLAMA_DIR.tmp" <<'EOF'
import io, sys, tarfile, urllib.request
data = urllib.request.urlopen(sys.argv[1], timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    for m in t.getmembers():
        m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
    t.extractall(sys.argv[2], members=[m for m in t.getmembers() if m.name], filter="data")
EOF
  fi
  touch "$LLAMA_DIR.tmp/.bpl_complete"; mv "$LLAMA_DIR.tmp" "$LLAMA_DIR"
fi

# 3. Build tools: cmake and ninja from the system or pip; compilers from the system or Zig
for t in cmake ninja; do
  if ! command -v "$t" >/dev/null && [[ ! -x "$BPL_VENV/bin/$t" ]]; then
    echo "[02_build_reference] Installing $t with pip"; "$BPL_VENV/bin/pip" install -q "$t"
  fi
done
export PATH="$BPL_VENV/bin:$PATH"
CC_ARGS=()
if [[ "${BPL_USE_ZIG:-0}" == 1 ]] || ! command -v cc >/dev/null || ! command -v c++ >/dev/null; then
  ZIG="$(bpl_zig)"; SHIMS="$BPL_TOOLS/zig-shims"; mkdir -p "$SHIMS"
  for pair in "cc:cc" "c++:c++" "ar:ar" "ranlib:ranlib"; do
    printf '#!/bin/sh\nexec %s %s "$@"\n' "$ZIG" "${pair#*:}" > "$SHIMS/zig-${pair%%:*}"; chmod +x "$SHIMS/zig-${pair%%:*}"
  done
  CC_ARGS=(-DCMAKE_C_COMPILER="$SHIMS/zig-cc" -DCMAKE_CXX_COMPILER="$SHIMS/zig-c++" -DCMAKE_AR="$SHIMS/zig-ar" -DCMAKE_RANLIB="$SHIMS/zig-ranlib")
  echo "[02_build_reference] Compiler: Zig $($ZIG version)"
else
  echo "[02_build_reference] Compiler: $(c++ --version | head -1)"
fi

# 4. Configure and build bpl_reference (ninja rebuilds only what changed)
if [[ ! -f "$REF_BUILD/build.ninja" ]] || [[ "$(cat "$REF_BUILD/.bpl_llama" 2>/dev/null)" != "$LLAMA_SHA ${CC_ARGS[*]:-system}" ]]; then
  rm -rf "$REF_BUILD"
  cmake -G Ninja -S "$BPL_ROOT/tools/reference" -B "$REF_BUILD" -DLLAMA_DIR="$LLAMA_DIR" -DCMAKE_BUILD_TYPE=Release "${CC_ARGS[@]}" > "$BPL_LOGS/02_cmake.log" 2>&1 \
    || { tail -30 "$BPL_LOGS/02_cmake.log"; exit 1; }
  echo "$LLAMA_SHA ${CC_ARGS[*]:-system}" > "$REF_BUILD/.bpl_llama"
fi
echo "[02_build_reference] Building bpl_reference (first build takes a few minutes)"
ninja -C "$REF_BUILD" bpl_reference > "$BPL_LOGS/02_ninja.log" 2>&1 || { tail -30 "$BPL_LOGS/02_ninja.log"; exit 1; }

# 5. Reference data
"$PY" -u "$BPL_ROOT/tools/reference/build_reference.py" "$BPL_ROOT" "$REF_BUILD/bpl_reference" "$LLAMA_DIR" --tiny
if (( ! TINY_ONLY )); then
  "$PY" -u "$BPL_ROOT/tools/reference/build_reference.py" "$BPL_ROOT" "$REF_BUILD/bpl_reference" "$LLAMA_DIR" "${MODELS_ARGS[@]}"
fi
