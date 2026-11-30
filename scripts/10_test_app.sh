#!/usr/bin/env bash
# 10_test_app.sh - tests the browser app: its pure logic in Node (SHA-256, the Qwen3 chat template against
# the model's own Jinja template, sampling), then the whole app in headless Chrome with the tiny model
# (download with a resume and SHA-256 check into the browser's storage, load, two chat turns reusing the
# KV cache, reload, delete, load from a picked file). Needs scripts/02_build_reference.sh --tiny-only
# (tiny model, Python packages, llama.cpp) and Google Chrome or Chromium; installs the Playwright Python
# package into .venv on first use (it drives the installed Chrome; no browser download).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 10_test_app
bpl_need_node
PY="$BPL_VENV/bin/python"
LLAMA_SHA="$(python3 -c "import json; print(json.load(open('$BPL_ROOT/config/models.json'))['llama_cpp']['commit'])")"
LLAMA_DIR="$BPL_TOOLS/llama.cpp-${LLAMA_SHA:0:12}"
if [[ ! -x "$PY" ]] || ! "$PY" -c "import jinja2" 2>/dev/null || [[ ! -f "$LLAMA_DIR/.bpl_complete" ]] || [[ ! -f "$BPL_ROOT/reference/tiny-qwen3/tiny-qwen3.gguf" ]]; then
  echo "[10_test_app] needs the tiny model, Python packages and llama.cpp from: bash $BPL_ROOT/scripts/02_build_reference.sh --tiny-only"
  exit 1
fi
bash "$BPL_ROOT/scripts/03_build_engine.sh" | tail -1
node "$BPL_ROOT/tests/node/test_app_logic.mjs" "$PY" "$LLAMA_DIR"
CHROME=""
for c in google-chrome google-chrome-stable chromium chromium-browser; do
  if command -v "$c" >/dev/null 2>&1; then CHROME="$(command -v "$c")"; break; fi
done
if [[ -z "$CHROME" ]]; then
  echo "[10_test_app] no Chrome or Chromium found: the in-browser test was skipped"
  exit 0
fi
"$PY" -c "import playwright" 2>/dev/null || { echo "[10_test_app] Installing the Playwright Python package"; "$BPL_VENV/bin/pip" install -q "playwright==1.65.2"; }
"$PY" "$BPL_ROOT/tests/browser/test_app.py" "$BPL_ROOT" "$CHROME"
echo "[10_test_app] All app tests passed."
