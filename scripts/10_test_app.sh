#!/usr/bin/env bash
# 10_test_app.sh - tests the browser app: its pure logic in Node (SHA-256, the Qwen3 chat template against
# the model's own Jinja template, sampling), then the whole app in headless Chrome with the tiny model
# (CSP, download with a 404 and a resume and SHA-256 check into the browser's storage, load, chat turns
# reusing the KV cache, attachments and their limits, Stop while the prompt is read, reload, delete, a
# failed load, load from a picked file). It uses the installed Chrome or Chromium, or else downloads
# Playwright's headless Chromium into .tools (BPL_CHROME=bundled forces that); if that download fails, the
# browser part is skipped, unless BPL_REQUIRE_BROWSER=1 (as in CI), which makes it a failure. Needs scripts/02_build_reference.sh --tiny-only
# (tiny model, Python packages, llama.cpp) and Google Chrome or Chromium; installs the Playwright Python
# package into .venv on first use (it drives the installed Chrome; no browser download).
#   bash scripts/10_test_app.sh             the tests above (no internet needed)
#   bash scripts/10_test_app.sh --online    also the real downloads from Hugging Face under the site's
#                                           Content-Security-Policy: every pinned file's first and last
#                                           64 KiB through its redirects, then the smallest model downloaded,
#                                           SHA-256 verified, loaded and asked one question by the app
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 10_test_app
ONLINE=0
case "${1:-}" in
  --online) ONLINE=1 ;;
  "") ;;
  *) echo "usage: bash scripts/10_test_app.sh [--online]"; exit 2 ;;
esac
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
"$PY" -c "import playwright" 2>/dev/null || { echo "[10_test_app] Installing the Playwright Python package"; "$BPL_VENV/bin/pip" install -q "playwright==1.65.2"; }
# The installed Chrome or Chromium; without one (or with BPL_CHROME=bundled), Playwright's own headless
# Chromium, downloaded once into .tools/ms-playwright (no root needed).
CHROME="${BPL_CHROME:-}"
if [[ -z "$CHROME" ]]; then
  for c in google-chrome google-chrome-stable chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1; then CHROME="$(command -v "$c")"; break; fi
  done
fi
if [[ -z "$CHROME" || "$CHROME" == bundled ]]; then
  export PLAYWRIGHT_BROWSERS_PATH="$BPL_TOOLS/ms-playwright"
  if [[ ! -f "$PLAYWRIGHT_BROWSERS_PATH/.bpl_complete" ]]; then
    echo "[10_test_app] No Chrome found: downloading Playwright's headless Chromium into $PLAYWRIGHT_BROWSERS_PATH"
    if "$PY" -m playwright install --only-shell chromium; then
      touch "$PLAYWRIGHT_BROWSERS_PATH/.bpl_complete"
    elif [[ "${BPL_REQUIRE_BROWSER:-0}" == 1 ]]; then
      echo "[10_test_app] FAILED: no Chrome found, Playwright's Chromium could not be downloaded, and BPL_REQUIRE_BROWSER=1"
      exit 1
    else
      echo "[10_test_app] no Chrome found and Playwright's Chromium could not be downloaded: the in-browser test was skipped"
      exit 0
    fi
  fi
  CHROME=bundled
fi
echo "[10_test_app] browser: $CHROME"
"$PY" "$BPL_ROOT/tests/browser/test_app.py" "$BPL_ROOT" "$CHROME"
if [[ "$ONLINE" == 1 ]]; then
  echo "[10_test_app] real downloads from Hugging Face (needs the internet)"
  "$PY" "$BPL_ROOT/tests/browser/test_hf_download.py" "$BPL_ROOT" "$CHROME"
fi
echo "[10_test_app] All app tests passed."
