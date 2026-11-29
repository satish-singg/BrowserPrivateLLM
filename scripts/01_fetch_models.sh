#!/usr/bin/env bash
# 01_fetch_models.sh - downloads the pinned model files from config/models.json into models/<id>/ and
# verifies size and SHA-256. Resumable: interrupted downloads continue from where they stopped, and
# verified files are skipped. Needs python3 (standard library only) and access to huggingface.co.
#   bash scripts/01_fetch_models.sh                                  # every enabled entry
#   bash scripts/01_fetch_models.sh --only qwen3-0.6b-q8_0,qwen3-tokenizer
#   bash scripts/01_fetch_models.sh --include-disabled              # also the embedding models
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 01_fetch_models
command -v python3 >/dev/null || { echo "[01_fetch_models] python3 is required."; exit 1; }
python3 -u "$BPL_ROOT/tools/reference/fetch_models.py" "$BPL_ROOT" "$@"
