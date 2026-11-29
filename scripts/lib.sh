#!/usr/bin/env bash
# Shared helpers for the numbered scripts. Source it; do not run it.
# Every script finds the project root from its own location and keeps all output inside it.
set -euo pipefail

BPL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BPL_ZIG_VERSION="0.17.1"
BPL_TOOLS="$BPL_ROOT/.tools"
BPL_VENV="$BPL_ROOT/.venv"
BPL_BUILD="$BPL_ROOT/build"
BPL_LOGS="$BPL_ROOT/logs"
mkdir -p "$BPL_LOGS"
# A Node.js installed by 00_setup.sh inside the project takes precedence over the system one.
if [[ -x "$BPL_TOOLS/node/bin/node" ]]; then export PATH="$BPL_TOOLS/node/bin:$PATH"; fi

# bpl_log_start <script-name>: tee all further output to logs/<name>_<timestamp>.log
bpl_log_start() {
  BPL_LOG="$BPL_LOGS/$1_$(date +%Y%m%d_%H%M%S).log"
  exec > >(tee -a "$BPL_LOG") 2>&1
  echo "[$1] root: $BPL_ROOT"
  echo "[$1] log:  $BPL_LOG"
}

# bpl_zig: print the command that runs the pinned Zig, or fail with a clear message.
bpl_zig() {
  local cand
  for cand in "$BPL_TOOLS/zig/zig" "$BPL_VENV/bin/python -m ziglang"; do
    if [[ "$cand" == *python* ]]; then [[ -x "$BPL_VENV/bin/python" ]] || continue; else [[ -x "$cand" ]] || continue; fi
    if [[ "$($cand version 2>/dev/null)" == "$BPL_ZIG_VERSION" ]]; then echo "$cand"; return 0; fi
  done
  echo "Pinned Zig $BPL_ZIG_VERSION not found. Run: bash $BPL_ROOT/scripts/00_setup.sh" >&2
  return 1
}

# bpl_sha256 [file]: SHA-256 hex digest of a file or of stdin (sha256sum on Linux, shasum on macOS).
bpl_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@" | cut -c1-64; else shasum -a 256 "$@" | cut -c1-64; fi
}

bpl_need_node() {
  command -v node >/dev/null 2>&1 || { echo "Node.js 18 or newer is required (node not found). Run: bash $BPL_ROOT/scripts/00_setup.sh" >&2; return 1; }
  local major; major="$(node -p 'process.versions.node.split(".")[0]')"
  (( major >= 18 )) || { echo "Node.js 18 or newer is required (found $(node -v))." >&2; return 1; }
}
