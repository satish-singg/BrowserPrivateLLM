#!/usr/bin/env bash
# 00_setup.sh - installs the pinned Zig toolchain inside the project, and Node.js 22 LTS into .tools/node/
# when the machine has no Node.js 18 or newer (no sudo needed).
# Order of attempts: an existing project copy, then pip (ziglang==<pinned>) into .venv/,
# then the official tarball from ziglang.org into .tools/zig/, verified against the SHA-256 that
# ziglang.org publishes before it is extracted. Platforms with a tarball fallback: Linux x86-64 and
# ARM64, macOS ARM64 and x86-64. Offline: put a Zig of the pinned version at .tools/zig/zig. Safe to re-run.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 00_setup

if ZIG="$(bpl_zig 2>/dev/null)"; then
  echo "[00_setup] Zig $BPL_ZIG_VERSION already installed ($ZIG)."
else
  echo "[00_setup] Installing Zig $BPL_ZIG_VERSION with pip into $BPL_VENV"
  if [[ ! -x "$BPL_VENV/bin/python" ]]; then python3 -m venv "$BPL_VENV"; fi
  if ! "$BPL_VENV/bin/pip" install -q "ziglang==$BPL_ZIG_VERSION"; then
    echo "[00_setup] pip install failed; trying the ziglang.org tarball"
    case "$(uname -s)-$(uname -m)" in
      Linux-x86_64)  TRIPLE="x86_64-linux" ;;
      Linux-aarch64) TRIPLE="aarch64-linux" ;;
      Darwin-arm64)  TRIPLE="aarch64-macos" ;;
      Darwin-x86_64) TRIPLE="x86_64-macos" ;;
      *) echo "[00_setup] Unsupported platform $(uname -s)-$(uname -m); install Zig $BPL_ZIG_VERSION into $BPL_TOOLS/zig/ by hand."; exit 1 ;;
    esac
    TARBALL="zig-$TRIPLE-$BPL_ZIG_VERSION.tar.xz"
    mkdir -p "$BPL_TOOLS"
    curl -fL -C - -o "$BPL_TOOLS/$TARBALL" "https://ziglang.org/download/$BPL_ZIG_VERSION/$TARBALL"
    # Verify against the SHA-256 that ziglang.org publishes for this exact file before extracting it.
    curl -fsSL -o "$BPL_TOOLS/zig-index.json" "https://ziglang.org/download/index.json"
    WANT="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]]['shasum'])" "$BPL_TOOLS/zig-index.json" "$BPL_ZIG_VERSION" "${TRIPLE}")"
    GOT="$(sha256sum "$BPL_TOOLS/$TARBALL" | cut -d' ' -f1)"
    if [[ "$WANT" != "$GOT" ]]; then
      echo "[00_setup] SHA-256 mismatch for $TARBALL: published $WANT, downloaded $GOT. Not extracting."
      mv "$BPL_TOOLS/$TARBALL" "$BPL_TOOLS/$TARBALL.bad"; exit 1
    fi
    echo "[00_setup] $TARBALL verified (sha256 $GOT)"
    mkdir -p "$BPL_TOOLS/zig"
    tar -xJf "$BPL_TOOLS/$TARBALL" -C "$BPL_TOOLS/zig" --strip-components=1
  fi
  ZIG="$(bpl_zig)"
  echo "[00_setup] Zig ready: $ZIG ($($ZIG version))"
fi

# Node.js: use the system one if it is 18 or newer, otherwise install the latest Node.js 22 LTS release
# from nodejs.org into .tools/node/ (no sudo), verified against nodejs.org's SHASUMS256.txt.
node_ok() { command -v node >/dev/null 2>&1 && (( $(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0) >= 18 )); }
if node_ok; then
  echo "[00_setup] Node.js $(node -v) already available ($(command -v node))."
else
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)  NPLAT="linux-x64";    NEXT="tar.xz" ;;
    Linux-aarch64) NPLAT="linux-arm64";  NEXT="tar.xz" ;;
    Darwin-arm64)  NPLAT="darwin-arm64"; NEXT="tar.gz" ;;
    Darwin-x86_64) NPLAT="darwin-x64";   NEXT="tar.gz" ;;
    *) echo "[00_setup] No Node.js build for $(uname -s)-$(uname -m); install Node.js 18+ by hand into $BPL_TOOLS/node/."; exit 1 ;;
  esac
  DIST="${BPL_NODE_DIST:-https://nodejs.org/dist/latest-v22.x}"
  mkdir -p "$BPL_TOOLS"
  echo "[00_setup] Installing Node.js 22 LTS ($NPLAT) from $DIST into $BPL_TOOLS/node"
  curl -fsSL -o "$BPL_TOOLS/node-SHASUMS256.txt" "$DIST/SHASUMS256.txt"
  read -r NSHA NFILE < <(grep -E "  node-v[0-9.]+-$NPLAT\.$NEXT\$" "$BPL_TOOLS/node-SHASUMS256.txt" | head -1)
  [[ -n "${NFILE:-}" ]] || { echo "[00_setup] $NPLAT.$NEXT not listed in $DIST/SHASUMS256.txt"; exit 1; }
  curl -fL -C - -o "$BPL_TOOLS/$NFILE" "$DIST/$NFILE"
  GOT="$( (sha256sum "$BPL_TOOLS/$NFILE" 2>/dev/null || shasum -a 256 "$BPL_TOOLS/$NFILE") | cut -d' ' -f1)"
  if [[ "$GOT" != "$NSHA" ]]; then
    echo "[00_setup] SHA-256 mismatch for $NFILE: published $NSHA, downloaded $GOT. Not extracting."
    mv "$BPL_TOOLS/$NFILE" "$BPL_TOOLS/$NFILE.bad"; exit 1
  fi
  rm -rf "$BPL_TOOLS/node.tmp" && mkdir -p "$BPL_TOOLS/node.tmp"
  tar -xf "$BPL_TOOLS/$NFILE" -C "$BPL_TOOLS/node.tmp" --strip-components=1
  rm -rf "$BPL_TOOLS/node" && mv "$BPL_TOOLS/node.tmp" "$BPL_TOOLS/node" && rm -f "$BPL_TOOLS/$NFILE"
  export PATH="$BPL_TOOLS/node/bin:$PATH"
  echo "[00_setup] $NFILE verified (sha256 $GOT); Node.js $(node -v) installed. The project's scripts use it automatically."
fi
bpl_need_node
echo "[00_setup] Node.js $(node -v) OK."
echo "[00_setup] All setup work is finished."
