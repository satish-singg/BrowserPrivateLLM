#!/usr/bin/env bash
# 00_setup.sh - installs the pinned Zig toolchain inside the project and checks Node.js.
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

bpl_need_node
echo "[00_setup] Node.js $(node -v) OK."
echo "[00_setup] All setup work is finished."
