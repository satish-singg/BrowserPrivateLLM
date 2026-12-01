#!/usr/bin/env bash
# 06_test_tokenizer.sh - tests the tokenizer (engine/tokenizer/) natively and as WebAssembly:
#   * the Unicode tables against the oracle (regenerated and compared with the committed header);
#   * lossy streaming UTF-8 decoding against Python's decoder;
#   * the committed Qwen3 fixture (tests/tokenizer/qwen3_fixture.jsonl.gz, 2,213 strings) on llama.cpp's
#     Qwen2 vocabulary with Qwen3's added tokens laid over it (works offline, also in CI);
#   * the tiny models' fixtures (Qwen3's qwen2 and SmolLM's smollm pre-tokenizer), when
#     scripts/02_build_reference.sh has written them;
#   * llama.cpp's StarCoder and Refact test vocabularies (split as smollm, without some single bytes, as
#     SmolLM2's) on llama.cpp's own cases, text with the missing bytes, and an irregular vocabulary
#     (tools/reference/make_odd_vocab.py), all against llama.cpp;
#   * every fetched chat model on its own GGUF vocabulary against the fixture of its tokenizer, when
#     scripts/01_fetch_models.sh and 02_build_reference.sh have run (the phase 3 gate on Qwen3-0.6B).
# Needs scripts/00_setup.sh (Zig, Node.js) and scripts/02_build_reference.sh (Python packages, llama.cpp);
# builds build/tokenizer.wasm with scripts/03_build_engine.sh if it is missing.
# Inputs are rebuilt only when their sources change. Exits non-zero if any check fails.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 06_test_tokenizer
ZIG="$(bpl_zig)"
ZIG_EXE="$($ZIG env | sed -n 's/.*\.zig_exe = "\(.*\)",/\1/p')"
bpl_need_node
PY="$BPL_VENV/bin/python"
LLAMA_SHA="$(python3 -c "import json; print(json.load(open('$BPL_ROOT/config/models.json'))['llama_cpp']['commit'])")"
LLAMA_DIR="$BPL_TOOLS/llama.cpp-${LLAMA_SHA:0:12}"
if [[ ! -x "$PY" ]] || ! "$PY" -c "import numpy, tokenizers" 2>/dev/null || [[ ! -f "$LLAMA_DIR/.bpl_complete" ]]; then
  echo "[06_test_tokenizer] needs the Python packages and llama.cpp from: bash $BPL_ROOT/scripts/02_build_reference.sh --tiny-only"
  exit 1
fi
OUT="$BPL_BUILD/tok"; mkdir -p "$OUT"

# 1. Native test program
EXE="$OUT/test_tokenizer"
FLAGS="-O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L"
STAMP="$(cat "$BPL_ROOT"/tests/native/test_tokenizer.c "$BPL_ROOT"/engine/tokenizer/* "$BPL_ROOT"/engine/kernels/status.h | bpl_sha256 | cut -c1-16)-$($ZIG version)-$(bpl_sha256 "$ZIG_EXE" | cut -c1-16)-$(echo "$FLAGS" | bpl_sha256 | cut -c1-8)"
if [[ -x "$EXE" && "$(cat "$EXE.stamp" 2>/dev/null)" == "$STAMP" ]]; then
  echo "[06_test_tokenizer] up to date: test_tokenizer"
else
  # shellcheck disable=SC2086
  $ZIG cc $FLAGS "$BPL_ROOT/tests/native/test_tokenizer.c" "$BPL_ROOT/engine/tokenizer/tokenizer.c" -o "$EXE"
  echo "$STAMP" > "$EXE.stamp"
  echo "[06_test_tokenizer] built: test_tokenizer"
fi
bash "$BPL_ROOT/scripts/03_build_engine.sh" | tail -1   # brings build/tokenizer.wasm up to date with the sources

# vectors OUT_FILE ARGS...: run tok_vectors.py unless OUT_FILE is newer than its inputs (by content hash)
vectors() {
  local out="$1"; shift
  local key x; key="$( { bpl_sha256 "$BPL_ROOT/tools/reference/tok_vectors.py"; echo "$*"; for x in "$@"; do if [[ -f "$x" ]]; then bpl_sha256 "$x"; fi; done; } | bpl_sha256)"
  if [[ -f "$out" && "$(cat "$out.key" 2>/dev/null)" == "$key" ]]; then return 0; fi
  "$PY" "$BPL_ROOT/tools/reference/tok_vectors.py" "$@" "$out" > /dev/null
  echo "$key" > "$out.key"
}
# raw_flag MODEL.gguf: --raw when the model's tokenizer has no normaliser (smollm), so decoding must give the
# text itself back rather than its NFC
raw_flag() {
  local pre; pre="$("$PY" -c "import sys; sys.path.insert(0, sys.argv[2] + '/gguf-py'); import gguf; print(gguf.GGUFReader(sys.argv[1]).fields['tokenizer.ggml.pre'].contents())" "$1" "$LLAMA_DIR")"
  if [[ "$pre" == smollm ]]; then echo --raw; fi
}
# fixture_test LABEL VOCAB_BIN FIXTURE_BIN: native, then WebAssembly
fixture_test() {
  "$EXE" fixture "$2" "$3" "$1"
  node "$BPL_ROOT/tests/node/test_tokenizer_wasm.mjs" "$2" "$3" "$1"
}

# 2. The committed Unicode tables are what the generator makes from the pinned oracle (it checks every code
#    point against the oracle before writing)
"$PY" "$BPL_ROOT/tools/unicode/gen_unicode_tables.py" "$OUT/unicode_tables.h" | sed 's/^/[06_test_tokenizer] /'
cmp -s "$OUT/unicode_tables.h" "$BPL_ROOT/engine/tokenizer/unicode_tables.h" \
  || { echo "[06_test_tokenizer] engine/tokenizer/unicode_tables.h differs from the generator's output"; exit 1; }
echo "[06_test_tokenizer] engine/tokenizer/unicode_tables.h matches the generator"

# 3. Lossy UTF-8
vectors "$OUT/utf8.bin" utf8
"$EXE" utf8 "$OUT/utf8.bin"

# 4. Committed Qwen3 fixture on the Qwen2 vocabulary with Qwen3's added tokens
vectors "$OUT/qwen3_overlay.vocab.bin" vocab "$LLAMA_DIR" "$LLAMA_DIR/models/ggml-vocab-qwen2.gguf" --overlay "$BPL_ROOT/tests/tokenizer/qwen3_overlay.json"
vectors "$OUT/qwen3_committed.fix.bin" fixture "$BPL_ROOT/tests/tokenizer/qwen3_fixture.jsonl.gz"
fixture_test "qwen3 (committed fixture, Qwen2 vocabulary + Qwen3 added tokens)" "$OUT/qwen3_overlay.vocab.bin" "$OUT/qwen3_committed.fix.bin"

# 5. Tiny models: Qwen3 (qwen2 pre-tokenizer) and SmolLM (smollm pre-tokenizer)
for tiny in tiny-qwen3 tiny-smollm; do
  TINY_FIX="$BPL_ROOT/reference/tokenizer/$tiny/fixture.jsonl"
  TINY_GGUF="$BPL_ROOT/reference/$tiny/$tiny.gguf"
  if [[ -f "$TINY_FIX" && -f "$TINY_GGUF" ]]; then
    vectors "$OUT/$tiny.vocab.bin" vocab "$LLAMA_DIR" "$TINY_GGUF"
    # shellcheck disable=SC2046
    vectors "$OUT/$tiny.fix.bin" fixture "$TINY_FIX" $(raw_flag "$TINY_GGUF")
    fixture_test "$tiny" "$OUT/$tiny.vocab.bin" "$OUT/$tiny.fix.bin"
  else
    echo "[06_test_tokenizer] $tiny fixture not built yet (bash $BPL_ROOT/scripts/02_build_reference.sh --tiny-only); skipped"
  fi
done

# 6. Vocabularies split like smollm that lack some single bytes, as SmolLM2's does: llama.cpp's StarCoder and
#    Refact test vocabularies with llama.cpp's own cases (ids from the Hugging Face tokenizer), and text with
#    the bytes StarCoder's lacks against llama.cpp at the pinned commit (a byte with no token gives no token)
for v in starcoder refact; do
  VG="$LLAMA_DIR/models/ggml-vocab-$v.gguf"
  vectors "$OUT/$v.vocab.bin" vocab "$LLAMA_DIR" "$VG" --pre-as smollm
  "$EXE" cases "$OUT/$v.vocab.bin" "$VG.inp" "$VG.out" "llama.cpp $v vocabulary"
done
"$EXE" cases "$OUT/starcoder.vocab.bin" "$BPL_ROOT/tests/tokenizer/starcoder_missing_bytes.inp" "$BPL_ROOT/tests/tokenizer/starcoder_missing_bytes.out" \
  "bytes the StarCoder vocabulary has no token for"
# an irregular vocabulary (an ASCII byte without a token, an ordinary token outside the byte mapping, a
# repeated merge, a merge that can never apply), taken as llama.cpp takes it
"$PY" "$BPL_ROOT/tools/reference/make_odd_vocab.py" "$LLAMA_DIR" "$OUT/odd_vocab.gguf" > /dev/null
vectors "$OUT/odd_vocab.vocab.bin" vocab "$LLAMA_DIR" "$OUT/odd_vocab.gguf"
"$EXE" cases "$OUT/odd_vocab.vocab.bin" "$BPL_ROOT/tests/tokenizer/odd_vocab.inp" "$BPL_ROOT/tests/tokenizer/odd_vocab.out" "irregular vocabulary"
# ... and with two tokens of one text, which llama.cpp refuses too
"$PY" "$BPL_ROOT/tools/reference/make_odd_vocab.py" "$LLAMA_DIR" "$OUT/odd_vocab_dup.gguf" --duplicate > /dev/null
vectors "$OUT/odd_vocab_dup.vocab.bin" vocab "$LLAMA_DIR" "$OUT/odd_vocab_dup.gguf"
"$EXE" refuse "$OUT/odd_vocab_dup.vocab.bin" "same text"

# 7. Fetched chat models on their own vocabulary
ran=0
while IFS='|' read -r mid gguf tokid; do
  fix="$BPL_ROOT/reference/tokenizer/$tokid/fixture.jsonl"
  if [[ ! -f "$gguf" || ! -f "$fix" ]]; then
    echo "[06_test_tokenizer] $mid: model file or tokenizer fixture not present; skipped"
    continue
  fi
  vectors "$OUT/$mid.vocab.bin" vocab "$LLAMA_DIR" "$gguf"
  # shellcheck disable=SC2046
  vectors "$OUT/$tokid.fix.bin" fixture "$fix" $(raw_flag "$gguf")
  fixture_test "$mid (model vocabulary)" "$OUT/$mid.vocab.bin" "$OUT/$tokid.fix.bin"
  ran=$((ran + 1))
done < <(python3 - "$BPL_ROOT" <<'EOF'
import json, os, sys
root = sys.argv[1]
for m in json.load(open(os.path.join(root, "config/models.json")))["models"]:
    if m.get("enabled") and m.get("role") == "chat" and m.get("tokenizer"):
        print(f"{m['id']}|{os.path.join(root, 'models', m['id'], m['files'][0]['path'])}|{m['tokenizer']}")
EOF
)
echo "[06_test_tokenizer] All tokenizer tests passed ($ran fetched model(s) checked on their own vocabulary)."
