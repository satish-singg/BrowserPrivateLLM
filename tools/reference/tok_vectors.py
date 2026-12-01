#!/usr/bin/env python3
"""Binary inputs for the native tokenizer test (tests/native/test_tokenizer.c).

  tok_vectors.py vocab LLAMA_CPP_DIR MODEL.gguf [--overlay OVERLAY.json] [--pre-as smollm] OUT.bin
      the tokenizer arrays of a GGUF file, exactly as stored (tokens, token types, merges). The overlay
      ({"id": [text, type], ...}) replaces single tokens; it is used only to turn llama.cpp's Qwen2
      vocabulary into a Qwen3 one for the committed fixture (see tests/tokenizer/README.md). --pre-as smollm
      reads a file whose pre-tokenizer llama.cpp splits exactly as smollm (starcoder, refact) as smollm.
  tok_vectors.py fixture FIXTURE.jsonl[.gz] [--raw] OUT.bin
      the fixture cases with what decoding the ids must give back: the oracle's NFC of each text, or with
      --raw the text itself (a tokenizer without a normaliser, such as SmolLM's)
  tok_vectors.py utf8 OUT.bin
      byte strings, many of them ill-formed, with Python's errors="replace" decoding (one U+FFFD per
      maximal subpart, as the Hugging Face decoder's from_utf8_lossy does)

Formats (little-endian):
  BPLV u32 version=2, n_tokens, n_merges, pre (0 qwen2, 1 smollm: tokenizer.ggml.pre), then
       u32 tok_off[n_tokens+1], i32 types[n_tokens], u32 merge_off[n_merges+1], token bytes, merge bytes
  BPLT u32 version=1, n_cases, per case: u32 parse_special, u32 len + name, u32 len + text,
       u32 n + i32 ids, u32 len + NFC text
  BPLU u32 version=1, n_cases, per case: u32 len + input bytes, u32 len + expected output
"""
import gzip
import json
import random
import struct
import sys


def blob(b):
    return struct.pack("<I", len(b)) + b


SAME_AS_SMOLLM = {"starcoder", "refact"}   # one regex list in llama.cpp's llama-vocab.cpp


def cmd_vocab(llama_dir, model, out, overlay=None, pre_as=None):
    sys.path.insert(0, f"{llama_dir}/gguf-py")
    import gguf
    r = gguf.GGUFReader(model)

    def strings(key):
        f = r.fields[key]
        return [bytes(f.parts[i]) for i in f.data]

    if r.fields["tokenizer.ggml.model"].contents() != "gpt2":
        sys.exit(f"{model}: tokenizer.ggml.model is not gpt2 (byte-level BPE)")
    PRE = {"qwen2": 0, "smollm": 1}
    pre = r.fields["tokenizer.ggml.pre"].contents()
    if pre_as == "smollm" and pre in SAME_AS_SMOLLM:
        pre = "smollm"
    if pre not in PRE:
        sys.exit(f"{model}: tokenizer.ggml.pre {pre!r} is not one the tokenizer implements ({', '.join(PRE)})")
    toks = strings("tokenizer.ggml.tokens")
    types = [int(x) for x in r.fields["tokenizer.ggml.token_type"].contents()]
    merges = strings("tokenizer.ggml.merges")
    if overlay:
        for k, (text, ty) in json.load(open(overlay))["tokens"].items():
            toks[int(k)], types[int(k)] = text.encode(), int(ty)
    def offs(items):
        o, out_ = 0, [0]
        for it in items:
            o += len(it); out_.append(o)
        return out_
    with open(out, "wb") as f:
        f.write(b"BPLV" + struct.pack("<4I", 2, len(toks), len(merges), PRE[pre]))
        f.write(struct.pack(f"<{len(toks) + 1}I", *offs(toks)))
        f.write(struct.pack(f"<{len(types)}i", *types))
        f.write(struct.pack(f"<{len(merges) + 1}I", *offs(merges)))
        f.write(b"".join(toks)); f.write(b"".join(merges))
    print(f"{out}: {len(toks)} tokens, {len(merges)} merges, pre-tokenizer {r.fields['tokenizer.ggml.pre'].contents()}")


def cmd_fixture(path, out, raw=False):
    from tokenizers import normalizers
    nfc = normalizers.NFC()
    opener = gzip.open if path.endswith(".gz") else open
    rows = [json.loads(line) for line in opener(path, "rt", encoding="utf-8")]
    with open(out, "wb") as f:
        f.write(b"BPLT" + struct.pack("<2I", 1, len(rows)))
        for r in rows:
            f.write(struct.pack("<I", 1 if r["parse_special"] else 0) + blob(r["name"].encode()) + blob(r["text"].encode()))
            f.write(struct.pack(f"<I{len(r['ids'])}i", len(r["ids"]), *r["ids"]))
            f.write(blob((r["text"] if raw else nfc.normalize_str(r["text"])).encode()))
    print(f"{out}: {len(rows)} cases")


def cmd_utf8(out):
    rng = random.Random(7)
    pieces = [b"a", b"\xc3\xa9", b"\xe2\x82\xac", b"\xf0\x9f\x98\x80", b"\xed\x9f\xbf", b"\xee\x80\x80", b"\xf4\x8f\xbf\xbf"]
    bad = [b"\x80", b"\xbf", b"\xc0", b"\xc1", b"\xc3", b"\xe0\x80", b"\xe0\xa0", b"\xed\xa0\x80", b"\xf0\x80", b"\xf0\x90",
           b"\xf0\x90\x80", b"\xf4\x90", b"\xf5", b"\xff", b"\xe2\x82", b"\xf8\x88\x80\x80\x80"]
    cases = [b"", b"\xe2", b"\xe2\x82", b"\xf0\x9f\x98", b"\xed\xa0\x80", b"\xc0\xaf", b"\xe0\x9f\xbf", b"\xf4\x90\x80\x80"]
    for _ in range(3000):
        cases.append(b"".join(rng.choice(pieces if rng.random() < 0.6 else bad) for _ in range(rng.randint(1, 12))))
    for _ in range(1000):
        cases.append(bytes(rng.randrange(256) for _ in range(rng.randint(1, 16))))
    with open(out, "wb") as f:
        f.write(b"BPLU" + struct.pack("<2I", 1, len(cases)))
        for c in cases:
            f.write(blob(c) + blob(c.decode("utf-8", "replace").encode("utf-8")))
    print(f"{out}: {len(cases)} cases")


if __name__ == "__main__":
    a, overlay, pre_as = sys.argv[1:], None, None
    raw = "--raw" in a
    a = [x for x in a if x != "--raw"]
    if "--overlay" in a:
        k = a.index("--overlay")
        overlay = a[k + 1] if k + 1 < len(a) else sys.exit(__doc__)
        del a[k:k + 2]
    if "--pre-as" in a:
        k = a.index("--pre-as")
        pre_as = a[k + 1] if k + 1 < len(a) else sys.exit(__doc__)
        del a[k:k + 2]
    if a[:1] == ["vocab"] and len(a) == 4:
        cmd_vocab(a[1], a[2], a[3], overlay, pre_as)
    elif a[:1] == ["fixture"] and len(a) == 3:
        cmd_fixture(a[1], a[2], raw)
    elif a[:1] == ["utf8"] and len(a) == 2:
        cmd_utf8(a[1])
    else:
        sys.exit(__doc__)
