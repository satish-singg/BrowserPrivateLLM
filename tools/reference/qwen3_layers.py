#!/usr/bin/env python3
"""Layer-local check of llama.cpp against the float64 Qwen3 reference (the strict cross-check).

Whole-model comparisons cannot separate a small implementation difference from rounding differences
that grow through 28 layers. Here every sub-layer is computed from llama.cpp's own input to it and
compared with llama.cpp's own output of that sub-layer:

  attention of layer i   input: embedding (i = 0) or llama.cpp's l_out-(i-1); compared with attn_out-i
  FFN of layer i         input: llama.cpp's ffn_inp-i; compared with ffn_out-i
  final norm             input: llama.cpp's last l_out, compared with result_norm
  LM head                input: llama.cpp's result_norm, compared with llama.cpp's logits

with llama.cpp's activation quantisation emulated (ggml_emul.py) and float64 everywhere else. Each
comparison is per token row: ||ours - llama|| / ||llama||. The sub-layer outputs are recorded directly
(bpl_reference layers) rather than recovered as a difference of residuals, because the residual of
Qwen3's first token holds values in the thousands, whose float32 spacing would swamp a small sub-layer
output. An error in any operation shows up in the sub-layer that contains it; rounding differences
cannot accumulate.

The dump is checked for consistency first: llama.cpp's residual adds must reproduce bit for bit
(ffn_inp-i = attn_out-i + l_out-(i-1) for i >= 1, l_out-i = ffn_out-i + ffn_inp-i, all in float32), which
shows that the recorded tensors are the ones that were added to the residual.

Gate (exit code 1): every row of every sub-layer within 0.01, and, for sub-layers with at least 8 rows,
the median over the rows within 1e-4. A systematic error, such as a 0.1 % mistake in RoPE, gives a
median of about 3e-3. Isolated rows can legitimately be larger than the median: the first matmul of
each sub-layer quantises bit-identical activations, but the inputs of the attention output projection
and of ffn_down are float64 here and float32 in llama.cpp, and when a last-bit difference moves a value
across a quantisation boundary in a block holding one of Qwen3's outlier activations, the block's large
scale turns a one-step rounding difference into a visible error in that row. One row cannot separate
that from a systematic error, so prompts shorter than 8 tokens are held to the per-row bound only.
Non-finite values fail. The same comparison without activation quantisation is reported for
information.

Usage: qwen3_layers.py LLAMA_CPP_DIR MODEL.gguf LAYERS.bin REF.bin REPORT.json --policy x86|arm|ggml_ref
  LAYERS.bin from `bpl_reference layers` (format version 2), REF.bin from `bpl_reference generate` (its
  full-logit rows include every prompt position).
"""
import argparse, json, os, struct, sys

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir")
ap.add_argument("model")
ap.add_argument("layers")
ap.add_argument("ref")
ap.add_argument("report")
ap.add_argument("--policy", default="ggml_ref", choices=["ggml_ref", "x86", "arm"])
a = ap.parse_args()
sys.path.insert(0, f"{a.llama_dir}/gguf-py")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import gguf  # noqa: E402
from qwen3_model import Qwen3  # noqa: E402
from refbin import read_bplr  # noqa: E402

b = open(a.layers, "rb").read()
if b[:4] != b"BPLL":
    raise SystemExit(f"{a.layers}: not a layers file")
ver, n, D, L = struct.unpack_from("<4I", b, 4)
if ver != 2:
    raise SystemExit(f"{a.layers}: layers format version {ver}, expected 2 (rebuild bpl_reference and rerun scripts/02_build_reference.sh)")
tokens = np.frombuffer(b, "<i4", n, 20)
o = 20 + 4 * n
tens = []
for _ in range(1 + 4 * L):
    tens.append(np.frombuffer(b, "<f4", n * D, o).reshape(n, D)); o += 4 * n * D
if o != len(b):
    raise SystemExit(f"{a.layers}: unexpected size")
attn_out, ffn_inp, ffn_out, l_out = (tens[k:4 * L:4] for k in range(4))
result_norm = tens[4 * L].astype(np.float64)

# Consistency of the dump: llama.cpp's float32 residual adds, reproduced bit for bit.
for i in range(L):
    if i > 0 and not np.array_equal(ffn_inp[i], attn_out[i] + l_out[i - 1]):
        raise SystemExit(f"{a.layers}: ffn_inp-{i} is not attn_out-{i} + l_out-{i - 1}; the recorded attention output is not the one llama.cpp added")
    if not np.array_equal(l_out[i], ffn_out[i] + ffn_inp[i]):
        raise SystemExit(f"{a.layers}: l_out-{i} is not ffn_out-{i} + ffn_inp-{i}; the recorded FFN output is not the one llama.cpp added")
f64 = lambda ts: [t.astype(np.float64) for t in ts]  # noqa: E731
attn_out, ffn_inp, ffn_out, l_out = f64(attn_out), f64(ffn_inp), f64(ffn_out), f64(l_out)
m = Qwen3(gguf, a.model)
ref = read_bplr(a.ref)
if not np.array_equal(ref["prompt"], tokens):
    raise SystemExit("the layers file and the reference run used different prompt tokens")
logits_llama = ref["full"][:n].astype(np.float64)


def rel_rows(ours, theirs):
    if not (np.isfinite(ours).all() and np.isfinite(theirs).all()):
        raise SystemExit("non-finite values in a layer-local comparison")
    return np.linalg.norm(ours - theirs, axis=1) / np.maximum(np.linalg.norm(theirs, axis=1), 1e-30)


report = {"tokens": n, "layers": L, "policy": a.policy, "residual_adds_exact": True}
for mode, emulate in (("emulated", True), ("unquantised", False)):
    subs, allrows = [], []
    x0 = m.embed(tokens)
    for i in range(L):
        xin = x0 if i == 0 else l_out[i - 1]
        e = rel_rows(m.attention(i, xin, emulate, a.policy), attn_out[i])
        subs.append({"sublayer": f"attention-{i}", "max": float(e.max()), "median": float(np.median(e)), "worst_row": int(e.argmax())}); allrows.append(e)
        e = rel_rows(m.ffn(i, ffn_inp[i], emulate, a.policy), ffn_out[i])
        subs.append({"sublayer": f"ffn-{i}", "max": float(e.max()), "median": float(np.median(e)), "worst_row": int(e.argmax())}); allrows.append(e)
    e = rel_rows(m.final_norm(l_out[L - 1], emulate), result_norm)
    subs.append({"sublayer": "final_norm", "max": float(e.max()), "median": float(np.median(e)), "worst_row": int(e.argmax())}); allrows.append(e)
    e = rel_rows(m.lm_head(result_norm, emulate, a.policy).astype(np.float64), logits_llama)
    subs.append({"sublayer": "lm_head", "max": float(e.max()), "median": float(np.median(e)), "worst_row": int(e.argmax())}); allrows.append(e)
    allr = np.concatenate(allrows)
    worst = max(subs, key=lambda d: d["max"])
    report[mode] = {"max": float(allr.max()), "median": float(np.median(allr)), "worst_sublayer": worst["sublayer"],
                    "worst_row": worst["worst_row"], "sublayers": subs}
json.dump(report, open(a.report, "w"), indent=1)
e = report["emulated"]
print(json.dumps({"emulated_max": e["max"], "emulated_median": e["median"], "worst": e["worst_sublayer"], "worst_row": e["worst_row"],
                  "unquantised_max": report["unquantised"]["max"], "unquantised_worst": report["unquantised"]["worst_sublayer"]}))
bad_median = [d for d in e["sublayers"] if d["median"] > 1e-4 and n >= 8]
if e["max"] > 0.01 or bad_median:
    msg = f"max {e['max']:.3e} in {e['worst_sublayer']} (row {e['worst_row']})"
    if bad_median:
        msg += "; median above 1e-4 in " + ", ".join(f"{d['sublayer']} ({d['median']:.1e})" for d in bad_median[:6])
    print(f"layer-local disagreement: {msg}")
    raise SystemExit(1)
