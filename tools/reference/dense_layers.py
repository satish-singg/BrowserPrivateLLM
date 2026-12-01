#!/usr/bin/env python3
"""Layer-local check of llama.cpp against the float64 reference (Qwen3 or Llama) (the strict cross-check).

Whole-model comparisons cannot separate a small implementation difference from rounding differences
that grow through 28 layers. Here every sub-layer is computed from llama.cpp's own input to it and
compared with llama.cpp's own output of that sub-layer:

  attention-i       input: embedding (i = 0) or llama.cpp's l_out-(i-1); compared with attn_out-i
  ffn-i             input: llama.cpp's ffn_inp-i; compared with ffn_out-i
  final_norm        input: llama.cpp's last l_out, compared with result_norm
  lm_head           input: llama.cpp's result_norm, compared with llama.cpp's logits

and each attention and FFN sub-layer is also split at its last matmul into two stages:

  attention-core-i  as attention-i, up to the input of the output projection; compared with kqv_out-i
  attention-proj-i  the output projection on llama.cpp's kqv_out-i; compared with attn_out-i
  ffn-core-i        as ffn-i, up to silu(gate) * up; compared with ffn_swiglu-i
  ffn-proj-i        ffn_down on llama.cpp's ffn_swiglu-i; compared with ffn_out-i

with llama.cpp's activation quantisation emulated (ggml_emul.py) and float64 everywhere else. Each
comparison is per token row: ||ours - llama|| / ||llama||. The sub-layer outputs are recorded directly
(bpl_reference layers) rather than recovered as a difference of residuals, because the residual of
Qwen3's first token holds values in the thousands, whose float32 spacing would swamp a small sub-layer
output. An error in any operation shows up in the sub-layer that contains it; rounding differences
cannot accumulate.

The dump is checked for consistency first: llama.cpp's residual adds must reproduce bit for bit
(ffn_inp-i = attn_out-i + l_out-(i-1) for i >= 1, l_out-i = ffn_out-i + ffn_inp-i, all in float32), which
shows that the recorded tensors are the ones that were added to the residual.

Every stage starts from activations that quantise bit-identically to llama.cpp's (ggml's float32
RMSNorm is reproduced, and the projections take llama.cpp's own input), so each stage differs only by
float32-versus-float64 arithmetic. A whole sub-layer additionally carries one effect the stages do not:
the projection input is float64 here and float32 in llama.cpp, and a last-bit difference can cross a
quantisation boundary. Either an element's integer code changes by one step, or a block's maximum moves
its fp16 scale (Q8_0, Q8_1) by one step, which scales the whole block by about 1e-3. Both are
visible errors in that row. The report counts them ("flips": changed codes and changed block scales,
found by quantising both projection inputs as ggml does) for the worst row of each sub-layer.

Gate (exit code 1):
  stages               every row within 1e-4
  whole sub-layers     every row within 0.01, and, with at least 8 rows, the median within 1e-4
A systematic error, such as a 0.1 % mistake in RoPE, gives a median of about 3e-3 and fails the stage
bound by far. Non-finite values fail. The same comparison without activation quantisation is reported
for information.

Usage: dense_layers.py LLAMA_CPP_DIR MODEL.gguf LAYERS.bin REF.bin REPORT.json --policy x86|arm|ggml_ref
  LAYERS.bin from `bpl_reference layers` (format version 3), REF.bin from `bpl_reference generate` (its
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
from ggml_emul import act_codes  # noqa: E402
from dense_model import DenseModel  # noqa: E402
from refbin import read_bplr  # noqa: E402

STAGE_MAX, SUB_MAX, SUB_MEDIAN, MEDIAN_MIN_ROWS = 1e-4, 0.01, 1e-4, 8

b = open(a.layers, "rb").read()
if b[:4] != b"BPLL":
    raise SystemExit(f"{a.layers}: not a layers file")
ver = struct.unpack_from("<I", b, 4)[0]
if ver != 3:
    raise SystemExit(f"{a.layers}: layers format version {ver}, expected 3 (rebuild bpl_reference and rerun scripts/02_build_reference.sh)")
n, D, L, NQ, NFF = struct.unpack_from("<5I", b, 8)
tokens = np.frombuffer(b, "<i4", n, 28)
o = 28 + 4 * n


def take(width):
    global o
    t = np.frombuffer(b, "<f4", n * width, o).reshape(n, width)
    o += 4 * n * width
    return t


names = ("kqv_out", "attn_out", "ffn_inp", "ffn_swiglu", "ffn_out", "l_out")
widths = {"kqv_out": NQ, "ffn_swiglu": NFF}
T = {k: [] for k in names}
for _ in range(L):
    for k in names:
        T[k].append(take(widths.get(k, D)))
result_norm = take(D).astype(np.float64)
if o != len(b):
    raise SystemExit(f"{a.layers}: unexpected size")

# Consistency of the dump: llama.cpp's float32 residual adds, reproduced bit for bit.
for i in range(L):
    if i > 0 and not np.array_equal(T["ffn_inp"][i], T["attn_out"][i] + T["l_out"][i - 1]):
        raise SystemExit(f"{a.layers}: ffn_inp-{i} is not attn_out-{i} + l_out-{i - 1}; the recorded attention output is not the one llama.cpp added")
    if not np.array_equal(T["l_out"][i], T["ffn_out"][i] + T["ffn_inp"][i]):
        raise SystemExit(f"{a.layers}: l_out-{i} is not ffn_out-{i} + ffn_inp-{i}; the recorded FFN output is not the one llama.cpp added")
T = {k: [t.astype(np.float64) for t in v] for k, v in T.items()}

m = DenseModel(gguf, a.model)
if (m.D, m.L, m.NH * m.HD) != (D, L, NQ):
    raise SystemExit(f"{a.layers}: dimensions do not match {a.model}")
ref = read_bplr(a.ref)
if not np.array_equal(ref["prompt"], tokens):
    raise SystemExit("the layers file and the reference run used different prompt tokens")
logits_llama = ref["full"][:n].astype(np.float64)


def rel_rows(ours, theirs):
    if not (np.isfinite(ours).all() and np.isfinite(theirs).all()):
        raise SystemExit("non-finite values in a layer-local comparison")
    return np.linalg.norm(ours - theirs, axis=1) / np.maximum(np.linalg.norm(theirs, axis=1), 1e-30)


def flips(ours_in, llama_in, weight, row):
    """Where ggml's activation quantisation of one projection-input row differs between our input and
    llama.cpp's: {"codes": elements with a different integer code, "scales": blocks with a different fp16
    scale (0 for Q8_K, whose scales are float32)}, or None when that weight type does not quantise its
    activations."""
    t = m.T[weight]
    qo, ql = act_codes(ours_in[row:row + 1], t, a.policy), act_codes(llama_in[row:row + 1], t, a.policy)
    return None if qo is None else {"codes": int((qo[0] != ql[0]).sum()), "scales": 0 if qo[1] is None else int((qo[1] != ql[1]).sum())}


report = {"tokens": n, "layers": L, "policy": a.policy, "residual_adds_exact": True,
          "bounds": {"stage_max": STAGE_MAX, "sublayer_max": SUB_MAX, "sublayer_median": SUB_MEDIAN, "median_min_rows": MEDIAN_MIN_ROWS}}
for mode, emulate in (("emulated", True), ("unquantised", False)):
    subs, stages = [], []

    def add(lst, name, e, **extra):
        lst.append({"sublayer": name, "max": float(e.max()), "median": float(np.median(e)), "worst_row": int(e.argmax()), **extra})
        return int(e.argmax())

    x0 = m.embed(tokens)
    for i in range(L):
        p = f"blk.{i}."
        xin = x0 if i == 0 else T["l_out"][i - 1]
        core = m.attention_core(i, xin, emulate, a.policy)
        add(stages, f"attention-core-{i}", rel_rows(core, T["kqv_out"][i]))
        add(stages, f"attention-proj-{i}", rel_rows(m.mm(T["kqv_out"][i], p + "attn_output.weight", emulate, a.policy), T["attn_out"][i]))
        e = rel_rows(m.mm(core, p + "attn_output.weight", emulate, a.policy), T["attn_out"][i])
        r = int(e.argmax())
        add(subs, f"attention-{i}", e, worst_row_flips=flips(core, T["kqv_out"][i], p + "attn_output.weight", r) if emulate else None)
        core = m.ffn_core(i, T["ffn_inp"][i], emulate, a.policy)
        add(stages, f"ffn-core-{i}", rel_rows(core, T["ffn_swiglu"][i]))
        add(stages, f"ffn-proj-{i}", rel_rows(m.mm(T["ffn_swiglu"][i], p + "ffn_down.weight", emulate, a.policy), T["ffn_out"][i]))
        e = rel_rows(m.mm(core, p + "ffn_down.weight", emulate, a.policy), T["ffn_out"][i])
        r = int(e.argmax())
        add(subs, f"ffn-{i}", e, worst_row_flips=flips(core, T["ffn_swiglu"][i], p + "ffn_down.weight", r) if emulate else None)
    add(stages, "final_norm", rel_rows(m.final_norm(T["l_out"][L - 1], emulate), result_norm))
    add(stages, "lm_head", rel_rows(m.lm_head(result_norm, emulate, a.policy).astype(np.float64), logits_llama))
    ws, wt = max(subs, key=lambda d: d["max"]), max(stages, key=lambda d: d["max"])
    report[mode] = {"max": ws["max"], "median": float(np.median([d["median"] for d in subs])), "worst_sublayer": ws["sublayer"],
                    "worst_row": ws["worst_row"], "worst_row_flips": ws.get("worst_row_flips"),
                    "stage_max": wt["max"], "worst_stage": wt["sublayer"], "worst_stage_row": wt["worst_row"],
                    "sublayers": subs, "stages": stages}
json.dump(report, open(a.report, "w"), indent=1)
e = report["emulated"]
print(json.dumps({k: e[k] for k in ("max", "median", "worst_sublayer", "worst_row", "worst_row_flips", "stage_max", "worst_stage")}))
problems = []
if e["stage_max"] > STAGE_MAX:
    problems.append(f"stage {e['worst_stage']} row {e['worst_stage_row']} at {e['stage_max']:.3e} (bound {STAGE_MAX:g})")
if e["max"] > SUB_MAX:
    problems.append(f"sub-layer {e['worst_sublayer']} row {e['worst_row']} at {e['max']:.3e} (bound {SUB_MAX:g})")
if n >= MEDIAN_MIN_ROWS:
    bad = [d for d in e["sublayers"] if d["median"] > SUB_MEDIAN]
    if bad:
        problems.append("median above 1e-4 in " + ", ".join(f"{d['sublayer']} ({d['median']:.1e})" for d in bad[:6]))
if problems:
    print("layer-local disagreement: " + "; ".join(problems))
    raise SystemExit(1)
