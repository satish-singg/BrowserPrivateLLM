#!/usr/bin/env python3
"""Float64 Qwen3 forward passes on the dequantized GGUF weights, compared with llama.cpp.

Two passes over the same token sequence (prompt plus generated tokens, teacher-forced):
  exact     float64 activations everywhere. Saved as OUT.npy: the reference for the engine's fp32 path.
  emulated  identical, except that the input of every matmul is first quantised exactly as llama.cpp's
            CPU backend does for that weight type (Q8_0 blocks of 32 with fp16 scales and the detected
            rounding policy for Q8_0/Q4_0/Q5_0 weights; Q8_K blocks of 256 for k-quants; fp16 for F16
            weights). Saved as OUT_q8emu.npy. It isolates activation quantisation from everything else.
  emulated_float32  the emulated pass with every activation in float32, as llama.cpp computes (diagnostic,
            reported only): if it is much closer to llama.cpp than the float64 emulated pass, the remaining
            gap is float32 rounding amplified through the layers, not an implementation difference.
For each pass and each stored full-logit row: relative L2 error ||z_llama - z_ref|| / ||z_ref||,
KL(P_ref || P_llama) of the softmax at temperature 1 (natural log), cosine, max |difference| / std(z_ref);
greedy agreement and top-5 overlap on every row; and the worst row with its position.

Gates (exit code 1):
  * any non-finite logit or metric;
  * the emulated pass against llama.cpp: relative L2 > 0.05, KL > 0.02, cosine < 0.998, greedy < 95 %.
    Both sides then compute the same quantised arithmetic, so a failure means one implementation is wrong.
The exact pass is reported, not gated: its distance to llama.cpp is activation-quantisation error, which
on real models (outlier activations at the first positions) can be large.

Usage: qwen3_numpy.py LLAMA_CPP_DIR MODEL.gguf REF.bin OUT.npy [--report REPORT.json] [--policy x86|arm|ggml_ref]
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir")
ap.add_argument("model")
ap.add_argument("ref")
ap.add_argument("out")
ap.add_argument("--report")
ap.add_argument("--policy", default="ggml_ref", choices=["ggml_ref", "x86", "arm"])
a = ap.parse_args()
sys.path.insert(0, f"{a.llama_dir}/gguf-py")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import gguf  # noqa: E402
from refbin import read_bplr  # noqa: E402

r = gguf.GGUFReader(a.model)
arch = r.fields["general.architecture"].contents()
if arch != "qwen3":
    raise SystemExit(f"{a.model}: architecture {arch}, this reference implements qwen3 only")
meta = lambda k, d=None: r.fields[f"qwen3.{k}"].contents() if f"qwen3.{k}" in r.fields else d  # noqa: E731
D, L = meta("embedding_length"), meta("block_count")
NH, NKV = meta("attention.head_count"), meta("attention.head_count_kv")
HD = meta("attention.key_length", D // NH)
EPS, BASE = meta("attention.layer_norm_rms_epsilon"), meta("rope.freq_base", 10000.0)
T = {t.name: t for t in r.tensors}


def w(name, dtype=np.float64):
    t = T[name]
    return gguf.quants.dequantize(t.data, t.tensor_type).astype(dtype)


def rms(x, g):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * g


def rope(x, pos):  # NEOX: rotate the two halves of each head
    half = HD // 2
    inv = BASE ** (-np.arange(half, dtype=np.float64) * 2 / HD)
    ang = pos[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


ref = read_bplr(a.ref)
seq = np.concatenate([ref["prompt"], ref["gen"][:-1]]).astype(np.int64)
n = len(seq)
pos = np.arange(n, dtype=np.float64)
f32 = np.float32
QT = gguf.GGMLQuantizationType


def fp16r(v):
    return v.astype(np.float16).astype(f32)


def act_q8_0(h):          # ggml Q8_0 activation blocks, scale stored as fp16
    x = h.astype(f32).reshape(h.shape[0], -1, 32)
    amax = np.abs(x).max(axis=2, keepdims=True)
    d = (amax / f32(127)).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore"):
        if a.policy == "x86":
            iden = np.where(amax != 0, f32(127) / amax, f32(0)).astype(f32)
        else:
            iden = np.where(d != 0, f32(1) / d, f32(0)).astype(f32)
    v = (x * iden).astype(f32)
    q = np.where(v < 0, -np.floor(-v + 0.5), np.floor(v + 0.5)) if a.policy == "ggml_ref" else np.rint(v)
    q = np.clip(np.nan_to_num(q), -127, 127)
    return (q * fp16r(d)).reshape(h.shape).astype(np.float64)


def act_q8_k(h):          # ggml quantize_row_q8_K_ref: blocks of 256, f32 scale from the signed maximum
    x = h.astype(f32).reshape(h.shape[0], -1, 256)
    idx = np.abs(x).argmax(axis=2)[..., None]
    mx = np.take_along_axis(x, idx, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        isc = np.where(mx != 0, f32(-127) / mx, f32(0)).astype(f32)
        d = np.where(isc != 0, f32(1) / isc, f32(0)).astype(f32)
    q = np.minimum(127, np.rint((isc * x).astype(f32)))
    return (q * d).reshape(h.shape).astype(np.float64)


VEC_DOT = {QT.Q8_0: act_q8_0, QT.Q4_0: act_q8_0, QT.Q5_0: act_q8_0, QT.Q4_1: act_q8_0, QT.Q5_1: act_q8_0,
           QT.Q2_K: act_q8_k, QT.Q3_K: act_q8_k, QT.Q4_K: act_q8_k, QT.Q5_K: act_q8_k, QT.Q6_K: act_q8_k,
           QT.F16: lambda h: h.astype(np.float16).astype(np.float64), QT.F32: lambda h: h.astype(f32).astype(np.float64)}
CACHE = {}


def wcached(name, dt):
    if (name, dt) not in CACHE:
        CACHE[(name, dt)] = w(name, dt)
    return CACHE[(name, dt)]


def forward(emulate, dt=np.float64):
    """dt = np.float32 runs every activation in float32, as llama.cpp does (diagnostic pass)."""
    def mm(h, name):
        if emulate:
            fn = VEC_DOT.get(T[name].tensor_type)
            if fn is None:
                raise SystemExit(f"no activation emulation for {T[name].tensor_type.name} ({name})")
            h = fn(h).astype(dt)
        return h @ wcached(name, dt).T

    def rms(x, g):
        return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + dt(EPS)) * g).astype(dt)

    def rope(x, pos):
        half = HD // 2
        inv = BASE ** (-np.arange(half, dtype=np.float64) * 2 / HD)
        ang = pos[:, None] * inv[None, :]
        c, s_ = np.cos(ang)[:, None, :].astype(dt), np.sin(ang)[:, None, :].astype(dt)
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * c - x2 * s_, x2 * c + x1 * s_], axis=-1)

    x = w("token_embd.weight", np.float32)[seq].astype(dt)
    mask = np.triu(np.full((n, n), -np.inf), 1)
    for i in range(L):
        p = f"blk.{i}."
        h = rms(x, w(p + "attn_norm.weight", dt))
        q = mm(h, p + "attn_q.weight").reshape(n, NH, HD)
        k = mm(h, p + "attn_k.weight").reshape(n, NKV, HD)
        v = mm(h, p + "attn_v.weight").reshape(n, NKV, HD)
        if p + "attn_q_norm.weight" in T:
            q, k = rms(q, w(p + "attn_q_norm.weight", dt)), rms(k, w(p + "attn_k_norm.weight", dt))
        q, k = rope(q, pos), rope(k, pos)
        g = NH // NKV
        att = np.empty((n, NH, HD), dt)
        for hh in range(NH):
            s_ = (q[:, hh] @ k[:, hh // g].T * dt(1 / np.sqrt(HD)) + mask).astype(dt)
            s_ = np.exp(s_ - s_.max(axis=1, keepdims=True))
            att[:, hh] = (s_ / s_.sum(axis=1, keepdims=True)) @ v[:, hh // g]
        x = x + mm(att.reshape(n, NH * HD), p + "attn_output.weight")
        h = rms(x, w(p + "ffn_norm.weight", dt))
        gt, up = mm(h, p + "ffn_gate.weight"), mm(h, p + "ffn_up.weight")
        x = x + mm((gt / (1 + np.exp(-gt)) * up).astype(dt), p + "ffn_down.weight")
        for key in list(CACHE):
            if key[0].startswith(p):
                del CACHE[key]
    x = rms(x, w("output_norm.weight", dt))
    head = T["output.weight"] if "output.weight" in T else T["token_embd.weight"]
    if emulate:
        x = VEC_DOT[head.tensor_type](x).astype(dt)
    V = int(head.shape[1])
    out = np.empty((n, V), np.float32)
    CH = 16384
    for r0 in range(0, V, CH):
        rows = gguf.quants.dequantize(head.data[r0:r0 + CH], head.tensor_type).astype(dt)
        out[:, r0:r0 + CH] = (x @ rows.T).astype(np.float32)
    return out


logits = forward(False)
logits_emu = forward(True)
logits_emu32 = forward(True, np.float32)
np.save(a.out, logits)
np.save(a.out.removesuffix(".npy") + "_q8emu.npy", logits_emu)

# Compare with llama.cpp: full rows where stored, greedy choice and top 5 on every row.
def bad(msg):
    print(msg)
    raise SystemExit(1)


def softmax_log(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


full = ref["full"].astype(np.float64)
if not np.isfinite(full).all():
    bad("non-finite logits in the llama.cpp output")


def metrics(lg):
    if not np.isfinite(lg).all():
        bad("non-finite logits in the float64 reference")
    mine = lg[: len(full)].astype(np.float64)
    ref_norm = np.linalg.norm(mine, axis=1)
    rel_l2 = np.linalg.norm(full - mine, axis=1) / np.maximum(ref_norm, 1e-30)
    lp, lq = softmax_log(mine), softmax_log(full)
    kl = (np.exp(lp) * (lp - lq)).sum(axis=1)
    cos = (mine * full).sum(1) / np.maximum(ref_norm * np.linalg.norm(full, axis=1), 1e-30)
    rel = np.abs(mine - full).max(1) / np.maximum(mine.std(1), 1e-30)
    agree = float((ref["top_ids"][:, 0] == lg.argmax(1)).mean())
    top5 = float(np.mean([len(set(ref["top_ids"][i, :5]) & set(np.argsort(-lg[i])[:5])) / 5 for i in range(n)]))
    worst = int(rel_l2.argmax())
    m = {"max_rel_l2": float(rel_l2.max()), "median_rel_l2": float(np.median(rel_l2)), "max_kl": float(kl.max()),
         "min_cosine": float(cos.min()), "max_abs_diff_over_std": float(rel.max()), "greedy_agreement": agree, "top5_overlap": top5,
         "worst_row": worst, "worst_row_token": int(seq[worst]), "rel_l2_first_rows": [round(float(v), 4) for v in rel_l2[:4]]}
    if not all(np.isfinite(v) for v in (m["max_rel_l2"], m["max_kl"], m["min_cosine"], m["max_abs_diff_over_std"])):
        bad("a comparison metric is non-finite")
    return m


rep = {"rows": n, "full_rows": len(full), "tied_head": "output.weight" not in T, "activation_policy": a.policy,
       "kl_direction": "KL(P_float64_reference || P_llama.cpp), temperature 1, natural log",
       "exact": metrics(logits), "emulated": metrics(logits_emu), "emulated_float32": metrics(logits_emu32)}
print(json.dumps(rep))
if a.report:
    json.dump(rep, open(a.report, "w"), indent=1)
e = rep["emulated"]
fails = [k for k, ok in [("max_rel_l2", e["max_rel_l2"] <= 0.05), ("max_kl", e["max_kl"] <= 0.02), ("min_cosine", e["min_cosine"] >= 0.998),
                         ("greedy_agreement", e["greedy_agreement"] >= 0.95)] if not ok]
if fails:
    bad(f"llama.cpp and the quantisation-emulating float64 reference disagree: {', '.join(fails)} "
        f"(rel L2 {e['max_rel_l2']:.4f} at row {e['worst_row']}, cosine {e['min_cosine']:.5f})")
