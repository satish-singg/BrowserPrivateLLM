#!/usr/bin/env python3
"""Whole-model float64 passes (Qwen3 or Llama) on the dequantised GGUF weights, compared with llama.cpp.

Two passes over the same token sequence (prompt plus generated tokens, teacher-forced):
  exact     float64 activations everywhere. Saved as OUT.npy: the reference for the engine's fp32 path.
  emulated  the input of every weight matmul quantised as the pinned ggml CPU backend does for that
            weight type (ggml_emul.py), float64 everywhere else. Saved as OUT_q8emu.npy.
For each pass and each stored full-logit row: relative L2 error ||z_llama - z_ref|| / ||z_ref||,
KL(P_ref || P_llama) of the softmax at temperature 1 (natural log), cosine, max |difference| / std(z_ref);
greedy agreement and top-5 overlap on every row; and the worst row.

These numbers are reported, not gated (only non-finite values fail): over 28 layers, rounding
differences between float64 and llama.cpp's float32 change individual quantised activations, and the
changes grow through the network, so a whole-model distance cannot separate a small implementation
error from that growth. The strict cross-check is layer-local (dense_layers.py).

With --kv-f16 both passes round K (after RoPE) and V to fp16 as an fp16 KV cache stores them: the
reference for llama.cpp's and the engine's fp16 KV cache runs.

Usage: dense_numpy.py LLAMA_CPP_DIR MODEL.gguf REF.bin OUT.npy [--report REPORT.json] [--policy x86|arm|ggml_ref] [--kv-f16]
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir")
ap.add_argument("model")
ap.add_argument("ref")
ap.add_argument("out")
ap.add_argument("--report")
ap.add_argument("--policy", default="ggml_ref", choices=["ggml_ref", "x86", "arm"])
ap.add_argument("--kv-f16", action="store_true")
a = ap.parse_args()
sys.path.insert(0, f"{a.llama_dir}/gguf-py")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import gguf  # noqa: E402
from dense_model import DenseModel  # noqa: E402
from refbin import read_bplr  # noqa: E402

m = DenseModel(gguf, a.model)
m.kv_f16 = a.kv_f16
ref = read_bplr(a.ref)
seq = np.concatenate([ref["prompt"], ref["gen"][:-1]]).astype(np.int64)
n = len(seq)
logits = m.forward(seq, False, a.policy)
logits_emu = m.forward(seq, True, a.policy)
np.save(a.out, logits)
np.save(a.out.removesuffix(".npy") + "_q8emu.npy", logits_emu)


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
    res = {"max_rel_l2": float(rel_l2.max()), "median_rel_l2": float(np.median(rel_l2)), "max_kl": float(kl.max()),
           "min_cosine": float(cos.min()), "max_abs_diff_over_std": float(rel.max()), "greedy_agreement": agree, "top5_overlap": top5,
           "worst_row": worst, "worst_row_token": int(seq[worst])}
    if not all(np.isfinite(v) for v in (res["max_rel_l2"], res["max_kl"], res["min_cosine"], res["max_abs_diff_over_std"])):
        bad("a comparison metric is non-finite")
    return res


rep = {"rows": n, "full_rows": len(full), "tied_head": m.tied, "activation_policy": a.policy,
       "kl_direction": "KL(P_float64_reference || P_llama.cpp), temperature 1, natural log",
       "exact": metrics(logits), "emulated": metrics(logits_emu)}
print(json.dumps(rep))
if a.report:
    json.dump(rep, open(a.report, "w"), indent=1)
