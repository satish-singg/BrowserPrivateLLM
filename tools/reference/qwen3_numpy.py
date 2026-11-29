#!/usr/bin/env python3
"""Float64 Qwen3 forward pass on the dequantized GGUF weights: the reference for the engine's fp32 path.

Reads a BPLR file from bpl_reference, runs the same token sequence (prompt plus generated tokens,
teacher-forced) through the model with float64 activations, writes <name>.deq.npy with float32 logits for
every row, and prints how far llama.cpp (Q8_0-quantised activations) is from it. Exit code 1 if the two
disagree beyond the sanity bounds (row cosine < 0.99 or greedy agreement < 90 %), which means one of the
two pipelines is wrong, not that the quantisation is lossy.

Usage: qwen3_numpy.py LLAMA_CPP_DIR MODEL.gguf REF.bin OUT.deq.npy [--report REPORT.json]
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir")
ap.add_argument("model")
ap.add_argument("ref")
ap.add_argument("out")
ap.add_argument("--report")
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
x = w("token_embd.weight", np.float32)[seq].astype(np.float64)
mask = np.triu(np.full((n, n), -np.inf), 1)
for i in range(L):
    p = f"blk.{i}."
    h = rms(x, w(p + "attn_norm.weight"))
    q = (h @ w(p + "attn_q.weight").T).reshape(n, NH, HD)
    k = (h @ w(p + "attn_k.weight").T).reshape(n, NKV, HD)
    v = (h @ w(p + "attn_v.weight").T).reshape(n, NKV, HD)
    if p + "attn_q_norm.weight" in T:
        q, k = rms(q, w(p + "attn_q_norm.weight")), rms(k, w(p + "attn_k_norm.weight"))
    q, k = rope(q, pos), rope(k, pos)
    g = NH // NKV
    att = np.empty((n, NH, HD))
    for hh in range(NH):
        s = q[:, hh] @ k[:, hh // g].T / np.sqrt(HD) + mask
        s = np.exp(s - s.max(axis=1, keepdims=True))
        att[:, hh] = (s / s.sum(axis=1, keepdims=True)) @ v[:, hh // g]
    x = x + att.reshape(n, NH * HD) @ w(p + "attn_output.weight").T
    h = rms(x, w(p + "ffn_norm.weight"))
    gt, up = h @ w(p + "ffn_gate.weight").T, h @ w(p + "ffn_up.weight").T
    x = x + (gt / (1 + np.exp(-gt)) * up) @ w(p + "ffn_down.weight").T
x = rms(x, w("output_norm.weight"))
head = T["output.weight"] if "output.weight" in T else T["token_embd.weight"]
V = int(head.shape[1])
logits = np.empty((n, V), np.float32)
CH = 16384
for r0 in range(0, V, CH):
    rows = gguf.quants.dequantize(head.data[r0:r0 + CH], head.tensor_type).astype(np.float64)
    logits[:, r0:r0 + CH] = (x @ rows.T).astype(np.float32)
np.save(a.out, logits)

# Compare with llama.cpp: full rows where stored, greedy choice on every row.
full = ref["full"].astype(np.float64)
mine = logits[: len(full)].astype(np.float64)
cos = (mine * full).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(full, axis=1))
rel = np.abs(mine - full).max(1) / full.std(1)
greedy_ref = ref["top_ids"][:, 0]
greedy_mine = logits.argmax(1)
agree = float((greedy_ref == greedy_mine).mean())
top5 = float(np.mean([len(set(ref["top_ids"][i, :5]) & set(np.argsort(-logits[i])[:5])) / 5 for i in range(n)]))
rep = {"rows": n, "full_rows": len(full), "min_cosine": float(cos.min()), "max_abs_diff_over_std": float(rel.max()),
       "greedy_agreement": agree, "top5_overlap": top5, "tied_head": "output.weight" not in T}
print(json.dumps(rep))
if a.report:
    json.dump(rep, open(a.report, "w"), indent=1)
if rep["min_cosine"] < 0.99 or agree < 0.9:
    raise SystemExit("llama.cpp and the float64 reference disagree beyond the sanity bounds")
