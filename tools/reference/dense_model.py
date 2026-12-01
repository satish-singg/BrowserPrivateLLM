"""The dense transformers the engine implements (Qwen3 and Llama, chosen by general.architecture) in NumPy
float64 on the dequantised weights of a GGUF file, written from the architecture: Qwen3 has QK-Norm, NEOX
RoPE and a stated head size; Llama has no QK-Norm, NORM RoPE (adjacent pairs) and head size width / heads
unless stated.

Shared by dense_numpy.py (whole-model passes) and dense_layers.py (layer-local check). Every weight
matmul can optionally reproduce the pinned ggml CPU backend's activation quantisation (ggml_emul.py),
together with ggml's float32 RMSNorm (so the values that get quantised match llama.cpp's bit for bit when
the input does); everything else is float64. It is a high-precision reference with llama.cpp-style
activation quantisation, not a bit-exact copy of llama.cpp's f32 arithmetic: matmul sums, softmax and
SiLU are float64 here and float32 in llama.cpp.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggml_emul import emul_matmul  # noqa: E402


class DenseModel:
    def __init__(self, gguf, path):
        self.gguf = gguf
        r = gguf.GGUFReader(path)
        arch = r.fields["general.architecture"].contents()
        if arch not in ("qwen3", "llama"):
            raise SystemExit(f"{path}: architecture {arch}, this reference implements qwen3 and llama")
        self.arch = arch
        meta = lambda k, d=None: r.fields[f"{arch}.{k}"].contents() if f"{arch}.{k}" in r.fields else d  # noqa: E731
        self.D, self.L = meta("embedding_length"), meta("block_count")
        self.NH, self.NKV = meta("attention.head_count"), meta("attention.head_count_kv")
        self.HD = meta("attention.key_length")   # Qwen3's head size is not width / heads, so it must be stated
        if self.HD is None and arch == "qwen3":
            raise SystemExit(f"{path}: missing qwen3.attention.key_length (the head size)")
        if self.HD is None:
            self.HD = self.D // self.NH
        self.rope_norm = arch == "llama"
        self.EPS, self.BASE = meta("attention.layer_norm_rms_epsilon"), meta("rope.freq_base", 10000.0)
        self.T = {t.name: t for t in r.tensors}
        self.tied = "output.weight" not in self.T
        self.kv_f16 = False      # True: K (after RoPE) and V are rounded to fp16, as an fp16 KV cache stores them
        self._cache = {}

    def w(self, name, dtype=np.float64):
        t = self.T[name]
        return self.gguf.quants.dequantize(t.data, t.tensor_type).astype(dtype)

    def _wc(self, name):
        if name not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k.split(".")[1] == name.split(".")[1]} if name.startswith("blk.") else {}
            self._cache[name] = self.w(name)
        return self._cache[name]

    def mm(self, h, name, emulate, policy):
        W = self._wc(name)
        return emul_matmul(h, self.T[name], W, policy) if emulate else h @ W.T

    def rms(self, x, g):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.EPS) * g

    def rms_ggml(self, x, g):
        """RMSNorm exactly as ggml's CPU rms_norm_f32 (+ mul by the weight) computes it in float32:
        squares rounded to f32 and summed in double, mean = (float)(sum / n), scale = 1.0f / sqrtf(mean + eps),
        y = (x * scale) * w with each product rounded to f32. Used before every quantised matmul in the
        emulated passes, so that, given llama.cpp's own f32 input, the activations that get quantised are
        bit-identical to llama.cpp's."""
        f32 = np.float32
        x32 = np.asarray(x, f32)
        sq = (x32 * x32).astype(np.float64)
        mean = (sq.sum(axis=-1, keepdims=True) / x32.shape[-1]).astype(f32)
        scale = (f32(1.0) / np.sqrt((mean + f32(self.EPS)).astype(f32))).astype(f32)
        y = (x32 * scale).astype(f32)
        return (y * np.asarray(g, f32)).astype(f32).astype(np.float64)

    def norm(self, x, g, emulate):
        return self.rms_ggml(x, g) if emulate else self.rms(x, g)

    def rope(self, x, pos):  # NEOX rotates the two halves of each head, NORM the adjacent pairs
        half = self.HD // 2
        inv = self.BASE ** (-np.arange(half, dtype=np.float64) * 2 / self.HD)
        ang = pos[:, None] * inv[None, :]
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        if self.rope_norm:
            x1, x2 = x[..., 0::2], x[..., 1::2]
            out = np.empty_like(x)
            out[..., 0::2], out[..., 1::2] = x1 * c - x2 * s, x2 * c + x1 * s
            return out
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def embed(self, tokens):
        return self.w("token_embd.weight", np.float32)[np.asarray(tokens, np.int64)].astype(np.float64)

    def attention(self, i, x, emulate, policy):
        """Attention sub-layer of layer i on residual x (n, D); returns its contribution to the residual."""
        return self.mm(self.attention_core(i, x, emulate, policy), f"blk.{i}.attn_output.weight", emulate, policy)

    def attention_core(self, i, x, emulate, policy):
        """Attention of layer i up to the output projection: the (n, heads x head size) input of attn_output."""
        n, p = len(x), f"blk.{i}."
        pos = np.arange(n, dtype=np.float64)
        h = self.norm(x, self.w(p + "attn_norm.weight"), emulate)
        q = self.mm(h, p + "attn_q.weight", emulate, policy).reshape(n, self.NH, self.HD)
        k = self.mm(h, p + "attn_k.weight", emulate, policy).reshape(n, self.NKV, self.HD)
        v = self.mm(h, p + "attn_v.weight", emulate, policy).reshape(n, self.NKV, self.HD)
        if p + "attn_q_norm.weight" in self.T:
            q, k = self.norm(q, self.w(p + "attn_q_norm.weight"), emulate), self.norm(k, self.w(p + "attn_k_norm.weight"), emulate)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if self.kv_f16:
            k, v = (t.astype(np.float32).astype(np.float16).astype(np.float64) for t in (k, v))
        g, mask = self.NH // self.NKV, np.triu(np.full((n, n), -np.inf), 1)
        att = np.empty((n, self.NH, self.HD))
        for hh in range(self.NH):
            s = q[:, hh] @ k[:, hh // g].T / np.sqrt(self.HD) + mask
            s = np.exp(s - s.max(axis=1, keepdims=True))
            att[:, hh] = (s / s.sum(axis=1, keepdims=True)) @ v[:, hh // g]
        return att.reshape(n, self.NH * self.HD)

    def ffn(self, i, x, emulate, policy):
        """SwiGLU sub-layer of layer i on residual x; returns its contribution to the residual."""
        return self.mm(self.ffn_core(i, x, emulate, policy), f"blk.{i}.ffn_down.weight", emulate, policy)

    def ffn_core(self, i, x, emulate, policy):
        """FFN of layer i up to ffn_down: silu(gate) * up, the (n, n_ff) input of ffn_down."""
        p = f"blk.{i}."
        h = self.norm(x, self.w(p + "ffn_norm.weight"), emulate)
        gt, up = self.mm(h, p + "ffn_gate.weight", emulate, policy), self.mm(h, p + "ffn_up.weight", emulate, policy)
        return gt / (1 + np.exp(-gt)) * up

    def final_norm(self, x, emulate=False):
        return self.norm(x, self.w("output_norm.weight"), emulate)

    def lm_head(self, xn, emulate, policy):
        head = self.T["output.weight"] if not self.tied else self.T["token_embd.weight"]
        V, out, CH = int(head.shape[1]), None, 16384
        out = np.empty((len(xn), V), np.float32)
        for r0 in range(0, V, CH):
            rows = self.gguf.quants.dequantize(head.data[r0:r0 + CH], head.tensor_type).astype(np.float64)
            if emulate:
                class _Slice:  # the emulation needs the tensor's type (and raw blocks for Q4_1/Q5_1)
                    tensor_type, name, data = head.tensor_type, head.name, head.data[r0:r0 + CH]
                out[:, r0:r0 + CH] = emul_matmul(xn, _Slice, rows, policy).astype(np.float32)
            else:
                out[:, r0:r0 + CH] = (xn @ rows.T).astype(np.float32)
        return out

    def forward(self, tokens, emulate, policy):
        x = self.embed(tokens)
        for i in range(self.L):
            x = x + self.attention(i, x, emulate, policy)
            x = x + self.ffn(i, x, emulate, policy)
        return self.lm_head(self.final_norm(x, emulate), emulate, policy)
