"""Emulation of the pinned ggml CPU backend's activation quantisation for weight matmuls.

For each weight type, ggml first converts the activation row to the type's vec_dot_type (table in
ggml/src/ggml-cpu/ggml-cpu.c) and then computes the dot product in that representation:

  vec_dot_type F32  : F32 and F16 weights (activations stay f32; F16 is not applied to them)
  vec_dot_type BF16 : BF16 weights (activations rounded to bf16)
  vec_dot_type Q8_0 : Q8_0, Q4_0, Q5_0, IQ4_NL, MXFP4 weights
  vec_dot_type Q8_1 : Q4_1, Q5_1 weights. Same int8 values and fp16 scale d as Q8_0, plus s = fp16(d * sum q)
                      per block; the dot product uses m_w * s for the weight's min term, so the result
                      differs from the plain dequantised product by m_w * (s - fp16(d) * sum q)
  vec_dot_type Q8_K : all k-quants and i-quants (blocks of 256, f32 scale from the signed maximum)

Q8_0 and Q8_1 have three quantisers in the pinned ggml (see engine/kernels/q8_0.c): policy "ggml_ref"
(id = 1/d, ties away from zero), "x86" (id = 127/amax, ties to even), "arm" (id = 1/d, ties to even).
Q8_K has one on every CPU (quantize_row_q8_K_ref): iscale = -127/max, nearest-even, min(127, q).

emul_matmul(h, tensor, W, policy) returns what ggml computes, in float64, given the dequantised
weights W; tests/reference/test_act_emulation.py checks every quantiser here against ggml itself.
"""
import numpy as np

f32 = np.float32


def fp16r(v):
    with np.errstate(over="ignore"):        # values beyond the fp16 range become Inf, as in ggml
        return np.asarray(v, f32).astype(np.float16).astype(f32)


def bf16r(v):
    u = np.asarray(v, f32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000      # round to nearest even, as ggml's fp32->bf16
    return u.astype(np.uint32).view(f32)


def q8_0_blocks(h, policy):
    """int8 values (n, nb, 32), f32 scale d before fp16 rounding (n, nb, 1)."""
    x = np.asarray(h, f32).reshape(h.shape[0], -1, 32)
    amax = np.abs(x).max(axis=2, keepdims=True)
    d = (amax / f32(127)).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if policy == "x86":
            iden = np.where(amax != 0, f32(127) / amax, f32(0)).astype(f32)
        else:
            iden = np.where(d != 0, f32(1) / d, f32(0)).astype(f32)
        v = (x * iden).astype(f32)
    q = np.where(v < 0, -np.floor(-v + 0.5), np.floor(v + 0.5)) if policy == "ggml_ref" else np.rint(v)
    q = np.clip(np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0), -127, 127)
    return q, d


def q8_k_blocks(h):
    """int8 values (n, nb, 256) and f32 scale d (n, nb, 1), as quantize_row_q8_K_ref."""
    x = np.asarray(h, f32).reshape(h.shape[0], -1, 256)
    idx = np.abs(x).argmax(axis=2)[..., None]
    mx = np.take_along_axis(x, idx, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        isc = np.where(mx != 0, f32(-127) / mx, f32(0)).astype(f32)
        d = np.where(isc != 0, f32(1) / isc, f32(0)).astype(f32)
    q = np.minimum(127, np.rint((isc * x).astype(f32)))
    return q, d


VEC_DOT_TYPE = {
    "F32": "F32", "F16": "F32", "BF16": "BF16",
    "Q8_0": "Q8_0", "Q4_0": "Q8_0", "Q5_0": "Q8_0", "IQ4_NL": "Q8_0", "MXFP4": "Q8_0",
    "Q4_1": "Q8_1", "Q5_1": "Q8_1",
    "Q2_K": "Q8_K", "Q3_K": "Q8_K", "Q4_K": "Q8_K", "Q5_K": "Q8_K", "Q6_K": "Q8_K",
    "IQ2_XXS": "Q8_K", "IQ2_XS": "Q8_K", "IQ3_XXS": "Q8_K", "IQ3_S": "Q8_K", "IQ2_S": "Q8_K",
    "IQ1_S": "Q8_K", "IQ1_M": "Q8_K", "IQ4_XS": "Q8_K",
}
MIN_OFFSET = {"Q4_1": (20, 2), "Q5_1": (24, 2)}   # block bytes, offset of the fp16 min m


def act_codes(h, tensor, policy):
    """How ggml's CPU backend quantises the activations for this weight: (integer codes (n, nb, B),
    fp16 block scales as used in the dot product (n, nb, 1), or None for Q8_K, whose scales are float32
    and so carry no rounding boundary), or None when the activations are not quantised to integers (F32,
    BF16). Used to count where two activation rows quantise differently."""
    vt = VEC_DOT_TYPE.get(tensor.tensor_type.name)
    if vt is None:
        raise SystemExit(f"no ggml vec_dot_type emulation for weight type {tensor.tensor_type.name} ({tensor.name})")
    if vt in ("F32", "BF16"):
        return None
    if vt == "Q8_K":
        return q8_k_blocks(h)[0], None
    q, d = q8_0_blocks(h, policy)
    return q, fp16r(d)


def emul_matmul(h, tensor, W, policy):
    """h: (n, K) activations; tensor: gguf ReaderTensor of the weight; W: (rows, K) dequantised float64."""
    tname = tensor.tensor_type.name
    vt = VEC_DOT_TYPE.get(tname)
    if vt is None:
        raise SystemExit(f"no ggml vec_dot_type emulation for weight type {tname} ({tensor.name})")
    if vt == "F32":
        return np.asarray(h, f32).astype(np.float64) @ W.T
    if vt == "BF16":
        return bf16r(h).astype(np.float64) @ W.T
    if vt == "Q8_K":
        q, d = q8_k_blocks(h)
        return (q * d).reshape(h.shape).astype(np.float64) @ W.T
    q, d = q8_0_blocks(h, policy)
    d16 = fp16r(d)
    out = (q * d16).reshape(h.shape).astype(np.float64) @ W.T
    if vt == "Q8_1":
        bb, off = MIN_OFFSET[tname]
        raw = np.asarray(tensor.data, np.uint8).reshape(W.shape[0], -1, bb)
        m = raw[:, :, off:off + 2].copy().view(np.float16)[..., 0].astype(np.float64)   # (rows, nb)
        qsum = q.sum(axis=2)                                                            # (n, nb)
        s = fp16r((d[..., 0] * qsum).astype(f32)).astype(np.float64)
        out += (s - d16[..., 0].astype(np.float64) * qsum) @ m.T
    return out
