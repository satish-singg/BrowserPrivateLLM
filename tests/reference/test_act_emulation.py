#!/usr/bin/env python3
"""tools/reference/ggml_emul.py against the pinned ggml itself (bpl_reference actquant).

The CPU backend's activation quantisers for Q8_0, Q8_1 and Q8_K are run on rows with Gaussian,
wide-range, tiny and large values, exact ties and outliers; the emulation must reproduce every int8
value and every scale (fp16 d for Q8_0/Q8_1, fp16 s for Q8_1, f32 d for Q8_K) exactly, and the Q8_K
block sums. The k-quant dot products themselves are covered end to end by the layer-local check on
the tiny k-quant model (tools/reference/dense_layers.py).

Needs build/reference/bpl_reference and .tools/llama.cpp-*/gguf-py; skips (and passes) without them.
Usage: test_act_emulation.py ROOT
"""
import glob, os, subprocess, sys, tempfile

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.path.join(ROOT, "build/reference/bpl_reference")
LL = sorted(glob.glob(os.path.join(ROOT, ".tools/llama.cpp-*")))
if not os.path.exists(BIN) or not LL:
    print("SKIP  build/reference/bpl_reference not built (run: bash scripts/02_build_reference.sh --tiny-only)")
    print("test_act_emulation: all checks passed")
    sys.exit(0)
sys.path.insert(0, os.path.join(LL[-1], "gguf-py"))
sys.path.insert(0, os.path.join(ROOT, "tools/reference"))
import numpy as np  # noqa: E402
from ggml_emul import q8_0_blocks, q8_k_blocks, fp16r  # noqa: E402

failures = 0


def check(ok, label):
    global failures
    print(("PASS  " if ok else "FAIL  ") + label)
    failures += 0 if ok else 1


R = np.random.default_rng(7)
K, rows = 1024, []
rows.append(R.standard_normal(K) * 3)
rows.append(R.standard_normal(K) * 10 ** R.uniform(-5, 5, K))
rows.append(R.standard_normal(K) * 1e-30)
rows.append(R.standard_normal(K) * 1e5)
r = R.standard_normal(K); r[::37] *= 3000; rows.append(r)                         # outliers, as at Qwen3's first positions
t = np.zeros(K); t[0::32] = 127; t[1::32] = 0.5; t[2::32] = -2.5; t[3::32] = 1.5; t[5::256] = -127; rows.append(t)   # exact ties
x = np.asarray(rows, np.float32)
n = len(x)
policy = subprocess.run([BIN, "policy"], capture_output=True, text=True, check=True).stdout.strip()
with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "in.bin"), "wb").write(b"BPLA" + np.array([1, n, K], "<u4").tobytes() + x.tobytes())
    subprocess.run([BIN, "actquant", "--in", os.path.join(d, "in.bin"), "--out", os.path.join(d, "out.bin")], check=True)
    out = open(os.path.join(d, "out.bin"), "rb").read()
o = 0
q8_0 = np.frombuffer(out, np.uint8, n * K // 32 * 34, o).reshape(n, K // 32, 34); o += q8_0.size
q8_1 = np.frombuffer(out, np.uint8, n * K // 32 * 36, o).reshape(n, K // 32, 36); o += q8_1.size
q8_k = np.frombuffer(out, np.uint8, n * K // 256 * 292, o).reshape(n, K // 256, 292); o += q8_k.size
check(o == len(out), f"ggml output size ({len(out)} bytes for {n} rows of {K})")

q, dd = q8_0_blocks(x, policy)
gd = q8_0[:, :, 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
gq = q8_0[:, :, 2:].view(np.int8)
check(np.array_equal(gq, q.astype(np.int8)) and np.array_equal(gd, fp16r(dd)[..., 0]),
      f"Q8_0 ({policy} policy): int8 values and fp16 scales identical to the ggml CPU quantiser")
gd1 = q8_1[:, :, 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
gs1 = q8_1[:, :, 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
gq1 = q8_1[:, :, 4:].view(np.int8)
s_emul = fp16r((dd[..., 0] * q.sum(axis=2)).astype(np.float32))
check(np.array_equal(gq1, q.astype(np.int8)) and np.array_equal(gd1, fp16r(dd)[..., 0]) and np.array_equal(gs1, s_emul),
      "Q8_1: same int8 values and scale as Q8_0, and s = fp16(d * sum q) identical to ggml")
qk, dk = q8_k_blocks(x)
gdk = q8_k[:, :, 0:4].copy().view(np.float32)[..., 0]
gqk = q8_k[:, :, 4:260].view(np.int8)
gbs = q8_k[:, :, 260:292].copy().view(np.int16)
bs = qk.reshape(n, K // 256, 16, 16).sum(axis=3)
check(np.array_equal(gqk, qk.astype(np.int8)) and np.array_equal(gdk, dk[..., 0]) and np.array_equal(gbs, bs.astype(np.int16)),
      "Q8_K: int8 values, f32 scales and 16-value block sums identical to ggml quantize_row_q8_K")

if failures:
    print(f"test_act_emulation: {failures} check(s) FAILED")
    sys.exit(1)
print("test_act_emulation: all checks passed")
