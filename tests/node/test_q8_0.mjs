// Q8_0 correctness: activation quantiser, GGUF -> Rows repack and validation, and both matmul
// layouts in every build, checked on EVERY output row against a float64 reference.
import {
  loadSingle, ensure, align, rng, f32ToF16, f16ToF32, quantizeBlockRef, compare, bitEqual,
  check, finish, fmt, RELAXED_SUPPORTED, PROBE_EXPECTED,
} from './common.mjs';

const SHAPES = [{ N: 1536, K: 1024 }, { N: 512, K: 3072 }];   // Qwen3-0.6B row lengths: 1024 and 3072
const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
if (!RELAXED_SUPPORTED) console.log('NOTE  relaxed SIMD not supported by this engine; relaxed build skipped');

// Build one GGUF Q8_0 matrix (bytes) plus the decoded weights used by the reference.
function makeMatrix(N, K, seed) {
  const nb = K / 32, R = rng(seed), gguf = new Uint8Array(N * nb * 34), dv = new DataView(gguf.buffer);
  const qAll = new Int8Array(N * K), dAll = new Float64Array(N * nb);
  const x = new Float32Array(32);
  for (let r = 0; r < N; r++) {
    const amp = r === 0 ? 0 : r === 1 ? 1e-3 : r === 2 ? 1e6 : 10 ** (R.uni() * 4 - 3);   // zero, subnormal-scale, near-max-scale, mixed rows
    for (let b = 0; b < nb; b++) {
      for (let j = 0; j < 32; j++) x[j] = R.gauss() * amp;
      const { d, q } = quantizeBlockRef(x), h = f32ToF16(d), o = (r * nb + b) * 34;
      dv.setUint16(o, h, true);
      for (let j = 0; j < 32; j++) { gguf[o + 2 + j] = q[j] & 0xff; qAll[r * K + b * 32 + j] = q[j]; }
      dAll[r * nb + b] = f16ToF32(h);
    }
  }
  return { gguf, qAll, dAll };
}

for (const { N, K } of SHAPES) {
  const nb = K / 32, stride = K + nb * 2;
  const { gguf, qAll, dAll } = makeMatrix(N, K, 0x51A7 + K);
  const R = rng(99 + K), xin = new Float32Array(K);
  for (let k = 0; k < K; k++) xin[k] = R.gauss() * 3;
  // Adversarial first block: amax 127 makes d = 1, so these hit the .5 rounding boundaries exactly.
  [127, 0.5, 1.5, -2.5, 0.49999997, -0.49999997, 126.5, -126.5, 0, -0].forEach((v, j) => { xin[j] = v; });

  // JS reference for the activation quantiser.
  const xqRef = new Int8Array(K), xsRef = new Float32Array(nb);
  for (let b = 0; b < nb; b++) { const { d, q } = quantizeBlockRef(xin.subarray(b * 32, b * 32 + 32)); xsRef[b] = d; xqRef.set(q, b * 32); }
  const ref = new Float64Array(N), mag = new Float64Array(N);   // mag: sum of |terms| per row
  for (let r = 0; r < N; r++) {
    let s = 0, a = 0;
    for (let b = 0; b < nb; b++) {
      let dot = 0, adot = 0;
      for (let j = 0; j < 32; j++) { const p = qAll[r * K + b * 32 + j] * xqRef[b * 32 + j]; dot += p; adot += Math.abs(p); }
      const sc = Math.abs(dAll[r * nb + b] * xsRef[b]);
      s += dot * dAll[r * nb + b] * xsRef[b]; a += adot * sc;
    }
    ref[r] = s; mag[r] = a;
  }

  for (const name of builds) {
    const { ex, mem } = loadSingle(name);
    const base = align(ex.__heap_base.value);
    const W = base, RW = align(W + gguf.length), XIN = align(RW + N * stride), XQ = align(XIN + K * 4),
      XS = align(XQ + K), OG = align(XS + nb * 4), OR = align(OG + N * 4), END = OR + N * 4;
    const v = ensure(mem, END + 65536);
    v.u8.set(gguf, W);
    new Float32Array(mem.buffer, XIN, K).set(xin);
    const tag = `${name} N=${N} K=${K}`;

    ex.quantize_x_q8_0(XIN, K, XQ, XS);
    const xq = new Int8Array(mem.buffer, XQ, K), xs = new Float32Array(mem.buffer, XS, nb);
    check(xq.every((q, i) => q === xqRef[i]) && xs.every((d, i) => Object.is(d, xsRef[i])),
      `${tag}: quantize_x_q8_0 matches the ggml reference exactly (incl. .5 boundaries)`);
    check(xq.every((q) => q >= -127 && q <= 127), `${tag}: activations stay within [-127, 127]`);

    check(ex.rows_stride_q8_0(K) === stride, `${tag}: row stride ${stride} bytes`);
    check(ex.repack_q8_0_rows(W, RW, N, K) === 0, `${tag}: repack GGUF -> Rows accepted`);

    ex.matmul_q8_0_gguf(W, XQ, XS, OG, K, 0, N);
    ex.matmul_q8_0_rows(RW, XQ, XS, OR, K, 0, N);
    const outG = new Float32Array(mem.buffer, OG, N), outR = new Float32Array(mem.buffer, OR, N);
    const m = compare(ref, outG, { mag });
    check(m.pass, `${tag}: all ${N} rows within 1e-5 of each row's magnitude (max scaled ${fmt(m.maxScaled, 3)}, max abs ${fmt(m.maxAbs, 3)}, ` +
      `mean abs ${fmt(m.meanAbs, 3)}, cosine ${m.cosine.toFixed(9)})`);
    check(bitEqual(outG, outR), `${tag}: Rows layout output bit-identical to GGUF layout`);
    check(outG[0] === 0, `${tag}: all-zero row gives exactly 0`);
    const single = new Float32Array(N);
    for (let r = 0; r < N; r++) { ex.matmul_q8_0_rows(RW, XQ, XS, OG, K, r, r + 1); single[r] = new Float32Array(mem.buffer, OG, N)[r]; }
    check(bitEqual(single, outR), `${tag}: each row computed alone equals its value in a group of four`);
    check(ex.probe_block_dot() === PROBE_EXPECTED, `${tag}: probe_block_dot = ${PROBE_EXPECTED} (exact integer result)`);
  }
}

// Repack validation on single-block matrices.
{
  for (const name of builds) {
  const { ex, mem } = loadSingle(name);
  console.log(`repack validation: ${name}`);
  const base = align(ex.__heap_base.value), v = ensure(mem, base + 4096);
  const one = (d, q, pos = 0) => { v.dv.setUint16(base, d, true); for (let j = 0; j < 32; j++) v.i8[base + 2 + j] = j - 16; v.i8[base + 2 + pos] = q; return ex.repack_q8_0_rows(base, base + 256, 1, 32); };
  check(one(0x3c00, -128, 0) === -1, 'repack rejects a weight of -128 in the first half of a block (error -1)');
  check(one(0x3c00, -128, 27) === -1, 'repack rejects a weight of -128 in the second half of a block (error -1)');
  check(one(0x7c00, 0) === -2, 'repack rejects an Inf scale (error -2)');
  check(one(0x7e00, 0) === -2, 'repack rejects a NaN scale (error -2)');
  check(one(0x0001, 0) === 0, 'repack accepts a subnormal scale');
  check(one(0x8000, 0) === 0, 'repack accepts a negative-zero scale');
  check(ex.repack_q8_0_rows(base, base + 256, 1, 48) === -3, 'repack rejects K not a multiple of 32 (error -3)');
  check(ex.repack_q8_0_rows(base, base + 256, 1, 0) === -3, 'repack rejects K = 0 (error -3)');
  }
}

finish('test_q8_0');
