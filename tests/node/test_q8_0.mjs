// Q8_0 through the checked API in every WebAssembly build: the three ggml activation quantisers,
// matmul on every row against float64, both layouts, four-row groups against single rows, special
// rows, the relaxed-SIMD probe, and wasm-specific contract checks (memory bounds, growth).
import {
  loadSingle, ensure, align, rng, f32ToF16, f16ToF32, quantizeBlockRef, compare, bitEqual,
  check, finish, fmt, RELAXED_SUPPORTED, loadTensor, LAYOUT, STATUS, TSTATE, POLICY,
} from './common.mjs';

const SHAPES = [{ N: 1536, K: 1024 }, { N: 512, K: 3072 }];   // Qwen3-0.6B row lengths: 1024 and 3072
const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
if (!RELAXED_SUPPORTED) console.log('NOTE  relaxed SIMD not supported by this engine; relaxed build skipped');

// GGUF Q8_0 matrix (no -128 values, so the relaxed build runs it too) plus decoded weights.
function makeMatrix(N, K, seed) {
  const nb = K / 32, R = rng(seed), gguf = new Uint8Array(N * nb * 34), dv = new DataView(gguf.buffer);
  const qAll = new Int8Array(N * K), dAll = new Float64Array(N * nb), x = new Float32Array(32);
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
  const nb = K / 32;
  const { gguf, qAll, dAll } = makeMatrix(N, K, 0x51A7 + K);
  const R = rng(99 + K), xin = new Float32Array(K);
  for (let k = 0; k < K; k++) xin[k] = R.gauss() * 3;
  // Adversarial first block: amax 127 makes d = 1, so these hit the .5 rounding boundaries exactly.
  [127, 0.5, 1.5, -2.5, 0.49999997, -0.49999997, 126.5, -126.5, 0, -0].forEach((v, j) => { xin[j] = v; });

  const xqRef = new Int8Array(K), xsRef = new Float32Array(nb);
  for (let b = 0; b < nb; b++) { const { d, q } = quantizeBlockRef(xin.subarray(b * 32, b * 32 + 32)); xsRef[b] = d; xqRef.set(q, b * 32); }
  const ref = new Float64Array(N), mag = new Float64Array(N);
  for (let r = 0; r < N; r++) {
    let s = 0, a = 0;
    for (let b = 0; b < nb; b++) {
      let dot = 0, adot = 0;
      for (let j = 0; j < 32; j++) { const p = qAll[r * K + b * 32 + j] * xqRef[b * 32 + j]; dot += p; adot += Math.abs(p); }
      s += dot * dAll[r * nb + b] * xsRef[b]; a += adot * Math.abs(dAll[r * nb + b] * xsRef[b]);
    }
    ref[r] = s; mag[r] = a;
  }

  for (const name of builds) {
    const { ex, mem } = loadSingle(name);
    const heap = { p: align(ex.__heap_base.value) };
    const tag = `${name} N=${N} K=${K}`;
    const rowsT = loadTensor(ex, mem, heap, gguf, N, K, LAYOUT.ROWS, 4093 * 3);
    const ggufT = loadTensor(ex, mem, heap, gguf, N, K, LAYOUT.GGUF);
    check(ex.bpl_tensor_state(rowsT.T) === TSTATE.READY && ex.bpl_tensor_state(ggufT.T) === TSTATE.READY, `${tag}: both layouts READY after chunked ingest`);
    const XIN = align(heap.p), XQ = align(XIN + K * 4), XS = align(XQ + K), OG = align(XS + nb * 4), OR = align(OG + N * 4), O1 = align(OR + N * 4);
    heap.p = O1 + N * 4; ensure(mem, heap.p + 65536);
    new Float32Array(mem.buffer, XIN, K).set(xin);

    for (const [pname, pol] of Object.entries(POLICY)) {
      const pq = new Int8Array(K), ps = new Float32Array(nb);
      for (let b = 0; b < nb; b++) { const { d, q } = quantizeBlockRef(xin.subarray(b * 32, b * 32 + 32), pol); ps[b] = d; pq.set(q, b * 32); }
      check(ex.bpl_quantize_x_q8_0(XIN, K, XQ, XS, pol) === 0, `${tag}: quantize (${pname})`);
      const gq = new Int8Array(mem.buffer, XQ, K), gs = new Float32Array(mem.buffer, XS, nb);
      check(gq.every((q, i) => q === pq[i]) && gs.every((d, i) => Object.is(d, ps[i])),
        `${tag}: ${pname} quantiser matches its JavaScript port exactly (int8 values, fp16-rounded scales, .5 boundaries)`);
    }
    check(ex.bpl_quantize_x_q8_0(XIN, K, XQ, XS, POLICY.GGML_REF) === 0, `${tag}: quantize (GGML_REF) for the matmul`);

    check(ex.bpl_matmul_q8_0(ggufT.T, XQ, XS, OG, 0, N) === 0 && ex.bpl_matmul_q8_0(rowsT.T, XQ, XS, OR, 0, N) === 0, `${tag}: checked matmul, both layouts`);
    const outG = new Float32Array(mem.buffer, OG, N), outR = new Float32Array(mem.buffer, OR, N);
    const m = compare(ref, outG, { mag });
    check(m.pass, `${tag}: all ${N} rows within 1e-5 of each row's magnitude (max scaled ${fmt(m.maxScaled, 3)}, cosine ${m.cosine.toFixed(9)})`);
    check(bitEqual(outG, outR), `${tag}: Rows layout bit-identical to GGUF layout`);
    check(outG[0] === 0, `${tag}: all-zero row gives exactly 0`);
    for (let r = 0; r < N; r++) ex.bpl_matmul_q8_0(rowsT.T, XQ, XS, O1, r, r + 1);
    check(bitEqual(new Float32Array(mem.buffer, O1, N), outR), `${tag}: each row computed alone equals its value in a group of four`);
  }
}

// Relaxed-SIMD capability probe: 8 x 128 adversarial rows, exact integer answers.
for (const name of builds) {
  const { ex, mem } = loadSingle(name);
  const O = align(ex.__heap_base.value); ensure(mem, O + 64);
  ex.bpl_probe_matmul(O);
  const w = new Int8Array(mem.buffer, ex.bpl_probe_w(), 8 * 136), x = new Int8Array(mem.buffer, ex.bpl_probe_x(), 128);
  const got = new Float32Array(mem.buffer, O, 8);
  let ok = true;
  for (let r = 0; r < 8; r++) { let s = 0; for (let j = 0; j < 128; j++) s += w[r * 136 + j] * x[j]; if (got[r] !== s) ok = false; }
  check(ok, `${name}: probe matmul gives the exact integer answer on all 8 adversarial rows`);
}

// WebAssembly contract checks: memory bounds follow memory growth.
{
  const { ex, mem } = loadSingle('q8_0_simd');
  const heap = { p: align(ex.__heap_base.value) };
  const { gguf } = makeMatrix(4, 64, 3);
  const { T } = loadTensor(ex, mem, heap, gguf, 4, 64, LAYOUT.ROWS);
  const XQ = align(heap.p), XS = align(XQ + 64), X = align(XS + 8);
  ensure(mem, X + 256 + 65536);
  new Float32Array(mem.buffer, X, 64).fill(1.5);
  check(ex.bpl_quantize_x_q8_0(X, 64, XQ, XS, 0) === 0, 'wasm: quantize');
  const end = mem.buffer.byteLength;
  check(ex.bpl_matmul_q8_0(T, XQ, XS, end - 8, 0, 4) === -6, `wasm: output past the end of memory refused (${STATUS[-6]})`);
  mem.grow(1);
  check(ex.bpl_matmul_q8_0(T, XQ, XS, end - 8, 0, 4) === 0, 'wasm: the same output accepted after memory.grow (bounds read at each call)');
  check(ex.bpl_matmul_q8_0(T, XQ, XS, 0xFFFFFFF0 | 0, 0, 4) === -6, 'wasm: output pointer near 4 GiB refused without overflow');
  const hb = ex.__heap_base.value;
  check(ex.bpl_matmul_q8_0(T, XQ, XS, hb - 64, 0, 4) === -6, 'wasm: output below __heap_base (stack and static data) refused by the default arena');
  const mem32 = mem.buffer.byteLength;
  check(ex.bpl_arena_set(hb - 16, 1024n) === -6, 'wasm: arena may not be widened below __heap_base');
  check(ex.bpl_arena_set(X + 256, BigInt(mem32 - (X + 256))) === 0 && ex.bpl_matmul_q8_0(T, XQ, XS, end, 0, 4) === -8,
    'wasm: a narrowed arena excludes the region below it (the tensor descriptor is now outside: STATE)');
  check(ex.bpl_arena_set(hb, BigInt(mem32 - hb)) === 0 && ex.bpl_matmul_q8_0(T, XQ, XS, end, 0, 4) === 0, 'wasm: arena restored');
}

finish('test_q8_0');
