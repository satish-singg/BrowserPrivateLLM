// Shared helpers for the Node test and benchmark scripts.
import fs from 'node:fs';

export const ROOT = new URL('../../', import.meta.url);
export const buildPath = (name) => new URL(`build/${name}.wasm`, ROOT);

// Relaxed SIMD support of the running engine: does it accept the relaxed build at all?
export const RELAXED_SUPPORTED = WebAssembly.validate(fs.readFileSync(new URL('build/q8_0_relaxed.wasm', ROOT)));

export function loadSingle(name) {
  const mod = new WebAssembly.Module(fs.readFileSync(buildPath(name)));
  const inst = new WebAssembly.Instance(mod, {});
  return { mod, ex: inst.exports, mem: inst.exports.memory };
}

// Grow a memory so that at least `bytes` are addressable; returns fresh views.
export function ensure(mem, bytes) {
  const cur = mem.buffer.byteLength;
  if (bytes > cur) mem.grow(Math.ceil((bytes - cur) / 65536));
  return views(mem);
}
export const views = (mem) => ({
  u8: new Uint8Array(mem.buffer), i8: new Int8Array(mem.buffer),
  f32: new Float32Array(mem.buffer), u32: new Uint32Array(mem.buffer), dv: new DataView(mem.buffer),
});
export const align = (x, a = 64) => Math.ceil(x / a) * a;

// Deterministic PRNG (xorshift32) and a roughly Gaussian draw.
export function rng(seed) {
  let s = seed >>> 0 || 1;
  const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
  const uni = () => next() / 4294967296;
  const gauss = () => { let t = 0; for (let i = 0; i < 4; i++) t += uni(); return (t - 2) * 1.7320508; };
  return { next, uni, gauss };
}

// IEEE binary16 helpers (reference implementations, independent of the kernel code).
const f32buf = new Float32Array(1), u32buf = new Uint32Array(f32buf.buffer);
export function f32ToF16(x) {                       // round to nearest even
  f32buf[0] = x; const u = u32buf[0];
  const s = (u >>> 16) & 0x8000, e = (u >>> 23) & 0xff, m = u & 0x7fffff;
  if (e === 0xff) return s | 0x7c00 | (m ? 0x200 : 0);
  let exp = e - 127 + 15;
  if (exp >= 0x1f) return s | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return s;
    const mm = (m | 0x800000) >>> 0, shift = 14 - exp;
    let h = mm >>> shift; const rem = mm & ((1 << shift) - 1), half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return s | h;
  }
  let h = (exp << 10) | (m >>> 13); const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return s | h;
}
export function f16ToF32(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >>> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0x1f) return m ? NaN : s * Infinity;
  if (e === 0) return s * m * 2 ** -24;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// The three quantisers of the pinned ggml (engine/kernels/q8_0.c): d = amax/127 per block, scale stored
// as fp16; q = round(x * id). REF: id = 1/d, ties away from zero; X86: id = 127/amax, ties to even;
// ARM: id = 1/d, ties to even. Returns d as the fp16-rounded scale (what the dot product uses).
export const POLICY = { GGML_REF: 0, GGML_X86: 1, GGML_ARM: 2 };
const fr = Math.fround;
const roundAway = (v) => (v < 0 ? -Math.floor(-v + 0.5) : Math.floor(v + 0.5));
const roundEven = (v) => { const f = Math.floor(v), r = v - f; return r > 0.5 ? f + 1 : r < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
export function quantizeBlockRef(x /* 32 floats */, policy = POLICY.GGML_REF) {
  let amax = 0; for (const v of x) amax = Math.max(amax, Math.abs(fr(v)));
  const d = fr(amax / 127);
  const id = policy === POLICY.GGML_X86 ? (amax !== 0 ? fr(127 / amax) : 0) : (d !== 0 ? fr(1 / d) : 0);
  const h = f32ToF16(d), q = new Int8Array(32);
  for (let j = 0; j < 32; j++) {
    const v = fr(fr(x[j]) * id);
    const r = !Number.isFinite(id) ? 0 : policy === POLICY.GGML_REF ? roundAway(v) : roundEven(v);
    q[j] = Math.max(-127, Math.min(127, r));
  }
  return { d: f16ToF32(h), h, q, dRaw: d };
}

// Error metrics over a whole output vector. Each element i passes when
//   |ref[i] - got[i]| <= rtol * mag[i] + tiny
// where mag[i] is the sum of absolute values of the terms that make up ref[i] (the scale that
// float rounding error follows). Without mag, the mixed tolerance atol + rtol * |ref[i]| is used
// with atol = rtol * rms(ref).
export function compare(ref, got, { mag = null, rtol = 1e-5 } = {}) {
  const n = ref.length; let ss = 0;
  for (let i = 0; i < n; i++) ss += ref[i] * ref[i];
  const atol = rtol * Math.sqrt(ss / n);
  let maxAbs = 0, sumAbs = 0, maxScaled = 0, dot = 0, gg = 0, nonFinite = 0;
  for (let i = 0; i < n; i++) {
    const g = got[i];
    if (!Number.isFinite(g)) { nonFinite++; continue; }
    const d = Math.abs(ref[i] - g);
    const tol = mag ? rtol * mag[i] + 1e-30 : atol + rtol * Math.abs(ref[i]);
    maxAbs = Math.max(maxAbs, d); sumAbs += d;
    maxScaled = Math.max(maxScaled, d / tol);
    dot += ref[i] * g; gg += g * g;
  }
  const cosine = ss && gg ? dot / Math.sqrt(ss * gg) : (ss === gg ? 1 : 0);
  return { n, maxAbs, meanAbs: sumAbs / n, maxScaled, cosine, nonFinite, pass: nonFinite === 0 && maxScaled <= 1 };
}

export function bitEqual(a, b) {
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}

export const fmt = (x, d = 2) => (typeof x === 'number' ? (Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(d) : x.toFixed(d)) : String(x));

let failures = 0;
export function check(ok, label) {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}`);
  if (!ok) failures++;
}
export function finish(name) {
  if (failures) { console.log(`${name}: ${failures} check(s) FAILED`); process.exit(1); }
  console.log(`${name}: all checks passed`);
}

// ---- checked-API helpers -------------------------------------------------------------------
export const STATUS = {
  0: 'OK', [-2]: 'NONFINITE_SCALE', [-3]: 'BAD_K', [-4]: 'NONFINITE_INPUT', [-5]: 'RANGE', [-6]: 'BOUNDS',
  [-7]: 'ALIAS', [-8]: 'STATE', [-9]: 'PARTIAL_BLOCK', [-10]: 'NEEDS_EXACT_BUILD', [-11]: 'OVERRUN', [-12]: 'ARENA',
  [-13]: 'ALIGN', [-14]: 'BAD_ACTIVATION', [-15]: 'SCALE_OVERFLOW', [-16]: 'FULL',
};
export const LAYOUT = { GGUF: 1, ROWS: 2 };
export const TSTATE = { UNALLOCATED: 0, INGESTING: 1, READY: 2, INVALID: 3 };
export const TFLAG = { NEG128: 1, NEG_SCALE: 2, SUBNORMAL_SCALE: 4 };

// Mirror of make_case() in tests/native/test_kernels.c: GGUF Q8_0 bytes and f32 activations.
export function makeCase(N, K, seed, allowNeg128 = true) {
  const nb = K / 32, nblocks = N * nb, gguf = new Uint8Array(nblocks * 34), x = new Float32Array(K);
  let s = seed >>> 0 || 1;
  const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
  for (let i = 0; i < nblocks; i++) {
    const o = i * 34;
    let d = 0x1000 + (next() % 0x1800);
    if (i % 97 === 5) d = 0x0001 + (next() % 0x3ff);
    if (i % 89 === 3) d |= 0x8000;
    gguf[o] = d & 0xff; gguf[o + 1] = d >>> 8;
    for (let j = 0; j < 32; j += 4) {
      const v = next();
      for (let k = 0; k < 4; k++) gguf[o + 2 + j + k] = ((((v >>> (8 * k)) & 0xff) % 255) - 127) & 0xff;
    }
    if (allowNeg128 && i % 1000 === 7) gguf[o + 2] = 0x80;
  }
  for (let k = 0; k < K; k++) x[k] = ((next() % 20001) - 10000) / 1024;
  return { gguf, x };
}

// Load a GGUF Q8_0 matrix into a module as a READY tensor through the checked API.
// Allocates from `heap` (an object { p }) inside the module's memory; returns pointers.
export function loadTensor(ex, mem, heap, gguf, N, K, layout = LAYOUT.ROWS, chunk = 1 << 22) {
  const T = align(heap.p); heap.p = T + ex.bpl_tensor_sizeof();
  const D = align(heap.p); heap.p = D + gguf.length;
  const S = align(heap.p); heap.p = S + chunk + 64;
  ensure(mem, heap.p + 65536);
  const st = ex.bpl_tensor_init_q8_0(T, D, gguf.length, N, K, layout);
  if (st !== 0) throw new Error(`bpl_tensor_init_q8_0: ${STATUS[st]}`);
  let have = 0;
  for (let off = 0; off < gguf.length;) {
    const take = Math.min(chunk - have, gguf.length - off);
    new Uint8Array(mem.buffer, S + have, take).set(gguf.subarray(off, off + take));
    have += take; off += take;
    const whole = have - (have % 34);
    if (whole) {
      const e = ex.bpl_tensor_ingest_q8_0(T, S, whole);
      if (e !== 0) throw new Error(`bpl_tensor_ingest_q8_0: ${STATUS[e]}`);
      new Uint8Array(mem.buffer).copyWithin(S, S + whole, S + have); have -= whole;
    }
  }
  return { T, D };
}
