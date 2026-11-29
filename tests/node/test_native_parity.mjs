// WebAssembly builds against the native fixture (build/native_parity.bin, written by
// scripts/04_test_native.sh). The scalar build must be bit-identical to native on every case and
// row; SIMD128 and relaxed builds use other lane groupings, so they are checked to 1e-5 of each
// row's magnitude, and the relaxed build must refuse tensors that contain -128.
//
// Fixture format: "BPLP", u32 version = 1, u32 ncases, then per case u32 N, K, seed, r0, r1 and
// (r1 - r0) little-endian binary32 outputs.
import fs from 'node:fs';
import { loadSingle, ensure, align, check, finish, makeCase, loadTensor, LAYOUT, STATUS, RELAXED_SUPPORTED, ROOT } from './common.mjs';

const file = new URL('build/native_parity.bin', ROOT);
if (!fs.existsSync(file)) { console.log('FAIL  build/native_parity.bin missing: run scripts/04_test_native.sh first'); process.exit(1); }
const buf = fs.readFileSync(file), dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
check(buf.toString('latin1', 0, 4) === 'BPLP' && dv.getUint32(4, true) === 1, 'fixture magic and version');
const ncases = dv.getUint32(8, true);
const cases = []; let p = 12;
for (let c = 0; c < ncases; c++) {
  const [N, K, seed, r0, r1] = [0, 1, 2, 3, 4].map((i) => dv.getUint32(p + 4 * i, true)); p += 20;
  if (p + (r1 - r0) * 4 > buf.length) break;
  const out = new Float32Array(r1 - r0);
  for (let i = 0; i < out.length; i++) out[i] = dv.getFloat32(p + 4 * i, true);
  p += out.length * 4;
  cases.push({ N, K, seed, r0, r1, out });
}
check(cases.length === ncases && p === buf.length, `fixture size matches its ${ncases} cases exactly (${buf.length} bytes)`);

const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
for (const { N, K, seed, r0, r1, out: native } of cases) {
  const { gguf, x } = makeCase(N, K, seed, true);
  const mag = new Float64Array(N);                       // per-row magnitude bound from the fixture data
  for (const name of builds) {
    const { ex, mem } = loadSingle(name);
    const heap = { p: align(ex.__heap_base.value) };
    const { T } = loadTensor(ex, mem, heap, gguf, N, K, LAYOUT.ROWS);
    const X = align(heap.p), XQ = align(X + K * 4), XS = align(XQ + K), O = align(XS + K / 8);
    heap.p = O + N * 4; ensure(mem, heap.p + 65536);
    new Float32Array(mem.buffer, X, K).set(x);
    check(ex.bpl_quantize_x_q8_0(X, K, XQ, XS, 0) === 0, `${name} ${N}x${K}: quantize`);
    const st = ex.bpl_matmul_q8_0(T, XQ, XS, O, r0, r1);
    const tag = `${name} ${N}x${K}`;
    if (name === 'q8_0_relaxed' && (ex.bpl_tensor_flags(T) & 1)) {
      check(st === -10, `${tag}: relaxed build refuses a tensor containing -128 (${STATUS[st]})`);
      continue;
    }
    check(st === 0, `${tag}: checked matmul (${STATUS[st]})`);
    const got = new Float32Array(mem.buffer, O + r0 * 4, r1 - r0);
    if (name === 'q8_0_scalar') {
      const a = new Uint32Array(got.slice().buffer), b = new Uint32Array(native.slice().buffer);
      check(a.every((v, i) => v === b[i]), `${tag}: all ${r1 - r0} rows bit-identical to native`);
    } else {
      // Bound: 1e-5 of the row's sum of |terms|, estimated from the native output scale.
      let worst = 0;
      if (!mag[0]) {
        const xq = new Int8Array(mem.buffer, XQ, K), xs = new Float32Array(mem.buffer, XS, K / 32), nb = K / 32;
        const f16 = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e ? s * (1 + m / 1024) * 2 ** (e - 15) : s * m * 2 ** -24; };
        for (let r = r0; r < r1; r++) {
          let a = 0;
          for (let b = 0; b < nb; b++) {
            const o = (r * nb + b) * 34, sc = Math.abs(f16(gguf[o] | (gguf[o + 1] << 8)) * xs[b]);
            let ad = 0; for (let j = 0; j < 32; j++) ad += Math.abs(((gguf[o + 2 + j] << 24) >> 24) * xq[b * 32 + j]);
            a += ad * sc;
          }
          mag[r] = a;
        }
      }
      for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs(got[i] - native[i]) / (1e-5 * mag[r0 + i] + 1e-30));
      check(worst <= 1, `${tag}: all ${r1 - r0} rows within 1e-5 of the row magnitude of native (max scaled ${worst.toFixed(4)})`);
    }
  }
}
finish('test_native_parity');
