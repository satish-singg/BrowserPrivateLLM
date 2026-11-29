// Single-thread Q8_0 throughput, steady state, for every build and both weight layouts.
// Two sizes: 6.4 MiB (fits in cache) and at least 256 MiB per layout (streams from DRAM).
// The repack cost is reported too, since the Rows layout is only worth it if repack + kernel pay off.
import { loadSingle, ensure, align, rng, f32ToF16, quantizeBlockRef, fmt, RELAXED_SUPPORTED } from './common.mjs';

const K = 1024, nb = K / 32, stride = K + nb * 2;
const SIZES = [{ label: 'small (6.4 MiB)', N: 6144 }, { label: 'large (272 MiB)', N: 262144 }];
const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
const results = [];

for (const { label, N } of SIZES) {
  for (const name of builds) {
    const { ex, mem } = loadSingle(name);
    const W = align(ex.__heap_base.value), RW = align(W + N * nb * 34), XQ = align(RW + N * stride),
      XS = align(XQ + K), OUT = align(XS + nb * 4);
    const v = ensure(mem, OUT + N * 4 + 65536);
    const R = rng(11), scales = Array.from({ length: 64 }, () => f32ToF16(0.001 + R.uni() * 0.01));
    for (let blk = 0; blk < N * nb; blk++) {
      const o = W + blk * 34; v.dv.setUint16(o, scales[blk & 63], true);
      for (let j = 0; j < 32; j += 4) { const x = R.next(); for (let k = 0; k < 4; k++) v.u8[o + 2 + j + k] = ((((x >>> (8 * k)) & 0xff) % 255) - 127) & 0xff; }
    }
    const x = new Float32Array(K); for (let k = 0; k < K; k++) x[k] = R.gauss();
    for (let b = 0; b < nb; b++) { const { d, q } = quantizeBlockRef(x.subarray(b * 32, b * 32 + 32)); v.dv.setFloat32(XS + b * 4, d, true); for (let j = 0; j < 32; j++) v.u8[XQ + b * 32 + j] = q[j] & 0xff; }

    const t0 = performance.now();
    if (ex.repack_q8_0_rows(W, RW, N, K) !== 0) throw new Error('repack failed');
    const repackGBs = (N * stride) / ((performance.now() - t0) / 1000) / 1e9;
    const run = (fn, w) => {
      fn(w, XQ, XS, OUT, K, 0, N);                                   // warm-up
      let it = 0; const tb = performance.now();
      do { fn(w, XQ, XS, OUT, K, 0, N); it++; } while (performance.now() - tb < 1500);
      return (it * N * stride) / ((performance.now() - tb) / 1000) / 1e9;
    };
    const gguf = run(ex.matmul_q8_0_gguf, W), rows = run(ex.matmul_q8_0_rows, RW);
    results.push({ label, name, gguf, rows, repackGBs });
    console.log(`${label.padEnd(16)} ${name.padEnd(13)} GGUF ${fmt(gguf).padStart(6)} GB/s | Rows ${fmt(rows).padStart(6)} GB/s | repack ${fmt(repackGBs).padStart(6)} GB/s`);
  }
}
console.log('\nGB/s = weight bytes read per second, one thread, steady state (warm-up excluded).');
console.log('Repack runs once at load; at R GB/s it costs about 1/R seconds per GB of Q8_0 weights.');
