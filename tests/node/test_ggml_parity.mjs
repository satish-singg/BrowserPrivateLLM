// The engine's Q8_0 quantiser and matmul against the pinned ggml itself (bpl_reference kernels mode):
//   - each of our three quantiser policies against ggml's reference quantiser and the CPU backend's
//     optimised quantiser: the matching policy must give identical int8 values and fp16 scales
//   - our matmul (fed by the policy that matches the CPU backend) against the CPU backend's vec_dot,
//     within the per-row term bound; rows that are bit-identical are counted and reported
// Needs build/reference/bpl_reference (scripts/02_build_reference.sh --tiny-only builds it); without
// it the test reports SKIP and passes.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { loadSingle, ensure, align, rng, makeCase, loadTensor, LAYOUT, POLICY, quantizeBlockRef, f16ToF32, check, finish, fmt, RELAXED_SUPPORTED, ROOT } from './common.mjs';

const BIN = new URL('build/reference/bpl_reference', ROOT);
if (!fs.existsSync(BIN)) {
  console.log('SKIP  build/reference/bpl_reference not built (run: bash scripts/02_build_reference.sh --tiny-only)');
  finish('test_ggml_parity');
  process.exit(0);
}

// Cases: Qwen3 row lengths; activations with exact ties, Gaussian, wide dynamic range, tiny values.
const R = rng(31337);
function activations(K, kind) {
  const x = new Float32Array(K);
  for (let k = 0; k < K; k++) {
    const g = R.gauss();
    x[k] = kind === 'gauss' ? g * 3 : kind === 'wide' ? g * 10 ** (R.uni() * 10 - 5) : kind === 'tiny' ? g * 1e-30 : g * 1e5;
  }
  for (let b = 0; b < K / 32; b += 7) {                       // blocks of exact ties: amax 127 makes id = 1
    x[b * 32] = 127;
    for (let j = 1; j < 32; j++) x[b * 32 + j] = (j % 11) - 5.5;
  }
  return x;
}
const CASES = [[64, 1024, 'gauss'], [48, 3072, 'gauss'], [32, 1024, 'wide'], [16, 2048, 'tiny'], [16, 1024, 'large']];
const cases = CASES.map(([N, K, kind], i) => ({ N, K, kind, gguf: makeCase(N, K, 100 + i, true).gguf, x: activations(K, kind) }));

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bpl-ggml-'));
const parts = [Buffer.from('BPLK'), Buffer.from(new Uint32Array([1, cases.length]).buffer)];
for (const c of cases) parts.push(Buffer.from(new Uint32Array([c.N, c.K]).buffer), Buffer.from(c.gguf), Buffer.from(c.x.buffer));
fs.writeFileSync(path.join(dir, 'in.bin'), Buffer.concat(parts));
const log = execFileSync(BIN.pathname, ['kernels', '--in', path.join(dir, 'in.bin'), '--out', path.join(dir, 'out.bin')], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
const policyName = execFileSync(BIN.pathname, ['policy'], { encoding: 'utf8' }).trim();
const cpuPolicy = { ggml_ref: POLICY.GGML_REF, x86: POLICY.GGML_X86, arm: POLICY.GGML_ARM }[policyName];
void log;
console.log(`ggml CPU backend quantiser policy: ${policyName}`);
check(cpuPolicy !== undefined, `the pinned ggml CPU quantiser matches one of the three policies (${policyName})`);

const out = fs.readFileSync(path.join(dir, 'out.bin'));
let o = 12;
const blocks = (K) => { const b = out.subarray(o, o + (K / 32) * 34); o += (K / 32) * 34; return b; };
const results = cases.map((c) => { const ref = blocks(c.K), cpu = blocks(c.K); const dots = new Float32Array(out.buffer.slice(out.byteOffset + o, out.byteOffset + o + c.N * 4)); o += c.N * 4; return { ref, cpu, dots }; });
check(o === out.length, 'ggml output has the expected size');
fs.rmSync(dir, { recursive: true });

function sameBlocks(ggmlBlocks, K, x, policy) {
  for (let b = 0; b < K / 32; b++) {
    const { d, q } = quantizeBlockRef(x.subarray(b * 32, b * 32 + 32), policy);
    const gb = ggmlBlocks.subarray(b * 34, b * 34 + 34), gd = f16ToF32(gb[0] | (gb[1] << 8));
    if (!Object.is(gd, d)) return false;
    for (let j = 0; j < 32; j++) if (((gb[2 + j] << 24) >> 24) !== q[j]) return false;
  }
  return true;
}

const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
cases.forEach((c, i) => {
  const tag = `${c.N}x${c.K} ${c.kind}`, nb = c.K / 32;
  check(sameBlocks(results[i].ref, c.K, c.x, POLICY.GGML_REF), `${tag}: GGML_REF policy identical to ggml quantize_row_q8_0_ref (int8 values and fp16 scales)`);
  if (cpuPolicy !== undefined) check(sameBlocks(results[i].cpu, c.K, c.x, cpuPolicy), `${tag}: ${policyName} policy identical to the ggml CPU backend's quantiser`);
  for (const name of builds) {
    if (name === 'q8_0_relaxed') continue;                       // the cases contain -128 weights: exact builds only
    const { ex, mem } = loadSingle(name);
    const heap = { p: align(ex.__heap_base.value) };
    const { T } = loadTensor(ex, mem, heap, c.gguf, c.N, c.K, LAYOUT.GGUF);
    const X = align(heap.p), XQ = align(X + c.K * 4), XS = align(XQ + c.K), OUT = align(XS + nb * 4);
    ensure(mem, OUT + c.N * 4 + 65536);
    new Float32Array(mem.buffer, X, c.K).set(c.x);
    const st = ex.bpl_quantize_x_q8_0(X, c.K, XQ, XS, cpuPolicy ?? 0) || ex.bpl_matmul_q8_0(T, XQ, XS, OUT, 0, c.N);
    const xq = new Int8Array(mem.buffer, XQ, c.K), xs = new Float32Array(mem.buffer, XS, nb), got = new Float32Array(mem.buffer, OUT, c.N);
    let worst = 0, identical = 0;
    for (let r = 0; r < c.N; r++) {
      let mag = 0;
      for (let b = 0; b < nb; b++) {
        const w = c.gguf.subarray((r * nb + b) * 34, (r * nb + b) * 34 + 34), dw = Math.abs(f16ToF32(w[0] | (w[1] << 8)) * xs[b]);
        let a = 0; for (let j = 0; j < 32; j++) a += Math.abs(((w[2 + j] << 24) >> 24) * xq[b * 32 + j]);
        mag += a * dw;
      }
      const e = Math.abs(got[r] - results[i].dots[r]) / (1e-5 * mag + 1e-30);
      if (e > worst) worst = e;
      if (Object.is(got[r], results[i].dots[r])) identical++;
    }
    check(st === 0 && worst <= 1, `${tag} ${name}: matmul within 1e-5 of each row's term sum of ggml's vec_dot (max scaled ${fmt(worst, 4)}; ${identical}/${c.N} rows bit-identical)`);
  }
});
finish('test_ggml_parity');
