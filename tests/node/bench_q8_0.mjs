// Single-thread Q8_0 benchmark on the Qwen3-0.6B tensor shapes, every build, both layouts.
//
// Metric: nominal weight-stream throughput = tensor bytes / measured time (GB/s, 1e9 bytes). It is
// not a DRAM bandwidth measurement: caches, prefetching and the four-row reuse all affect it, and
// small tensors are partly cache-resident. Each value is the median of >= 20 timed observations of
// >= 50 ms each, after 3 warm-up calls; min, p10, p90 and max are reported too.
//
// Break-even: a Rows tensor costs extra at load (repacking instead of a straight copy) and saves time
// on every use. Qwen3 uses each weight tensor once per generated token, so the break-even point in
// tokens is (ingest_rows - ingest_gguf) / (call_gguf - call_rows).
//
// Environment: BPL_BENCH_JSON=<path> also writes all results as JSON.
import fs from 'node:fs';
import os from 'node:os';
import crypto from 'node:crypto';
import { loadSingle, ensure, align, fmt, RELAXED_SUPPORTED, makeCase, LAYOUT, ROOT, buildPath } from './common.mjs';

const SHAPES = [
  { name: 'attn_q', N: 2048, K: 1024 }, { name: 'attn_k / attn_v', N: 1024, K: 1024 }, { name: 'attn_output', N: 1024, K: 2048 },
  { name: 'ffn_gate / ffn_up', N: 3072, K: 1024 }, { name: 'ffn_down', N: 1024, K: 3072 }, { name: 'output (LM head)', N: 151936, K: 1024 },
];
const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
const SEED = 4242, WARMUP = 3, OBS = 20, MIN_OBS_MS = 50;

function physicalCores() {
  try {
    const t = fs.readFileSync('/proc/cpuinfo', 'utf8'), pairs = new Set();
    let phys = '0';
    for (const line of t.split('\n')) {
      const [k, v] = line.split(':').map((s) => s && s.trim());
      if (k === 'physical id') phys = v;
      if (k === 'core id') pairs.add(`${phys}:${v}`);
    }
    return pairs.size || 'unknown';
  } catch { return 'unknown'; }
}
const env = {
  date: new Date().toISOString(), os: `${os.type()} ${os.release()}`, arch: process.arch, node: process.version, v8: process.versions.v8,
  cpu: os.cpus()[0]?.model, cpu_mhz_reported: os.cpus()[0]?.speed, logical_cpus: os.cpus().length, physical_cores: physicalCores(),
  seed: SEED, warmup_calls: WARMUP, observations: OBS, min_observation_ms: MIN_OBS_MS,
  builds: Object.fromEntries(builds.map((b) => {
    const bytes = fs.readFileSync(buildPath(b)), flagsFile = new URL(`build/${b}.wasm.flags`, ROOT);
    return [b, { sha256: crypto.createHash('sha256').update(bytes).digest('hex'), flags: fs.existsSync(flagsFile) ? fs.readFileSync(flagsFile, 'utf8').trim() : 'unknown' }];
  })),
};
for (const [k, v] of Object.entries(env)) if (k !== 'builds') console.log(`${k}: ${v}`);
for (const [b, v] of Object.entries(env.builds)) console.log(`${b}: sha256 ${v.sha256}\n  ${v.flags}`);

const pct = (s, p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
function measure(fn, bytes) {
  for (let i = 0; i < WARMUP; i++) fn();
  const gbs = [];
  for (let o = 0; o < OBS; o++) {
    let it = 0; const t0 = performance.now();
    do { fn(); it++; } while (performance.now() - t0 < MIN_OBS_MS);
    gbs.push((it * bytes) / ((performance.now() - t0) / 1000) / 1e9);
  }
  const s = gbs.slice().sort((a, b) => a - b);
  return { median: pct(s, 0.5), min: s[0], p10: pct(s, 0.1), p90: pct(s, 0.9), max: s.at(-1) };
}

const results = [];
console.log('\nnominal weight-stream throughput, one thread, GB/s: median [p10, p90] (min-max)');
for (const shape of SHAPES) {
  const { N, K } = shape, nb = K / 32, bytes = N * (K + nb * 2);
  const { gguf, x } = makeCase(N, K, SEED, false);
  for (const name of builds) {
    const { ex, mem } = loadSingle(name);
    let p = align(ex.__heap_base.value);
    const T = { gguf: p }; p = align(p + 64); T.rows = p; p = align(p + 64);
    const D = { gguf: p }; p = align(p + bytes); D.rows = p; p = align(p + bytes);
    const SRC = p; p = align(p + bytes);
    const X = p; p = align(p + K * 4); const XQ = p; p = align(p + K); const XS = p; p = align(p + nb * 4); const OUT = p; p = align(p + N * 4);
    ensure(mem, p + 65536);
    new Uint8Array(mem.buffer, SRC, bytes).set(gguf);
    new Float32Array(mem.buffer, X, K).set(x);
    const ingestMs = {};
    for (const [lay, code] of [['gguf', LAYOUT.GGUF], ['rows', LAYOUT.ROWS]]) {
      const times = [];
      for (let i = 0; i < 5; i++) {
        const t0 = performance.now();
        if (ex.bpl_tensor_init_q8_0(T[lay], D[lay], bytes, N, K, code) || ex.bpl_tensor_ingest_q8_0(T[lay], SRC, bytes)) throw new Error('ingest failed');
        times.push(performance.now() - t0);
      }
      ingestMs[lay] = times.sort((a, b) => a - b)[2];
    }
    if (ex.bpl_quantize_x_q8_0(X, K, XQ, XS)) throw new Error('quantize failed');
    const m = {};
    for (const lay of ['gguf', 'rows']) m[lay] = measure(() => ex.bpl_matmul_q8_0(T[lay], XQ, XS, OUT, 0, N), bytes);
    const callMs = { gguf: bytes / (m.gguf.median * 1e9) * 1000, rows: bytes / (m.rows.median * 1e9) * 1000 };
    const extra = ingestMs.rows - ingestMs.gguf, saving = callMs.gguf - callMs.rows;
    const breakEven = saving > 0 ? Math.max(0, extra) / saving : Infinity;
    const r = { shape: shape.name, N, K, mib: bytes / 2 ** 20, build: name, gguf: m.gguf, rows: m.rows, ingest_ms: ingestMs, call_ms: callMs, break_even_tokens: breakEven };
    results.push(r);
    const f = (q) => `${fmt(q.median)} [${fmt(q.p10)}, ${fmt(q.p90)}] (${fmt(q.min)}-${fmt(q.max)})`;
    console.log(`${shape.name.padEnd(18)} ${String(N).padStart(6)}x${String(K).padEnd(5)} ${name.padEnd(13)} GGUF ${f(m.gguf)} | Rows ${f(m.rows)} | ` +
      `ingest ${fmt(ingestMs.gguf, 1)}/${fmt(ingestMs.rows, 1)} ms | break-even ${Number.isFinite(breakEven) ? `${fmt(breakEven, 1)} tokens` : 'never (Rows not faster)'}`);
  }
}
if (process.env.BPL_BENCH_JSON) fs.writeFileSync(process.env.BPL_BENCH_JSON, JSON.stringify({ env, results }, null, 1));
