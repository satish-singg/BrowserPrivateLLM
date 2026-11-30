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
// Weights: synthetic matrices of each shape by default. With BPL_BENCH_MODEL=<model id> (for example
// qwen3-0.6b-q8_0) the Q8_0 tensors of layer 0 and the token embedding (the tied LM head) are read
// from models/<id>/ at the offsets in reference/<id>/inventory.json instead, and the model file's
// SHA-256 is recorded. Activations are synthetic in both cases (real activations need the forward pass).
// The ingest time is the kernel-level copy and validation only, not the browser download-to-ready path
// (OPFS reads, staging, hashing, memory growth).
//
// Environment: BPL_BENCH_JSON=<path> also writes all results as JSON.
import fs from 'node:fs';
import os from 'node:os';
import crypto from 'node:crypto';
import { loadSingle, ensure, align, fmt, RELAXED_SUPPORTED, makeCase, LAYOUT, ROOT, buildPath } from './common.mjs';

let SHAPES = [
  { name: 'attn_q', N: 2048, K: 1024 }, { name: 'attn_k / attn_v', N: 1024, K: 1024 }, { name: 'attn_output', N: 1024, K: 2048 },
  { name: 'ffn_gate / ffn_up', N: 3072, K: 1024 }, { name: 'ffn_down', N: 1024, K: 3072 }, { name: 'output (LM head)', N: 151936, K: 1024 },
];
const MODEL = process.env.BPL_BENCH_MODEL || '';
let modelInfo = null;
if (MODEL) {
  const inv = JSON.parse(fs.readFileSync(new URL(`reference/${MODEL}/inventory.json`, ROOT), 'utf8'));
  const file = new URL(`models/${MODEL}/${inv.file}`, ROOT), tiny = new URL(`reference/${MODEL}/${inv.file}`, ROOT);
  const gpath = fs.existsSync(file) ? file : tiny;
  const stamp = new URL(gpath.href + '.verified');
  let sha = null;
  if (fs.existsSync(stamp)) { try { sha = JSON.parse(fs.readFileSync(stamp, 'utf8')).sha256; } catch { sha = null; } }
  if (!/^[0-9a-f]{64}$/.test(sha || '')) sha = crypto.createHash('sha256').update(fs.readFileSync(gpath)).digest('hex');
  modelInfo = { id: MODEL, file: inv.file, sha256: sha };
  const want = ['blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_output.weight', 'blk.0.ffn_gate.weight', 'blk.0.ffn_down.weight', 'token_embd.weight'];
  const fd = fs.openSync(gpath, 'r');
  SHAPES = inv.tensors.filter((t) => want.includes(t.name) && t.type === 'Q8_0').map((t) => {
    const buf = Buffer.alloc(t.bytes), got = fs.readSync(fd, buf, 0, t.bytes, t.offset);
    if (got !== t.bytes) throw new Error(`${t.name}: read ${got} of ${t.bytes} bytes (file shorter than its inventory)`);
    return { name: `real ${t.name}`, N: t.shape[1], K: t.shape[0], gguf: new Uint8Array(buf.buffer, buf.byteOffset, t.bytes) };
  });
  fs.closeSync(fd);
  if (!SHAPES.length) throw new Error(`no Q8_0 tensors of interest in reference/${MODEL}/inventory.json`);
}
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
  weights: modelInfo ? { source: 'model', ...modelInfo } : { source: 'synthetic', seed: SEED }, seed: SEED, warmup_calls: WARMUP, observations: OBS, min_observation_ms: MIN_OBS_MS,
  builds: Object.fromEntries(builds.map((b) => {
    const bytes = fs.readFileSync(buildPath(b)), flagsFile = new URL(`build/${b}.wasm.flags`, ROOT);
    return [b, { sha256: crypto.createHash('sha256').update(bytes).digest('hex'), flags: fs.existsSync(flagsFile) ? fs.readFileSync(flagsFile, 'utf8').trim() : 'unknown' }];
  })),
};
for (const [k, v] of Object.entries(env)) if (k !== 'builds') console.log(`${k}: ${typeof v === 'object' ? JSON.stringify(v) : v}`);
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
  const syn = makeCase(N, K, SEED, false), gguf = shape.gguf || syn.gguf, x = syn.x;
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
    if (ex.bpl_quantize_x_q8_0(X, K, XQ, XS, 0)) throw new Error('quantize failed');
    const probe = ex.bpl_matmul_q8_0(T.gguf, XQ, XS, OUT, 0, N);
    if (probe === -10) { console.log(`${shape.name.padEnd(18)} ${name}: skipped, tensor holds -128 weights (exact builds only)`); continue; }
    if (probe !== 0) throw new Error(`matmul failed (${probe})`);
    const m = {};
    for (const lay of ['gguf', 'rows']) m[lay] = measure(() => ex.bpl_matmul_q8_0(T[lay], XQ, XS, OUT, 0, N), bytes);
    const callMs = { gguf: bytes / (m.gguf.median * 1e9) * 1000, rows: bytes / (m.rows.median * 1e9) * 1000 };
    const extra = ingestMs.rows - ingestMs.gguf, saving = callMs.gguf - callMs.rows;
    const breakEven = saving > 0 ? Math.max(0, extra) / saving : Infinity;
    const r = { shape: shape.name, N, K, mib: bytes / 2 ** 20, build: name, gguf: m.gguf, rows: m.rows, ingest_ms: ingestMs, call_ms: callMs,
      break_even_tokens: Number.isFinite(breakEven) ? breakEven : null, rows_layout_pays_off: Number.isFinite(breakEven),
      reason: Number.isFinite(breakEven) ? 'rows layout faster per call' : 'rows layout not faster per call' };
    results.push(r);
    const f = (q) => `${fmt(q.median)} [${fmt(q.p10)}, ${fmt(q.p90)}] (${fmt(q.min)}-${fmt(q.max)})`;
    console.log(`${shape.name.padEnd(28)} ${String(N).padStart(6)}x${String(K).padEnd(5)} ${name.padEnd(13)} GGUF ${f(m.gguf)} | Rows ${f(m.rows)} | ` +
      `ingest ${fmt(ingestMs.gguf, 1)}/${fmt(ingestMs.rows, 1)} ms | break-even ${Number.isFinite(breakEven) ? `${fmt(breakEven, 1)} tokens` : 'never (Rows not faster)'}`);
  }
}
if (process.env.BPL_BENCH_JSON) fs.writeFileSync(process.env.BPL_BENCH_JSON, JSON.stringify({ env, results }, null, 1));
