// test_engine_wasm.mjs - the whole engine as WebAssembly (build/engine_<build>.wasm, driven by
// app/engine.mjs) against llama.cpp's reference run, in the same form as tests/native/test_dense.c generate:
// teacher-forced logits on every recorded row and free-running greedy decoding, written as JSON for
// tools/reference/check_generate.py (including the FNV-1a hash of the teacher-forced logits, so the
// scalar build can be required bit-identical to native).
//   node tests/node/test_engine_wasm.mjs BUILD MODEL.gguf REF.bin POLICY KV(f32|f16) PREFILL(batch|single) OUT.json
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Engine } from '../../app/engine.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const [build, modelPath, refPath, pol, kv, prefill, outPath] = process.argv.slice(2);
if (!outPath) { console.error('usage: test_engine_wasm.mjs BUILD MODEL.gguf REF.bin POLICY f32|f16 batch|single OUT.json'); process.exit(2); }
const POLICY = { ggml_ref: 0, x86: 1, arm: 2 }[pol];

function readBplr(p) {
  const b = fs.readFileSync(p), v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b.toString('latin1', 0, 4) !== 'BPLR') throw new Error(`${p}: not BPLR`);
  const [ver, nVocab, nPrompt, nGen, nFull, topk] = [4, 8, 12, 16, 20, 24].map((o) => v.getUint32(o, true));
  if (ver !== 1) throw new Error(`${p}: BPLR version ${ver}`);
  let o = 32;
  const i32 = (n) => { const a = new Int32Array(b.buffer.slice(b.byteOffset + o, b.byteOffset + o + 4 * n)); o += 4 * n; return a; };
  const f32 = (n) => { const a = new Float32Array(b.buffer.slice(b.byteOffset + o, b.byteOffset + o + 4 * n)); o += 4 * n; return a; };
  const prompt = i32(nPrompt), gen = i32(nGen), rows = nPrompt + nGen - 1, topIds = [], topVal = [];
  for (let r = 0; r < rows; r++) { topIds.push(i32(topk)); topVal.push(f32(topk)); }
  const fullRows = Math.min(rows, nPrompt - 1 + nFull), full = f32(fullRows * nVocab);
  if (o !== b.length) throw new Error(`${p}: unexpected size`);
  return { nVocab, nPrompt, nGen, rows, prompt, gen, topIds, topVal, fullRows, full };
}

// FNV-1a 64 over bytes, in 32-bit halves (as tests/native/test_dense.c computes it)
function fnv64(u8) {
  let lo = 0x84222325, hi = 0xcbf29ce4;
  for (let i = 0; i < u8.length; i++) {
    lo = (lo ^ u8[i]) >>> 0;
    const p = lo * 0x1b3;
    const nlo = p >>> 0, carry = Math.floor(p / 4294967296);
    hi = (hi * 0x1b3 + carry + ((lo << 8) >>> 0)) >>> 0;
    lo = nlo;
  }
  return hi.toString(16).padStart(8, '0') + lo.toString(16).padStart(8, '0');
}

function relRow(a, b) {
  let num = 0, den = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
  return Math.sqrt(num) / (den > 1e-60 ? Math.sqrt(den) : 1e-30);
}
function klRow(p, q) {   // KL(P || Q) from logits, temperature 1
  let mp = -Infinity, mq = -Infinity, sp = 0, sq = 0, kl = 0;
  for (let i = 0; i < p.length; i++) { if (p[i] > mp) mp = p[i]; if (q[i] > mq) mq = q[i]; }
  for (let i = 0; i < p.length; i++) { sp += Math.exp(p[i] - mp); sq += Math.exp(q[i] - mq); }
  const lsp = Math.log(sp), lsq = Math.log(sq);
  for (let i = 0; i < p.length; i++) { const lp = p[i] - mp - lsp, lq = q[i] - mq - lsq; kl += Math.exp(lp) * (lp - lq); }
  return kl;
}
const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };

const r = readBplr(refPath);
// BPL_THREADS=n with the engine_simd_mt build: n threads (the coordinator and n - 1 helper worker threads)
const THREADS = Math.max(1, Number(process.env.BPL_THREADS || 1) | 0);
const { Worker } = await import('node:worker_threads');
const spawn = (data) => new Worker(new URL('../../app/engine_thread.mjs', import.meta.url), { workerData: data });
const engine = await Engine.create(fs.readFileSync(path.join(root, `build/engine_${build}.wasm`)), { threads: THREADS, spawn });
if (engine.threads !== THREADS) { console.error(`asked for ${THREADS} threads, the engine runs ${engine.threads}`); process.exit(1); }
const fd = fs.openSync(modelPath, 'r');
const source = {
  size: fs.fstatSync(fd).size,
  async read(off, len) { const b = Buffer.alloc(len); fs.readSync(fd, b, 0, len, off); return b; },
};
let t0 = performance.now();
const hp = await engine.loadModel(source, { nCtx: r.nPrompt + r.nGen + 8, nBatch: prefill === 'single' ? 1 : 64, kvF16: kv === 'f16', policy: POLICY });
const tLoad = performance.now() - t0;
if (hp.nVocab !== r.nVocab) throw new Error('vocabulary size differs from the reference');
const V = hp.nVocab;

// the prompt text, tokenized in WebAssembly from the GGUF's own vocabulary, gives llama.cpp's prompt tokens
let tokenizerNote = 'prompt text not available';
const tsv = path.join(path.dirname(path.dirname(refPath)), 'prompts.tsv'), name = path.basename(refPath, '.bin');
if (fs.existsSync(tsv)) {
  const line = fs.readFileSync(tsv, 'utf8').split('\n').find((l) => l.split('\t')[0] === name);
  if (line) {
    const [, ps, , hex] = line.split('\t');
    engine.initTokenizer();
    const ids = engine.encode(Buffer.from(hex, 'hex').toString('utf8'), ps === '1');
    const same = ids.length === r.prompt.length && ids.every((v, i) => v === r.prompt[i]);
    if (!same) { console.error(`tokenizer: the prompt text gives ${ids.length} tokens that differ from llama.cpp's ${r.prompt.length}`); process.exit(1); }
    let text = ''; const d = engine.decoder();
    for (const id of r.prompt) text += d.push(id);
    text += d.finish();
    tokenizerNote = `prompt tokenized identically (${ids.length} tokens)`;
  }
}

// teacher forcing
const tokens = new Int32Array(r.rows);
tokens.set(r.prompt); tokens.set(r.gen.subarray(0, r.nGen - 1), r.nPrompt);
t0 = performance.now();
const lg = engine.eval(tokens, 0, true);
const tTf = (performance.now() - t0) / 1000;
const rowsOut = [];
for (let i = 0; i < r.rows; i++) {
  const ours = lg.subarray(i * V, (i + 1) * V);
  const top = argmax(ours), lt = r.topIds[i][0], tk = r.topIds[i].length;
  const row = { top1_ours: top, top1_llama: lt, llama_margin: tk > 1 ? r.topVal[i][0] - r.topVal[i][1] : 1e9, llama_gap: 0, ours_gap: ours[top] - ours[lt] };
  if (top !== lt) {   // as in tests/native/test_dense.c
    if (i < r.fullRows) row.llama_gap = r.full[i * V + lt] - r.full[i * V + top];
    else {
      row.llama_gap = r.topVal[i][0] - r.topVal[i][tk - 1];
      for (let k = 0; k < tk; k++) if (r.topIds[i][k] === top) row.llama_gap = r.topVal[i][0] - r.topVal[i][k];
    }
  }
  if (i < r.fullRows) {
    const th = r.full.subarray(i * V, (i + 1) * V);
    row.rel_l2 = relRow(ours, th); row.kl = klRow(th, ours);
    let m1 = 0, m2 = 0;
    for (let k = 0; k < V; k++) { const d = ours[k] - th[k]; m1 += d; m2 += d * d; }
    m1 /= V; row.noise_sd = Math.sqrt(m2 / V - m1 * m1);
  }
  rowsOut.push(row);
}
if (process.env.BPL_DUMP_LOGITS) fs.writeFileSync(process.env.BPL_DUMP_LOGITS, new Uint8Array(lg.buffer, lg.byteOffset, lg.byteLength));
const hash = fnv64(new Uint8Array(lg.buffer, lg.byteOffset, lg.byteLength));

// free-running greedy decoding (fresh positions)
t0 = performance.now();
let last = engine.eval(r.prompt, 0, false);
const gen = []; let agree = 0, diverged = false;
for (let i = 0; i < r.nGen; i++) {
  const t = argmax(last); gen.push(t);
  if (!diverged && t === r.gen[i]) agree++; else diverged = true;
  if (i + 1 < r.nGen) last = engine.eval([t], r.nPrompt + i, false);
}
const tGen = (performance.now() - t0) / 1000;
fs.writeFileSync(outPath, JSON.stringify({ rows: r.rows, n_prompt: r.nPrompt, n_gen: r.nGen, full_rows: r.fullRows, logits_hash: hash,
  teacher_forced: rowsOut, greedy_agree_prefix: agree, greedy: gen, llama_gen: Array.from(r.gen),
  seconds_teacher_forced: tTf, seconds_greedy: tGen, build, threads: THREADS, seconds_load: tLoad / 1000, tokenizer: tokenizerNote }) + '\n');
engine.dispose();
console.error(`${refPath} (${build}, ${engine.threads === 1 ? THREADS : engine.threads} thread(s)): load ${(tLoad / 1000).toFixed(1)} s; ${r.rows} rows teacher-forced in ${tTf.toFixed(1)} s; greedy ${agree}/${r.nGen} in ${tGen.toFixed(1)} s; ${tokenizerNote}`);
