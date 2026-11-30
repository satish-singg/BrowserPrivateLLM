// test_engine_wasm_layers.mjs - the layer-local check (as tests/native/test_qwen3.c layers) on the
// WebAssembly engine: every sub-layer of build/engine_<build>.wasm on llama.cpp's own input to it.
//   node tests/node/test_engine_wasm_layers.mjs BUILD MODEL.gguf LAYERS.bin BATCH.bin POLICY
// Gates as native: every stage (cores, projections on llama.cpp's projection input, final norm, LM head)
// within 1e-4 per row; whole sub-layers within 0.01 per row and, with at least 8 rows, a median within
// 1e-4; the embedding bit-exact. Exit code 1 on failure.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Engine } from '../../app/engine.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const [build, modelPath, layersPath, batchPath, pol] = process.argv.slice(2);
if (!pol) { console.error('usage: test_engine_wasm_layers.mjs BUILD MODEL.gguf LAYERS.bin BATCH.bin POLICY'); process.exit(2); }

const b = fs.readFileSync(layersPath), v = new DataView(b.buffer, b.byteOffset, b.byteLength);
if (b.toString('latin1', 0, 4) !== 'BPLL' || v.getUint32(4, true) !== 3) throw new Error(`${layersPath}: not a version 3 layers file`);
const [n, D, L, NQ, NFF] = [8, 12, 16, 20, 24].map((o) => v.getUint32(o, true));
let o = 28;
const f32 = (count) => { const a = new Float32Array(b.buffer.slice(b.byteOffset + o, b.byteOffset + o + 4 * count)); o += 4 * count; return a; };
const tokens = new Int32Array(b.buffer.slice(b.byteOffset + o, b.byteOffset + o + 4 * n)); o += 4 * n;
const T = { kqv: [], aout: [], finp: [], swi: [], fout: [], lout: [] };
for (let i = 0; i < L; i++) {
  T.kqv.push(f32(n * NQ)); T.aout.push(f32(n * D)); T.finp.push(f32(n * D));
  T.swi.push(f32(n * NFF)); T.fout.push(f32(n * D)); T.lout.push(f32(n * D));
}
const rnorm = f32(n * D);
if (o !== b.length) throw new Error(`${layersPath}: unexpected size`);
// llama.cpp's logits for the prompt rows (BPLR full rows)
const rb = fs.readFileSync(batchPath), rv = new DataView(rb.buffer, rb.byteOffset, rb.byteLength);
const [nVocab, nPrompt, nGen, , topk] = [8, 12, 16, 20, 24].map((k) => rv.getUint32(k, true));
const fullOff = 32 + 4 * (nPrompt + nGen) + (nPrompt + nGen - 1) * topk * 8;
const llamaLogits = new Float32Array(rb.buffer.slice(rb.byteOffset + fullOff, rb.byteOffset + fullOff + 4 * n * nVocab));

const engine = await Engine.create(fs.readFileSync(path.join(root, `build/engine_${build}.wasm`)));
const fd = fs.openSync(modelPath, 'r');
const source = { size: fs.fstatSync(fd).size, async read(off, len) { const x = Buffer.alloc(len); fs.readSync(fd, x, 0, len, off); return x; } };
const hp = await engine.loadModel(source, { nCtx: n, nBatch: n, kvF16: false, policy: { ggml_ref: 0, x86: 1, arm: 2 }[pol] });
if (hp.nEmbd !== D || hp.nLayer !== L || hp.nHead * hp.headDim !== NQ || hp.nFf !== NFF) throw new Error('the layers file does not match the model');
const x = engine.x, m = engine.model;
const buf = (count) => engine.alloc(4 * count, 64);
const pIn = buf(n * Math.max(D, NQ, NFF)), pCore = buf(n * Math.max(NQ, NFF)), pOut = buf(n * D), pLog = buf(n * hp.nVocab), pTok = buf(n);
const put = (p, arr) => new Float32Array(engine.mem.buffer, p, arr.length).set(arr);
const get = (p, count) => new Float32Array(engine.mem.buffer.slice(p, p + 4 * count));
new Int32Array(engine.mem.buffer, pTok, n).set(tokens);
const call = (rc, what) => { if (rc) throw new Error(`${what} failed (status ${rc})`); };

function compare(name, stage, ours, theirs, width) {
  const e = [];
  for (let r = 0; r < n; r++) {
    let num = 0, den = 0;
    for (let k = r * width; k < (r + 1) * width; k++) { const d = ours[k] - theirs[k]; num += d * d; den += theirs[k] * theirs[k]; }
    e.push(Math.sqrt(num) / (den > 1e-60 ? Math.sqrt(den) : 1e-30));
  }
  const s = [...e].sort((a, c) => a - c);
  const worst = e.indexOf(Math.max(...e));
  return { name, stage, max: e[worst], worst, median: n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]) };
}

const t0 = performance.now(), subs = [];
call(x.bpl_qwen3_embed(m, pTok, n, pOut), 'embed');
const emb = get(pOut, n * D);
let embExact = true;
for (let k = 0; k < n * D; k++) if (Math.fround(emb[k] + T.aout[0][k]) !== T.finp[0][k]) { embExact = false; break; }
for (let il = 0; il < L; il++) {
  put(pIn, il === 0 ? emb : T.lout[il - 1]);
  call(x.bpl_qwen3_attention(m, il, pIn, n, 0, pCore, pOut), 'attention');
  subs.push(compare(`attention-${il}`, 0, get(pOut, n * D), T.aout[il], D));
  subs.push(compare(`attention-core-${il}`, 1, get(pCore, n * NQ), T.kqv[il], NQ));
  put(pIn, T.kqv[il]);
  call(x.bpl_qwen3_project(m, il, 0, pIn, n, pOut), 'projection');
  subs.push(compare(`attention-proj-${il}`, 1, get(pOut, n * D), T.aout[il], D));
  put(pIn, T.finp[il]);
  call(x.bpl_qwen3_ffn(m, il, pIn, n, pCore, pOut), 'ffn');
  subs.push(compare(`ffn-${il}`, 0, get(pOut, n * D), T.fout[il], D));
  subs.push(compare(`ffn-core-${il}`, 1, get(pCore, n * NFF), T.swi[il], NFF));
  put(pIn, T.swi[il]);
  call(x.bpl_qwen3_project(m, il, 1, pIn, n, pOut), 'projection');
  subs.push(compare(`ffn-proj-${il}`, 1, get(pOut, n * D), T.fout[il], D));
}
put(pIn, T.lout[L - 1]);
call(x.bpl_qwen3_final_norm(m, pIn, n, pOut), 'final norm');
subs.push(compare('final_norm', 1, get(pOut, n * D), rnorm, D));
put(pIn, rnorm);
call(x.bpl_qwen3_lm_head(m, pIn, n, pLog), 'LM head');
subs.push(compare('lm_head', 1, get(pLog, n * hp.nVocab), llamaLogits, hp.nVocab));

const stages = subs.filter((s) => s.stage), whole = subs.filter((s) => !s.stage);
const ws = whole.reduce((a, c) => (c.max >= a.max ? c : a)), wt = stages.reduce((a, c) => (c.max >= a.max ? c : a));
const wm = whole.reduce((a, c) => (c.median > a.median ? c : a));
const fail = !embExact || wt.max > 1e-4 || ws.max > 1e-2 || (n >= 8 && wm.median > 1e-4);
console.log(`engine layer-local (WebAssembly ${build}): ${n} rows; sub-layers max ${ws.max.toExponential(2)} (${ws.name} row ${ws.worst}), largest median ${wm.median.toExponential(1)} (${wm.name}); ` +
  `stages max ${wt.max.toExponential(2)} (${wt.name} row ${wt.worst}); embedding ${embExact ? 'exact' : 'NOT EXACT'}; ${((performance.now() - t0) / 1000).toFixed(1)} s${fail ? ' - FAILED' : ''}`);
process.exit(fail ? 1 : 0);
