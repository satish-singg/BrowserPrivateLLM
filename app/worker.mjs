// worker.mjs - the coordinator worker: it owns the WebAssembly engine, the model download into the
// browser's private storage (OPFS), loading, and generation. The page only draws.
//
// Messages in:  init | stored | download {id} | delete {id} | load {from: 'opfs', id} or {from: 'file', file}
//               | generate {messages, thinking, sampling, maxTokens} | stop | reset
// Messages out: ready {build} | stored {models} | progress {phase, done, total} | downloaded {id} | loaded {...} | unloaded
//               | token {text} | done {stats} | error {message}
import { Engine } from './engine.mjs';
import { MODELS } from './models.mjs';
import { Sha256 } from './sha256.mjs';
import { renderQwen3, sample } from './chat.mjs';

const N_CTX = 4096;
let engine = null, wasmModule = null, build = '', ctx = [], stopFlag = false, busy = false, stopIds = [];
const post = (m) => self.postMessage(m);
const tick = () => new Promise((r) => setTimeout(r, 0));   // lets a 'stop' message in between tokens

async function init() {
  for (const b of ['simd', 'scalar']) {      // SIMD128 when the browser supports it
    try {
      const bytes = await (await fetch(new URL(`../build/engine_${b}.wasm`, import.meta.url))).arrayBuffer();
      wasmModule = await WebAssembly.compile(bytes);
      build = b;
      break;
    } catch (e) { if (b === 'scalar') throw new Error(`cannot load the engine: ${e.message}`); }
  }
  post({ type: 'ready', build });
}

async function opfsDir() { return navigator.storage.getDirectory(); }

async function stored() {
  const dir = await opfsDir(), out = [];
  for (const m of MODELS) {
    let size = 0, verified = false;
    try { size = (await (await dir.getFileHandle(`${m.id}.gguf`)).getFile()).size; } catch { /* not there */ }
    try { verified = (await (await (await dir.getFileHandle(`${m.id}.verified`)).getFile()).text()) === m.sha256 && size === m.size; } catch { /* no marker */ }
    out.push({ id: m.id, name: m.name, size, total: m.size, verified });
  }
  post({ type: 'stored', models: out });
}

// Download into OPFS, resuming from what is already stored, then verify the SHA-256 of the whole file.
async function download(id) {
  const m = MODELS.find((x) => x.id === id);
  const dir = await opfsDir();
  try { await dir.removeEntry(`${id}.verified`); } catch { /* none */ }
  const fh = await dir.getFileHandle(`${id}.gguf`, { create: true });
  const h = await fh.createSyncAccessHandle();
  try {
    let have = h.getSize();
    if (have > m.size) { h.truncate(0); have = 0; }
    for (let attempt = 0; have < m.size; attempt++) {
      if (attempt >= 20) throw new Error('the download keeps failing; check the connection and try again');
      try {
        const res = await fetch(m.url, have ? { headers: { Range: `bytes=${have}-` } } : {});
        if (have && res.status !== 206) { h.truncate(0); have = 0; if (res.body) await res.body.cancel(); continue; }   // no resume: start over
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const reader = res.body.getReader();
        for (;;) {
          if (stopFlag) throw new Error('download stopped');
          const { done, value } = await reader.read();
          if (done) break;
          h.write(value, { at: have });
          have += value.length;
          post({ type: 'progress', phase: 'download', done: have, total: m.size });
        }
        h.flush();
      } catch (e) {
        if (stopFlag) throw e;
        await new Promise((r) => setTimeout(r, Math.min(30000, 1000 * 2 ** attempt)));
      }
    }
    if (have !== m.size) throw new Error(`downloaded ${have} bytes, expected ${m.size}`);
    // verify
    const sha = new Sha256(), chunk = new Uint8Array(8 << 20);
    for (let off = 0; off < m.size; off += chunk.length) {
      const n = h.read(chunk, { at: off });
      sha.update(n === chunk.length ? chunk : chunk.subarray(0, n));
      post({ type: 'progress', phase: 'verify', done: off + n, total: m.size });
    }
    const got = sha.hex();
    if (got !== m.sha256) { h.truncate(0); throw new Error(`the downloaded file does not have the pinned SHA-256 (got ${got.slice(0, 16)}...); it was removed`); }
  } finally { h.close(); }
  const vh = await (await dir.getFileHandle(`${id}.verified`, { create: true })).createSyncAccessHandle();
  try { vh.truncate(0); vh.write(new TextEncoder().encode(m.sha256), { at: 0 }); vh.flush(); } finally { vh.close(); }
  post({ type: 'downloaded', id });
}

let openHandle = null;
async function load(msg) {
  if (openHandle) { openHandle.close(); openHandle = null; }
  let source, label;
  if (msg.from === 'opfs') {
    const m = MODELS.find((x) => x.id === msg.id);
    const dir = await opfsDir();
    const marker = await (await (await dir.getFileHandle(`${msg.id}.verified`)).getFile()).text();
    if (marker !== m.sha256) throw new Error('the stored model is not verified; download it again');
    openHandle = await (await dir.getFileHandle(`${msg.id}.gguf`)).createSyncAccessHandle();
    const h = openHandle;
    source = { size: h.getSize(), async read(off, len) { const b = new Uint8Array(len); h.read(b, { at: off }); return b; } };
    label = m.name;
  } else {
    const f = msg.file;
    source = { size: f.size, async read(off, len) { return new Uint8Array(await f.slice(off, off + len).arrayBuffer()); } };
    label = f.name;
  }
  engine = await Engine.create(wasmModule);     // a fresh instance: memory from any earlier model is released
  const t0 = performance.now();
  const hp = await engine.loadModel(source, { nCtx: N_CTX, nBatch: 64, kvF16: true, policy: 0 },
    (done, total) => post({ type: 'progress', phase: 'load', done, total }));
  engine.initTokenizer();
  stopIds = ['<|im_end|>', '<|endoftext|>'].map((t) => engine.tokenId(t)).filter((x) => x >= 0);
  if (!stopIds.length) throw new Error('this model has no <|im_end|> token; it is not a Qwen3 chat model');
  ctx = [];
  post({ type: 'loaded', name: label, hp, build, seconds: (performance.now() - t0) / 1000, nCtx: N_CTX, memoryMiB: engine.mem.buffer.byteLength / 2 ** 20 });
}

async function generate({ messages, thinking, sampling, maxTokens }) {
  if (!engine) throw new Error('no model loaded');
  const prompt = engine.encodeParts(renderQwen3(messages, { thinking }));
  if (prompt.length + maxTokens > N_CTX) throw new Error(`the conversation is ${prompt.length} tokens; with ${maxTokens} more it would not fit in ${N_CTX}. Start a new chat.`);
  // reuse the KV cache for the longest common prefix with what it already holds
  let keep = 0;
  while (keep < ctx.length && keep < prompt.length && ctx[keep] === prompt[keep]) keep++;
  if (keep === prompt.length) keep--;           // the last prompt token is run again for its logits
  const t0 = performance.now();
  let logits = engine.eval(prompt.slice(keep), keep, false);
  const tPrefill = (performance.now() - t0) / 1000;
  ctx = prompt.slice();
  const dec = engine.decoder();
  let n = 0;
  const t1 = performance.now();
  while (n < maxTokens) {
    const t = sample(logits, sampling);
    if (stopIds.includes(t)) break;
    const text = dec.push(t);
    if (text) post({ type: 'token', text });
    ctx.push(t); n++;
    await tick();
    if (stopFlag) break;
    if (ctx.length >= N_CTX) break;
    logits = engine.eval([t], ctx.length - 1, false);
  }
  const tail = dec.finish();
  if (tail) post({ type: 'token', text: tail });
  const tGen = (performance.now() - t1) / 1000;
  post({ type: 'done', stats: { promptTokens: prompt.length, reused: keep, prefillSeconds: tPrefill, tokens: n, seconds: tGen,
    tokensPerSecond: n / Math.max(tGen, 1e-9), stopped: stopFlag, contextUsed: ctx.length } });
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'stop') { stopFlag = true; return; }
  if (msg.type === 'reset') { ctx = []; return; }
  if (busy) { post({ type: 'error', message: 'busy: wait for the current task or press Stop' }); return; }
  busy = true; stopFlag = false;
  try {
    if (msg.type === 'init') await init();
    else if (msg.type === 'stored') await stored();
    else if (msg.type === 'download') { await download(msg.id); await stored(); }
    else if (msg.type === 'delete') {
      if (openHandle) { openHandle.close(); openHandle = null; engine = null; post({ type: 'unloaded' }); }
      const dir = await opfsDir();
      for (const suffix of ['.gguf', '.verified']) { try { await dir.removeEntry(msg.id + suffix); } catch { /* none */ } }
      await stored();
    } else if (msg.type === 'load') await load(msg);
    else if (msg.type === 'generate') await generate(msg);
  } catch (err) {
    post({ type: 'error', message: err.message || String(err) });
  } finally { busy = false; }
};
