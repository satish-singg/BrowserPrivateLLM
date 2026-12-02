// worker.mjs - the coordinator worker: it owns the WebAssembly engine, the model download into the
// browser's private storage (OPFS), loading, and generation. The page only draws.
//
// Every request carries an id (rid); every reply to it carries the same rid and the request's type as op.
// Requests:  init | stored | download {id} | delete {id} | load {from: 'opfs', id} or {from: 'file', file}
//            (load also takes nCtx) | generate {messages, thinking, sampling, maxTokens} | reset | stop
// Replies:   ready {build} | stored {models} | progress {phase, done, total} | downloaded {id}
//            | loaded {id, name, hp, nCtx, chat ('qwen3' | 'smollm2'), thinking (whether it has a thinking mode), ...}
//            | unloaded | prompt {done, total} | token {text} | done {stats} | reset | error {message, stopped}
//            and last, always: finished
// One request runs at a time; another is refused with an error (and finished) while one runs. 'stop' is the
// exception: it interrupts the running download, load or generation and is never answered itself.
import { Engine } from './engine.mjs';
import { MODELS } from './models.mjs';
import { Sha256 } from './sha256.mjs';
import { CHATS, chatFormat, sample, seededRandom } from './chat.mjs';

const CONTEXTS = [2048, 4096, 8192, 16384];
let nCtx = 8192;
let engine = null, wasmModule = null, build = '', ctx = [], stopIds = [], chat = null;
// Threads: the shared-memory build where the page is cross-origin isolated (which shared memory needs) and
// the device has more than one core. Both cores on a 2-core device, else one left for the browser itself and
// at most 4: decoding is limited by memory bandwidth, and on an 8-core machine 4 threads were as fast as 8 or
// faster for every model (07_bench.sh --engine). The helpers are nested workers (app/engine_thread.mjs).
let mtModule = null, threads = 1;
const spawnHelper = (data) => {
  const w = new Worker(new URL('./engine_thread.mjs', import.meta.url), { type: 'module' });
  w.postMessage(data);
  return w;
};
let busy = false, stopFlag = false, abort = null, wake = null;
const tick = () => new Promise((r) => setTimeout(r, 0));   // lets a 'stop' message in between steps

class Stopped extends Error { constructor(what) { super(`${what} stopped`); } }

const engineUrl = (b) => new URL(`../build/engine_${b}.wasm`, import.meta.url);

async function init(post) {
  for (const b of ['simd', 'scalar']) {      // SIMD128 when the browser supports it
    try {
      const bytes = await (await fetch(engineUrl(b))).arrayBuffer();
      wasmModule = await WebAssembly.compile(bytes);
      build = b;
      break;
    } catch (e) { if (b === 'scalar') throw new Error(`cannot load the engine: ${e.message}`); }
  }
  const cores = navigator.hardwareConcurrency || 1;
  if (build === 'simd' && self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined' && cores > 1 && typeof Worker !== 'undefined') {
    try {
      const bytes = await (await fetch(engineUrl('simd_mt'))).arrayBuffer();
      mtModule = await WebAssembly.compile(bytes);
      threads = cores <= 2 ? cores : Math.min(4, cores - 1);
    } catch { mtModule = null; threads = 1; }
  }
  post({ type: 'ready', build, threads });
}

// A fresh engine for each model: the threaded one when available (a device that cannot give it its shared
// memory, or start its helpers, gets the one-thread engine instead).
async function newEngine() {
  if (mtModule) {
    try {
      const e = await Engine.create(mtModule, { threads, spawn: spawnHelper });
      if (e.threads > 1) return e;
      e.dispose();
    } catch { /* fall back to one thread */ }
  }
  return Engine.create(wasmModule);
}

// The browser's private storage (OPFS). It needs a secure page (https, or this computer) and a browser that
// offers it to workers (current Chrome, Edge, Firefox and Safari; not some private-browsing modes).
const opfsDir = () => {
  if (!self.isSecureContext || !navigator.storage?.getDirectory)
    throw new Error('This browser does not offer private storage for the model here. Open the https:// address in a current Chrome, Edge, Firefox or Safari window (not a private window).');
  return navigator.storage.getDirectory();
};
const catalog = (id) => {
  const m = MODELS.find((x) => x.id === id);
  if (!m) throw new Error(`unknown model ${id}`);
  return m;
};

async function stored(post) {
  const dir = await opfsDir(), out = [];
  for (const m of MODELS) {
    let size = 0, verified = false;
    try { size = (await (await dir.getFileHandle(`${m.id}.gguf`)).getFile()).size; } catch { /* not there */ }
    try { verified = (await (await (await dir.getFileHandle(`${m.id}.verified`)).getFile()).text()) === m.sha256 && size === m.size; } catch { /* no marker */ }
    out.push({ id: m.id, name: m.name, family: m.family, quant: m.quant, note: m.note, size, total: m.size, verified,
      kvPerToken: m.kvPerToken, ctx: m.ctx });
  }
  post({ type: 'stored', models: out });
}

// Wait, but wake up at once on Stop.
function pause(ms) {
  return new Promise((r) => { const t = setTimeout(() => { wake = null; r(); }, ms); wake = () => { clearTimeout(t); wake = null; r(); }; });
}

// "bytes START-END/TOTAL" -> { start, total }, or null when absent or unreadable
function contentRange(res) {
  const m = /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(res.headers.get('Content-Range') || '');
  return m ? { start: +m[1], end: +m[2], total: m[3] === '*' ? null : +m[3] } : null;
}

// Download into OPFS, resuming from what is already stored, then verify the SHA-256 of the whole file.
// A permanent HTTP error (4xx other than 408 and 429) fails at once; others are retried with backoff.
async function download(post, id) {
  const m = catalog(id);
  const dir = await opfsDir();
  try { await dir.removeEntry(`${id}.verified`); } catch { /* none */ }
  const fh = await dir.getFileHandle(`${id}.gguf`, { create: true });
  const h = await fh.createSyncAccessHandle();
  try {
    let have = h.getSize();
    if (have > m.size) { h.truncate(0); have = 0; }
    for (let attempt = 0; have < m.size; attempt++) {
      if (attempt >= 20) throw new Error('the download keeps failing; check the connection and try again');
      let reader = null;
      try {
        abort = new AbortController();
        const res = await fetch(m.url, { signal: abort.signal, ...(have ? { headers: { Range: `bytes=${have}-` } } : {}) });
        if (res.status >= 400 && res.status < 500 && res.status !== 408 && res.status !== 429) {
          if (res.body) await res.body.cancel();
          const e = new Error(`the server refused the download (HTTP ${res.status}); the model URL may have changed`);
          e.permanent = true;
          throw e;
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        if (have && res.status !== 206) { if (res.body) await res.body.cancel(); h.truncate(0); have = 0; continue; }   // no resume: start over
        if (res.status === 206) {
          // when the range is visible (it may be hidden by CORS), it must be the rest of the file asked for:
          // from where the stored part ends to the model's last byte, of a file of the model's size
          const cr = contentRange(res);
          if (cr && (cr.start !== have || cr.end !== m.size - 1 || (cr.total !== null && cr.total !== m.size))) {
            await res.body.cancel();
            h.truncate(0); have = 0;
            continue;
          }
        }
        reader = res.body.getReader();
        for (;;) {
          if (stopFlag) throw new Stopped('download');
          // a connection that stops delivering data is abandoned after 60 s and retried
          let idle;
          const stalled = new Promise((_, no) => { idle = setTimeout(() => { abort?.abort(); no(new Error('no data for 60 s')); }, 60000); });
          const { done, value } = await Promise.race([reader.read(), stalled]).finally(() => clearTimeout(idle));
          if (done) break;
          if (value.length > m.size - have) throw new Error(`the server sent more than the ${m.size} bytes of the model`);
          // the stored length only ever counts bytes the storage confirms it wrote
          const wrote = h.write(value, { at: have });
          if (wrote !== value.length) {
            const e = new Error(`the browser's storage wrote ${wrote} of ${value.length} bytes (is the disk full?)`);
            e.permanent = true;
            throw e;
          }
          have += wrote;
          post({ type: 'progress', phase: 'download', done: have, total: m.size });
        }
        h.flush();
      } catch (e) {
        if (reader) { try { await reader.cancel(); } catch { /* already closed */ } }
        h.flush();
        if (stopFlag) throw new Stopped('download');
        if (e.permanent) throw e;
        if (e.name === 'QuotaExceededError') throw new Error("the browser's storage for this site is full; delete a stored model or free disk space, then resume");
        if (/more than the/.test(e.message)) { h.truncate(0); throw new Error(`${e.message}; the partial file was removed`); }
        await pause(Math.min(30000, 1000 * 2 ** attempt));
        if (stopFlag) throw new Stopped('download');
      } finally { abort = null; }
    }
    // verify
    const sha = new Sha256(), chunk = new Uint8Array(8 << 20);
    for (let off = 0; off < m.size; off += chunk.length) {
      const want = Math.min(chunk.length, m.size - off);
      const n = h.read(chunk.subarray(0, want), { at: off });
      if (n !== want) throw new Error(`reading the stored model failed at byte ${off}`);
      sha.update(chunk.subarray(0, n));
      post({ type: 'progress', phase: 'verify', done: off + n, total: m.size });
      if (stopFlag) throw new Stopped('verification');
      await tick();
    }
    const got = sha.hex();
    if (got !== m.sha256) { h.truncate(0); throw new Error(`the downloaded file does not have the pinned SHA-256 (got ${got.slice(0, 16)}...); it was removed`); }
  } finally { h.close(); }
  const vh = await (await dir.getFileHandle(`${id}.verified`, { create: true })).createSyncAccessHandle();
  try {
    const mark = new TextEncoder().encode(m.sha256);
    vh.truncate(0);
    const wrote = vh.write(mark, { at: 0 });
    if (wrote !== mark.length) throw new Error(`storing the verification mark failed (${wrote} of ${mark.length} bytes); download the model again`);
    vh.flush();
  } finally { vh.close(); }
  post({ type: 'downloaded', id });
}

// Loading replaces the current model: the old one is dropped first, and after a failure none is loaded.
// The whole model is copied into WebAssembly memory, so the file is closed again when loading ends.
async function load(post, msg) {
  if (engine) { engine.dispose(); engine = null; ctx = []; post({ type: 'unloaded' }); }
  let source, label, close = () => {};
  if (msg.from === 'opfs') {
    const m = catalog(msg.id);
    const dir = await opfsDir();
    const marker = await (await (await dir.getFileHandle(`${msg.id}.verified`)).getFile()).text();
    if (marker !== m.sha256) throw new Error('the stored model is not verified; download it again');
    const h = await (await dir.getFileHandle(`${msg.id}.gguf`)).createSyncAccessHandle();
    close = () => h.close();
    const stored = h.getSize();
    if (stored !== m.size) { close(); throw new Error(`the stored model is ${stored} bytes, expected ${m.size}; download it again`); }
    source = { size: m.size, async read(off, len) { const b = new Uint8Array(len); const n = h.read(b, { at: off }); return n === len ? b : b.subarray(0, n); } };
    label = m.name;
  } else if (msg.from === 'file' && msg.file instanceof Blob) {
    const f = msg.file, AHEAD = 64 << 20;
    let at = 0, buf = new Uint8Array(0);        // reads ahead in large slices: one slice per chunk is slow
    source = { size: f.size, async read(off, len) {
      if (off < at || off + len > at + buf.length) {
        at = off;
        buf = new Uint8Array(await f.slice(off, Math.min(f.size, off + Math.max(len, AHEAD))).arrayBuffer());
      }
      return buf.subarray(off - at, off - at + len);
    } };
    label = f.name;
  } else throw new Error('load needs {from: "opfs", id} or {from: "file", file}');
  let e = null;
  try {
    const want = CONTEXTS.includes(msg.nCtx) ? msg.nCtx : 8192;
    e = await newEngine();     // a fresh instance: memory from any earlier model is released
    const t0 = performance.now();
    let next = 0;
    // a memory budget where the browser tells the device's memory (Chrome, Edge: in GB, at most 8): half of it,
    // so the tab leaves room for the system; elsewhere only the 4 GiB a tab can address limits it
    const maxBytes = navigator.deviceMemory > 0 ? navigator.deviceMemory * 2 ** 30 / 2 : 0;
    const hp = await e.loadModel(source, { nCtx: want, nBatch: 64, kvF16: true, policy: 0, maxBytes }, async (done, total) => {
      post({ type: 'progress', phase: 'load', done, total });
      if (done >= next) { next = done + (32 << 20); await tick(); }     // reading OPFS never yields by itself; let Stop in
      if (stopFlag) throw new Stopped('loading');
    });
    e.initTokenizer();
    // the chat format follows from the file: Qwen3, or SmolLM2 (a Llama file with the smollm tokenizer)
    const format = chatFormat(hp.arch, e.pre);
    if (!format) throw new Error(`no chat format is known for this model (${hp.arch}, tokenizer ${e.pre}); the app chats with Qwen3 and SmolLM2 models`);
    const ids = ['<|im_end|>', '<|endoftext|>'].map((t) => e.tokenId(t)).filter((x) => x >= 0);
    if (e.tokenId('<|im_start|>') < 0 || !ids.length) throw new Error('this model has no <|im_start|> and <|im_end|> tokens; it is not a chat model the app knows');
    engine = e; stopIds = ids; nCtx = hp.nCtx; ctx = []; chat = format;
    post({ type: 'loaded', id: msg.from === 'opfs' ? msg.id : null, name: label, hp, build, seconds: (performance.now() - t0) / 1000, nCtx, requestedCtx: want,
      memoryMiB: e.mem.buffer.byteLength / 2 ** 20, chat: format, thinking: CHATS[format].thinking, threads: e.threads });
  } catch (err) {
    if (e && e !== engine) e.dispose();      // a failed load stops its helper threads
    throw err;
  } finally { close(); }
}

async function generate(post, { messages, thinking, sampling, maxTokens }) {
  if (!engine) throw new Error('no model loaded');
  if (!Array.isArray(messages) || !messages.length) throw new Error('generate needs messages');
  maxTokens = Math.max(1, Math.min(nCtx, maxTokens | 0 || 512));
  const prompt = engine.encodeParts(CHATS[chat].render(messages, { thinking: !!thinking && CHATS[chat].thinking }));
  if (prompt.length + maxTokens > nCtx)
    throw new Error(`the conversation is ${prompt.length} tokens; with ${maxTokens} more it does not fit in the context of ${nCtx} tokens. ` +
      'Start a new chat, attach less, or load the model with a larger context.');
  // reuse the KV cache for the longest common prefix with what it already holds
  let keep = 0;
  while (keep < ctx.length && keep < prompt.length && ctx[keep] === prompt[keep]) keep++;
  if (keep === prompt.length) keep--;           // the last prompt token is run again for its logits
  // the prompt in chunks, so progress shows and Stop works during a long prompt
  const t0 = performance.now(), CHUNK = 32;
  let logits = null;
  ctx = prompt.slice(0, keep);
  const stats = (extra) => ({ promptTokens: prompt.length, reused: keep, contextUsed: ctx.length, nCtx, ...extra });
  for (let p = keep; p < prompt.length; p += CHUNK) {
    const part = prompt.slice(p, Math.min(prompt.length, p + CHUNK));
    logits = engine.eval(part, p, false);
    for (const t of part) ctx.push(t);
    if (prompt.length - keep > CHUNK) post({ type: 'prompt', done: ctx.length - keep, total: prompt.length - keep });
    await tick();
    if (stopFlag) {
      post({ type: 'done', stats: stats({ prefillSeconds: (performance.now() - t0) / 1000, tokens: 0, seconds: 0, tokensPerSecond: 0, stopped: true }) });
      return;
    }
  }
  const tPrefill = (performance.now() - t0) / 1000;
  const dec = engine.decoder();
  const pick = sampling || { greedy: true };
  const rand = Number.isInteger(pick.seed) ? seededRandom(pick.seed) : Math.random;   // a seed repeats the draws
  let n = 0;
  const t1 = performance.now();
  // ctx lists exactly the tokens whose keys and values are in the KV cache: a sampled token joins it only
  // once it has been evaluated, so a Stop (or a full context) never leaves a token there that is not
  while (n < maxTokens) {
    const t = sample(logits, pick, rand);
    if (stopIds.includes(t)) break;
    const text = dec.push(t);
    if (text) post({ type: 'token', text });
    n++;
    await tick();
    if (stopFlag) break;
    if (ctx.length >= nCtx) break;
    logits = engine.eval([t], ctx.length, false);
    ctx.push(t);
  }
  const tail = dec.finish();
  if (tail) post({ type: 'token', text: tail });
  const tGen = (performance.now() - t1) / 1000;
  post({ type: 'done', threads: engine.threads, stats: stats({ prefillSeconds: tPrefill, tokens: n, seconds: tGen, tokensPerSecond: n / Math.max(tGen, 1e-9), stopped: stopFlag }) });
}

async function remove(post, id) {
  catalog(id);
  const dir = await opfsDir();
  for (const suffix of ['.gguf', '.verified']) { try { await dir.removeEntry(id + suffix); } catch { /* none */ } }
  await stored(post);
}

const HANDLERS = {
  init: (post) => init(post),
  stored: (post) => stored(post),
  download: async (post, msg) => { await download(post, msg.id); await stored(post); },
  delete: (post, msg) => remove(post, msg.id),
  load: (post, msg) => load(post, msg),
  generate: (post, msg) => generate(post, msg),
  reset: async (post) => { ctx = []; post({ type: 'reset' }); },
};

self.onmessage = async (e) => {
  const msg = e.data || {};
  const post = (m) => self.postMessage({ ...m, rid: msg.rid, op: msg.type });
  if (msg.type === 'stop') {
    stopFlag = true;
    if (abort) abort.abort();
    if (wake) wake();
    return;
  }
  const run = HANDLERS[msg.type];
  if (!run) { post({ type: 'error', message: `unknown request ${JSON.stringify(msg.type)}` }); post({ type: 'finished' }); return; }
  if (busy) { post({ type: 'error', message: 'busy: wait for the current task or press Stop' }); post({ type: 'finished' }); return; }
  busy = true; stopFlag = false;
  try {
    await run(post, msg);
  } catch (err) {
    if (msg.type === 'generate') ctx = [];     // after a failed generation, nothing in the KV cache is reused
    post({ type: 'error', message: err.message || String(err), stopped: err instanceof Stopped });
  } finally { busy = false; post({ type: 'finished' }); }
};

