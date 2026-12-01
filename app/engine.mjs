// engine.mjs - JavaScript host for the WebAssembly engine (build/engine_*.wasm): memory, GGUF header,
// model loading, evaluation and the tokenizer. Plain ES module with no Node or browser APIs, so the Node
// tests and the browser app use the same code.
//
// A model is read through a source: { size, read(offset, length) -> Promise<Uint8Array> } (a file on
// disk in Node, a file in the browser's private storage in the app). The header is read in growing
// pieces as the reader asks, and each weight is streamed through the engine's staging buffer, so the
// file is never held whole in JavaScript.

const NEED_MORE = -22;
const ENCODE_CHUNK = 64 << 10;    // bytes of text per tokenizer call, aimed at (its scratch is about 124 bytes per byte)
const ENCODE_MAX = 256 << 10;     // and never more
const enc = new TextEncoder(), textDec = new TextDecoder();
// browsers refuse to decode a view of shared memory (the threaded build's), so the bytes are copied first
const dec = { decode: (u) => textDec.decode(u.buffer instanceof ArrayBuffer ? u : u.slice()) };

export class EngineError extends Error {}

const HELPER_STACK = 1 << 20;
const E_THREADS = -24;
const HOST_BYTES = 128 << 20;     // memory outside the engine's: a read chunk while loading, logits copies, the page            // BPL_E_THREADS (engine/kernels/status.h)     // each helper thread's stack (the engine's frames are small)

// Where to cut UTF-8 text b for the tokenizer: the end of each piece (the last is b.length). Pieces are about
// chunk bytes and never more than max. A cut is made only where both pre-tokenizers already end a piece and
// nothing joins across it, so encoding the pieces gives the ids of the whole text:
//   * after a line break that follows a character other than whitespace and precedes one (atNewline): a
//     longer run of whitespace ending in a line break ("\n\n") is one piece at the end of a text in the
//     GPT-2 split (smollm) but two before a word;
//   * before a space that follows a printable ASCII character and precedes an ASCII letter (atSpace): the
//     space starts the next piece, and NFC never composes across it;
// the host turns a kind off when an added token of the vocabulary spans it. A run of max bytes with no such
// place (one enormous word, a long line of base64 or of text without spaces) is cut at a character
// boundary; the ids next to that cut can differ from encoding the whole text.
export function encodeCuts(b, chunk, max, atNewline = true, atSpace = true) {
  const isWs = (c) => c === 0x20 || (c >= 0x09 && c <= 0x0d);
  const isAlpha = (c) => (c | 0x20) >= 0x61 && (c | 0x20) <= 0x7a;
  const safe = (k) => (atNewline && b[k - 1] === 0x0a && k >= 2 && !isWs(b[k - 2]) && !isWs(b[k])) ||
    (atSpace && b[k] === 0x20 && b[k - 1] > 0x20 && b[k - 1] < 0x7f && isAlpha(b[k + 1]));
  const cuts = [];
  for (let s = 0; s < b.length;) {
    let e = b.length;
    if (e - s > chunk) {
      e = 0;
      for (let k = s + chunk; k > s; k--) if (safe(k)) { e = k; break; }
      if (!e) for (let k = s + chunk + 1; k < b.length && k <= s + max; k++) if (safe(k)) { e = k; break; }
      if (!e) {
        if (b.length - s <= max) e = b.length;
        else { e = s + max; while (e > s + 1 && (b[e] & 0xc0) === 0x80) e--; }      // a character boundary
      }
    }
    cuts.push(e);
    s = e;
  }
  return cuts;
}

export class Engine {
  // wasm: bytes or a compiled WebAssembly.Module of build/engine_scalar.wasm, engine_simd.wasm or
  // engine_simd_mt.wasm. The _mt build runs on a shared memory; with threads > 1 and spawn, it starts
  // threads - 1 helper threads: spawn({ module, memory, tid, stackTop }) must start app/engine_thread.mjs
  // with that data in a new worker and return it (a browser Worker or a Node worker_threads Worker: its
  // error and exit events are watched; anything with terminate() will do). The engine uses the helpers
  // 1..k that have all started within readyMs, with no gap (engine.threads = 1 + k), and stops the rest;
  // a helper that fails or exits while starting ends the wait for the ones after it. The thread that calls eval must be
  // allowed to block (a worker, or Node's main thread). dispose() stops the helpers. If a helper stops
  // responding during an eval (no progress for stallMs), the engine stops all of them and finishes that
  // eval, and all later ones, on one thread.
  static async create(wasm, { threads = 1, spawn = null, readyMs = 10000, stallMs = 5000 } = {}) {
    const mod = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
    const shared = WebAssembly.Module.imports(mod).some((i) => i.kind === 'memory');
    let memory = null, inst;
    if (shared) {
      memory = new WebAssembly.Memory({ initial: 1024, maximum: 65535, shared: true });   // 64 MiB, up to 4 GiB
      inst = await WebAssembly.instantiate(mod, { env: { memory } });
    } else {
      inst = await WebAssembly.instantiate(mod, {});
    }
    const e = new Engine(inst, memory);
    e.module = mod;
    if (shared) e.x.bpl_pool_set_stall_ms(stallMs);
    if (shared && threads > 1 && spawn) await e.startThreads(threads, spawn, readyMs);
    return e;
  }

  constructor(inst, memory = null) {
    this.x = inst.exports;
    this.mem = memory || this.x.memory;
    this.top = (this.x.__heap_base.value + 63) & ~63;
    this.model = 0;
    this.threads = 1;
    this.helpers = [];
  }

  async startThreads(n, spawn, readyMs = 10000) {
    const want = Math.min(n, 16) - 1;
    const failed = new Set();         // helpers that reported an error or exited
    for (let t = 1; t <= want; t++) {
      const onFail = () => failed.add(t);
      const bottom = this.alloc(HELPER_STACK, 16);
      let h;
      try { h = spawn({ module: this.module, memory: this.mem, tid: t, stackTop: bottom + HELPER_STACK }); } catch { break; }
      if (!h) break;
      if (h.addEventListener) { h.addEventListener('error', onFail); h.addEventListener('messageerror', onFail); }
      else if (h.on) { h.on('error', onFail); h.on('exit', onFail); }
      this.helpers.push(h);
    }
    // until every helper is waiting, the next one in line has failed (the run cannot grow), or time is up
    const t0 = Date.now();
    for (let k; (k = this.x.bpl_pool_ready()) < this.helpers.length && !failed.has(k + 1) && Date.now() - t0 < readyMs;)
      await new Promise((r) => setTimeout(r, 5));
    this.threads = this.x.bpl_pool_set_threads(1 + this.x.bpl_pool_ready());
    for (const h of this.helpers.splice(this.threads - 1)) { try { h.terminate(); } catch { /* already gone */ } }
    return this.threads;
  }

  // Stop the helper threads (the engine continues on one thread).
  dispose() {
    if (this.x.bpl_pool_set_threads) this.x.bpl_pool_set_threads(1);
    for (const h of this.helpers) { try { h.terminate(); } catch { /* already gone */ } }
    this.helpers = [];
    this.threads = 1;
  }

  // ---- memory: a bump allocator above __heap_base (everything the engine keeps lives there)
  alloc(n, align = 64) {
    const p = Math.ceil(this.top / align) * align;
    const end = p + n;
    if (end > 4294901760) throw new EngineError(`out of WebAssembly memory (${(end / 2 ** 20).toFixed(0)} MiB needed)`);
    const have = this.mem.buffer.byteLength;
    if (end > have) {
      try { this.mem.grow(Math.ceil((end - have) / 65536)); }
      catch (e) { throw new EngineError(`the browser refused ${((end - have) / 2 ** 20).toFixed(0)} MiB more memory (${e.message})`); }
    }
    this.top = end;
    return p;
  }
  get u8() { return new Uint8Array(this.mem.buffer); }
  get dv() { return new DataView(this.mem.buffer); }
  put(bytes) { const p = this.alloc(bytes.length, 8); this.u8.set(bytes, p); return p; }
  cstr(s) { return this.put(enc.encode(s + '\0')); }
  str(p) { const u = this.u8; let e = p; while (u[e]) e++; return dec.decode(u.subarray(p, e)); }
  mark() { return this.top; }
  release(m) { this.top = m; }
  // a 64-bit size or offset written by the engine, as a JavaScript number (refused when it would lose precision)
  u64at(p, what) {
    const v = this.dv.getBigUint64(p, true);
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new EngineError(`${what} is too large (${v})`);
    return Number(v);
  }

  // ---- model
  // opts: { nCtx, nBatch, kvF16, policy (0 ggml_ref, 1 x86, 2 arm), maxBytes (optional memory budget) };
  // onProgress(doneBytes, totalBytes). nCtx is lowered to the model's trained context when it is longer (the
  // result says which was used). Every read must return exactly the bytes asked for; a short read is an I/O
  // error. One model per engine. A load that fails (or is cancelled) leaves the engine as it was before it:
  // the model is destroyed, its weights are unregistered, and its memory is given back to the allocator.
  async loadModel(source, opts, onProgress = () => {}) {
    if (this.model || this.loading) throw new EngineError('this engine already holds a model; create a new engine for another');
    if (!Number.isSafeInteger(source.size) || source.size < 0) throw new EngineError(`the model file size ${source.size} is not usable`);
    const mark = this.mark();
    this.loading = true;
    this.pending = 0;
    try {
      return await this.loadModelSteps(source, opts, onProgress);
    } catch (e) {
      if (this.pending) this.x.bpl_dense_destroy(this.pending);
      this.pending = 0; this.model = 0; this.gguf = 0; this.hp = null; this.tok = 0;
      this.release(mark);
      throw e;
    } finally { this.loading = false; }
  }

  async loadModelSteps(source, opts, onProgress) {
    const x = this.x;
    const read = async (off, len) => {
      const b = await source.read(off, len);
      if (!b || b.length !== len) throw new EngineError(`reading the model file failed: ${b ? b.length : 0} of ${len} bytes at offset ${off}`);
      return b;
    };
    // header, read in growing pieces
    let have = Math.min(source.size, 1 << 20);
    let hdr = this.put(await read(0, have));
    const g = this.alloc(256, 8), needp = this.alloc(8, 8);
    const mb = x.bpl_gguf_mem_bytes(hdr, BigInt(have));
    if (mb > BigInt(256 * 2 ** 20)) throw new EngineError('the GGUF header needs more parser memory than is allowed (256 MiB)');
    const memBytes = Number(mb);
    if (!memBytes) throw new EngineError('not a GGUF file this engine reads (magic, version or counts)');
    const gmem = this.alloc(memBytes, 8);
    for (;;) {
      const rc = x.bpl_gguf_parse(g, hdr, BigInt(have), BigInt(source.size), gmem, BigInt(memBytes), needp);
      if (rc === 0) break;
      if (rc !== NEED_MORE) throw new EngineError(`GGUF: ${this.str(x.bpl_gguf_error(g))}`);
      const need = this.u64at(needp, 'the GGUF header size');
      if (need > 256 * 2 ** 20) throw new EngineError(`the GGUF header claims ${(need / 2 ** 20).toFixed(0)} MiB of metadata (at most 256 MiB is read)`);
      const more = await read(have, need - have);
      const nh = this.alloc(need, 8);
      this.u8.copyWithin(nh, hdr, hdr + have);
      this.u8.set(more, nh + have);
      hdr = nh; have = need;
    }
    this.gguf = g;
    // the tokenizer first, so its memory counts in the admission check below (a model whose tokenizer the
    // engine cannot build is refused here, before its weights are read)
    this.initTokenizer(opts.maxBytes || 0);
    const ctxp = this.alloc(4, 4);
    // the trained context (<architecture>.context_length) caps the context asked for
    for (const arch of ['qwen3', 'llama'])
      if (x.bpl_gguf_get_u32(g, this.cstr(`${arch}.context_length`), ctxp) === 0) opts = { ...opts, nCtx: Math.min(opts.nCtx, this.dv.getUint32(ctxp, true)) };
    // plan and create
    const o = this.alloc(16, 8), whyp = this.alloc(4, 4), bytesp = this.alloc(8, 8);
    [opts.nCtx, opts.nBatch, opts.kvF16 ? 1 : 0, opts.policy].forEach((v, i) => this.dv.setUint32(o + 4 * i, v, true));
    let rc = x.bpl_dense_plan(g, o, bytesp, whyp);
    if (rc) throw new EngineError(`model: ${this.str(this.dv.getUint32(whyp, true))}`);
    const bytes = this.u64at(bytesp, 'the model\'s memory plan');
    // admission: everything must fit the budget before the model's memory is reserved: what is held already
    // (header, tokenizer), the model (weights, KV cache, work space), and what each request takes for a while
    // (the logits of one row, and the tokenizer's scratch for one chunk of text, see encode). The WebAssembly
    // memory never shrinks, so it is at least its present size. Outside it, the host holds a read chunk
    // while loading, copies of logits and the page itself: HOST_BYTES for all of that.
    const perRequest = 4 * this.nTokens + Number(this.x.bpl_tok_scratch_bytes(ENCODE_MAX)) + 4 * this.x.bpl_tok_max_ids(ENCODE_MAX) + (1 << 20);
    const wasmNeed = Math.max(this.mem.buffer.byteLength, Math.ceil(this.top / 64) * 64 + bytes + perRequest);
    const needAll = wasmNeed + HOST_BYTES;
    if (opts.maxBytes && needAll > opts.maxBytes)
      throw new EngineError(`this model with a context of ${opts.nCtx} tokens needs about ${(needAll / 2 ** 20).toFixed(0)} MiB of memory, ` +
        `more than this device can safely give a browser tab (about ${(opts.maxBytes / 2 ** 20).toFixed(0)} MiB). Choose a shorter context or a smaller model.`);
    if (wasmNeed > 4294901760)
      throw new EngineError(`this model with a context of ${opts.nCtx} tokens needs about ${(wasmNeed / 2 ** 20).toFixed(0)} MiB, more than a browser tab can address (4 GiB). Choose a shorter context.`);
    const mem = this.alloc(bytes, 64), mp = this.alloc(4, 4);
    rc = x.bpl_dense_create(mem, BigInt(bytes), g, o, mp, whyp);
    if (rc) throw new EngineError(`model: ${this.str(this.dv.getUint32(whyp, true))}`);
    const m = this.dv.getUint32(mp, true);
    this.pending = m;
    // stream every weight through the staging buffer
    const sbp = this.alloc(4, 4), stage = x.bpl_dense_stage(m, sbp), sb = this.dv.getUint32(sbp, true);
    const offp = this.alloc(8, 8), nbp = this.alloc(8, 8), namep = this.alloc(4, 4);
    const nw = x.bpl_dense_n_weights(m);
    let total = 0, done = 0;
    for (let i = 0; i < nw; i++) { x.bpl_dense_weight(m, i, offp, nbp, namep); total += this.u64at(nbp, 'a weight size'); }
    for (let i = 0; i < nw; i++) {
      x.bpl_dense_weight(m, i, offp, nbp, namep);
      const off = this.u64at(offp, 'a weight offset'), nb = this.u64at(nbp, 'a weight size');
      for (let d = 0; d < nb;) {
        const k = Math.min(sb, nb - d);
        this.u8.set(await read(off + d, k), stage);
        rc = x.bpl_dense_ingest(m, i, k);
        if (rc) throw new EngineError(`loading ${this.str(this.dv.getUint32(namep, true))} failed (status ${rc})`);
        d += k; done += k;
      }
      await onProgress(done, total);   // may throw to cancel the load
    }
    if (!x.bpl_dense_ready(m)) throw new EngineError('model incomplete after loading every weight');
    this.model = m; this.pending = 0;
    const hp = x.bpl_dense_hp(m), u = (k) => this.dv.getUint32(hp + 4 * k, true);
    this.hp = { nEmbd: u(0), nLayer: u(1), nHead: u(2), nHeadKv: u(3), headDim: u(4), nFf: u(5), nVocab: u(6), nCtxTrain: u(7), tied: u(8),
      arch: u(11) === 1 ? 'llama' : 'qwen3', nCtx: opts.nCtx };
    this.opts = opts;
    this.ioMark = this.mark();
    return this.hp;
  }

  // Run tokens at positions pos0..; returns a Float32Array copy of the logits (last row, or every row).
  eval(tokens, pos0, allRows = false) {
    const x = this.x, V = this.hp.nVocab, m0 = this.mark();
    try {
      const tp = this.alloc(4 * tokens.length, 4);
      new Int32Array(this.mem.buffer, tp, tokens.length).set(tokens);
      const rows = allRows ? tokens.length : 1;
      const lp = this.alloc(4 * rows * V, 64);
      let rc = x.bpl_dense_eval(this.model, tp, tokens.length, pos0, lp, allRows ? 1 : 0);
      if (rc === E_THREADS) {
        // a helper thread stopped responding: stop them all (so none can come back to a finished task) and
        // run the same tokens again on this thread (they rewrite the same KV cache rows and logits)
        this.dispose();
        rc = x.bpl_dense_eval(this.model, tp, tokens.length, pos0, lp, allRows ? 1 : 0);
      }
      if (rc) throw new EngineError(`eval failed (status ${rc})`);
      return new Float32Array(this.mem.buffer.slice(lp, lp + 4 * rows * V));
    } finally { this.release(m0); }
  }

  // ---- tokenizer, from the GGUF vocabulary
  // With a memory budget (maxBytes), the tokenizer's memory is estimated from the sizes of its GGUF arrays
  // and checked before any of it is reserved.
  initTokenizer(maxBytes = 0) {
    if (this.tok) return;                       // built once per model (loadModel builds it)
    const x = this.x, g = this.gguf, nP = this.alloc(8, 8), bP = this.alloc(8, 8);
    if (maxBytes) {
      let est = 1 << 20;
      for (const key of ['tokenizer.ggml.tokens', 'tokenizer.ggml.merges']) {
        if (x.bpl_gguf_str_array_bytes(g, this.cstr(key), nP, bP)) continue;
        const n = Number(this.dv.getBigUint64(nP, true)), b = Number(this.dv.getBigUint64(bP, true));
        // the strings read out (text, offsets, types) and the tokenizer built from them (text, offsets,
        // types, a hash of twice the entries, merge tables of twice the entries, sort space)
        est += 2 * b + 64 * n;
      }
      const need = Math.max(this.mem.buffer.byteLength, this.top + est) + HOST_BYTES;
      if (need > maxBytes)
        throw new EngineError(`this model's tokenizer alone needs about ${(need / 2 ** 20).toFixed(0)} MiB, more than this device can safely give a browser tab (about ${(maxBytes / 2 ** 20).toFixed(0)} MiB)`);
    }
    const strArr = (key) => {
      const k = this.cstr(key);
      if (x.bpl_gguf_str_array_bytes(g, k, nP, bP)) throw new EngineError(`GGUF has no ${key}`);
      const n = Number(this.dv.getBigUint64(nP, true)), b = Number(this.dv.getBigUint64(bP, true));
      const text = this.alloc(b + 1, 8), off = this.alloc(4 * (n + 1), 4);
      if (x.bpl_gguf_str_array(g, k, text, BigInt(b + 1), off, BigInt(n + 1))) throw new EngineError(`cannot read ${key}`);
      return { n, text, off };
    };
    const toks = strArr('tokenizer.ggml.tokens'), merges = strArr('tokenizer.ggml.merges');
    const types = this.alloc(4 * toks.n, 4), k = this.cstr('tokenizer.ggml.token_type');
    if (x.bpl_gguf_i32_array(g, k, types, BigInt(toks.n), nP)) throw new EngineError('cannot read tokenizer.ggml.token_type');
    const src = this.alloc(28, 4);
    [toks.n, toks.text, toks.off, types, merges.n, merges.text, merges.off].forEach((v, i) => this.dv.setUint32(src + 4 * i, v, true));
    const tb = x.bpl_tok_mem_bytes(src);
    if (!tb) throw new EngineError('malformed tokenizer vocabulary');
    const tm = this.alloc(tb, 8), tp = this.alloc(4, 4);
    const rc = x.bpl_tok_init(tm, tb, src, tp);
    if (rc) throw new EngineError(`this model's tokenizer cannot be used (status ${rc}${rc === -18 ? `: ${this.str(x.bpl_tok_init_error())}` : ''})`);
    this.tok = this.dv.getUint32(tp, true);
    this.nTokens = toks.n;
    // the pre-tokenizer named by the file (tokenizer.ggml.pre): qwen2 (Qwen3) or smollm (SmolLM2)
    const model = this.ggufStr('tokenizer.ggml.model'), pre = this.ggufStr('tokenizer.ggml.pre');
    const PRE = { qwen2: 0, smollm: 1 };
    if (model !== 'gpt2') throw new EngineError(`this model's tokenizer (${model}) is not byte-level BPE (gpt2)`);
    if (!(pre in PRE)) throw new EngineError(`this model's pre-tokenizer (${pre}) is not one the engine implements (${Object.keys(PRE).join(', ')})`);
    if (x.bpl_tok_set_pre(this.tok, PRE[pre])) throw new EngineError('cannot set the pre-tokenizer');
    this.pre = pre;
    // where encode may cut a long text: not inside an added token, so not at a kind of place one spans
    this.cutAtNewline = true; this.cutAtSpace = true;
    {
      const bp = this.alloc(4, 4), lp = this.alloc(4, 4);
      for (let id = 0; id < toks.n; id++) {
        const ty = x.bpl_tok_type(this.tok, id);
        if ((ty !== 3 && ty !== 4) || x.bpl_tok_token_bytes(this.tok, id, bp, lp)) continue;
        const p = this.dv.getUint32(bp, true), n = this.dv.getUint32(lp, true);
        for (let i = 0; i < n; i++) {
          if (this.u8[p + i] === 0x0a) this.cutAtNewline = false;
          if (this.u8[p + i] === 0x20) this.cutAtSpace = false;
        }
      }
    }
    this.decBuf = { st: this.alloc(8, 4), bp: this.alloc(4, 4), lp: this.alloc(4, 4), out: this.alloc(4096, 8) };
    this.ioMark = this.mark();
  }

  // A string from the GGUF metadata, or null when the key is absent.
  ggufStr(key) {
    const m0 = this.mark();
    try {
      const sp = this.alloc(4, 4), np = this.alloc(8, 8);
      if (this.x.bpl_gguf_get_str(this.gguf, this.cstr(key), sp, np)) return null;
      const p = this.dv.getUint32(sp, true), n = this.u64at(np, key);
      return dec.decode(this.u8.slice(p, p + n));
    } finally { this.release(m0); }
  }

  // The id of an added token (such as <|im_end|>) with exactly this text, or -1.
  tokenId(text) {
    const m0 = this.mark();
    try { const b = enc.encode(text); return this.x.bpl_tok_find_added(this.tok, this.put(b), b.length); } finally { this.release(m0); }
  }

  // Encode chat-template parts: control tokens with special parsing, text without it (see app/chat.mjs).
  encodeParts(parts) {
    const ids = [];
    for (const p of parts) for (const id of this.encode(p.text, p.special)) ids.push(id);
    return ids;
  }

  // Encode text in pieces of about ENCODE_CHUNK bytes and never more than ENCODE_MAX (see encodeCuts), so
  // the tokenizer's scratch stays bounded however long the text, such as attached files.
  encode(text, parseSpecial = true, chunk = ENCODE_CHUNK, max = ENCODE_MAX) {
    const b = enc.encode(text), ids = [];
    let s = 0;
    for (const e of encodeCuts(b, chunk, max, this.cutAtNewline !== false, this.cutAtSpace !== false)) {
      for (const id of this.encodeBytes(b.subarray(s, e), parseSpecial)) ids.push(id);
      s = e;
    }
    return ids;
  }

  encodeBytes(b, parseSpecial) {
    const x = this.x, m0 = this.mark();
    try {
      const tp = this.put(b);
      const sb = x.bpl_tok_scratch_bytes(b.length), cap = x.bpl_tok_max_ids(b.length);
      if (!sb || !cap) throw new EngineError(`the text is too long to encode (${b.length} bytes in one piece)`);
      const sp = this.alloc(sb, 8), ip = this.alloc(4 * cap, 4), np = this.alloc(4, 4);
      const rc = x.bpl_tok_encode(this.tok, tp, b.length, parseSpecial ? 1 : 0, ip, cap, np, sp, sb);
      if (rc) throw new EngineError(`tokenizer: status ${rc}`);
      return Array.from(new Int32Array(this.mem.buffer, ip, this.dv.getUint32(np, true)));
    } finally { this.release(m0); }
  }


  // Streaming decoder: push(id) returns the text completed by that token (UTF-8 split across tokens is
  // held until it completes); finish() returns what is left.
  // One decoder at a time: a new one resets the shared state.
  decoder() {
    const x = this.x, { st, bp, lp, out } = this.decBuf;
    this.u8.fill(0, st, st + 8);
    const self = this;
    return {
      push(id) {
        if (x.bpl_tok_token_bytes(self.tok, id, bp, lp)) return '';
        let src = self.dv.getUint32(bp, true), n = self.dv.getUint32(lp, true), s = '';
        while (n > 0) {
          const k = Math.min(n, 1000);
          const w = x.bpl_utf8_stream_push(st, src, k, out);
          s += dec.decode(self.u8.subarray(out, out + w));
          src += k; n -= k;
        }
        return s;
      },
      finish() { const w = x.bpl_utf8_stream_finish(st, out); return dec.decode(self.u8.subarray(out, out + w)); },
    };
  }
}
