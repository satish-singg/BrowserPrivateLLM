// test_tokenizer_wasm.mjs - the tokenizer as WebAssembly (build/tokenizer.wasm) on a fixture: every case
// must encode to the oracle's ids and decode, streamed token by token, to the NFC text. Then all the
// fixture's texts joined by line breaks are encoded whole and in pieces cut where app/engine.mjs cuts long
// text (encodeCuts, 1 KiB pieces): the ids must be identical.
//   node tests/node/test_tokenizer_wasm.mjs VOCAB.bin FIXTURE.bin LABEL
// Inputs from tools/reference/tok_vectors.py (scripts/06_test_tokenizer.sh writes them into build/tok/).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { encodeCuts } from '../../app/engine.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const [vocabPath, fixPath, label] = process.argv.slice(2);
if (!label) { console.error('usage: test_tokenizer_wasm.mjs VOCAB.bin FIXTURE.bin LABEL'); process.exit(2); }

const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(root, 'build/tokenizer.wasm')), {});
const ex = instance.exports;
const mem = ex.memory;
let top = (ex.__heap_base.value + 7) & ~7;
const u8 = () => new Uint8Array(mem.buffer);
const dv = () => new DataView(mem.buffer);
function alloc(n) {
  const p = top;
  top = (top + n + 7) & ~7;
  if (top > mem.buffer.byteLength) mem.grow(Math.ceil((top - mem.buffer.byteLength) / 65536));
  return p;
}
function put(bytes) { const p = alloc(bytes.length); u8().set(bytes, p); return p; }

// ---- vocabulary
const vb = fs.readFileSync(vocabPath);
const v = new DataView(vb.buffer, vb.byteOffset, vb.byteLength);
if (vb.toString('latin1', 0, 4) !== 'BPLV' || v.getUint32(4, true) !== 2) throw new Error(`${vocabPath}: not BPLV v2`);
const nTok = v.getUint32(8, true), nMerge = v.getUint32(12, true), pre = v.getUint32(16, true);
let o = 20;
const tokOff = vb.subarray(o, o += 4 * (nTok + 1));
const types = vb.subarray(o, o += 4 * nTok);
const mergeOff = vb.subarray(o, o += 4 * (nMerge + 1));
const textLen = v.getUint32(20 + 4 * nTok, true), mergeLen = v.getUint32(20 + 4 * (nTok + 1) + 4 * nTok + 4 * nMerge, true);
const tokText = vb.subarray(o, o += textLen), mergeText = vb.subarray(o, o += mergeLen);
const src = alloc(28), pTokText = put(tokText), pTokOff = put(tokOff), pTypes = put(types), pMergeText = put(mergeText), pMergeOff = put(mergeOff);
for (const [i, val] of [nTok, pTokText, pTokOff, pTypes, nMerge, pMergeText, pMergeOff].entries()) dv().setUint32(src + 4 * i, val, true);
const memBytes = ex.bpl_tok_mem_bytes(src);
if (!memBytes) throw new Error('bpl_tok_mem_bytes refused the vocabulary');
const tokMem = alloc(memBytes), outTok = alloc(4);
const t0 = performance.now();
const rc = ex.bpl_tok_init(tokMem, memBytes, src, outTok);
if (rc !== 0) {
  const u8 = new Uint8Array(ex.memory.buffer), w = ex.bpl_tok_init_error();
  let e = w; while (u8[e]) e++;
  throw new Error(`bpl_tok_init failed (${rc}): ${Buffer.from(u8.subarray(w, e)).toString()}`);
}
const tok = dv().getUint32(outTok, true);
if (ex.bpl_tok_set_pre(tok, pre) !== 0) throw new Error(`pre-tokenizer ${pre} refused`);
console.log(`vocab ${vocabPath}: ${nTok} tokens, ${nMerge} merges, ${(memBytes / 1048576).toFixed(1)} MiB, init ${(performance.now() - t0).toFixed(0)} ms (WebAssembly)`);

// ---- fixture
const fb = fs.readFileSync(fixPath);
const f = new DataView(fb.buffer, fb.byteOffset, fb.byteLength);
if (fb.toString('latin1', 0, 4) !== 'BPLT' || f.getUint32(4, true) !== 1) throw new Error(`${fixPath}: not BPLT v1`);
const cases = f.getUint32(8, true);
o = 12;
const rd = () => { const x = f.getUint32(o, true); o += 4; return x; };
const blob = () => { const n = rd(); const b = fb.subarray(o, o + n); o += n; return b; };
const mark = top;
let pass = 0, decodeFail = 0, shown = 0, bytes = 0, tEnc = 0;
const corpus = [];
for (let c = 0; c < cases; c++) {
  const ps = rd(), name = blob().toString(), text = blob();
  corpus.push(text);
  const ni = rd(); const want = new Int32Array(fb.buffer.slice(fb.byteOffset + o, fb.byteOffset + o + 4 * ni)); o += 4 * ni;
  const nfc = blob();
  top = mark;
  const pText = put(text), sb = ex.bpl_tok_scratch_bytes(text.length), cap = ex.bpl_tok_max_ids(text.length);
  const pScratch = alloc(sb), pIds = alloc(4 * cap), pN = alloc(4);
  const t1 = performance.now();
  const r = ex.bpl_tok_encode(tok, pText, text.length, ps, pIds, cap, pN, pScratch, sb);
  tEnc += performance.now() - t1; bytes += text.length;
  const n = dv().getUint32(pN, true);
  const got = new Int32Array(mem.buffer.slice(pIds, pIds + 4 * n));
  const ok = r === 0 && n === ni && got.every((x, i) => x === want[i]);
  if (ok) pass++;
  else if (shown++ < 8) console.log(`  FAIL ${name}: rc ${r}, ${n} ids, want ${ni}`);
  if (r !== 0) continue;
  // decode through the streaming UTF-8 assembler
  const st = alloc(8), pB = alloc(4), pL = alloc(4), out = alloc(3 * (nfc.length + 4 * n) + 64);
  u8().fill(0, st, st + 8);
  let w = 0;
  for (let i = 0; i < n; i++) {
    if (ex.bpl_tok_token_bytes(tok, got[i], pB, pL) !== 0) { w = -1; break; }
    w += ex.bpl_utf8_stream_push(st, dv().getUint32(pB, true), dv().getUint32(pL, true), out + w);
  }
  if (w >= 0) w += ex.bpl_utf8_stream_finish(st, out + w);
  if (w !== nfc.length || !Buffer.from(u8().subarray(out, out + w)).equals(nfc)) { if (decodeFail++ < 4) console.log(`  DECODE MISMATCH ${name}`); }
}
console.log(`tokenizer fixture ${label} (WebAssembly): ${pass} / ${cases} cases${decodeFail ? `, ${decodeFail} decode failures` : ', every decode gives the NFC text back'}; encode ${(bytes / tEnc / 1e3).toFixed(1)} MB/s`);

// ---- encoding in pieces, as app/engine.mjs does for long text, gives the ids of the whole text
let atNewline = true, atSpace = true;
{
  top = mark;
  const bp = alloc(4), lp = alloc(4);
  for (let id = 0; id < nTok; id++) {
    const ty = ex.bpl_tok_type(tok, id);
    if ((ty !== 3 && ty !== 4) || ex.bpl_tok_token_bytes(tok, id, bp, lp)) continue;
    const p = dv().getUint32(bp, true), n = dv().getUint32(lp, true), u8 = new Uint8Array(mem.buffer, p, n);
    if (u8.includes(0x0a)) atNewline = false;
    if (u8.includes(0x20)) atSpace = false;
  }
}
const encodeAll = (b) => {
  top = mark;
  const pText = put(b), sb = ex.bpl_tok_scratch_bytes(b.length), cap = ex.bpl_tok_max_ids(b.length);
  const pScratch = alloc(sb), pIds = alloc(4 * cap), pN = alloc(4);
  if (ex.bpl_tok_encode(tok, pText, b.length, 0, pIds, cap, pN, pScratch, sb) !== 0) throw new Error('encoding the joined texts failed');
  return Array.from(new Int32Array(mem.buffer, pIds, dv().getUint32(pN, true)));
};
const joined = Buffer.concat(corpus.flatMap((t) => [t, Buffer.from('\n')]));
const whole = encodeAll(joined);
let same = true;
// both kinds of cut, then before spaces alone (so that kind is exercised on its own)
for (const [nl, sp, what] of [[atNewline, atSpace, 'after line breaks and before spaces'], [false, atSpace, 'before spaces only']]) {
  if (!nl && !sp) continue;
  const parts = [];
  let s0 = 0;
  const cuts = encodeCuts(joined, 1024, 1 << 30, nl, sp);
  for (const e of cuts) { for (const id of encodeAll(joined.subarray(s0, e))) parts.push(id); s0 = e; }
  const ok = parts.length === whole.length && parts.every((x, i) => x === whole[i]);
  same &&= ok;
  console.log(`encoding in pieces ${label} (WebAssembly): ${ok ? 'identical' : 'DIFFERENT'} ids for ${joined.length} bytes in ${cuts.length} pieces cut ${what}`);
}
process.exit(pass === cases && !decodeFail && same ? 0 : 1);
