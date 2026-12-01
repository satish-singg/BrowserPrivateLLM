// test_engine_lifecycle.mjs - loading through app/engine.mjs fails cleanly: a load that fails at any stage
// (a model too big for the memory budget, a weight block with an Inf scale, a short read in the middle of a
// matrix, a cancel after the first weights) leaves the engine exactly as before it (no model, allocator back
// at its mark), many such failures in a row leak nothing (neither memory nor tensor registrations), and the
// same engine then loads the model and evaluates it. A second model on the same engine is refused.
//   node tests/node/test_engine_lifecycle.mjs ENGINE.wasm MODEL.gguf
import fs from 'node:fs';
import { Engine } from '../../app/engine.mjs';

const [wasmPath, modelPath] = process.argv.slice(2);
if (!modelPath) { console.error('usage: test_engine_lifecycle.mjs ENGINE.wasm MODEL.gguf'); process.exit(2); }
let failed = 0;
const check = (ok, what) => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${what}`); if (!ok) failed++; };

const data = fs.readFileSync(modelPath);
const sourceOf = (bytes, { shortAt = -1 } = {}) => ({
  size: bytes.length,
  async read(off, len) { return shortAt >= 0 && off > 0 && off + len > shortAt ? bytes.subarray(off, Math.max(off, shortAt)) : bytes.subarray(off, off + len); },
});
const OPTS = { nCtx: 64, nBatch: 8, kvF16: true, policy: 0 };
const engine = await Engine.create(fs.readFileSync(wasmPath));
const start = engine.mark();

// a copy with an Inf block scale in the last weight matrix (found through a first, good load's weight list)
const probe = await Engine.create(fs.readFileSync(wasmPath));
await probe.loadModel(sourceOf(data), OPTS);
const x = probe.x, offp = probe.alloc(8, 8), nbp = probe.alloc(8, 8), namep = probe.alloc(4, 4);
let lastBig = null;
for (let i = 0; i < x.bpl_dense_n_weights(probe.model); i++) {
  x.bpl_dense_weight(probe.model, i, offp, nbp, namep);
  const nb = probe.u64at(nbp, 'size');
  if (nb >= 210 && probe.str(probe.dv.getUint32(namep, true)).includes('ffn_down')) lastBig = { off: probe.u64at(offp, 'off'), nb };
}
const infScale = Buffer.from(data);
// fp16 +Inf where the first block keeps its scale d: byte 0 (Q8_0, Q4_K, Q5_K) and byte 208 (Q6_K); in the
// other formats the second spot falls on quantized values, where any bits are valid
if (lastBig) for (const at of [0, 208]) { infScale[lastBig.off + at] = 0x00; infScale[lastBig.off + at + 1] = 0x7c; }

const cases = [
  ['a memory budget too small', () => engine.loadModel(sourceOf(data), { ...OPTS, maxBytes: 1 << 20 }), /more than this device/],
  ['an Inf block scale in a weight matrix', () => engine.loadModel(sourceOf(infScale), OPTS), /failed/],
  ['a short read in the middle of the weights', () => engine.loadModel(sourceOf(data, { shortAt: Math.floor(data.length * 0.6) }), OPTS), /reading the model file failed/],
  ['a cancel after the first weights', () => engine.loadModel(sourceOf(data), OPTS, () => { throw new Error('cancelled'); }), /cancelled/],
];
for (const [what, run, why] of cases) {
  let err = null;
  try { await run(); } catch (e) { err = e; }
  check(err && why.test(err.message) && engine.model === 0 && engine.mark() === start,
        `${what}: the load fails (${err ? err.message.slice(0, 70) : 'no error'}) and the engine is as before`);
}
check(!!lastBig, 'the Inf-scale case changed a real weight block');
for (let i = 0; i < 300; i++) {
  try { await engine.loadModel(sourceOf(infScale), OPTS); } catch { /* expected */ }
  try { await engine.loadModel(sourceOf(data), OPTS, () => { throw new Error('cancelled'); }); } catch { /* expected */ }
}
check(engine.model === 0 && engine.mark() === start, '600 more failed loads leave the engine as before');
const hp = await engine.loadModel(sourceOf(data), OPTS);
const logits = engine.eval([1, 2, 3], 0, false);
check(engine.model !== 0 && hp.nLayer > 0 && logits.length === hp.nVocab && logits.every(Number.isFinite),
      'then the same engine loads the model (no leaked tensor registrations) and evaluates it');
let again = null;
try { await engine.loadModel(sourceOf(data), OPTS); } catch (e) { again = e; }
check(again && /already holds a model/.test(again.message) && engine.model !== 0, 'a second model on the same engine is refused, and the first stays');

console.log(failed ? `test_engine_lifecycle: ${failed} check(s) FAILED` : 'test_engine_lifecycle: all checks passed');
process.exit(failed ? 1 : 0);
