// test_engine_threads.mjs - the threaded engine (build/engine_simd_mt.wasm through app/engine.mjs, helper
// threads from app/engine_thread.mjs) behaves like the one-thread engine whatever happens to its helpers:
// with 2, 3 and 4 threads the logits are bit-identical to the single-thread SIMD build's (a batch prompt
// with every row, then single tokens); helpers that never start leave one thread, and spawning that fails
// after one helper leaves two; a helper whose worker fails after it was created (an error event) ends the
// wait at once and only the gap-free run of helpers before it is used (helper 1 failing: one thread;
// helper 2 failing: two), the others stopped; a helper that dies holding an unfinished chunk in the middle
// of an eval, and one that dies while the engine is idle, are noticed after the stall time, and that eval
// and the later ones still return the right logits (on one thread, with the helpers stopped); after
// dispose() the engine works on one thread; and many engines created and disposed in a row leave no
// thread running (the process ends by itself).
//   node tests/node/test_engine_threads.mjs BUILD_DIR MODEL.gguf
import fs from 'node:fs';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { Engine } from '../../app/engine.mjs';

const [buildDir, modelPath] = process.argv.slice(2);
if (!modelPath) { console.error('usage: test_engine_threads.mjs BUILD_DIR MODEL.gguf'); process.exit(2); }
let failed = 0;
const check = (ok, what) => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${what}`); if (!ok) failed++; };

const data = fs.readFileSync(modelPath);
const source = { size: data.length, async read(off, len) { return data.subarray(off, off + len); } };
const OPTS = { nCtx: 256, nBatch: 32, kvF16: true, policy: 0 };
const ST = await WebAssembly.compile(fs.readFileSync(path.join(buildDir, 'engine_simd.wasm')));
const MT = await WebAssembly.compile(fs.readFileSync(path.join(buildDir, 'engine_simd_mt.wasm')));
const helperUrl = new URL('../../app/engine_thread.mjs', import.meta.url);
const spawn = (d) => new Worker(helperUrl, { workerData: d });

const prompt = Array.from({ length: 40 }, (_, i) => (i * 37 + 11) % 200);
async function run(engine) {          // a batch prompt (every row), then 8 single tokens
  await engine.loadModel(source, OPTS);
  const out = [engine.eval(prompt, 0, true)];
  for (let i = 0; i < 8; i++) out.push(engine.eval([(i * 13) % 200], prompt.length + i, false));
  return out;
}
const same = (a, b) => a.length === b.length && a.every((x, i) => x.length === b[i].length &&
  Buffer.from(x.buffer, x.byteOffset, x.byteLength).equals(Buffer.from(b[i].buffer, b[i].byteOffset, b[i].byteLength)));

const ref = await run(await Engine.create(ST));

for (const n of [2, 3, 4]) {
  const e = await Engine.create(MT, { threads: n, spawn });
  const got = await run(e);
  check(e.threads === n && same(got, ref), `${n} threads: logits bit-identical to the single-thread build (${e.threads} running)`);
  e.dispose();
}

{
  const e = await Engine.create(MT, { threads: 4, spawn: () => ({ terminate() {} }), readyMs: 300 });
  check(e.threads === 1 && same(await run(e), ref), `helpers that never start: one thread (${e.threads}), right logits`);
}
{
  const e = await Engine.create(MT, { threads: 4, spawn: (d) => { if (d.tid > 1) throw new Error('no more workers'); return spawn(d); } });
  check(e.threads === 2 && same(await run(e), ref), `only one helper could be spawned: two threads (${e.threads}), right logits`);
  e.dispose();
}
// a worker that starts but then fails (as a browser Worker whose module fails to load or run)
const broken = () => new Worker('throw new Error("helper failed to start")', { eval: true });
for (const [bad, expect] of [[1, 1], [2, 2]]) {
  const t0 = Date.now();
  const e = await Engine.create(MT, { threads: 4, spawn: (d) => (d.tid === bad ? broken() : spawn(d)), readyMs: 20000 });
  const secs = (Date.now() - t0) / 1000;
  check(e.threads === expect && e.helpers.length === expect - 1 && secs < 10 && same(await run(e), ref),
    `helper ${bad} fails after its worker was created: ${e.threads} thread(s) (the helpers before it), the wait ended after ${secs.toFixed(1)} s, right logits`);
  e.dispose();
}
{
  const e = await Engine.create(MT, { threads: 3, spawn, stallMs: 500 });
  await e.loadModel(source, OPTS);
  e.x.bpl_pool_test_hang(2);            // helper 2 stops for good inside its next chunk
  const t0 = Date.now();
  const got = [e.eval(prompt, 0, true)];
  const secs = (Date.now() - t0) / 1000;
  for (let i = 0; i < 8; i++) got.push(e.eval([(i * 13) % 200], prompt.length + i, false));
  check(e.threads === 1 && e.helpers.length === 0 && secs < 5 && same(got, ref),
    `a helper that dies holding a chunk in the middle of an eval: noticed in ${secs.toFixed(1)} s (stall time 0.5 s), the helpers stopped, right logits on one thread`);
}
{
  const e = await Engine.create(MT, { threads: 3, spawn, stallMs: 500 });
  await e.loadModel(source, OPTS);
  await e.helpers[1].terminate();       // dies while waiting for work
  const t0 = Date.now();
  const got = [e.eval(prompt, 0, true)];
  const secs = (Date.now() - t0) / 1000;
  for (let i = 0; i < 8; i++) got.push(e.eval([(i * 13) % 200], prompt.length + i, false));
  check(e.threads === 1 && e.helpers.length === 0 && secs < 5 && same(got, ref),
    `a helper that died while idle: noticed in ${secs.toFixed(1)} s, the helpers stopped, right logits on one thread`);
}
{
  const e = await Engine.create(MT, { threads: 4, spawn });
  e.dispose();
  check(e.threads === 1 && same(await run(e), ref), 'after dispose(): one thread, right logits');
}
for (let i = 0; i < 20; i++) { const e = await Engine.create(MT, { threads: 4, spawn }); await e.loadModel(source, OPTS); e.eval([1, 2, 3], 0); e.dispose(); }
check(true, '20 threaded engines created, used and disposed');

if (failed) { console.log(`${failed} check(s) failed`); process.exit(1); }
console.log('All thread checks passed.');
