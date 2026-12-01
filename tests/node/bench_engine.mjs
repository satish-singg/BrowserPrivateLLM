// bench_engine.mjs - whole-model speed of the WebAssembly engine (app/engine.mjs) with 1 thread (the SIMD
// build) and with 2, 4, ... threads (the threaded build), as the browser app runs it: an fp16 KV cache, a
// 256-token prompt read in chunks of 32 (prompt tokens/s), then 64 tokens one at a time (decode tokens/s).
// Each figure is the best of 3 runs. Prints a table and, with BPL_BENCH_JSON=path, writes the figures.
//   node tests/node/bench_engine.mjs MODEL.gguf [MODEL.gguf ...]
//   BPL_BENCH_THREADS=1,2,4 node tests/node/bench_engine.mjs MODEL.gguf     (thread counts; default 1, 2, 4,
//                                                         ... below the machine's cores, then cores - 1 and cores)
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { Engine } from '../../app/engine.mjs';

const models = process.argv.slice(2);
if (!models.length) { console.error('usage: bench_engine.mjs MODEL.gguf [MODEL.gguf ...]'); process.exit(2); }
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const cores = os.availableParallelism ? os.availableParallelism() : os.cpus().length;
let counts = [1];
for (let t = 2; t < Math.min(cores, 16); t *= 2) counts.push(t);
if (cores > 2) counts.push(Math.min(cores - 1, 16));          // all but one core
if (cores > 1) counts.push(Math.min(cores, 16));
counts.sort((a, b) => a - b);
counts = [...new Set(counts)];
if (process.env.BPL_BENCH_THREADS) counts = process.env.BPL_BENCH_THREADS.split(',').map(Number).filter((n) => n >= 1 && n <= 16);
const ST = await WebAssembly.compile(fs.readFileSync(path.join(root, 'build/engine_simd.wasm')));
const MT = await WebAssembly.compile(fs.readFileSync(path.join(root, 'build/engine_simd_mt.wasm')));
const helperUrl = new URL('../../app/engine_thread.mjs', import.meta.url);
const spawn = (d) => new Worker(helperUrl, { workerData: d });
const PROMPT = 256, DECODE = 64, CHUNK = 32, RUNS = 3;

console.log(`${cores} cores; threads tried: ${counts.join(', ')}`);
const results = [];
for (const file of models) {
  const data = fs.readFileSync(file);
  const source = { size: data.length, async read(off, len) { return data.subarray(off, off + len); } };
  console.log(`\n${path.basename(file)} (${(data.length / 2 ** 20).toFixed(0)} MiB)`);
  console.log('threads   prompt tokens/s   decode tokens/s   decode speed-up');
  let base = 0;
  for (const n of counts) {
    const e = await Engine.create(n > 1 ? MT : ST, { threads: n, spawn });
    await e.loadModel(source, { nCtx: 512, nBatch: CHUNK, kvF16: true, policy: 0 });
    const V = e.hp.nVocab;
    const prompt = Array.from({ length: PROMPT }, (_, i) => (i * 7919 + 13) % V);
    let pf = Infinity, dc = Infinity;
    for (let r = 0; r < RUNS; r++) {
      let t0 = performance.now();
      for (let p = 0; p < PROMPT; p += CHUNK) e.eval(prompt.slice(p, p + CHUNK), p, false);
      pf = Math.min(pf, (performance.now() - t0) / 1000);
      t0 = performance.now();
      for (let i = 0; i < DECODE; i++) e.eval([(i * 104729) % V], PROMPT + i, false);
      dc = Math.min(dc, (performance.now() - t0) / 1000);
    }
    const ran = e.threads;
    e.dispose();
    const prompt_tps = PROMPT / pf, decode_tps = DECODE / dc;
    if (n === 1) base = decode_tps;
    console.log(`${String(ran).padStart(7)}   ${prompt_tps.toFixed(1).padStart(15)}   ${decode_tps.toFixed(1).padStart(15)}   ${base ? (decode_tps / base).toFixed(2).padStart(13) + 'x' : ''}`);
    results.push({ model: path.basename(file), threads: ran, prompt_tokens_per_s: prompt_tps, decode_tokens_per_s: decode_tps });
  }
}
if (process.env.BPL_BENCH_JSON) fs.writeFileSync(process.env.BPL_BENCH_JSON, JSON.stringify({ cores, results }, null, 1));
