// Multi-threaded checked matmul on one shared WebAssembly.Memory (pool.mjs).
//
// Correctness: every output bit-identical to the single-thread result for 1, 2, 4 and 8 workers,
// both layouts, with even, random and mostly-empty row partitions (fewer rows than workers);
// invalid partitions refused before anything runs; cancellation before a job writes nothing and
// cancellation from another thread stops a running job at a tile boundary; memory growth while the
// pool runs; a checked-call error inside a worker fails the job.
// Robustness: injected failures (before ready, exception mid-job, silent exit mid-job, hang mid-job)
// end the job with an error within the deadline and the pool shuts down; a new pool then works.
// Instantiation: stack placed first, initialised data not reset by later instances, guard zones
// between worker stacks intact, stack high-water mark reported.
// Throughput (steady state, spawn excluded) and barrier round trip are reported.
//
// Environment: BPL_BIG=1 uses a 272 MiB weight matrix (streams from memory) instead of 8.5 MiB.
//              BPL_BUILD=q8_0_relaxed_mt tests the relaxed-SIMD build instead of SIMD128.
import fs from 'node:fs';
import os from 'node:os';
import { Worker } from 'node:worker_threads';
import { Pool, PoolError, INJECT, CTL, CTL_BYTES, cancelJob } from './pool.mjs';
import { rng, check, finish, fmt, bitEqual, align, ROOT, loadTensor, LAYOUT, makeCase } from './common.mjs';

const BUILD = process.env.BPL_BUILD || 'q8_0_simd_mt', BIG = process.env.BPL_BIG === '1';
const K = 1024, N = BIG ? 262144 : 8192, nb = K / 32, stride = K + nb * 2;
const mod = new WebAssembly.Module(fs.readFileSync(new URL(`build/${BUILD}.wasm`, ROOT)));
console.log(`build ${BUILD}, matrix ${N} x ${K} (${fmt(N * stride / 2 ** 20, 1)} MiB per layout), ${os.cpus().length} logical CPUs`);

const mem = new WebAssembly.Memory({ initial: 64, maximum: 65535, shared: true });
const main = new WebAssembly.Instance(mod, { env: { memory: mem } }).exports;
check(main.__stack_pointer.value <= main.__data_end.value, `stack placed first (stack top ${main.__stack_pointer.value} <= data end ${main.__data_end.value})`);

// Memory: the pool's control block and worker stacks first, then the arena for everything the
// checked calls may touch, so no tensor, activation or output can land on a stack.
const REGION = align(main.__heap_base.value), poolEnd = align(REGION + CTL_BYTES + 8 * (256 * 1024 + 4096) + 4096);
check(main.bpl_arena_set(poolEnd, BigInt(2 ** 32 - poolEnd)) === 0, 'arena set above the worker stacks');
// Weights: no -128 values so the relaxed build can run them too.
const { gguf, x } = makeCase(N, K, 7, false);
const heap = { p: poolEnd };
const rowsT = loadTensor(main, mem, heap, gguf, N, K, LAYOUT.ROWS);
const ggufT = loadTensor(main, mem, heap, gguf, N, K, LAYOUT.GGUF);
const small = makeCase(3, K, 9, false), smallT = loadTensor(main, mem, heap, small.gguf, 3, K, LAYOUT.ROWS);
const X = align(heap.p), XQ = align(X + K * 4), XS = align(XQ + K), OUT = align(XS + nb * 4), REF = align(OUT + N * 4), END = align(REF + N * 4);
mem.grow(Math.max(0, Math.ceil((END + 65536 - mem.buffer.byteLength) / 65536)));
new Float32Array(mem.buffer, X, K).set(x);
check(main.bpl_quantize_x_q8_0(X, K, XQ, XS, 0) === 0, 'quantize activations');

const refs = {};
for (const [name, t] of [['Rows', rowsT.T], ['GGUF', ggufT.T]]) {
  check(main.bpl_matmul_q8_0(t, XQ, XS, REF, 0, N) === 0, `single-thread reference, ${name} layout`);
  refs[name] = new Float32Array(mem.buffer, REF, N).slice();
}
check(bitEqual(refs.Rows, refs.GGUF), 'single thread: Rows output bit-identical to GGUF output');
check(main.bpl_matmul_q8_0(rowsT.T, XQ, XS, REGION + 4096, 0, 4) === -6, 'an output inside the worker-stack region is refused (outside the arena)');
check(main.bpl_matmul_q8_0(smallT.T, XQ, XS, REF, 0, 3) === 0, 'single-thread reference, 3-row tensor');
const smallRef = new Float32Array(mem.buffer, REF, 3).slice();

const segAddr = main.segment_probe_addr();
check(new Uint32Array(mem.buffer)[segAddr >>> 2] === 0x5EED1234, 'initialised data present after the first instance');
new Uint32Array(mem.buffer)[segAddr >>> 2] = 777;

const evenCuts = (T, n = N) => Array.from({ length: T + 1 }, (_, i) => Math.floor((n * i) / T));
const R = rng(2024);
const randomCuts = (T) => [0, ...Array.from({ length: T - 1 }, () => R.next() % (N + 1)), N].sort((a, b) => a - b);
const outView = () => new Float32Array(mem.buffer, OUT, N);

const table = [];
for (const T of [1, 2, 4, 8]) {
  const pool = await new Pool(mem, mod, REGION).start(T);
  check(new Uint32Array(mem.buffer)[segAddr >>> 2] === 777, `${T} worker(s): initialised data not reset by ${T} more instance(s)`);
  const row = { T, spawnMs: pool.spawnMs };
  for (const [name, t] of [['GGUF', ggufT.T], ['Rows', rowsT.T]]) {
    outView().fill(NaN);
    pool.run(t, N, XQ, XS, OUT, evenCuts(T));
    check(bitEqual(outView(), refs[name]), `${T} worker(s), ${name} layout, even partition: all ${N} outputs bit-identical to 1 thread`);
    let allSame = true;
    for (let i = 0; i < 5; i++) { outView().fill(NaN); pool.run(t, N, XQ, XS, OUT, randomCuts(T)); allSame &&= bitEqual(outView(), refs[name]); }
    check(allSame, `${T} worker(s), ${name} layout, 5 random partitions: bit-identical every time`);
    let it = 0; const tb = performance.now();
    do { pool.run(t, N, XQ, XS, OUT, evenCuts(T)); it++; } while (performance.now() - tb < (BIG ? 2000 : 500));
    row[name] = (it * N * stride) / ((performance.now() - tb) / 1000) / 1e9;
  }
  outView().fill(NaN);
  const cr = pool.run(rowsT.T, N, XQ, XS, OUT, evenCuts(T), { cancel: true });
  check(cr.cancelled && outView().every(Number.isNaN), `${T} worker(s): a job cancelled before it starts reports cancelled and writes nothing`);
  outView().fill(NaN);
  pool.run(smallT.T, 3, XQ, XS, OUT, evenCuts(T, 3));
  check(bitEqual(outView().subarray(0, 3), smallRef) && Number.isNaN(outView()[3]), `${T} worker(s): 3 rows over ${T} worker(s) (empty ranges) bit-identical, nothing written past row 3`);
  let refused = 0;
  for (const bad of [[1, ...evenCuts(T).slice(1)], [...evenCuts(T).slice(0, T), N - 1], evenCuts(T).slice(1), [...evenCuts(T).slice(0, T), N + 1]]) {
    try { pool.run(rowsT.T, N, XQ, XS, OUT, bad); } catch (e) { if (e instanceof RangeError) refused++; }
  }
  if (T > 1) { try { pool.run(rowsT.T, N, XQ, XS, OUT, [0, N, ...Array(T - 1).fill(N / 2)]); } catch (e) { if (e instanceof RangeError) refused++; } }
  check(refused === (T > 1 ? 5 : 4), `${T} worker(s): partitions that skip rows, overrun, have the wrong length or go backwards are refused (${refused})`);
  { let it = 0; const tb = performance.now();
    do { pool.run(smallT.T, 3, XQ, XS, OUT, evenCuts(T, 3)); it++; } while (performance.now() - tb < 300);
    row.barrierUs = ((performance.now() - tb) * 1000) / it; }
  const { used, guardsIntact } = pool.stackReport();
  check(guardsIntact && used.every((u) => u >= 4096 && u < 256 * 1024), `${T} worker(s): each stack used in its own region (high-water ${Math.min(...used)}-${Math.max(...used)} bytes), guard zones untouched`);
  await pool.close();
  table.push(row);
}

// A checked-call error inside a worker fails the job (output overlapping the weights).
{
  const pool = await new Pool(mem, mod, REGION).start(2);
  let err = null;
  try { pool.run(rowsT.T, N, XQ, XS, rowsT.D, evenCuts(2)); } catch (e) { err = e; }
  check(err instanceof PoolError && /code -7/.test(err.message), `checked error inside a worker fails the job: ${err && err.message}`);
  await pool.close();
}

// Memory growth while the pool is running: an output placed beyond the old end of memory.
{
  const pool = await new Pool(mem, mod, REGION).start(2);
  const oldEnd = mem.buffer.byteLength;
  mem.grow(Math.ceil((N * 4 + 65536) / 65536));
  const OUT2 = align(oldEnd);
  new Float32Array(mem.buffer, OUT2, N).fill(NaN);
  pool.run(rowsT.T, N, XQ, XS, OUT2, evenCuts(2));
  check(bitEqual(new Float32Array(mem.buffer, OUT2, N), refs.Rows), 'memory grown while the pool runs: output beyond the old end is correct');
  await pool.close();
}

// Cancellation from another thread while the job runs: a helper waits for the job, lets 100 tiles
// finish, then sets CANCEL. Workers stop at the next tile; the next job runs normally. On a busy
// machine the helper may only be scheduled after the job ends, so up to 5 attempts are made and
// the check needs one in which the cancel landed mid-job.
{
  const pool = await new Pool(mem, mod, REGION, { tileRows: 1 }).start(2);
  let landed = null;
  for (let attempt = 1; attempt <= 5 && !landed; attempt++) {
    const helper = new Worker(`
      const { workerData, parentPort } = require('node:worker_threads');
      const ctl = new Int32Array(workerData.mem.buffer, workerData.ctlAddr, 32);
      const gen = Atomics.load(ctl, ${CTL.GEN});
      parentPort.postMessage('ready');
      while (Atomics.load(ctl, ${CTL.GEN}) === gen) {}
      while (Atomics.load(ctl, ${CTL.PROGRESS}) < 100) {}
      Atomics.store(ctl, ${CTL.CANCEL}, Atomics.load(ctl, ${CTL.GEN}));`, { eval: true, workerData: { mem, ctlAddr: REGION } });
    await new Promise((r) => helper.once('message', r));
    outView().fill(NaN);
    const res = pool.run(rowsT.T, N, XQ, XS, OUT, evenCuts(2));
    const tiles = Atomics.load(pool.ctl, CTL.PROGRESS), computed = outView().filter((v) => !Number.isNaN(v)).length;
    await new Promise((r) => helper.once('exit', r));
    if (res.cancelled && tiles >= 100 && tiles < N && computed < N) landed = { attempt, tiles, computed };
  }
  check(landed !== null, landed ? `cancel from another thread mid-job: stopped after ${landed.tiles} of ${N} tiles (${landed.computed} rows written, output discarded; attempt ${landed.attempt})`
    : 'cancel from another thread mid-job: the cancel never landed while the job ran in 5 attempts');
  outView().fill(NaN);
  const r2 = pool.run(rowsT.T, N, XQ, XS, OUT, evenCuts(2));
  check(!r2.cancelled && bitEqual(outView(), refs.Rows), 'the next job after a cancelled one runs to completion and is correct');
  cancelJob(pool.ctl, r2.gen);                      // a request for a job that already finished
  outView().fill(NaN);
  const r3 = pool.run(rowsT.T, N, XQ, XS, OUT, evenCuts(2));
  check(!r3.cancelled && bitEqual(outView(), refs.Rows), 'a cancel request for a finished job affects neither that result nor the next job');
  await pool.close();
}

// Pool options are validated.
{
  let refusedOpts = 0;
  for (const tileRows of [0, -1, 1.5, NaN, Infinity]) { try { new Pool(mem, mod, REGION, { tileRows }); } catch (e) { if (e instanceof RangeError) refusedOpts++; } }
  check(refusedOpts === 5, `tileRows of 0, -1, 1.5, NaN and Infinity are refused (${refusedOpts}/5)`);
}

// Failure injection: each must end with an error inside the deadline, then a fresh pool must work.
for (const [mode, label] of [[INJECT.THROW_BEFORE_READY, 'exception before ready'], [INJECT.THROW_MID_JOB, 'exception mid-job'],
  [INJECT.EXIT_MID_JOB, 'silent exit mid-job'], [INJECT.HANG_MID_JOB, 'hang mid-job']]) {
  const t0 = performance.now();
  let err = null;
  const pool = new Pool(mem, mod, REGION, { jobTimeoutMs: 800 });
  try { await pool.start(4, { injectId: 2, injectMode: mode }); pool.run(rowsT.T, N, XQ, XS, OUT, evenCuts(4)); } catch (e) { err = e; }
  await pool.close();
  const ms = performance.now() - t0;
  check(err instanceof PoolError && ms < 5000, `injected ${label}: job fails cleanly in ${fmt(ms, 0)} ms (${err && err.message})`);
  const fresh = await new Pool(mem, mod, REGION).start(4);
  outView().fill(NaN);
  fresh.run(rowsT.T, N, XQ, XS, OUT, evenCuts(4));
  check(bitEqual(outView(), refs.Rows), `after ${label}: a new pool gives correct results`);
  await fresh.close();
}

console.log('\nworkers | spawn + instantiate | GGUF layout | Rows layout | barrier round trip');
for (const r of table) console.log(`${String(r.T).padStart(7)} | ${fmt(r.spawnMs, 1).padStart(16)} ms | ${fmt(r.GGUF, 2).padStart(6)} GB/s | ${fmt(r.Rows, 2).padStart(6)} GB/s | ${fmt(r.barrierUs, 1).padStart(8)} us`);
console.log('(nominal weight-stream throughput: matrix bytes / time, steady state, spawn excluded;');
console.log(` worker counts above the ${os.cpus().length} logical CPUs are oversubscribed and show scheduling robustness, not efficiency)`);
finish('test_threads');
