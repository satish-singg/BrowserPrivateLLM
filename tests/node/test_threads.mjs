// Multi-threaded checked matmul on one shared WebAssembly.Memory (pool.mjs).
//
// Correctness: every output bit-identical to the single-thread result for 1, 2, 4 and 8 workers,
// both layouts, with even and random row partitions; cancellation leaves the output untouched;
// memory growth while the pool runs; a checked-call error inside a worker fails the job.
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
import { Pool, PoolError, INJECT } from './pool.mjs';
import { rng, check, finish, fmt, bitEqual, align, ROOT, loadTensor, LAYOUT, makeCase } from './common.mjs';

const BUILD = process.env.BPL_BUILD || 'q8_0_simd_mt', BIG = process.env.BPL_BIG === '1';
const K = 1024, N = BIG ? 262144 : 8192, nb = K / 32, stride = K + nb * 2;
const mod = new WebAssembly.Module(fs.readFileSync(new URL(`build/${BUILD}.wasm`, ROOT)));
console.log(`build ${BUILD}, matrix ${N} x ${K} (${fmt(N * stride / 2 ** 20, 1)} MiB per layout), ${os.cpus().length} logical CPUs`);

const mem = new WebAssembly.Memory({ initial: 17, maximum: 65535, shared: true });
const main = new WebAssembly.Instance(mod, { env: { memory: mem } }).exports;
check(main.__stack_pointer.value <= main.__data_end.value, `stack placed first (stack top ${main.__stack_pointer.value} <= data end ${main.__data_end.value})`);

// Weights: no -128 values so the relaxed build can run them too.
const { gguf, x } = makeCase(N, K, 7, false);
const heap = { p: align(main.__heap_base.value) };
const rowsT = loadTensor(main, mem, heap, gguf, N, K, LAYOUT.ROWS);
const ggufT = loadTensor(main, mem, heap, gguf, N, K, LAYOUT.GGUF);
const X = align(heap.p), XQ = align(X + K * 4), XS = align(XQ + K), OUT = align(XS + nb * 4), REF = align(OUT + N * 4), REGION = align(REF + N * 4);
const poolEnd = REGION + 128 + 8 * (256 * 1024 + 4096) + 4096;
mem.grow(Math.max(0, Math.ceil((poolEnd + 65536 - mem.buffer.byteLength) / 65536)));
new Float32Array(mem.buffer, X, K).set(x);
check(main.bpl_quantize_x_q8_0(X, K, XQ, XS) === 0, 'quantize activations');

const refs = {};
for (const [name, t] of [['Rows', rowsT.T], ['GGUF', ggufT.T]]) {
  check(main.bpl_matmul_q8_0(t, XQ, XS, REF, 0, N) === 0, `single-thread reference, ${name} layout`);
  refs[name] = new Float32Array(mem.buffer, REF, N).slice();
}
check(bitEqual(refs.Rows, refs.GGUF), 'single thread: Rows output bit-identical to GGUF output');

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
    pool.run(t, XQ, XS, OUT, evenCuts(T));
    check(bitEqual(outView(), refs[name]), `${T} worker(s), ${name} layout, even partition: all ${N} outputs bit-identical to 1 thread`);
    let allSame = true;
    for (let i = 0; i < 5; i++) { outView().fill(NaN); pool.run(t, XQ, XS, OUT, randomCuts(T)); allSame &&= bitEqual(outView(), refs[name]); }
    check(allSame, `${T} worker(s), ${name} layout, 5 random partitions: bit-identical every time`);
    let it = 0; const tb = performance.now();
    do { pool.run(t, XQ, XS, OUT, evenCuts(T)); it++; } while (performance.now() - tb < (BIG ? 2000 : 500));
    row[name] = (it * N * stride) / ((performance.now() - tb) / 1000) / 1e9;
  }
  outView().fill(NaN);
  pool.run(rowsT.T, XQ, XS, OUT, evenCuts(T), { cancel: true });
  check(outView().every(Number.isNaN), `${T} worker(s): a cancelled job writes nothing`);
  { let it = 0; const tb = performance.now();
    do { pool.run(rowsT.T, XQ, XS, OUT, evenCuts(T, T)); it++; } while (performance.now() - tb < 300);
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
  try { pool.run(rowsT.T, XQ, XS, rowsT.D, evenCuts(2)); } catch (e) { err = e; }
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
  pool.run(rowsT.T, XQ, XS, OUT2, evenCuts(2));
  check(bitEqual(new Float32Array(mem.buffer, OUT2, N), refs.Rows), 'memory grown while the pool runs: output beyond the old end is correct');
  await pool.close();
}

// Failure injection: each must end with an error inside the deadline, then a fresh pool must work.
for (const [mode, label] of [[INJECT.THROW_BEFORE_READY, 'exception before ready'], [INJECT.THROW_MID_JOB, 'exception mid-job'],
  [INJECT.EXIT_MID_JOB, 'silent exit mid-job'], [INJECT.HANG_MID_JOB, 'hang mid-job']]) {
  const t0 = performance.now();
  let err = null;
  const pool = new Pool(mem, mod, REGION, { jobTimeoutMs: 800 });
  try { await pool.start(4, { injectId: 2, injectMode: mode }); pool.run(rowsT.T, XQ, XS, OUT, evenCuts(4)); } catch (e) { err = e; }
  await pool.close();
  const ms = performance.now() - t0;
  check(err instanceof PoolError && ms < 5000, `injected ${label}: job fails cleanly in ${fmt(ms, 0)} ms (${err && err.message})`);
  const fresh = await new Pool(mem, mod, REGION).start(4);
  outView().fill(NaN);
  fresh.run(rowsT.T, XQ, XS, OUT, evenCuts(4));
  check(bitEqual(outView(), refs.Rows), `after ${label}: a new pool gives correct results`);
  await fresh.close();
}

console.log('\nworkers | spawn + instantiate | GGUF layout | Rows layout | barrier round trip');
for (const r of table) console.log(`${String(r.T).padStart(7)} | ${fmt(r.spawnMs, 1).padStart(16)} ms | ${fmt(r.GGUF, 2).padStart(6)} GB/s | ${fmt(r.Rows, 2).padStart(6)} GB/s | ${fmt(r.barrierUs, 1).padStart(8)} us`);
console.log('(nominal weight-stream throughput: matrix bytes / time, steady state, spawn excluded;');
console.log(` worker counts above the ${os.cpus().length} logical CPUs are oversubscribed and show scheduling robustness, not efficiency)`);
finish('test_threads');
