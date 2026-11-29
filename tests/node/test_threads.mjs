// Multi-threaded Q8_0 matmul on one shared WebAssembly.Memory with persistent workers.
//
// Barrier protocol (the one the engine uses):
//   coordinator: done = T; op = job; gen += 1; notify(gen)
//                spin up to SPIN_MS on done == 0, then Atomics.wait(done, current) until it is 0
//   worker:      while (gen == seen) wait(gen, seen); seen = gen; compute its rows;
//                if (sub(done, 1) == 1) notify(done)
// The last worker to finish always notifies the coordinator, so its wait cannot miss the wake-up,
// and every wait sits in a loop that re-checks its condition, because a wait can return early.
//
// Checks: every output element bit-identical to the single-thread result for 1, 2, 4 and 8 workers,
// on both weight layouts; initialised data not reset by later instances (passive segments);
// per-worker stack canaries intact; spawn cost reported apart from steady-state throughput.
//
// Environment:  BPL_BIG=1  use a matrix of at least 256 MiB per layout (DRAM-bound) instead of 8.5 MiB.
//               BPL_BUILD=q8_0_relaxed_mt  test the relaxed-SIMD build instead of SIMD128.
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import fs from 'node:fs';

const CTL = { GEN: 0, DONE: 1, OP: 2, N: 3, K: 4, W: 5, XQ: 6, XS: 7, OUT: 8, T: 9 };   // Int32 slots
const OP_GGUF = 1, OP_ROWS = 2, OP_STOP = 3;
const STACK_SIZE = 256 * 1024, CANARY = 0xC0FFEE11 | 0;

if (!isMainThread) {
  // ---------------- worker ----------------
  const { mem, mod, id, ctlAddr, stackTop, stackBottom } = workerData;
  try {
    const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
    inst.exports.__stack_pointer.value = stackTop;
    const ctl = new Int32Array(mem.buffer, ctlAddr, 32), u32 = new Uint32Array(mem.buffer);
    for (let i = 0; i < 4; i++) u32[(stackBottom >>> 2) + i] = CANARY >>> 0;
    let seen = Atomics.load(ctl, CTL.GEN);     // start from the current generation, never from 0
    parentPort.postMessage({ ready: true });
    for (;;) {
      // Re-check after every wake-up: a wait can return without the generation having changed.
      while (Atomics.load(ctl, CTL.GEN) === seen) Atomics.wait(ctl, CTL.GEN, seen);
      seen = Atomics.load(ctl, CTL.GEN);
      const op = ctl[CTL.OP];
      if (op === OP_STOP) break;
      const N = ctl[CTL.N], T = ctl[CTL.T], r0 = Math.floor((N * id) / T), r1 = Math.floor((N * (id + 1)) / T);
      const fn = op === OP_GGUF ? inst.exports.matmul_q8_0_gguf : inst.exports.matmul_q8_0_rows;
      fn(ctl[CTL.W] >>> 0, ctl[CTL.XQ] >>> 0, ctl[CTL.XS] >>> 0, ctl[CTL.OUT] >>> 0, ctl[CTL.K], r0, r1);
      if (Atomics.sub(ctl, CTL.DONE, 1) === 1) Atomics.notify(ctl, CTL.DONE);
    }
    let ok = true;
    for (let i = 0; i < 4; i++) ok &&= u32[(stackBottom >>> 2) + i] === CANARY >>> 0;
    parentPort.postMessage({ stopped: true, canaryOk: ok });
  } catch (e) {
    parentPort.postMessage({ error: String(e && e.stack || e) });
  }
} else {
  // ---------------- coordinator ----------------
  const { rng, f32ToF16, quantizeBlockRef, check, finish, fmt, bitEqual, align, ROOT } = await import('./common.mjs');
  const BUILD = process.env.BPL_BUILD || 'q8_0_simd_mt', BIG = process.env.BPL_BIG === '1';
  const SPIN_MS = 0.2, TIMEOUT_MS = 10000, THREADS = [1, 2, 4, 8];
  const K = 1024, N = BIG ? 262144 : 8192, nb = K / 32, stride = K + nb * 2;    // 262144 rows = 272 MiB per layout
  const mod = new WebAssembly.Module(fs.readFileSync(new URL(`build/${BUILD}.wasm`, ROOT)));
  console.log(`build ${BUILD}, matrix ${N} x ${K} (${fmt(N * stride / 2 ** 20, 1)} MiB per layout), ` +
    `${(await import('node:os')).cpus().length} logical CPUs`);

  // Memory layout: [stack of instance 0 | data] heap: ctl | worker stacks | W gguf | W rows | xq | xs | out x2
  const mem = new WebAssembly.Memory({ initial: 17, maximum: 65535, shared: true });
  const main = new WebAssembly.Instance(mod, { env: { memory: mem } }).exports;
  let p = align(main.__heap_base.value);
  const ctlAddr = p; p = align(p + 128);
  const stacks = []; for (let t = 0; t < 8; t++) { stacks.push({ bottom: p, top: p + STACK_SIZE }); p += STACK_SIZE; }
  const W = p; p = align(p + N * nb * 34);
  const RW = p; p = align(p + N * stride);
  const XQ = p; p = align(p + K); const XS = p; p = align(p + nb * 4);
  const OUT = p; p = align(p + N * 4); const REF = p; p = align(p + N * 4);
  mem.grow(Math.ceil((p - mem.buffer.byteLength) / 65536) + 1);
  const u8 = new Uint8Array(mem.buffer), dv = new DataView(mem.buffer), ctl = new Int32Array(mem.buffer, ctlAddr, 32);

  // Deterministic GGUF Q8_0 weights (fast fill: per-block scale from a table, int8 in [-127, 127]).
  const R = rng(7);
  const scales = Array.from({ length: 64 }, () => f32ToF16(0.0005 + R.uni() * 0.02));
  for (let blk = 0; blk < N * nb; blk++) {
    const o = W + blk * 34;
    dv.setUint16(o, scales[blk & 63], true);
    for (let j = 0; j < 32; j += 4) { const v = R.next(); for (let k = 0; k < 4; k++) u8[o + 2 + j + k] = ((((v >>> (8 * k)) & 0xff) % 255) - 127) & 0xff; }
  }
  const x = new Float32Array(K); for (let k = 0; k < K; k++) x[k] = R.gauss();
  for (let b = 0; b < nb; b++) { const { d, q } = quantizeBlockRef(x.subarray(b * 32, b * 32 + 32)); dv.setFloat32(XS + b * 4, d, true); for (let j = 0; j < 32; j++) u8[XQ + b * 32 + j] = q[j] & 0xff; }
  const tr0 = performance.now();
  check(main.repack_q8_0_rows(W, RW, N, K) === 0, `repack GGUF -> Rows (${fmt(N * stride / 2 ** 20, 1)} MiB in ${fmt(performance.now() - tr0, 1)} ms)`);

  // Passive-segment check: change initialised data, then create more instances.
  const segAddr = main.segment_probe_addr(), u32 = new Uint32Array(mem.buffer);
  check(u32[segAddr >>> 2] === 0x5EED1234, 'initialised data present after the first instance');
  u32[segAddr >>> 2] = 777;

  // Single-thread references computed by instance 0 on this thread.
  const refs = {};
  for (const [op, fn, w] of [[OP_GGUF, main.matmul_q8_0_gguf, W], [OP_ROWS, main.matmul_q8_0_rows, RW]]) {
    fn(w, XQ, XS, REF, K, 0, N);
    refs[op] = new Float32Array(mem.buffer, REF, N).slice();
  }
  check(bitEqual(refs[OP_GGUF], refs[OP_ROWS]), 'single thread: Rows output bit-identical to GGUF output');

  function job(op, T) {
    Atomics.store(ctl, CTL.DONE, T);
    ctl[CTL.OP] = op; ctl[CTL.N] = N; ctl[CTL.K] = K; ctl[CTL.T] = T;
    ctl[CTL.W] = op === OP_GGUF ? W : RW; ctl[CTL.XQ] = XQ; ctl[CTL.XS] = XS; ctl[CTL.OUT] = OUT;
    Atomics.add(ctl, CTL.GEN, 1);
    Atomics.notify(ctl, CTL.GEN);
    if (op === OP_STOP) return;
    const t0 = performance.now();
    while (Atomics.load(ctl, CTL.DONE) !== 0 && performance.now() - t0 < SPIN_MS) { /* short spin */ }
    for (let v; (v = Atomics.load(ctl, CTL.DONE)) !== 0;) {
      if (Atomics.wait(ctl, CTL.DONE, v, TIMEOUT_MS) === 'timed-out') throw new Error(`barrier timed out (done=${v})`);
    }
  }

  const rows = [];
  for (const T of THREADS) {
    const t0 = performance.now();
    const workers = [], messages = [];
    await Promise.all(Array.from({ length: T }, (_, id) => new Promise((resolve, reject) => {
      const w = new Worker(new URL(import.meta.url), { workerData: { mem, mod, id, ctlAddr, stackTop: stacks[id].top, stackBottom: stacks[id].bottom } });
      workers.push(w);
      w.on('message', (m) => { if (m.error) { console.error(`worker ${id} failed: ${m.error}`); process.exit(1); } else if (m.ready) resolve(); else messages.push(m); });
      w.on('error', reject);
    })));
    const spawnMs = performance.now() - t0;
    check(u32[segAddr >>> 2] === 777, `${T} worker(s): initialised data not reset by ${T} more instance(s)`);

    const result = { T, spawnMs };
    for (const op of [OP_GGUF, OP_ROWS]) {
      job(op, T);                                                   // warm-up and correctness
      const out = new Float32Array(mem.buffer, OUT, N);
      check(bitEqual(out, refs[op]), `${T} worker(s), ${op === OP_GGUF ? 'GGUF' : 'Rows'} layout: all ${N} outputs bit-identical to 1 thread`);
      out.fill(NaN);
      let iters = 0; const tb = performance.now();
      do { job(op, T); iters++; } while (performance.now() - tb < (BIG ? 2000 : 600));
      const sec = (performance.now() - tb) / 1000;
      result[op] = (iters * N * stride) / sec / 1e9;
    }
    // Barrier latency: a 1-row-per-worker job, so the time is almost all synchronisation.
    { const saveN = N; let it = 0; const tb = performance.now();
      do { Atomics.store(ctl, CTL.DONE, T); ctl[CTL.OP] = OP_ROWS; ctl[CTL.N] = T; ctl[CTL.T] = T; Atomics.add(ctl, CTL.GEN, 1); Atomics.notify(ctl, CTL.GEN);
        const t1 = performance.now(); while (Atomics.load(ctl, CTL.DONE) !== 0 && performance.now() - t1 < SPIN_MS) {}
        for (let v; (v = Atomics.load(ctl, CTL.DONE)) !== 0;) if (Atomics.wait(ctl, CTL.DONE, v, TIMEOUT_MS) === 'timed-out') throw new Error('barrier timed out');
        it++; } while (performance.now() - tb < 300);
      result.barrierUs = ((performance.now() - tb) * 1000) / it; ctl[CTL.N] = saveN; }

    const stopped = new Promise((resolve) => { let n = 0; for (const w of workers) w.on('message', (m) => { if (m.stopped) { messages.push(m); if (++n === T) resolve(); } }); });
    job(OP_STOP, T);
    await Promise.race([stopped, new Promise((_, rej) => setTimeout(() => rej(new Error('workers did not stop')), TIMEOUT_MS))]);
    check(messages.filter((m) => m.stopped).every((m) => m.canaryOk), `${T} worker(s): stack canaries intact`);
    await Promise.all(workers.map((w) => w.terminate()));
    rows.push(result);
  }

  console.log('\nworkers | spawn + instantiate | GGUF layout | Rows layout | barrier round trip');
  for (const r of rows) console.log(`${String(r.T).padStart(7)} | ${fmt(r.spawnMs, 1).padStart(16)} ms | ${fmt(r[OP_GGUF], 2).padStart(6)} GB/s | ${fmt(r[OP_ROWS], 2).padStart(6)} GB/s | ${fmt(r.barrierUs, 1).padStart(8)} us`);
  console.log('(steady state: spawn excluded; worker counts above the logical CPU count are oversubscribed)');
  finish('test_threads');
}
