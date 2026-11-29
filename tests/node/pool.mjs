// pool.mjs - the persistent worker pool and barrier the engine uses, in Node.js form.
//
// One shared WebAssembly.Memory; every worker instantiates the same module on it and runs jobs
// described by a control block of Int32 slots in shared memory.
//
// Barrier protocol
//   coordinator: done = T; write job; gen += 1; notify(gen)
//                spin up to SPIN_MS, then wait on done in slices; re-check fail and the deadline
//                after every wake-up
//   worker:      while (gen == seen) wait(gen, seen); seen = gen;
//                compute rows [cut[id], cut[id + 1]) in tiles of TILE rows; before each tile, stop if
//                cancel == gen (and record stopped = gen); after each tile, progress += 1 (the heartbeat)
//                on a checked-call error or an exception: fail = code; notify(done)
//                if (sub(done, 1) == 1) notify(done)
// Every wait sits in a loop that re-checks its condition, because a wait can return early. The
// deadline is a stall timeout: it restarts whenever progress moves, so a long job on a slow or busy
// machine is not mistaken for a dead worker, while a worker that crashes, exits or hangs without
// reporting stops the heartbeat and is caught. After any failure the pool is closed: all workers are
// told to stop, then terminated.
//
// Cancellation is tied to a job generation: cancelJob(ctl, gen) from any thread that shares the memory
// stops job `gen` (by default the job currently published) at the workers' next tile boundary. A
// request for a job that has already finished, or for an earlier job, affects nothing. run() reports
// { cancelled: true } only if at least one worker actually skipped work because of the request, so a
// job that completed every row is never reported as cancelled; the output of a cancelled job is
// incomplete and must be discarded. To cancel a job before it starts, pass { cancel: true } to run().
import { Worker } from 'node:worker_threads';

export const CTL = { GEN: 0, DONE: 1, OP: 2, T: 3, TENS: 4, XQ: 5, XS: 6, OUT: 7, FAIL: 8, FAIL_ID: 9, CANCEL: 10, INJ_ID: 11, INJ_MODE: 12, TILE: 13, PROGRESS: 14, STOPPED: 15, CUTS: 16 };
export const CTL_BYTES = 128;                 // 32 Int32 slots: CUTS holds up to 9 cut points
export const OP = { MATMUL: 1, STOP: 2 };
export const INJECT = { NONE: 0, THROW_BEFORE_READY: 1, THROW_MID_JOB: 2, EXIT_MID_JOB: 3, HANG_MID_JOB: 4 };
export const STACK_SIZE = 256 * 1024, GUARD = 4096, PATTERN = 0xA5;

export class PoolError extends Error {}

// Request cancellation of job `gen` (default: the job currently published) from any thread: ctl is an
// Int32Array view of the pool's control block (pool.ctl, or a view of the same memory and ctlAddr).
export function cancelJob(ctl, gen = Atomics.load(ctl, CTL.GEN)) { Atomics.store(ctl, CTL.CANCEL, gen); }

export class Pool {
  // mem: shared WebAssembly.Memory; mod: compiled module; region: base address for ctl + stacks
  constructor(mem, mod, region, { spinMs = 0.2, jobTimeoutMs = 5000, tileRows = 256 } = {}) {
    if (!Number.isInteger(tileRows) || tileRows < 1 || tileRows > 2 ** 30) throw new RangeError(`tileRows must be a positive integer, got ${tileRows}`);
    if (!(jobTimeoutMs > 0) || !Number.isFinite(jobTimeoutMs)) throw new RangeError(`jobTimeoutMs must be a positive number, got ${jobTimeoutMs}`);
    Object.assign(this, { mem, mod, spinMs, jobTimeoutMs, tileRows, workers: [], closed: false });
    this.ctlAddr = region;
    this.stacks = [];
    let p = region + CTL_BYTES + GUARD;
    for (let t = 0; t < 8; t++) { this.stacks.push({ bottom: p, top: p + STACK_SIZE }); p += STACK_SIZE + GUARD; }
    this.end = p;
    this.ctl = new Int32Array(mem.buffer, this.ctlAddr, CTL_BYTES / 4);
    new Uint8Array(mem.buffer, region + CTL_BYTES, this.end - region - CTL_BYTES).fill(PATTERN);   // stacks + guard zones
    this.ctl.fill(0);
  }

  async start(T, { injectId = -1, injectMode = INJECT.NONE } = {}) {
    if (T < 1 || T > 8) throw new RangeError('1..8 workers');
    this.T = T;
    Atomics.store(this.ctl, CTL.INJ_ID, injectId); Atomics.store(this.ctl, CTL.INJ_MODE, injectMode);
    const t0 = performance.now();
    const ready = [];
    for (let id = 0; id < T; id++) {
      const w = new Worker(new URL('./pool_worker.mjs', import.meta.url), {
        workerData: { mem: this.mem, mod: this.mod, id, ctlAddr: this.ctlAddr, stackTop: this.stacks[id].top },
      });
      this.workers.push(w);
      ready.push(new Promise((resolve, reject) => {
        w.once('message', (m) => (m.ready ? resolve() : reject(new PoolError(`worker ${id}: ${m.error}`))));
        w.once('error', (e) => reject(new PoolError(`worker ${id}: ${e.message}`)));
        w.once('exit', (c) => reject(new PoolError(`worker ${id} exited (${c}) before it was ready`)));
      }));
    }
    let timer;
    try {
      await Promise.race([Promise.all(ready), new Promise((_, rej) => { timer = setTimeout(() => rej(new PoolError('workers not ready in time')), this.jobTimeoutMs); })]);
    } catch (e) { await this.close(); throw e; } finally { clearTimeout(timer); }
    this.spawnMs = performance.now() - t0;
    return this;
  }

  // Run one matmul job over all workers. cuts = T + 1 row boundaries covering [0, rows) exactly:
  // cuts[0] = 0, cuts[T] = rows, non-decreasing integers (empty ranges allowed). Throws RangeError for
  // an invalid partition (nothing is published), PoolError on a worker failure (after closing the
  // pool); otherwise returns { cancelled, gen } — cancelled is true only if a worker skipped work.
  run(tensor, rows, xq, xs, out, cuts, { cancel = false } = {}) {
    const c = this.ctl, T = this.T;
    if (this.closed) throw new PoolError('pool is closed');
    if (!Number.isInteger(rows) || rows < 0) throw new RangeError(`rows must be a non-negative integer, got ${rows}`);
    if (!Array.isArray(cuts) || cuts.length !== T + 1) throw new RangeError(`need ${T + 1} cut points, got ${cuts && cuts.length}`);
    for (let i = 0; i <= T; i++) {
      if (!Number.isInteger(cuts[i]) || cuts[i] < 0 || cuts[i] > rows || (i > 0 && cuts[i] < cuts[i - 1]))
        throw new RangeError(`cut ${i} = ${cuts[i]} is not an integer in [cut ${i - 1}, ${rows}]`);
    }
    if (cuts[0] !== 0 || cuts[T] !== rows) throw new RangeError(`cuts must start at 0 and end at ${rows} so every row is computed`);
    for (let i = 0; i <= T; i++) c[CTL.CUTS + i] = cuts[i];
    c[CTL.OP] = OP.MATMUL; c[CTL.T] = T; c[CTL.TENS] = tensor; c[CTL.XQ] = xq; c[CTL.XS] = xs; c[CTL.OUT] = out;
    c[CTL.TILE] = this.tileRows;
    Atomics.store(c, CTL.PROGRESS, 0);
    const gen = (Atomics.load(c, CTL.GEN) + 1) | 0;
    if (cancel) Atomics.store(c, CTL.CANCEL, gen);
    Atomics.store(c, CTL.DONE, T);
    Atomics.store(c, CTL.GEN, gen);
    Atomics.notify(c, CTL.GEN);
    const t0 = performance.now();
    let lastProgress = 0, lastMove = t0;
    while (Atomics.load(c, CTL.DONE) !== 0 && Atomics.load(c, CTL.FAIL) === 0 && performance.now() - t0 < this.spinMs) { /* short spin */ }
    for (;;) {
      if (Atomics.load(c, CTL.FAIL) !== 0) { const err = `worker ${c[CTL.FAIL_ID]} failed (code ${c[CTL.FAIL]})`; this.closeSync(); throw new PoolError(err); }
      const v = Atomics.load(c, CTL.DONE);
      if (v === 0) return { cancelled: Atomics.load(c, CTL.STOPPED) === gen, gen };
      const now = performance.now(), p = Atomics.load(c, CTL.PROGRESS);
      if (p !== lastProgress) { lastProgress = p; lastMove = now; }
      if (now - lastMove > this.jobTimeoutMs) { this.closeSync(); throw new PoolError(`no progress for ${this.jobTimeoutMs} ms with ${v} worker(s) unfinished`); }
      Atomics.wait(c, CTL.DONE, v, 50);
    }
  }

  // Tell workers to stop and terminate them. Safe to call more than once.
  closeSync() {
    if (this.closed) return;
    this.closed = true;
    this.ctl[CTL.OP] = OP.STOP;
    Atomics.add(this.ctl, CTL.GEN, 1);
    Atomics.notify(this.ctl, CTL.GEN);
    this.terminating = Promise.all(this.workers.map((w) => w.terminate()));
  }
  async close() { this.closeSync(); await this.terminating; }

  // Stack checks: bytes used per worker (high-water mark) and whether every guard zone is intact.
  stackReport() {
    const u8 = new Uint8Array(this.mem.buffer);
    const used = this.stacks.slice(0, this.T).map(({ bottom, top }) => { let a = bottom; while (a < top && u8[a] === PATTERN) a++; return top - a; });
    let guardsIntact = true;
    for (let g = this.ctlAddr + CTL_BYTES; g < this.end; g += STACK_SIZE + GUARD) for (let i = 0; i < GUARD; i++) if (u8[g + i] !== PATTERN) guardsIntact = false;
    return { used, guardsIntact };
  }
}
