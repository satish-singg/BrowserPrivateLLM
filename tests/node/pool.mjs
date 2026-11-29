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
//                if cancel: skip the work; else compute rows [cut[id], cut[id + 1])
//                on a checked-call error or an exception: fail = code; notify(done)
//                if (sub(done, 1) == 1) notify(done)
// Every wait sits in a loop that re-checks its condition, because a wait can return early. A worker
// that dies without reporting (crash, silent exit, hang) is caught by the job deadline. After any
// failure the pool is closed: all workers are told to stop, then terminated.
import { Worker } from 'node:worker_threads';

export const CTL = { GEN: 0, DONE: 1, OP: 2, T: 3, TENS: 4, XQ: 5, XS: 6, OUT: 7, FAIL: 8, FAIL_ID: 9, CANCEL: 10, INJ_ID: 11, INJ_MODE: 12, CUTS: 16 };
export const CTL_BYTES = 128;                 // 32 Int32 slots: CUTS holds up to 9 cut points
export const OP = { MATMUL: 1, STOP: 2 };
export const INJECT = { NONE: 0, THROW_BEFORE_READY: 1, THROW_MID_JOB: 2, EXIT_MID_JOB: 3, HANG_MID_JOB: 4 };
export const STACK_SIZE = 256 * 1024, GUARD = 4096, PATTERN = 0xA5;

export class PoolError extends Error {}

export class Pool {
  // mem: shared WebAssembly.Memory; mod: compiled module; region: base address for ctl + stacks
  constructor(mem, mod, region, { spinMs = 0.2, jobTimeoutMs = 5000 } = {}) {
    Object.assign(this, { mem, mod, spinMs, jobTimeoutMs, workers: [], closed: false });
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
    try {
      await Promise.race([Promise.all(ready), new Promise((_, rej) => setTimeout(() => rej(new PoolError('workers not ready in time')), this.jobTimeoutMs))]);
    } catch (e) { await this.close(); throw e; }
    this.spawnMs = performance.now() - t0;
    return this;
  }

  // Run one matmul job over all workers; cuts = T + 1 row boundaries. Throws PoolError on failure
  // (after closing the pool) or returns normally.
  run(tensor, xq, xs, out, cuts, { cancel = false } = {}) {
    const c = this.ctl, T = this.T;
    if (this.closed) throw new PoolError('pool is closed');
    for (let i = 0; i <= T; i++) c[CTL.CUTS + i] = cuts[i];
    c[CTL.OP] = OP.MATMUL; c[CTL.T] = T; c[CTL.TENS] = tensor; c[CTL.XQ] = xq; c[CTL.XS] = xs; c[CTL.OUT] = out;
    Atomics.store(c, CTL.CANCEL, cancel ? 1 : 0);
    Atomics.store(c, CTL.DONE, T);
    Atomics.add(c, CTL.GEN, 1);
    Atomics.notify(c, CTL.GEN);
    const t0 = performance.now(), deadline = t0 + this.jobTimeoutMs;
    while (Atomics.load(c, CTL.DONE) !== 0 && Atomics.load(c, CTL.FAIL) === 0 && performance.now() - t0 < this.spinMs) { /* short spin */ }
    for (;;) {
      if (Atomics.load(c, CTL.FAIL) !== 0) { const err = `worker ${c[CTL.FAIL_ID]} failed (code ${c[CTL.FAIL]})`; this.closeSync(); throw new PoolError(err); }
      const v = Atomics.load(c, CTL.DONE);
      if (v === 0) return;
      if (performance.now() > deadline) { this.closeSync(); throw new PoolError(`job deadline of ${this.jobTimeoutMs} ms passed with ${v} worker(s) unfinished`); }
      Atomics.wait(c, CTL.DONE, v, 50);
    }
  }

  // Tell workers to stop and terminate them. Safe to call more than once.
  closeSync() {
    if (this.closed) return;
    this.closed = true;
    Atomics.store(this.ctl, CTL.CANCEL, 1);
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
