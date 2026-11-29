// pool_worker.mjs - one compute worker of tests/node/pool.mjs (see the protocol there).
import { workerData, parentPort } from 'node:worker_threads';
import { CTL, OP, INJECT } from './pool.mjs';

const { mem, mod, id, ctlAddr, stackTop } = workerData;
const ctl = new Int32Array(mem.buffer, ctlAddr, 32);
const injected = Atomics.load(ctl, CTL.INJ_ID) === id ? Atomics.load(ctl, CTL.INJ_MODE) : INJECT.NONE;

function fail(code) {
  Atomics.store(ctl, CTL.FAIL_ID, id);
  Atomics.store(ctl, CTL.FAIL, code);
  Atomics.notify(ctl, CTL.DONE);
}

let ex;
try {
  if (injected === INJECT.THROW_BEFORE_READY) throw new Error('injected failure before ready');
  ex = new WebAssembly.Instance(mod, { env: { memory: mem } }).exports;
  ex.__stack_pointer.value = stackTop;
  ex.bpl_stack_probe();                    // touches 4 KiB of this worker's stack
} catch (e) {
  parentPort.postMessage({ error: String(e && e.message || e) });
  process.exit(1);
}

let seen = Atomics.load(ctl, CTL.GEN);   // start from the current generation, never from 0
parentPort.postMessage({ ready: true });
try {
  for (;;) {
    while (Atomics.load(ctl, CTL.GEN) === seen) Atomics.wait(ctl, CTL.GEN, seen);
    seen = Atomics.load(ctl, CTL.GEN);
    if (ctl[CTL.OP] === OP.STOP) break;
    const r0 = ctl[CTL.CUTS + id] >>> 0, r1 = ctl[CTL.CUTS + id + 1] >>> 0, tile = ctl[CTL.TILE] >>> 0;
    const args = [ctl[CTL.TENS] >>> 0, ctl[CTL.XQ] >>> 0, ctl[CTL.XS] >>> 0, ctl[CTL.OUT] >>> 0];
    if (injected >= INJECT.THROW_MID_JOB && Atomics.load(ctl, CTL.CANCEL) !== seen) {
      const mid = r0 + ((r1 - r0) >>> 1);
      ex.bpl_matmul_q8_0(...args, r0, mid);                     // half the rows, then fail
      Atomics.add(ctl, CTL.PROGRESS, 1);
      if (injected === INJECT.THROW_MID_JOB) throw new Error('injected failure mid-job');
      if (injected === INJECT.EXIT_MID_JOB) process.exit(0);    // dies without reporting
      for (;;) { /* hangs without reporting */ }
    }
    for (let r = r0; r < r1; r += tile) {
      if (Atomics.load(ctl, CTL.CANCEL) === seen) { Atomics.store(ctl, CTL.STOPPED, seen); break; }
      const st = ex.bpl_matmul_q8_0(...args, r, Math.min(r + tile, r1));
      if (st !== 0) { fail(st); break; }
      Atomics.add(ctl, CTL.PROGRESS, 1);
    }
    if (Atomics.sub(ctl, CTL.DONE, 1) === 1) Atomics.notify(ctl, CTL.DONE);
  }
} catch (e) {
  fail(-1000);
}
