// engine_thread.mjs - one helper thread of the engine's thread pool (engine/kernels/pool.h): it instantiates
// the engine module on the shared memory, moves its stack pointer to the stack given to it, and waits for
// work in bpl_thread_loop, which never returns. Started by app/engine.mjs's spawn callback: in the
// browser as a module worker that receives { module, memory, tid, stackTop } as its first message, in
// Node as a worker thread with that as its workerData.
function run({ module, memory, tid, stackTop }) {
  const ex = new WebAssembly.Instance(module, { env: { memory } }).exports;
  ex.__stack_pointer.value = stackTop;
  ex.bpl_thread_loop(tid);
}

if (typeof process === 'undefined' || !process.versions?.node) {
  self.onmessage = (e) => run(e.data);
} else {
  const { workerData } = await import('node:worker_threads');
  run(workerData);
}
