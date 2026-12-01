// pool.h - a thread pool for the engine's row-parallel work, freestanding.
//
// In the WebAssembly build with shared memory (-matomics) the threads are instances of the same module on
// one shared memory, each in its own Web Worker (or Node worker thread) with its own stack: the host starts
// a helper by calling bpl_thread_loop(tid) in it, where it waits for work. The thread that calls
// bpl_pool_run (the coordinator) publishes a task, works on it too, and waits until every helper has
// finished. Waiting uses the memory's atomic wait and notify; the coordinator must be allowed to block,
// which a worker is (the browser's main thread is not). Everywhere else (native builds, single-memory
// WebAssembly) bpl_pool_run calls the task once on the caller, with every row.
//
// A task covers items [0, n) (matrix rows, attention heads): the threads take chunks of `grain` items
// from a shared counter until none is left, so a slower core simply takes fewer chunks. Every item is
// computed by exactly one thread with the same code as on one thread, so results are bit-identical
// whatever the number of threads. The task receives the id of the thread running it (0 the coordinator,
// 1.. the helpers) for per-thread scratch.
#ifndef BPL_POOL_H
#define BPL_POOL_H

#include <stdint.h>

#define BPL_POOL_MAX_THREADS 16

// Returns BPL_OK or a status; the first non-zero status of any chunk is the task's result.
typedef int (*bpl_task_fn)(void *ctx, uint32_t i0, uint32_t i1, uint32_t tid);

// Threads that take part in tasks from now on (1..BPL_POOL_MAX_THREADS, including the coordinator), at
// most 1 + the helpers that are waiting in bpl_thread_loop. Returns the number set. Call it only between
// tasks, from the coordinator.
uint32_t bpl_pool_set_threads(uint32_t n);
uint32_t bpl_pool_threads(void);
// Helpers that have entered bpl_thread_loop (the host waits for them before bpl_pool_set_threads).
uint32_t bpl_pool_ready(void);
// 1 when the shared-memory build is in use (threads possible), else 0.
uint32_t bpl_pool_supported(void);

// Run fn over items [0, n) in chunks of grain items (at least 1) on the pool's threads. A helper that
// stops responding (no chunk finished for about 30 s) fails the task with BPL_E_THREADS; the pool then
// stays at one thread, because the late helper may still write.
int bpl_pool_run(bpl_task_fn fn, void *ctx, uint32_t n, uint32_t grain);

// Helper thread entry (WebAssembly shared-memory build): never returns. tid 1..BPL_POOL_MAX_THREADS-1.
void bpl_thread_loop(uint32_t tid);

#endif
