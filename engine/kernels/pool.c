// pool.c - see pool.h. Freestanding.
#include "pool.h"
#include "status.h"

typedef uint32_t u32;

#if defined(__wasm__)
#  define EXPORT(name) __attribute__((export_name(#name)))
#else
#  define EXPORT(name)
#endif

#if defined(__wasm__) && defined(__wasm_atomics__)
#define POOL_THREADS 1
// All of this lives in the shared linear memory, seen by every thread. The task's description is written
// before the generation counter is raised (a sequentially consistent atomic), so a helper that sees the
// new generation also sees the task.
static u32 g_gen;                    // raised once per task; helpers wait on it
static u32 g_busy;                   // helpers still working on the current task; the coordinator waits on it
static u32 g_next;                   // first item of the next chunk to take
static int g_status;                 // first non-zero status of the task
static u32 g_progress;               // chunks finished, ever (a stalled helper stops it moving)
static u32 g_ready;                  // helpers waiting in bpl_thread_loop
static u32 g_threads = 1;            // threads taking part in tasks
static u32 g_task_threads;           // the same, as captured for the current task
static bpl_task_fn g_fn;
static void *g_ctx;
static u32 g_n, g_grain;

#define LOAD(p) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define STORE(p, v) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define SPIN 4096                    // atomic loads before a thread sleeps (work often follows within microseconds)

static void work(u32 tid) {
    const bpl_task_fn fn = g_fn;
    void *const ctx = g_ctx;
    const u32 n = g_n, grain = g_grain;
    for (;;) {
        u32 i0 = __atomic_fetch_add(&g_next, grain, __ATOMIC_SEQ_CST);
        if (i0 >= n) return;
        u32 i1 = n - i0 > grain ? i0 + grain : n;
        int rc = fn(ctx, i0, i1, tid);
        if (rc) { int z = 0; __atomic_compare_exchange_n(&g_status, &z, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); }
        __atomic_fetch_add(&g_progress, 1, __ATOMIC_SEQ_CST);
    }
}

EXPORT(bpl_thread_loop) void bpl_thread_loop(uint32_t tid) {
    u32 seen = LOAD(&g_gen);
    __atomic_fetch_add(&g_ready, 1, __ATOMIC_SEQ_CST);
    for (;;) {
        u32 g, spins = 0;
        while ((g = LOAD(&g_gen)) == seen)
            if (++spins > SPIN) __builtin_wasm_memory_atomic_wait32((int *) &g_gen, (int) seen, -1);
        seen = g;
        if (tid == 0 || tid >= LOAD(&g_task_threads)) continue;       // not in this task
        work(tid);
        if (__atomic_sub_fetch(&g_busy, 1, __ATOMIC_SEQ_CST) == 0) __builtin_wasm_memory_atomic_notify((int *) &g_busy, 1);
    }
}

EXPORT(bpl_pool_set_threads) uint32_t bpl_pool_set_threads(uint32_t n) {
    u32 most = 1 + LOAD(&g_ready);
    if (most > BPL_POOL_MAX_THREADS) most = BPL_POOL_MAX_THREADS;
    if (n < 1) n = 1;
    if (n > most) n = most;
    STORE(&g_threads, n);
    return n;
}
EXPORT(bpl_pool_ready) uint32_t bpl_pool_ready(void) { return LOAD(&g_ready); }
EXPORT(bpl_pool_supported) uint32_t bpl_pool_supported(void) { return 1; }
EXPORT(bpl_pool_threads) uint32_t bpl_pool_threads(void) { return LOAD(&g_threads); }

int bpl_pool_run(bpl_task_fn fn, void *ctx, uint32_t n, uint32_t grain) {
    if (grain == 0) grain = 1;
    const u32 T = LOAD(&g_threads);
    if (T <= 1 || n <= grain) return n ? fn(ctx, 0, n, 0) : BPL_OK;
    g_fn = fn; g_ctx = ctx; g_n = n; g_grain = grain;
    STORE(&g_next, 0); STORE(&g_status, 0);
    STORE(&g_task_threads, T); STORE(&g_busy, T - 1);
    __atomic_fetch_add(&g_gen, 1, __ATOMIC_SEQ_CST);
    __builtin_wasm_memory_atomic_notify((int *) &g_gen, 0xFFFFFFFFu);
    work(0);
    // wait for the helpers; a task whose chunks stop finishing for about 30 s has lost a helper
    u32 last = LOAD(&g_progress), stalls = 0, spins = 0, b;
    while ((b = LOAD(&g_busy)) != 0) {
        if (++spins <= SPIN) continue;
        if (__builtin_wasm_memory_atomic_wait32((int *) &g_busy, (int) b, 1000000000LL) != 2) continue;
        u32 p = LOAD(&g_progress);
        if (p != last) { last = p; stalls = 0; continue; }
        if (++stalls >= 30) { STORE(&g_threads, 1); return BPL_E_THREADS; }
    }
    return LOAD(&g_status);
}

#else
// One thread: tasks run on the caller.
EXPORT(bpl_pool_set_threads) uint32_t bpl_pool_set_threads(uint32_t n) { (void) n; return 1; }
EXPORT(bpl_pool_ready) uint32_t bpl_pool_ready(void) { return 0; }
EXPORT(bpl_pool_supported) uint32_t bpl_pool_supported(void) { return 0; }
EXPORT(bpl_pool_threads) uint32_t bpl_pool_threads(void) { return 1; }
int bpl_pool_run(bpl_task_fn fn, void *ctx, uint32_t n, uint32_t grain) {
    (void) grain;
    return n ? fn(ctx, 0, n, 0) : BPL_OK;
}
void bpl_thread_loop(uint32_t tid) { (void) tid; }
#endif
