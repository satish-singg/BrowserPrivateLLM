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
static u32 g_ready_mask;             // bit t: helper t has entered bpl_thread_loop
static u32 g_stall_ms = 5000;        // a task whose chunks stop finishing this long has lost a helper
static u32 g_hang_tid;               // test hook: this helper stops for good inside its next chunk
static u32 g_threads = 1;            // threads taking part in tasks
static u32 g_task_threads;           // the same, as captured for the current task
static bpl_task_fn g_fn;
static void *g_ctx;
static u32 g_n, g_grain;

#define LOAD(p) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define STORE(p, v) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define SPIN 4096                    // atomic loads before a thread sleeps (work often follows within microseconds)

static u32 g_never;                  // never written: a hung helper waits on it

static void work(u32 tid) {
    const bpl_task_fn fn = g_fn;
    void *const ctx = g_ctx;
    const u32 n = g_n, grain = g_grain;
    for (;;) {
        u32 i0 = __atomic_fetch_add(&g_next, grain, __ATOMIC_SEQ_CST);
        if (i0 >= n) return;
        if (tid && LOAD(&g_hang_tid) == tid)             // test hook: die holding an unfinished chunk
            for (;;) __builtin_wasm_memory_atomic_wait32((int *) &g_never, 0, -1);
        u32 i1 = n - i0 > grain ? i0 + grain : n;
        int rc = fn(ctx, i0, i1, tid);
        if (rc) { int z = 0; __atomic_compare_exchange_n(&g_status, &z, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); }
        __atomic_fetch_add(&g_progress, 1, __ATOMIC_SEQ_CST);
    }
}

EXPORT(bpl_thread_loop) void bpl_thread_loop(uint32_t tid) {
    if (tid == 0 || tid >= BPL_POOL_MAX_THREADS) return;
    u32 seen = LOAD(&g_gen);
    __atomic_fetch_or(&g_ready_mask, 1u << tid, __ATOMIC_SEQ_CST);
    for (;;) {
        u32 g, spins = 0;
        while ((g = LOAD(&g_gen)) == seen)
            if (++spins > SPIN) __builtin_wasm_memory_atomic_wait32((int *) &g_gen, (int) seen, -1);
        seen = g;
        if (tid >= LOAD(&g_task_threads)) continue;                   // not in this task
        work(tid);
        if (__atomic_sub_fetch(&g_busy, 1, __ATOMIC_SEQ_CST) == 0) __builtin_wasm_memory_atomic_notify((int *) &g_busy, 1);
    }
}

// helpers 1..k all waiting (a task uses threads 0..T-1, so only a gap-free run of helpers counts)
static u32 ready_run(void) {
    u32 m = LOAD(&g_ready_mask), k = 0;
    while (k + 1 < BPL_POOL_MAX_THREADS && (m >> (k + 1) & 1)) k++;
    return k;
}

EXPORT(bpl_pool_set_threads) uint32_t bpl_pool_set_threads(uint32_t n) {
    u32 most = 1 + ready_run();
    if (n < 1) n = 1;
    if (n > most) n = most;
    STORE(&g_threads, n);
    return n;
}
EXPORT(bpl_pool_ready) uint32_t bpl_pool_ready(void) { return ready_run(); }
EXPORT(bpl_pool_set_stall_ms) uint32_t bpl_pool_set_stall_ms(uint32_t ms) {
    STORE(&g_stall_ms, ms < 100 ? 100 : ms);
    return LOAD(&g_stall_ms);
}
EXPORT(bpl_pool_test_hang) void bpl_pool_test_hang(uint32_t tid) { STORE(&g_hang_tid, tid); }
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
    // wait for the helpers in slices of 100 ms; a task whose chunks stop finishing for the stall time
    // (5 s unless set) has lost a helper
    const u32 limit = LOAD(&g_stall_ms) / 100;
    u32 last = LOAD(&g_progress), stalls = 0, spins = 0, b;
    while ((b = LOAD(&g_busy)) != 0) {
        if (++spins <= SPIN) continue;
        if (__builtin_wasm_memory_atomic_wait32((int *) &g_busy, (int) b, 100000000LL) != 2) continue;
        u32 p = LOAD(&g_progress);
        if (p != last) { last = p; stalls = 0; continue; }
        if (++stalls >= limit) { STORE(&g_threads, 1); return BPL_E_THREADS; }
    }
    return LOAD(&g_status);
}

#else
// One thread: tasks run on the caller.
EXPORT(bpl_pool_set_threads) uint32_t bpl_pool_set_threads(uint32_t n) { (void) n; return 1; }
EXPORT(bpl_pool_ready) uint32_t bpl_pool_ready(void) { return 0; }
EXPORT(bpl_pool_set_stall_ms) uint32_t bpl_pool_set_stall_ms(uint32_t ms) { return ms; }
EXPORT(bpl_pool_test_hang) void bpl_pool_test_hang(uint32_t tid) { (void) tid; }
EXPORT(bpl_pool_supported) uint32_t bpl_pool_supported(void) { return 0; }
EXPORT(bpl_pool_threads) uint32_t bpl_pool_threads(void) { return 1; }
int bpl_pool_run(bpl_task_fn fn, void *ctx, uint32_t n, uint32_t grain) {
    (void) grain;
    return n ? fn(ctx, 0, n, 0) : BPL_OK;
}
void bpl_thread_loop(uint32_t tid) { (void) tid; }
#endif
