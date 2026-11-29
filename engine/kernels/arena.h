// arena.h - memory-range validation for checked engine calls.
//
// Every buffer a checked call touches must lie inside the arena. In WebAssembly the arena is the
// whole linear memory, [0, memory.size * 64 KiB), read at each check so growth is seen. Native
// builds have no such bound, so the host must set one with bpl_arena_set() before checked calls.
// All arithmetic is overflow-safe: an offset is compared before a length is added to it.
#ifndef BPL_ARENA_H
#define BPL_ARENA_H

#include <stddef.h>
#include <stdint.h>

#if defined(__wasm__)
static inline int bpl_arena_ok(void) { return 1; }
static inline uintptr_t bpl_arena_base(void) { return 0; }
static inline uint64_t bpl_arena_size(void) { return (uint64_t)__builtin_wasm_memory_size(0) * 65536u; }
#else
static uintptr_t g_bpl_arena_base = 0;
static uint64_t g_bpl_arena_size = 0;
static inline void bpl_arena_set(const void *base, uint64_t size) { g_bpl_arena_base = (uintptr_t)base; g_bpl_arena_size = size; }
static inline int bpl_arena_ok(void) { return g_bpl_arena_size != 0; }
static inline uintptr_t bpl_arena_base(void) { return g_bpl_arena_base; }
static inline uint64_t bpl_arena_size(void) { return g_bpl_arena_size; }
#endif

// 1 if [p, p + len) lies inside the arena (len may be 0).
static inline int bpl_in_arena(const void *p, uint64_t len) {
    uintptr_t a = (uintptr_t)p, base = bpl_arena_base();
    if (a < base) return 0;
    uint64_t off = (uint64_t)(a - base), size = bpl_arena_size();
    return off <= size && len <= size - off;
}

// 1 if [a, a + la) and [b, b + lb) share at least one byte (empty ranges never overlap).
static inline int bpl_overlap(const void *a, uint64_t la, const void *b, uint64_t lb) {
    if (la == 0 || lb == 0) return 0;
    uint64_t x = (uint64_t)(uintptr_t)a, y = (uint64_t)(uintptr_t)b;
    return x < y + lb && y < x + la;   // both ranges are already known to lie inside the arena
}

#endif
