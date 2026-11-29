// arena.h - memory-range validation for checked engine calls.
//
// Every buffer a checked call touches must lie inside the arena. The arena lives in q8_0.c (one
// definition, so a host in another translation unit sets the same state the kernels read):
//   WebAssembly : [__heap_base, memory size) by default, so the stack and static data are excluded;
//                 bpl_arena_set(base, size) narrows it (base >= __heap_base), for example to exclude
//                 the region holding worker stacks and job control. The upper end never exceeds the
//                 current memory size, read at every check, so growth is seen.
//   Native      : no arena until the host calls bpl_arena_set(); checked calls fail with BPL_E_ARENA.
// All arithmetic is overflow-safe: an offset is compared before a length is added to it.
#ifndef BPL_ARENA_H
#define BPL_ARENA_H

#include <stddef.h>
#include <stdint.h>

int bpl_arena_set(const void *base, uint64_t size);   // BPL_OK, or BPL_E_BOUNDS for a bad region
int bpl_arena_ok(void);
int bpl_in_arena(const void *p, uint64_t len);       // 1 if [p, p + len) lies inside the arena

// 1 if [a, a + la) and [b, b + lb) share at least one byte (empty ranges never overlap). Both
// ranges must already be known to lie inside the arena, so the additions cannot overflow.
static inline int bpl_overlap(const void *a, uint64_t la, const void *b, uint64_t lb) {
    if (la == 0 || lb == 0) return 0;
    uint64_t x = (uint64_t)(uintptr_t)a, y = (uint64_t)(uintptr_t)b;
    return x < y + lb && y < x + la;
}

static inline int bpl_aligned(const void *p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

#endif
