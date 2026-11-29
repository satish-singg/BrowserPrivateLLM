// The host and the kernels in separate translation units, linked together: the arena set here must
// be the one the kernels in q8_0.c check (arena.h declares it; q8_0.c defines it once).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "../../engine/kernels/arena.h"
#include "../../engine/kernels/status.h"

int32_t bpl_quantize_x_q8_0(const float *x, uint32_t K, int8_t *xq, float *xs, uint32_t policy);

int main(void) {
    static float x[64]; static int8_t xq[64]; static float xs[2];
    for (int i = 0; i < 64; i++) x[i] = (float)(i - 32);
    int before = bpl_quantize_x_q8_0(x, 64, xq, xs, 0);
    char *base = (char *)x < (char *)xq ? (char *)x : (char *)xq;
    char *hi = (char *)x; if ((char *)xq > hi) hi = (char *)xq; if ((char *)xs > hi) hi = (char *)xs;
    int set = bpl_arena_set(base, (uint64_t)(hi - base) + 4096);
    int after = bpl_quantize_x_q8_0(x, 64, xq, xs, 0);
    int ok = before == BPL_E_ARENA && set == BPL_OK && after == BPL_OK && bpl_arena_ok();
    printf("%s  arena set from another translation unit is seen by the kernels (before %d, after %d)\n", ok ? "PASS" : "FAIL", before, after);
    return ok ? 0 : 1;
}
