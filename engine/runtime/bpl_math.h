// bpl_math.h - freestanding math for the runtime (no libm): exp, log, sin and cos evaluated in double and
// rounded to float, so the float results are within one rounding of the exact values (as glibc's
// correctly rounded or near-correctly rounded expf / cosf / sinf / powf, which llama.cpp calls).
// sqrt uses the compiler builtin, a single instruction on x86, ARM and WebAssembly.
#ifndef BPL_MATH_H
#define BPL_MATH_H

#include <stdint.h>

static inline double bpl_ldexp_int(int k) {          // 2^k for -1022 <= k <= 1023
    union { uint64_t u; double d; } v;
    v.u = (uint64_t) (k + 1023) << 52;
    return v.d;
}

static inline double bpl_round_d(double x) { return (double) (int64_t) (x >= 0 ? x + 0.5 : x - 0.5); }

// e^x in double, |relative error| < 1e-15 for |x| < 700.
static inline double bpl_exp_d(double x) {
    if (x != x) return x;
    if (x > 709.0) return 1.0 / 0.0;
    if (x < -740.0) return 0.0;
    double k = bpl_round_d(x * 1.4426950408889634);
    double r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;   // ln2 split (fdlibm)
    double p = 1.0 / 6227020800.0;                     // Taylor series to r^13 / 13!, |r| <= 0.35
    p = p * r + 1.0 / 479001600.0; p = p * r + 1.0 / 39916800.0; p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0; p = p * r + 1.0 / 40320.0; p = p * r + 1.0 / 5040.0; p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0; p = p * r + 1.0 / 24.0; p = p * r + 1.0 / 6.0; p = p * r + 0.5; p = p * r + 1.0; p = p * r + 1.0;
    int ki = (int) k;
    if (ki < -1000) return p * bpl_ldexp_int(ki + 200) * bpl_ldexp_int(-200);
    return p * bpl_ldexp_int(ki);
}

static inline float bpl_expf(float x) { return (float) bpl_exp_d((double) x); }

// natural log of x > 0 in double
static inline double bpl_log_d(double x) {
    union { double d; uint64_t u; } v = {x};
    int e = (int) ((v.u >> 52) & 0x7FF) - 1023;
    v.u = (v.u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;   // mantissa in [1, 2)
    double m = v.d;
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    double s = (m - 1.0) / (m + 1.0), s2 = s * s, t = 0.0;     // log m = 2 atanh(s), |s| <= 0.172
    for (int k = 23; k >= 3; k -= 2) t = (t + 1.0 / k) * s2;
    return 2.0 * s * (1.0 + t) + e * 0.6931471805599453;
}

static inline float bpl_powf_pos(float base, float ex) { return (float) bpl_exp_d((double) ex * bpl_log_d((double) base)); }

// sin and cos of x in double for |x| < 2^19 * pi (Cody-Waite reduction by pi/2, fdlibm constants)
static inline void bpl_sincos_d(double x, double *s, double *c) {
    double k = bpl_round_d(x * 0.63661977236758134308);
    double r = ((x - k * 1.57079632673412561417e+00) - k * 6.07710050630396597660e-11) - k * 2.02226624879595063154e-21;
    double r2 = r * r;
    double sp = 1.0 / 355687428096000.0;                // sin to r^17, cos to r^18, |r| <= pi/4
    sp = sp * r2 - 1.0 / 1307674368000.0; sp = sp * r2 + 1.0 / 6227020800.0; sp = sp * r2 - 1.0 / 39916800.0;
    sp = sp * r2 + 1.0 / 362880.0; sp = sp * r2 - 1.0 / 5040.0; sp = sp * r2 + 1.0 / 120.0; sp = sp * r2 - 1.0 / 6.0;
    double sn = r + r * r2 * sp;
    double cp = -1.0 / 6402373705728000.0;
    cp = cp * r2 + 1.0 / 20922789888000.0; cp = cp * r2 - 1.0 / 87178291200.0; cp = cp * r2 + 1.0 / 479001600.0;
    cp = cp * r2 - 1.0 / 3628800.0; cp = cp * r2 + 1.0 / 40320.0; cp = cp * r2 - 1.0 / 720.0; cp = cp * r2 + 1.0 / 24.0;
    double cs = 1.0 - 0.5 * r2 + r2 * r2 * cp;
    switch ((int64_t) k & 3) {
        case 0: *s = sn; *c = cs; break;
        case 1: *s = cs; *c = -sn; break;
        case 2: *s = -sn; *c = -cs; break;
        default: *s = -cs; *c = sn; break;
    }
}

static inline float bpl_sqrtf(float x) { return __builtin_sqrtf(x); }

#endif
