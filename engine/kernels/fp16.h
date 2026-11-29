// fp16.h - IEEE-754 binary16 <-> binary32 conversion for wasm32-freestanding.
// Decoding handles every encoding: signed zero, subnormals, normals, infinity and NaN (payload kept).
// Encoding rounds to nearest, ties to even (as F16C and ggml's fp32->fp16 do), including results that
// become subnormal, and overflows to infinity.
#ifndef BPL_FP16_H
#define BPL_FP16_H

typedef unsigned int u32;
typedef unsigned short u16;

static inline float bpl_fp16_to_f32(u16 h) {
    u32 s = (u32)(h & 0x8000u) << 16;
    u32 e = (h >> 10) & 0x1fu;
    u32 m = h & 0x3ffu;
    u32 bits;
    if (e == 0x1fu) {                       // infinity (m == 0) or NaN (m != 0)
        bits = s | 0x7f800000u | (m << 13);
    } else if (e != 0) {                    // normal
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else {                                // zero or subnormal: m * 2^-24 is exact in binary32
        union { float f; u32 u; } z = { (float)m * 0x1p-24f };
        bits = s | z.u;
    }
    union { u32 u; float f; } v = { bits };
    return v.f;
}

static inline u16 bpl_f32_to_fp16(float f) {
    union { float f; u32 u; } v = { f };
    u32 u = v.u, s = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
    if (e == 0xffu) return (u16)(s | 0x7c00u | (m ? 0x200u | (m >> 13) : 0));   // Inf, or NaN kept quiet
    int exp = (int)e - 127 + 15;
    if (exp >= 0x1f) return (u16)(s | 0x7c00u);                                  // overflow
    if (exp <= 0) {                                                               // subnormal or zero
        if (exp < -10) return (u16)s;
        u32 mm = m | 0x800000u, shift = (u32)(14 - exp);
        u32 h = mm >> shift, rem = mm & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) h++;                         // may carry into the
        return (u16)(s | h);                                                      // smallest normal
    }
    u32 h = ((u32)exp << 10) | (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;                       // may carry to Inf
    return (u16)(s | h);
}

// Finite and usable as a quantisation scale (not Inf/NaN).
static inline int bpl_fp16_is_finite(u16 h) { return ((h >> 10) & 0x1fu) != 0x1fu; }

#endif
