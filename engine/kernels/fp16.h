// fp16.h - IEEE-754 binary16 -> binary32 conversion for wasm32-freestanding.
// Handles every encoding: signed zero, subnormals, normals, infinity and NaN (payload kept).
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
    } else if (m == 0) {                    // signed zero
        bits = s;
    } else {                                // subnormal: normalise the mantissa
        u32 shift = 0;
        while ((m & 0x400u) == 0) { m <<= 1; shift++; }
        m &= 0x3ffu;
        bits = s | ((113u - shift) << 23) | (m << 13);
    }
    union { u32 u; float f; } v = { bits };
    return v.f;
}

// Finite and usable as a quantisation scale (not Inf/NaN).
static inline int bpl_fp16_is_finite(u16 h) { return ((h >> 10) & 0x1fu) != 0x1fu; }

#endif
