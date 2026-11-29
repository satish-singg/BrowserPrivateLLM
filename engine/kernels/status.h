// status.h - status codes returned by every checked engine function (0 = success).
#ifndef BPL_STATUS_H
#define BPL_STATUS_H

#define BPL_OK                    0
#define BPL_E_NONFINITE_SCALE   (-2)   // a block scale is Inf or NaN
#define BPL_E_BAD_K             (-3)   // K is zero, not a multiple of 32, or too large
#define BPL_E_NONFINITE_INPUT   (-4)   // an activation is Inf or NaN
#define BPL_E_RANGE             (-5)   // row range outside the tensor, r0 > r1, or rows == 0
#define BPL_E_BOUNDS            (-6)   // a buffer lies (partly) outside the memory arena
#define BPL_E_ALIAS             (-7)   // two buffers that must be disjoint overlap
#define BPL_E_STATE             (-8)   // tensor not in the state the call needs (e.g. not READY)
#define BPL_E_PARTIAL_BLOCK     (-9)   // an ingest chunk is not a whole number of quantisation blocks
#define BPL_E_NEEDS_EXACT_BUILD (-10)  // tensor holds -128 weights; the relaxed-SIMD build cannot run it
#define BPL_E_OVERRUN           (-11)  // an ingest chunk goes past the end of the tensor
#define BPL_E_ARENA             (-12)  // no memory arena configured (native builds only)

#endif
