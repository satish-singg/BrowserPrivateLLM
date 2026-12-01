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
#define BPL_E_ALIGN             (-13)  // a pointer is not aligned for the type it holds
#define BPL_E_BAD_ACTIVATION    (-14)  // quantised activations not from the quantiser: -128, or a scale
                                       // that is negative, Inf or NaN
#define BPL_E_SCALE_OVERFLOW    (-15)  // an activation block's scale does not fit in fp16 (|x| > 8.3e6)
#define BPL_E_FULL              (-16)  // the live-tensor registry is full
#define BPL_E_UTF8              (-17)  // text is not well-formed UTF-8
#define BPL_E_VOCAB             (-18)  // tokenizer vocabulary or merges are malformed or inconsistent
#define BPL_E_SCRATCH           (-19)  // the scratch memory given is too small
#define BPL_E_OUT_FULL          (-20)  // the output buffer is too small
#define BPL_E_GGUF              (-21)  // the GGUF file is malformed (see bpl_gguf_error for the reason)
#define BPL_E_NEED_MORE         (-22)  // the GGUF header continues past the bytes given (*need says how many)
#define BPL_E_UNSUPPORTED       (-23)  // the model needs an architecture, tensor type or feature not implemented
#define BPL_E_THREADS           (-24)  // a helper thread stopped responding (the pool is back to one thread)

#endif
