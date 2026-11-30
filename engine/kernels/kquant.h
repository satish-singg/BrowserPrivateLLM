// kquant.h - k-quant weights (Q4_K, Q5_K, Q6_K) against Q8_K activations (engine/kernels/kquant.c).
// The tensors themselves (init, ingest, state) are the registry's in q8_0.h, with the k-quant layouts.
#ifndef BPL_KQUANT_H
#define BPL_KQUANT_H

#include <stdint.h>
#include "q8_0.h"

// Q8_K activations for a row of K values (K a multiple of 256): xq K int8 values in [-127, 127], xd one
// float32 scale per 256 values, bs the sum of each 16 values (K / 16 int16), as ggml's quantize_row_q8_K.
int32_t bpl_quantize_x_q8_k(const float *x, uint32_t K, int8_t *xq, float *xd, int16_t *bs);

// out[r] for r in [r0, r1) of a READY k-quant tensor, given the activations from bpl_quantize_x_q8_k.
int32_t bpl_matmul_k(const bpl_tensor *t, const int8_t *xq, const float *xd, const int16_t *bs, float *out, uint32_t r0, uint32_t r1);

// Row r of a READY k-quant tensor as float32, exactly as ggml's dequantize_row_q*_K (used for the
// token embedding lookup).
int32_t bpl_dequant_row_k(const bpl_tensor *t, uint32_t r, float *out);

#endif
