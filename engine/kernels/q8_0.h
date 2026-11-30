// q8_0.h - public declarations of the Q8_0 kernel package (engine/kernels/q8_0.c): the tensor
// descriptor, its states and layouts, the activation quantiser policies and the checked API. The tensor
// registry here also holds the k-quant tensors whose kernels are in kquant.c.
#ifndef BPL_Q8_0_H
#define BPL_Q8_0_H

#include <stdint.h>

enum { BPL_Q8_GGML_REF = 0, BPL_Q8_GGML_X86 = 1, BPL_Q8_GGML_ARM = 2 };   // activation quantiser policies
enum { BPL_T_UNALLOCATED = 0, BPL_T_INGESTING = 1, BPL_T_READY = 2, BPL_T_INVALID = 3 };
enum { BPL_LAYOUT_GGUF = 1, BPL_LAYOUT_ROWS = 2,                             // Q8_0
       BPL_LAYOUT_Q4_K = 12, BPL_LAYOUT_Q5_K = 13, BPL_LAYOUT_Q6_K = 14 };     // k-quants (kquant.h), as in the file
enum { BPL_F_NEG128 = 1u, BPL_F_NEG_SCALE = 2u, BPL_F_SUBNORMAL_SCALE = 4u };

typedef struct {
    uint32_t magic, state, layout, flags, rows, K;
    uint32_t slot, reserved;        // index of this tensor's registry entry
    uint64_t bytes;                 // size of the tensor's data in its layout
    uint64_t blocks_total, blocks_done;
    uint8_t *data;
} bpl_tensor;

int bpl_arena_set(const void *base, uint64_t size);
uint32_t bpl_tensor_sizeof(void);
uint32_t bpl_tensor_state(const bpl_tensor *t);
uint32_t bpl_tensor_flags(const bpl_tensor *t);
uint32_t bpl_tensor_bytes_needed(uint32_t rows, uint32_t K);
int32_t bpl_tensor_init_q8_0(bpl_tensor *t, uint8_t *dst, uint32_t capacity, uint32_t rows, uint32_t K, uint32_t layout);
int32_t bpl_tensor_init_k(bpl_tensor *t, uint8_t *dst, uint32_t capacity, uint32_t rows, uint32_t K, uint32_t layout);
uint32_t bpl_tensor_bytes_needed_k(uint32_t rows, uint32_t K, uint32_t layout);
int32_t bpl_tensor_ingest_k(bpl_tensor *t, const uint8_t *src, uint32_t nbytes);
int bpl_tensor_ready_as(const bpl_tensor *t, uint32_t layout);   // a READY tensor of this layout
int32_t bpl_tensor_invalidate(bpl_tensor *t);
int32_t bpl_tensor_ingest_q8_0(bpl_tensor *t, const uint8_t *src, uint32_t nbytes);
int32_t bpl_quantize_x_q8_0(const float *x, uint32_t K, int8_t *xq, float *xs, uint32_t policy);
int32_t bpl_matmul_q8_0(const bpl_tensor *t, const int8_t *xq, const float *xs, float *out, uint32_t r0, uint32_t r1);

#endif
