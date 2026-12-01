// dense.h - the dense transformer ModelRuntime, freestanding, for two families chosen by the GGUF file's
// general.architecture: Qwen3 (RMSNorm, QK-Norm, NEOX RoPE, grouped-query attention, SwiGLU, head size
// stated in the file) and Llama (the same without QK-Norm, with NORM RoPE on adjacent pairs, head size
// width / heads unless stated). Both have a tied or separate LM head and no biases. All memory is one
// caller-provided region inside the kernel arena (engine/kernels/arena.h): weights, KV cache, activations
// and a staging buffer for weight bytes. Each operation follows the pinned llama.cpp CPU backend's
// arithmetic order where it matters for parity (see docs/runtime.md); matmuls use the checked Q8_0 and
// k-quant kernels.
//
// Use: bpl_dense_plan -> allocate -> bpl_dense_create -> for every weight i, copy its file bytes (offset
// and size from bpl_dense_weight) chunk by chunk into the staging buffer and call bpl_dense_ingest ->
// bpl_dense_ready -> bpl_dense_eval.
#ifndef BPL_DENSE_H
#define BPL_DENSE_H

#include <stdint.h>
#include "../gguf/gguf.h"

typedef struct {
    uint32_t n_ctx;      // KV cache positions
    uint32_t n_batch;    // tokens processed per pass (activation buffers are sized for this many rows)
    uint32_t kv_f16;     // 0: float32 KV cache, 1: fp16
    uint32_t policy;     // activation quantiser policy (BPL_Q8_GGML_REF / _X86 / _ARM)
} bpl_dense_opts;

#define BPL_DENSE_QWEN3 0
#define BPL_DENSE_LLAMA 1

typedef struct {
    uint32_t n_embd, n_layer, n_head, n_head_kv, head_dim, n_ff, n_vocab, n_ctx_train, tied;
    float eps, rope_base;
    uint32_t arch;        // BPL_DENSE_QWEN3 or BPL_DENSE_LLAMA
    uint32_t qk_norm;     // 1: per-head RMSNorm of Q and K before RoPE (Qwen3)
    uint32_t rope_norm;   // 0: NEOX rotation (pairs i, i + head_dim / 2), 1: NORM (pairs 2i, 2i + 1)
} bpl_dense_hparams;

typedef struct bpl_dense bpl_dense;

// Memory needed for this model and these options, or an error with *why naming the missing key, tensor,
// shape or type (BPL_E_UNSUPPORTED / BPL_E_GGUF), or BPL_E_RANGE when n_ctx exceeds the model's trained
// context (<architecture>.context_length) or the plan would exceed 1 TiB. Dimensions are bounded (width up
// to 65,536, up to 512 layers, 1,024 heads, heads x head size up to 65,536, feed-forward up to 2^20) before
// any size is computed; qwen3.attention.key_length is required. RoPE scaling and frequency factors
// (rope_freqs.weight), attention biases, and QK-Norm tensors in a Llama file are refused.
int bpl_dense_plan(const bpl_gguf *g, const bpl_dense_opts *o, uint64_t *bytes, const char **why);
int bpl_dense_create(void *mem, uint64_t bytes, const bpl_gguf *g, const bpl_dense_opts *o, bpl_dense **out, const char **why);
const bpl_dense_hparams *bpl_dense_hp(const bpl_dense *m);
// Invalidate the model's tensors (removing them from the kernel registry) so its memory can be reused.
void bpl_dense_destroy(bpl_dense *m);

// Weights: their number, and for each its absolute file offset and size.
uint32_t bpl_dense_n_weights(const bpl_dense *m);
int bpl_dense_weight(const bpl_dense *m, uint32_t i, uint64_t *offset, uint64_t *bytes, const char **name);
// The staging buffer (inside the arena) that ingest reads from, and its size.
uint8_t *bpl_dense_stage(bpl_dense *m, uint32_t *bytes);
// Ingest the next n bytes of weight i, already copied to the start of the staging buffer. Chunks may
// end anywhere (a partial quantisation block is carried to the next chunk). F32 weights must be finite.
// Any error makes the model permanently unusable (ready() stays 0); create a new one to retry.
// Every function checks that m is a live model and fails safely on a stale or invalid handle.
int bpl_dense_ingest(bpl_dense *m, uint32_t i, uint32_t n);
int bpl_dense_ready(const bpl_dense *m);          // 1 when every weight has been ingested completely

// Run n tokens at positions pos0 .. pos0 + n - 1 (any n: processed n_batch at a time), extending the KV
// cache. logits: n_vocab floats for the last token, or n * n_vocab when all_rows is set; NULL for none.
int bpl_dense_eval(bpl_dense *m, const int32_t *tokens, uint32_t n, uint32_t pos0, float *logits, int all_rows);
int32_t bpl_argmax(const float *x, uint32_t n);    // lowest index of the maximum

// Single sub-layers, for the layer-local tests. Inputs and outputs are n rows (n <= n_batch) in caller
// memory. attention runs on positions pos0 .. pos0 + n - 1 and overwrites those KV cache rows of layer il;
// core receives the output projection's input (n x n_head * head_dim). ffn's core receives silu(gate) *
// up (n x n_ff). project applies one layer's attn_output (which = 0) or ffn_down (which = 1) to in.
int bpl_dense_embed(bpl_dense *m, const int32_t *tokens, uint32_t n, float *out);
int bpl_dense_attention(bpl_dense *m, uint32_t il, const float *x, uint32_t n, uint32_t pos0, float *core, float *out);
int bpl_dense_ffn(bpl_dense *m, uint32_t il, const float *x, uint32_t n, float *core, float *out);
int bpl_dense_project(bpl_dense *m, uint32_t il, int which, const float *in, uint32_t n, float *out);
int bpl_dense_final_norm(bpl_dense *m, const float *x, uint32_t n, float *out);
int bpl_dense_lm_head(bpl_dense *m, const float *xn, uint32_t n, float *logits);   // input already normed

#endif
