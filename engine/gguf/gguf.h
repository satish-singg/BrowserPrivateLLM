// gguf.h - GGUF reader, freestanding (no libc, no allocation). It parses the header (metadata and tensor
// table) from bytes the caller holds; tensor data is read by the caller at the absolute offsets it
// reports, so the whole file never has to be in memory.
//
// Everything is validated before use, with overflow-safe arithmetic: GGUF versions 2 and 3 (little-
// endian); counts, string and array lengths inside the header; known value types, no nested arrays; no
// repeated key or tensor name; general.alignment a power of two (default 32); every tensor with 1 to 4
// dimensions of at least one element, a known type, a first dimension that is a multiple of the type's
// block size, a byte size that matches type and shape, data aligned, inside the file and not overlapping
// another tensor. Any failure returns BPL_E_GGUF and bpl_gguf_error() names it.
#ifndef BPL_GGUF_H
#define BPL_GGUF_H

#include <stddef.h>
#include <stdint.h>

enum {
    BPL_GGUF_U8 = 0, BPL_GGUF_I8, BPL_GGUF_U16, BPL_GGUF_I16, BPL_GGUF_U32, BPL_GGUF_I32, BPL_GGUF_F32, BPL_GGUF_BOOL,
    BPL_GGUF_STRING, BPL_GGUF_ARRAY, BPL_GGUF_U64, BPL_GGUF_I64, BPL_GGUF_F64
};

// ggml tensor types used by the engine (the reader knows every type's block size)
#define BPL_GGML_F32 0
#define BPL_GGML_F16 1
#define BPL_GGML_Q8_0 8

typedef struct {
    const uint8_t *key;
    uint32_t key_len;
    uint32_t type;        // BPL_GGUF_*
    uint32_t arr_type;    // element type when type == BPL_GGUF_ARRAY
    uint64_t arr_n;       // element count when type == BPL_GGUF_ARRAY
    uint64_t val;         // offset of the value (or of the first array element) in the header
} bpl_gguf_kv;

typedef struct {
    const uint8_t *name;
    uint32_t name_len;
    uint32_t type;        // ggml type
    uint32_t n_dims;
    uint64_t ne[4];       // ne[0] is the row length; unused dimensions are 1
    uint64_t offset;      // absolute offset of the data in the file
    uint64_t bytes;
} bpl_gguf_tensor;

typedef struct {
    const uint8_t *hdr;
    uint64_t hdr_len, file_size, data_start;
    uint32_t version, alignment;
    uint64_t n_kv, n_tensors;
    bpl_gguf_kv *kv;
    bpl_gguf_tensor *t;
    uint32_t *order;      // tensor indices in offset order
    uint32_t *name_hash, hash_mask;
    const char *error;
} bpl_gguf;

// Memory bpl_gguf_parse needs, from the first 24 bytes of the file (0 if they are not a GGUF header the
// reader accepts: wrong magic, unsupported version, or counts above the limits of 2^20).
uint64_t bpl_gguf_mem_bytes(const uint8_t *hdr, uint64_t hdr_len);

// Parse the header held in hdr[0..hdr_len) of a file of file_size bytes. mem: 8-byte aligned, at least
// bpl_gguf_mem_bytes. Returns BPL_OK; BPL_E_NEED_MORE with *need set when the header continues past
// hdr_len; BPL_E_GGUF for a malformed file; BPL_E_SCRATCH if mem is too small. hdr must stay valid while
// g is used: keys, names and values point into it.
int bpl_gguf_parse(bpl_gguf *g, const uint8_t *hdr, uint64_t hdr_len, uint64_t file_size,
                   void *mem, uint64_t mem_bytes, uint64_t *need);

const char *bpl_gguf_error(const bpl_gguf *g);

// Block size and bytes per block of a ggml type (0, 0 if unknown).
void bpl_ggml_type_size(uint32_t type, uint32_t *block, uint32_t *bytes);

int64_t bpl_gguf_find_kv(const bpl_gguf *g, const char *key);           // index or -1
int64_t bpl_gguf_find_tensor(const bpl_gguf *g, const char *name);      // index or -1

// Typed scalar reads: BPL_E_RANGE if the key is missing, BPL_E_GGUF if its type does not fit.
int bpl_gguf_get_u32(const bpl_gguf *g, const char *key, uint32_t *out);   // any integer type in range
int bpl_gguf_get_f32(const bpl_gguf *g, const char *key, float *out);      // F32 (or F64 rounded)
int bpl_gguf_get_str(const bpl_gguf *g, const char *key, const uint8_t **s, uint64_t *n);

// String arrays (such as tokenizer.ggml.tokens) as concatenated bytes plus n + 1 offsets.
int bpl_gguf_str_array_bytes(const bpl_gguf *g, const char *key, uint64_t *n, uint64_t *bytes);
// text receives the strings back to back (text_cap bytes available), off n + 1 offsets (off_cap entries
// available); BPL_E_OUT_FULL, with nothing written, when either is too small (sizes: str_array_bytes).
int bpl_gguf_str_array(const bpl_gguf *g, const char *key, uint8_t *text, uint64_t text_cap, uint32_t *off, uint64_t off_cap);
// Integer arrays (such as tokenizer.ggml.token_type) as int32: any integer element type in range.
int bpl_gguf_i32_array(const bpl_gguf *g, const char *key, int32_t *out, uint64_t cap, uint64_t *n);

#endif
