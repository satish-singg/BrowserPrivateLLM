// tokenizer.h - byte-level BPE tokenizer of the Qwen2 / Qwen3 and SmolLM families, freestanding (no libc,
// no allocation: the caller provides all memory). It reproduces the Hugging Face tokenizer of these models:
//
//   1. added tokens are cut out of the raw text first, leftmost-longest: CONTROL tokens (GGUF token type
//      3) only when parse_special is set, USER_DEFINED tokens (type 4, such as <think>) always;
//   2. every other segment is pre-tokenized by the vocabulary's pre-type (tokenizer.ggml.pre):
//      qwen2 (the default): NFC-normalised (engine/tokenizer/unicode_tables.h), then split by
//        (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*
//        |\s*[\r\n]+|\s+(?!\S)|\s+
//      smollm: no normaliser; every \p{N} character becomes a piece of its own (the Digits pre-tokenizer
//        with individual digits), and each run between them is split by the GPT-2 pattern
//        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//      with the character classes of the oracle's regular-expression engine;
//   3. each piece's UTF-8 bytes are merged by rank (lowest rank first, leftmost on ties).
//
// The vocabulary is given as GGUF stores it (tokenizer.ggml.tokens, .token_type, .merges): ordinary
// tokens in the GPT-2 byte-to-character mapping, added tokens as raw text, merges as "left right".
// Tokens named "[PAD<id>]" with their own id are placeholders that the GGUF converter adds for ids the
// Hugging Face vocabulary does not have (type UNUSED, or USER_DEFINED in older files); they are never
// matched in text.
#ifndef BPL_TOKENIZER_H
#define BPL_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#define BPL_TOK_NORMAL 1
#define BPL_TOK_UNKNOWN 2
#define BPL_TOK_CONTROL 3
#define BPL_TOK_USER_DEFINED 4
#define BPL_TOK_UNUSED 5
#define BPL_TOK_BYTE 6

typedef struct {
    uint32_t n_tokens;
    const uint8_t *tok_text;    // all token strings, concatenated
    const uint32_t *tok_off;    // n_tokens + 1 offsets into tok_text
    const int32_t *tok_type;    // n_tokens GGUF token types
    uint32_t n_merges;
    const uint8_t *merge_text;  // all merges "left right", concatenated, in rank order
    const uint32_t *merge_off;  // n_merges + 1 offsets into merge_text
} bpl_vocab_src;

typedef struct bpl_tok bpl_tok;

// Bytes of memory bpl_tok_init needs for this vocabulary (0 if the offsets are malformed).
size_t bpl_tok_mem_bytes(const bpl_vocab_src *v);

// Build the tokenizer in mem (8-byte aligned, at least bpl_tok_mem_bytes). The source arrays are not
// referenced afterwards. The vocabulary is taken as llama.cpp takes it: an ordinary token outside the byte
// mapping can never be produced (it is kept for decoding), a byte without a token gives no token, a merge that can never apply is left out and a repeated
// one keeps its first rank. UNKNOWN and UNUSED tokens are ordinary text here, as in llama.cpp's BPE. Returns
// BPL_OK, or BPL_E_VOCAB for malformed offsets, a token type out of range, BYTE tokens (not implemented), two
// tokens with the same text (llama.cpp refuses those too), a merge that is not two parts, or more than 128 bytes without a token (not a byte-level vocabulary);
// bpl_tok_init_error() then says which.
int bpl_tok_init(void *mem, size_t mem_bytes, const bpl_vocab_src *v, bpl_tok **out);
// Why the last bpl_tok_init returned BPL_E_VOCAB (empty after a success). One thread at a time initialises.
const char *bpl_tok_init_error(void);

uint32_t bpl_tok_n_tokens(const bpl_tok *t);

// The pre-tokenizer (step 2 above), after init: BPL_TOK_PRE_QWEN2 (the default) or BPL_TOK_PRE_SMOLLM.
// BPL_E_RANGE for another value, BPL_E_STATE for an invalid tokenizer.
#define BPL_TOK_PRE_QWEN2 0
#define BPL_TOK_PRE_SMOLLM 1
int bpl_tok_set_pre(bpl_tok *t, int pre);
int32_t bpl_tok_type(const bpl_tok *t, int32_t id);           // 0 for an id out of range

// The bytes a token stands for: raw UTF-8 text for added tokens, the unmapped bytes for ordinary ones
// (possibly part of a UTF-8 sequence). BPL_E_RANGE for an id out of range.
int bpl_tok_token_bytes(const bpl_tok *t, int32_t id, const uint8_t **bytes, size_t *n);

// The id of an added token (CONTROL or USER_DEFINED) with exactly this text, or -1.
int32_t bpl_tok_find_added(const bpl_tok *t, const uint8_t *text, size_t n);

// The longest text one encode or NFC call takes: 16 MiB, so every size below fits a 32-bit size_t.
#define BPL_TOK_MAX_LEN (16u << 20)

// Scratch memory and output capacity that always suffice for encoding len bytes of text (0 when len is
// above BPL_TOK_MAX_LEN).
size_t bpl_tok_scratch_bytes(size_t len);
size_t bpl_tok_max_ids(size_t len);

// Encode UTF-8 text. Returns BPL_OK with *n_ids set, BPL_E_RANGE for text above BPL_TOK_MAX_LEN, BPL_E_UTF8
// for invalid UTF-8, BPL_E_SCRATCH if the scratch (8-byte aligned) is smaller than bpl_tok_scratch_bytes,
// BPL_E_OUT_FULL if more than cap ids would be written.
int bpl_tok_encode(const bpl_tok *t, const uint8_t *text, size_t len, int parse_special,
                   int32_t *ids, size_t cap, size_t *n_ids, void *scratch, size_t scratch_bytes);

// NFC normalisation as the tokenizer applies it (exposed for tests and for the app's display of
// prompts). in: UTF-8, out: at least BPL_NFC_BYTE_RATIO * n bytes, scratch: at least
// bpl_tok_nfc_scratch_bytes(n). Returns BPL_OK with *out_n set, or BPL_E_UTF8 / BPL_E_SCRATCH.
size_t bpl_tok_nfc_scratch_bytes(size_t n);
int bpl_tok_nfc(const uint8_t *in, size_t n, uint8_t *out, size_t *out_n, void *scratch, size_t scratch_bytes);

// Streaming UTF-8 assembly for decoding: token bytes go in, complete characters come out, and an
// incomplete sequence at the end of one token is held until the next. Ill-formed input becomes U+FFFD,
// one per maximal subpart (as Rust's String::from_utf8_lossy and Python's errors="replace" do).
typedef struct {
    uint8_t pend[4];
    uint32_t n_pend;
} bpl_utf8_stream;

// out must hold 3 * (n + 3) bytes. Returns the number of bytes written.
size_t bpl_utf8_stream_push(bpl_utf8_stream *s, const uint8_t *in, size_t n, uint8_t *out);
// End of text: a held incomplete sequence becomes U+FFFD. out must hold 3 bytes. Returns bytes written.
size_t bpl_utf8_stream_finish(bpl_utf8_stream *s, uint8_t *out);

#endif
