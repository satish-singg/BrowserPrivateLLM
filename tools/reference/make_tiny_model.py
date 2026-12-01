#!/usr/bin/env python3
"""Write a tiny random dense transformer GGUF (2 layers, 64 wide, ~300-token byte-level BPE vocabulary) for
testing the reference pipeline and the engine without downloading a real model.

--arch qwen3 (the default): the layout of Qwen3-0.6B: Q8_0 matrices, f32 norms, QK-Norm, grouped-query
attention (4 query heads, 2 KV heads, head size 16 stated in the file), NEOX RoPE with base 1e6, tied
output head, the qwen2 pre-tokenizer and the Qwen3 special tokens.
--arch llama: the layout of SmolLM2: the same without QK-Norm, head size width / heads (not stated), RoPE
base 1e5 (NORM rotation in llama.cpp), the smollm pre-tokenizer, SmolLM2's first special tokens, and, as
in SmolLM2's vocabulary, no token for the bytes 0xC0, 0xC1, 0xF1 and 0xF5-0xFF and a token for two line breaks.

Also writes OUT.tokenizer.json, the same vocabulary in Hugging Face tokenizers format (qwen3: NFC
normaliser and the Qwen2 split pattern; llama: no normaliser, individual digits, then the GPT-2 split of
the ByteLevel pre-tokenizer), so the tokenizer oracle path can be exercised offline.

Usage: make_tiny_model.py LLAMA_CPP_DIR OUT.gguf [--arch qwen3|llama] [--seed 7] [--width 64] [--f32]
"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("llama_dir")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--width", type=int, default=64, help="model width; 256 or more lets llama.cpp quantise to k-quants")
ap.add_argument("--f32", action="store_true", help="store the matrices as F32 (to be quantised by bpl_reference quantize)")
ap.add_argument("--arch", choices=["qwen3", "llama"], default="qwen3")
a = ap.parse_args()
sys.path.insert(0, f"{a.llama_dir}/gguf-py")
import numpy as np  # noqa: E402
import gguf  # noqa: E402

D, L, NH, NKV = a.width, 2, 4, 2
FF, HD = 2 * D, D // 4


def byte_symbols():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


LLAMA = a.arch == "llama"
syms = byte_symbols()
if LLAMA:   # SmolLM2's vocabulary has no token for these bytes (0xC0, 0xC1, 0xF1, 0xF5-0xFF); neither has this one
    syms = [s for b, s in enumerate(syms) if not (b in (0xC0, 0xC1, 0xF1) or b >= 0xF5)]
merges = ["Ġ t", "h e", "Ġt he", "i n", "Ġ a", "e r", "o n", "Ġ s", "r e", "Ġ w", "a t", "e n", "Ġ o", "Ġ c", "i s",
          "o r", "Ġ b", "Ġ f", "a n", "Ġa n", "Ġ m", "Ġ p", "i t", "Ġ h", "e s", "Ġ d", "a l", "Ġ i", "in g", "Ġ l"]
# as in SmolLM2's vocabulary, two line breaks are one token (the last ordinary one, as the Hugging Face
# tokenizer numbers added tokens after the vocabulary). Its embedding row comes from its own generator and
# every other token keeps the embedding it has without it, so the other weights are unchanged.
extra = ["\u010a \u010a"] if LLAMA else []
merges += extra
tokens = syms + ["".join(m.split()) for m in merges]
extra_at = len(tokens) - len(extra)
types = [gguf.TokenType.NORMAL] * len(tokens)
specials = [("<|endoftext|>", gguf.TokenType.CONTROL), ("<|im_start|>", gguf.TokenType.CONTROL), ("<|im_end|>", gguf.TokenType.CONTROL)]
specials += [("<repo_name>", gguf.TokenType.CONTROL), ("<file_sep>", gguf.TokenType.CONTROL)] if LLAMA else \
            [("<think>", gguf.TokenType.USER_DEFINED), ("</think>", gguf.TokenType.USER_DEFINED)]
first_special = len(tokens)
for t, ty in specials:
    tokens.append(t)
    types.append(ty)
V = len(tokens)

rng = np.random.default_rng(a.seed)
w = gguf.GGUFWriter(a.out, a.arch)
w.add_name(f"tiny-{a.arch}-test")
w.add_context_length(8192 if LLAMA else 32768)
w.add_embedding_length(D)
w.add_block_count(L)
w.add_feed_forward_length(FF)
w.add_head_count(NH)
w.add_head_count_kv(NKV)
if LLAMA:                                   # like SmolLM2's files: the head size follows from width / heads
    w.add_rope_dimension_count(HD)
    w.add_vocab_size(V)
    w.add_rope_freq_base(1e5)
else:
    w.add_key_length(HD)
    w.add_value_length(HD)
    w.add_rope_freq_base(1e6)
w.add_layer_norm_rms_eps(1e-6)
w.add_file_type(gguf.LlamaFileType.ALL_F32 if a.f32 else gguf.LlamaFileType.MOSTLY_Q8_0)
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("smollm" if LLAMA else "qwen2")
w.add_token_list(tokens)
w.add_token_types(types)
w.add_token_merges(merges)
w.add_eos_token_id(first_special + 2)
w.add_pad_token_id(first_special)
w.add_bos_token_id(first_special)
w.add_add_bos_token(False)


def q8(name, rows, cols, std, extra_rows=0, extra_at=0):
    m = (rng.standard_normal((rows, cols)) * std).astype(np.float32)
    if extra_rows:
        x = (np.random.default_rng(a.seed + 1).standard_normal((extra_rows, cols)) * std).astype(np.float32)
        m = np.concatenate([m[:extra_at], x, m[extra_at:]])
    if a.f32:
        w.add_tensor(name, m)
    else:
        w.add_tensor(name, gguf.quants.quantize(m, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)


def norm(name, n):
    w.add_tensor(name, (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32))


q8("token_embd.weight", V - len(extra), D, 1.0, len(extra), extra_at)
for i in range(L):
    p = f"blk.{i}."
    norm(p + "attn_norm.weight", D)
    q8(p + "attn_q.weight", NH * HD, D, D ** -0.5)
    q8(p + "attn_k.weight", NKV * HD, D, D ** -0.5)
    q8(p + "attn_v.weight", NKV * HD, D, D ** -0.5)
    if not LLAMA:
        norm(p + "attn_q_norm.weight", HD)
        norm(p + "attn_k_norm.weight", HD)
    q8(p + "attn_output.weight", D, NH * HD, (NH * HD) ** -0.5)
    norm(p + "ffn_norm.weight", D)
    q8(p + "ffn_gate.weight", FF, D, D ** -0.5)
    q8(p + "ffn_up.weight", FF, D, D ** -0.5)
    q8(p + "ffn_down.weight", D, FF, FF ** -0.5)
norm("output_norm.weight", D)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
               r"\s*[\r\n]+|\s+(?!\S)|\s+")
tj = {
    "version": "1.0", "truncation": None, "padding": None,
    "added_tokens": [{"id": first_special + i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": ty == gguf.TokenType.CONTROL} for i, (t, ty) in enumerate(specials)],
    "normalizer": None if LLAMA else {"type": "NFC"},
    "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Digits", "individual_digits": True},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}]} if LLAMA else
    {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
    "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
    "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
    "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "",
              "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
              "vocab": {t: i for i, t in enumerate(tokens[:first_special])}, "merges": merges},
}
with open(a.out.removesuffix(".gguf") + ".tokenizer.json", "w") as f:
    json.dump(tj, f, ensure_ascii=False)
print(f"wrote {a.out} ({a.arch}): {L} layers, width {D}, vocabulary {V}")
