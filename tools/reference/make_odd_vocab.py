#!/usr/bin/env python3
"""Write a vocabulary-only GGUF that is irregular in the ways real vocabularies can be, from llama.cpp's
StarCoder test vocabulary (split as smollm in llama.cpp, and already without tokens for 0xC0, 0xC1, 0xF1 and
0xF5-0xFF, as SmolLM2's):
  * the token of the ASCII byte 0x01 is renamed to text outside the byte mapping, so 0x01 has no token and
    that ordinary token can never come out of encoding;
  * a merge repeating the first one, and a merge whose left part is that unreachable token, are appended.
With --duplicate, the last token also takes the text of " the", so two tokens have one text: llama.cpp
refuses that vocabulary, and the tokenizer must too.
The tokenizer must take it as llama.cpp does (tests/tokenizer/odd_vocab.inp and .out hold llama.cpp's ids).

  make_odd_vocab.py LLAMA_CPP_DIR OUT.gguf [--duplicate]
"""
import sys

llama_dir, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, f"{llama_dir}/gguf-py")
import gguf  # noqa: E402

r = gguf.GGUFReader(f"{llama_dir}/models/ggml-vocab-starcoder.gguf")
f = lambda k: r.fields[k]  # noqa: E731
toks = [bytes(f("tokenizer.ggml.tokens").parts[i]).decode() for i in f("tokenizer.ggml.tokens").data]
types = [int(x) for x in f("tokenizer.ggml.token_type").contents()]
merges = [bytes(f("tokenizer.ggml.merges").parts[i]).decode() for i in f("tokenizer.ggml.merges").data]
one = toks.index("ā")                       # the GPT-2 mapping's character for the byte 0x01
toks[one] = "一odd"
merges += [merges[0], "一odd x"]
dup = None
if "--duplicate" in sys.argv:                   # a vocabulary llama.cpp refuses: two tokens with one text
    dup = toks.index("\u0120the")                # " the" in the GPT-2 mapping
    toks[-1] = toks[dup]

w = gguf.GGUFWriter(out, "starcoder2")
w.add_name("odd-vocab-test")
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("smollm")
w.add_token_list(toks)
w.add_token_types(types)
w.add_token_merges(merges)
w.add_bos_token_id(0)
w.add_eos_token_id(0)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
twice = "" if dup is None else f"; ' the' twice: tokens {dup} and {len(toks) - 1}"
print(f"wrote {out}: {len(toks)} tokens, {len(merges)} merges (byte 0x01 without a token: token {one}{twice})")
