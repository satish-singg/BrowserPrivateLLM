# Models

Qwen3-0.6B is the first model, and no other model is added until it runs end to end and passes its gates. Further open models follow in the order below, smallest engine change first. Until a model passes the same gates as Qwen3-0.6B ([testing.md](testing.md)) against llama.cpp on the same GGUF file, it is described as *expected compatible*, never as supported, and the app does not list it.

**Every model file is validated on its own, not by family.** Before a file is enabled, its `inventory.json` is compared with what its runtime expects: tensor names, types and shapes, quantisation types, norm epsilon, activation, Q/K/V bias, RoPE base and scaling, tensor presence for tied heads, tokenizer model and pre-type, special tokens and end-of-turn tokens, and the chat template. A family match is a reason to try a file, not proof that it loads.

Every model file is an entry in `config/models.json` with repository, commit, path, size, SHA-256, licence and provenance ([reference-data.md](reference-data.md)). The app shows the licence before a download starts; models under a licence that needs acceptance (Llama 3.2) are downloaded only after the user accepts it.

## Runtimes and what they detect

A family is a `ModelRuntime` chosen by `general.architecture` ([architecture.md](architecture.md)), and configuration read from GGUF metadata is validated against what that runtime implements. Qwen3 and Llama share one dense transformer runtime (`engine/runtime/dense.c`, [runtime.md](runtime.md)) that switches on the family: QK-Norm, RoPE variant and how the head size is found. Qwen2 (Q/K/V biases) is to join it the same way. Hybrid architectures (Qwen3.5's recurrent layers, Gemma's per-layer embeddings) get separate runtimes rather than conditionals inside the dense one. Optional features inside a family are detected from which tensors exist.

| Feature | How it is determined | Qwen3 | Llama (Llama 3.2, SmolLM2) | Qwen2 (Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen) |
| --- | --- | --- | --- | --- |
| RoPE variant | Architecture (llama.cpp code, no GGUF key) | NEOX | NORM (llama.cpp permutes Q/K at conversion) | NEOX |
| QK-Norm | `attn_q_norm.weight` present | Yes | No | No |
| Q/K/V bias | `attn_q.bias` etc. present | No | No | Yes |
| Head size | `attention.key_length`, else width / heads | 128 (not width / heads) | 64 | 64 (0.5B), 128 (1.5B) |
| RoPE frequency scaling | The file's `rope.scaling.*` metadata and, in files converted by llama.cpp's converter, a `rope_freqs.weight` tensor holding the precomputed Llama 3 factors; both are read and checked against llama.cpp's handling for the selected file | No | Yes for Llama 3.2 | No |
| LM head | `output.weight` present, else tied to `token_embd.weight` | Tied (0.6B, 1.7B) | Tied (Llama 3.2 1B, SmolLM2) | Tied for Qwen2.5-Coder 0.5B / 1.5B; separate for DeepSeek-R1-Distill-Qwen-1.5B |
| Tokenizer | `tokenizer.ggml.model` and `tokenizer.ggml.pre` | gpt2 BPE, pre `qwen2` | gpt2 BPE; pre `llama-bpe` (Llama 3.2) or `smollm` (SmolLM2) | gpt2 BPE, pre `qwen2` (DeepSeek-R1-Distill: its own pre type) |

Each tokenizer pre-type gets its own tokenizer test corpus run against its Hugging Face oracle before the model is enabled.

**Q4_K_M files contain more than Q4_K.** llama.cpp's quantiser falls back for tensors whose row length is not a multiple of 256: Q4_K to Q5_0, Q5_K to Q5_1 and Q6_K to Q8_0. This affects SmolLM2-135M (width 576), SmolLM2-360M (960) and Qwen2.5-Coder-0.5B (896), so the Q4_K_M phase also implements Q5_0, Q5_1 and Q4_0. The loader reads each tensor's type from the file and refuses types the runtime lacks.

## Order

| Step | Models | Licence | Engine work | Notes |
| --- | --- | --- | --- | --- |
| 1 | Qwen3-0.6B | Apache 2.0 | The whole engine | 28 layers, width 1,024, 16 query and 8 KV heads of 128, vocabulary 151,936, tied |
| 2 | Qwen3-1.7B | Apache 2.0 | The Qwen3 runtime, gated on its own files. Pinned in `config/models.json` as Q8_0 (1.83 GB) and Q4_K_M (1.11 GB), Unsloth's files of Qwen/Qwen3-1.7B; its `tokenizer.json` is byte-identical to Qwen3-0.6B's (same SHA-256), so `qwen3-tokenizer` is its oracle. The app lists the Q4_K_M file | 28 layers, width 2,048, same heads and KV cache per token as 0.6B, tied |
| 3 | Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | Apache 2.0 | Embedding output; reranker scoring | See below |
| 4 | SmolLM2-135M, -360M, -1.7B (Instruct) | Apache 2.0 | Done in the engine: the Llama family of the dense runtime (NORM RoPE, no QK-Norm, head size width / heads), the `smollm` pre-tokenizer, SmolLM2's chat format. Pinned as bartowski's files: 135M and 360M as Q8_0 (145 MB and 386 MB), whose widths need no new kernels; 1.7B as Q8_0 (1.82 GB) and Q4_K_M (1.06 GB; width 2,048, so no fallback types). One `tokenizer.json` (pinned by git object id as `smollm2-tokenizer`, identical in all three) is the oracle. The app lists 135M, 360M and 1.7B Q4_K_M. Q4_K_M files of 135M and 360M would need Q5_0 / Q5_1 kernels (see above) | 135M: 30 layers, width 576, 9 / 3 heads of 64. 360M: 32 layers, width 960, 15 / 5 heads. 1.7B: 24 layers, width 2,048, 32 / 32 heads of 64 (192 KiB of fp16 KV per token), trained context 8,192. All tied, vocabulary 49,152 |
| 5 | Llama 3.2 1B Instruct | Llama 3.2 Community License | `rope_freqs` scaling; `llama-bpe` tokenizer | 16 layers, width 2,048, 32 query and 8 KV heads of 64, tied, vocabulary 128,256 |
| 6 | Qwen2.5-Coder-0.5B / 1.5B | Apache 2.0 | Qwen2 runtime: Q/K/V bias; Q5_0 / Q5_1 / Q4_0 for the 0.5B fallback tensors (width 896) | Own tokenizer corpus run, prompt template and stop tokens |
| 6b | DeepSeek-R1-Distill-Qwen-1.5B | MIT | Qwen2 runtime with a separate LM head | Width 1,536, 28 layers, 12 query and 2 KV heads, untied. Tested separately from Qwen2.5-Coder: its own tokenizer pre-type, chat template, reasoning tokens and end-of-turn convention |
| 7 | BHARAT-GPT 751M | Own | A GGUF exporter from its PyTorch checkpoint, with provenance recorded; its tokenizer | The exporter is validated first: the exported GGUF run by llama.cpp must match the PyTorch checkpoint's logits on fixed prompts. Only then is the file used to test this engine, so exporter errors and engine errors stay apart |
| 8 | Qwen3.5-0.8B / 2B | Apache 2.0 | Gated-delta recurrent layers with state snapshots; vocabulary 248,320 | New runtime |
| 9 | Gemma 4 E2B (text only) | Apache 2.0 | Per-layer embeddings, sliding-window plus global attention | Likely infeasible on wasm32: about 5.1B parameters including per-layer embeddings. Evaluated only after the memory budget is measured with a real file |

Every model must fit the wasm32 budget computed before loading: weights plus KV cache plus activations well under 4 GiB on desktops. Models whose 4-bit file exceeds about 2.5 GiB are out of scope for wasm32.

## Embedding and reranking

- **Qwen3-Embedding-0.6B.** Queries are formatted `Instruct: {task}\nQuery:{query}`; documents get no instruction. The embedding is the final hidden state (after the output norm) at the last position of the sequence, L2-normalised. Whether the sequence ends with `<|endoftext|>` (id 151643) is taken from the oracle tokenizer by the reference run, not assumed. Official GGUF files exist as Q8_0 and f16; a Q4_K_M file made locally is recorded with its tool, commit and command in `provenance`.
- **Qwen3-Reranker-0.6B.** A causal LM used as a classifier, with its own output path: not the embedding path plus a switch. Input: `<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n` + `<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}` + `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`. The label token ids are looked up from the tokenizer (`yes` and `no` as single tokens) and checked at load. Score: softmax over the logits of those two tokens at the last position, taking the `yes` probability. Only those two LM-head rows are computed. Gate: scores and the ranking of a fixed query-document set match the reference implementation.
