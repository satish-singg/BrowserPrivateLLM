# Models

Qwen3-0.6B is the first model. Further open models are added in the order below, smallest engine change first. Until a model passes the same gates as Qwen3-0.6B ([testing.md](testing.md)) against llama.cpp on the same GGUF file, it is described as *expected compatible*, never as supported, and the app does not list it.

Every model file is an entry in `config/models.json` with repository, commit, path, size, SHA-256, licence and provenance ([reference-data.md](reference-data.md)). The app shows the licence before a download starts; models under a licence that needs acceptance (Llama 3.2) are downloaded only after the user accepts it.

## Runtimes and what they detect

A family is a `ModelRuntime` chosen by `general.architecture` ([architecture.md](architecture.md)); optional features inside a family are detected from which tensors exist.

| Feature | How it is determined | Qwen3 | Llama (Llama 3.2, SmolLM2) | Qwen2 (Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen) |
| --- | --- | --- | --- | --- |
| RoPE variant | Architecture (llama.cpp code, no GGUF key) | NEOX | NORM (llama.cpp permutes Q/K at conversion) | NEOX |
| QK-Norm | `attn_q_norm.weight` present | Yes | No | No |
| Q/K/V bias | `attn_q.bias` etc. present | No | No | Yes |
| Head size | `attention.key_length`, else width / heads | 128 (not width / heads) | 64 | 64 (0.5B), 128 (1.5B) |
| RoPE frequency scaling | `rope_freqs.weight` present | No | Yes for Llama 3.2 | No |
| LM head | `output.weight` present, else tied to `token_embd.weight` | Tied (0.6B, 1.7B) | Tied (Llama 3.2 1B, SmolLM2) | Tied for Qwen2.5-Coder 0.5B / 1.5B; separate for DeepSeek-R1-Distill-Qwen-1.5B |
| Tokenizer | `tokenizer.ggml.model` and `tokenizer.ggml.pre` | gpt2 BPE, pre `qwen2` | gpt2 BPE; pre `llama-bpe` (Llama 3.2) or `smollm` (SmolLM2) | gpt2 BPE, pre `qwen2` (DeepSeek-R1-Distill: its own pre type) |

Each tokenizer pre-type gets its own tokenizer test corpus run against its Hugging Face oracle before the model is enabled.

**Q4_K_M files contain more than Q4_K.** llama.cpp's quantiser falls back for tensors whose row length is not a multiple of 256: Q4_K to Q5_0, Q5_K to Q5_1 and Q6_K to Q8_0. This affects SmolLM2-135M (width 576), SmolLM2-360M (960) and Qwen2.5-Coder-0.5B (896), so the Q4_K_M phase also implements Q5_0, Q5_1 and Q4_0. The loader reads each tensor's type from the file and refuses types the runtime lacks.

## Order

| Step | Models | Licence | Engine work | Notes |
| --- | --- | --- | --- | --- |
| 1 | Qwen3-0.6B | Apache 2.0 | The whole engine | 28 layers, width 1,024, 16 query and 8 KV heads of 128, vocabulary 151,936, tied |
| 2 | Qwen3-1.7B | Apache 2.0 | None beyond step 1 | 28 layers, width 2,048, same heads and KV cache per token as 0.6B, tied |
| 3 | Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | Apache 2.0 | Embedding output; reranker scoring | See below |
| 4 | SmolLM2-135M, -360M, -1.7B | Apache 2.0 | Llama runtime: NORM RoPE, no QK-Norm; `smollm` tokenizer; Q5_0 / Q5_1 / Q4_0 kernels | 135M: 30 layers, width 576, 9 / 3 heads of 64. 360M: 32 layers, width 960, 15 / 5 heads. 1.7B: 24 layers, width 2,048, 32 query and 32 KV heads (multi-head attention, so 192 KiB of fp16 KV per token). All tied, vocabulary 49,152 |
| 5 | Llama 3.2 1B Instruct | Llama 3.2 Community License | `rope_freqs` scaling; `llama-bpe` tokenizer | 16 layers, width 2,048, 32 query and 8 KV heads of 64, tied, vocabulary 128,256 |
| 6 | Qwen2.5-Coder-0.5B / 1.5B, DeepSeek-R1-Distill-Qwen-1.5B | Apache 2.0; MIT | Qwen2 runtime: Q/K/V bias; separate LM head for DeepSeek | DeepSeek-R1-Distill-Qwen-1.5B: width 1,536, 28 layers, 12 query and 2 KV heads, untied |
| 7 | BHARAT-GPT 751M | Own | A GGUF exporter from its PyTorch checkpoint, with provenance recorded; its tokenizer | Own model, same gates |
| 8 | Qwen3.5-0.8B / 2B | Apache 2.0 | Gated-delta recurrent layers with state snapshots; vocabulary 248,320 | New runtime |
| 9 | Gemma 4 E2B (text only) | Apache 2.0 | Per-layer embeddings, sliding-window plus global attention | Likely infeasible on wasm32: about 5.1B parameters including per-layer embeddings. Evaluated only after the memory budget is measured with a real file |

Every model must fit the wasm32 budget computed before loading: weights plus KV cache plus activations well under 4 GiB on desktops. Models whose 4-bit file exceeds about 2.5 GiB are out of scope for wasm32.

## Embedding and reranking

- **Qwen3-Embedding-0.6B.** Queries are formatted `Instruct: {task}\nQuery:{query}`; documents get no instruction. The embedding is the final hidden state (after the output norm) at the last position of the sequence, L2-normalised. Whether the sequence ends with `<|endoftext|>` (id 151643) is taken from the oracle tokenizer by the reference run, not assumed. Official GGUF files exist as Q8_0 and f16; a Q4_K_M file made locally is recorded with its tool, commit and command in `provenance`.
- **Qwen3-Reranker-0.6B.** A causal LM used as a classifier. Input: `<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n` + `<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}` + `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`. Score: softmax over the logits of the tokens `no` and `yes` at the last position, taking the `yes` probability. Only those two LM-head rows are computed.
