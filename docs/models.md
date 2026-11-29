# Models

Qwen3-0.6B is the first model. Further open models are added in the order below, smallest engine change first. A model is listed in the app only after it passes the same gates as Qwen3-0.6B ([testing.md](testing.md)) against llama.cpp on the same GGUF file. The model list, with download URL, SHA-256, size and licence of every file, lives in `config/models.json` and drives `01_fetch_models.sh` and `02_build_reference.sh`.

## What changes between families

The engine reads its configuration from GGUF metadata, so a family is a set of switches, not a new engine.

| Feature | Qwen3 | Llama (Llama 3.2, SmolLM2) | Qwen2 (Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen) |
| --- | --- | --- | --- |
| QK-Norm (RMSNorm on Q and K per head) | Yes | No | No |
| Bias on Q, K, V projections | No | No | Yes |
| Head size | From metadata (128, larger than width / heads) | width / heads (64 for Llama 3.2 1B) | width / heads |
| RoPE layout in GGUF | NeoX (split halves) | Interleaved pairs (llama.cpp permutes Q/K at conversion) | NeoX |
| RoPE scaling | None at default context | Llama 3 frequency scaling (`rope_freqs` tensor) for Llama 3.2 | None at default context |
| Tied embedding and LM head | Yes (0.6B, 1.7B) | Yes for Llama 3.2 1B and SmolLM2 | Yes for 0.5B and 1.5B |
| Tokenizer pre-tokenizer | Qwen2 | Llama 3 / SmolLM | Qwen2 |

## Order

| Step | Models | Licence | Engine work | Why next |
| --- | --- | --- | --- | --- |
| 1 | Qwen3-0.6B | Apache 2.0 | The whole engine | First target |
| 2 | Qwen3-1.7B | Apache 2.0 | None: same architecture (28 layers, width 2,048, 16 query and 8 KV heads of 128, tied, vocabulary 151,936) | Better answers; same KV cache per token as 0.6B |
| 3 | Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | Apache 2.0 | Embedding output (last-token pooling, L2 norm); reranker yes/no scoring | Ask your files |
| 4 | SmolLM2-135M, -360M, -1.7B | Apache 2.0 | Llama switches: no QK-Norm, interleaved RoPE; its tokenizer | Very small: fast tests and phones (360M: 32 layers, width 960, 15 query and 5 KV heads, tied, vocabulary 49,152) |
| 5 | Llama 3.2 1B Instruct | Llama 3.2 Community License | Llama 3 RoPE scaling; Llama 3 tokenizer | Widely used baseline (16 layers, width 2,048, 32 query and 8 KV heads of 64, tied, vocabulary 128,256) |
| 6 | Qwen2.5-Coder-0.5B / 1.5B, DeepSeek-R1-Distill-Qwen-1.5B | Apache 2.0; MIT | Q/K/V bias | Code and reasoning in the browser |
| 7 | BHARAT-GPT 751M | Own | A GGUF exporter from its PyTorch checkpoint; its tokenizer | Own model, same gates |
| 8 | Qwen3.5-0.8B / 2B | Apache 2.0 | Gated-delta recurrent layers with state snapshots; vocabulary 248,320 | Newer family |
| 9 | Gemma 4 E2B (text only) | Apache 2.0 | Per-layer embeddings, sliding-window plus global attention, its RoPE variant; about 5.1B parameters including embeddings, so memory decides | Strongest small family; largest change |

Every model must also fit the wasm32 memory budget: weights plus KV cache plus scratch well under 4 GiB on desktops. Models whose 4-bit file exceeds about 2.5 GiB are out of scope for wasm32.
