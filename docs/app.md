# Browser app

The app is a static page (`app/`) that runs the WebAssembly engine in the tab. Nothing is installed and no server computes anything: the page draws, and a coordinator worker owns the engine.

## Running it

```bash
bash scripts/09_serve_app.sh        # builds the engine if needed, then serves http://127.0.0.1:8080/app/
```

Open that address in Chrome, Edge or Firefox on the same computer. The server answers only requests from this computer and only for `app/` and `build/*.wasm`.

## Getting a model

- **Download into the browser.** The pinned Qwen3-0.6B Q8_0 file (610 MiB, `app/models.mjs`, the same pin as `config/models.json`) is downloaded from Hugging Face into the browser's private storage (OPFS), resuming with a Range request after an interruption, and its SHA-256 is checked before it can be loaded. The page asks the browser to keep the storage (`navigator.storage.persist()`). A stored model is loaded with one click after a reload, and can be deleted.
- **A file from this computer.** Any Qwen3 Q8_0 GGUF picked with the file chooser is read in place; nothing is copied or uploaded.

After the model is in the browser, the page makes no network requests: the conversation never leaves the tab.

## Attaching files

**Attach files** (or dropping files on the page) adds text files to the next message: plain text, Markdown, CSV, JSON, logs and source code, up to 2 MiB each. The browser reads them; nothing is uploaded. Each file goes into the message as a fenced block under its name, before the question (or "Summarise the attached file" when the question is empty), and the message shows which files it carried. Binary files (including PDF and Word, which need a text extractor) are refused with a message. A message that does not fit in the context is refused before anything runs, and its text and files are given back.

The whole file has to fit in the context, and the prompt is read at the engine's prompt speed (with one thread, about 85 ms per token for Qwen3-0.6B on an 8-core Xeon, so a 3,000-token file takes about four minutes); the page shows the progress, and Stop works while the prompt is being read.

## Files

| File | Role |
| --- | --- |
| `index.html`, `main.mjs` | The page: model setup, context size, the chat view, attachments, Stop, New chat, settings |
| `worker.mjs` | Coordinator worker: engine, download and verification, loading, generation |
| `engine.mjs` | JavaScript host of the WebAssembly engine ([runtime.md](runtime.md)), shared with the Node tests |
| `chat.mjs` | The Qwen3 chat template and sampling |
| `sha256.mjs` | Incremental SHA-256 for verifying downloads |
| `models.mjs` | The pinned download catalog |

## Behaviour

- **Engine build.** The SIMD128 build when the browser supports it, otherwise scalar; one thread. The activation quantiser follows ggml's reference policy.
- **Context and memory.** Chosen before loading: 4,096, 8,192 (the default) or 16,384 tokens, with an fp16 KV cache of 112 KiB per token for Qwen3-0.6B. With the 610 MiB of weights that is about 1.1, 1.6 or 2.5 GiB of WebAssembly memory.
- **Chat template.** `chat.mjs` renders Qwen3's template exactly (tested against the model's own Jinja template), including dropping the reasoning of earlier turns and the empty `<think></think>` block when "think first" is off. Control tokens are separate parts: text a user types, such as `<|im_start|>`, is tokenized as text and cannot open a new turn.
- **KV cache reuse.** Each turn re-renders the conversation and computes only the tokens after the longest prefix the cache already holds. Because the template drops earlier reasoning, a turn after a reasoned answer recomputes that answer.
- **Sampling.** Qwen3's recommended settings: with thinking, temperature 0.6, top-p 0.95, top-k 20; without, 0.7, 0.8, 20; or greedy. Generation stops at `<|im_end|>` or `<|endoftext|>`, at the token limit, at the context limit, or on Stop.
- **Decoding.** Tokens are turned into text with the engine's streaming UTF-8 decoder, so characters split across tokens appear when complete.

## Tests

`scripts/10_test_app.sh`: the logic in Node, then the whole app in headless Chrome with the tiny model ([testing.md](testing.md#app-tests-10_test_appsh)).
