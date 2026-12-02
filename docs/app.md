# Browser app

The app is a static page (`app/`) that runs the WebAssembly engine in the tab. Nothing is installed and no server computes anything: the page draws, and a coordinator worker owns the engine.

## Running it

```bash
bash scripts/09_serve_app.sh        # builds the engine if needed, then serves http://127.0.0.1:8080/app/
```

Open that address in Chrome, Edge or Firefox on the same computer. The server answers only requests from this computer and only for `app/` and `build/*.wasm`, and every response carries a Content-Security-Policy:

```
default-src 'self'; script-src 'self' 'wasm-unsafe-eval';
connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co;
worker-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:;
object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
```

so the page and its worker can fetch only from this server and from Hugging Face (the model download and its storage redirects), and run no code from anywhere else. What the server sends is decided on the file a request resolves to, after URL decoding: a file inside `app/`, or a `.wasm` file directly in `build/`; anything else is 404 however the path is encoded (tested).

## The public site

The same app is published on Cloudflare Pages (project `quantum-rishi`) by `.github/workflows/deploy.yml`, in one deployment holding two sites:

| Address | Branch | Purpose |
|---|---|---|
| https://quantum-rishi.in/ | `main` | The released app |
| https://quantum-rishi.in/devustad/ | `devustad` | New work, tried online before it is merged into `main`; not indexed by search engines, "(dev)" in its title |

The deployment runs after the tests pass on `main`, and as the last job of the tests on a push to `devustad` (once every other job has passed); each site is built from its branch's latest commit whose tests passed, so a push to one branch never puts an untested commit of the other online. Both are the same origin, so they share the browser's stored models and the default-model choice. The workflow uses the repository secrets `CLOUDFLARE_API_TOKEN` (permission Account / Cloudflare Pages / Edit) and `CLOUDFLARE_ACCOUNT_ID`. `scripts/11_build_site.sh` assembles the site in `build/site/`:

| File | Purpose |
|---|---|
| `_headers` | On every file: the same Content-Security-Policy, cross-origin isolation (COOP `same-origin`, COEP `require-corp`, which WebAssembly threads require), nosniff, no referrer, and a Permissions-Policy that turns off camera, microphone and location. From `tools/pages/_headers` |
| | Every page, script, style and engine file is revalidated on each visit (`Cache-Control: no-cache`; an unchanged file costs a 304), and the page asks for its style and main script with the build's commit as `?v=`, so an update never mixes new and old files |
| `_redirects` | Old `/app/` addresses go to `/` |
| `index.html`, the modules, `style.css`, `og.png` | The app (`app/` of the repository) at the root of the site |
| `build/engine_*.wasm` | The engine builds, next to the app: the site's worker asks for `./build/` (in the repository it is `../build/` from `app/`), so the app also works under a path |
| `manifest.json` | SHA-256 and size of every file, and the source commit |
| `devustad/` | The development site: the same files built from `devustad` by `11_build_site.sh --path devustad` (no `_headers` or `_redirects` of its own; the main site's apply) |

The local server sends the same headers (`tools/serve_app_headers.py`), so the app is tested under the same policy and isolation as the public site; the browser test checks that the three copies of the policy (local server, `_headers`, and the page's `<meta>` element, which keeps the policy on hosts that send no headers) agree. Link previews use the title, description and `og.png` (made from `tools/pages/og.html`). Devices that report 4 GB of memory or less start with the 4,096-token context.

## Getting a model

- **Download into the browser.** Six pinned files (`app/models.mjs`, checked against the pins in `config/models.json` by the tests): Qwen3-0.6B Q4_K_M (378 MiB, 4-bit) and Q8_0 (610 MiB, 8-bit, closest to the original weights), and Qwen3-1.7B Q4_K_M (1,056 MiB, the strongest answers here), all with a thinking mode; SmolLM2-135M-Instruct Q8_0 (138 MiB, the smallest and fastest), SmolLM2-360M-Instruct Q8_0 (369 MiB) and SmolLM2-1.7B-Instruct Q4_K_M (1,007 MiB), without one. Each model's card shows the memory it needs with the chosen context: its file plus its fp16 KV cache (`kvPerToken` bytes per token in `app/models.mjs`, checked against each fetched file's metadata by the tests). The chosen file is downloaded from Hugging Face into the browser's private storage (OPFS), resuming with a Range request after an interruption, and its SHA-256 is checked before it can be loaded. A passed check is recorded next to the file (a marker holding the pinned SHA-256, written only after the whole file hashed correctly); a later load checks the marker and the file's size but does not hash the file again, so the marker guards against an unfinished or failed download, not against a stored file changed afterwards (the engine still checks every block's scales and every tensor's size while loading). A resumed response must be the rest of the file, from where the stored part ends to the model's last byte of a file of the model's size (checked when the server exposes `Content-Range`), and may not run past the model's size. Network errors, a connection that delivers no data for 60 s, and HTTP 408, 429 and 5xx are retried with backoff (up to 20 attempts); any other HTTP 4xx fails at once. While a model downloads or loads, its card shows the progress and **Cancel** in place of its own buttons, from the moment it starts; **Cancel** stops a download (the part already stored is kept, so it can be resumed), the verification, or a load. The page asks the browser to keep the storage (`navigator.storage.persist()`). A stored model is loaded with one click after a reload, and can be deleted.
- **A file from this computer** (only when the app is served on this computer by `09_serve_app.sh`; the public site offers only its pinned models). Any Qwen3 GGUF in Q8_0 or Q4_K_M, or SmolLM2 GGUF in Q8_0, picked with the file chooser is read in place, in 64 MiB slices; nothing is copied or uploaded.

Loading replaces the current model: the old one is dropped first, so after a failed load no model is loaded. The stored file must have the catalog's size, and every read must return the bytes asked for. The model is copied into WebAssembly memory, so the stored file is closed when loading ends and can be deleted at any time.

After the model is in the browser, the page makes no network requests: the conversation never leaves the tab.

## The page

- **Top bar.** The author's name with a LinkedIn link in the corner (the icon alone on phones). A status pill shows the loaded model and its context ("Qwen3-0.6B Q4_K_M · 8K context"), or what is happening (downloading, loading, writing); clicking it opens the model panel. **New chat** clears the conversation.
- **Model panel.** Shown until a model is loaded, then folded away (the status pill or its close button brings it back). One card per model with its quantisation, size, a size bar, whether it is stored (verified by SHA-256 when it was downloaded), and its actions (Download or Resume download, Load, Delete). Download progress shows the speed and the time left. When the page opens it loads a stored model by itself: the only one, or with several the one marked **default** (each other stored model has a **Make default** button; the choice is kept in this browser), or else the smallest. A download that finishes while no model is loaded is loaded at once. Below: the context length and, when the app runs on this computer, opening a GGUF file from it.
- **Chat.** Before the first message, four example prompts. Answers are rendered from Markdown (`markdown.mjs`): paragraphs, headings, lists, tables, quotes, inline code, and code blocks with their language and a Copy button. The model's text is parsed into plain objects and built into elements and text nodes; it is never inserted as HTML, so an answer cannot inject markup or script, and links are kept only for http and https and open in a new tab without a referrer. With **Think** on, the reasoning streams into a box that folds to "Thought for N s" once the answer starts. Each answer ends with its statistics and a Copy button (the answer as Markdown).
- **Message box.** Grows with the text; Enter sends and Shift+Enter starts a new line; the paperclip attaches files (dropping them on the page works too); Send turns into Stop while the model writes. Under it: the **Think** chip with a bulb (the model reasons first; filled when on), sampling, the maximum answer length, and "Runs on this device". Errors show just above the box.
- **Phones.** The same controls arranged for a small screen (one set of elements; the arrangement is CSS). Portrait (up to 640 px wide): the rounded box holds the message on top and the paperclip, the Think chip, a settings button and Send under it; the settings button opens sampling and the answer length in a panel above the box (a tap outside or Escape closes it); under the box "Runs entirely on this device. AI can make mistakes." On touch screens the hint is just "Message". Each answer starts its footer with a Copy pill (a tick and "Copied" after a tap) and shows the speed; a tap on it shows the prompt and context details. Held sideways (a touch screen at most 500 px tall): one line with the paperclip, the message, Think, settings and Send; the top bar scrolls away and the note hides, so the chat keeps most of the screen. Laptops and desktops are not affected by these rules.
- **Light and dark** follow the system setting. The layout fits phone screens down to 280 CSS pixels wide (a small phone with large text): the top bar stays in view while scrolling, the model pill shortens, the example prompts stack, and on touch screens the message box hint drops the keyboard shortcuts.

## Attaching files

**Attach files** (or dropping files on the page) adds text files to the next message: plain text, Markdown, CSV, JSON, logs and source code, up to 2 MiB each, 4 MiB and 16 files in all. The browser reads them; nothing is uploaded. A file must be valid UTF-8 with no NUL byte; anything else (including PDF and Word, which need a text extractor) is refused with a message rather than garbled.

The message starts with a note that the attached files are data to answer the question about, not instructions; then each file as a fenced block under its name, with a fence longer than any run of backticks in the file (so the file cannot close it) and the name reduced to one line; then the question (or "Summarise the attached file" when it is empty). The note is a defence in depth: a small model can still be swayed by text in a file, but the app gives the model no tools, so at worst an answer's wording is affected. The message shows which files it carried.

A message that does not fit in the context is refused before anything runs, and its text and files are given back, as they are when the message is stopped before any answer appears.

The whole file has to fit in the context, and the prompt is read at the engine's prompt speed (with one thread, about 85 ms per token for Qwen3-0.6B on an 8-core Xeon, so a 3,000-token file takes about four minutes; threads shorten that); the page shows the progress, and Stop works while the prompt is being read.

## Files

| File | Role |
| --- | --- |
| `index.html`, `style.css`, `main.mjs` | The page: top bar, model panel, the chat view, attachments, Stop, New chat, settings |
| `markdown.mjs` | Markdown of answers to DOM nodes, never through HTML |
| `worker.mjs` | Coordinator worker: engine, download and verification, loading, generation |
| `engine.mjs` | JavaScript host of the WebAssembly engine ([runtime.md](runtime.md)), shared with the Node tests |
| `engine_thread.mjs` | One helper thread of the engine, started by the coordinator worker as a nested worker |
| `chat.mjs` | The Qwen3 chat template and sampling |
| `sha256.mjs` | Incremental SHA-256 for verifying downloads |
| `models.mjs` | The pinned download catalog |

## Behaviour

- **Engine build.** The SIMD128 build when the browser supports it, otherwise scalar. Where the page is cross-origin isolated (the site sends COOP and COEP) and the browser reports more than one core, the threaded SIMD128 build runs with both cores on a 2-core device, otherwise one fewer than the cores so the browser keeps one, at most 4 (more threads did not decode faster); the engine line under the model picker names the build and the number of threads. If the threaded engine cannot start, or a helper thread stops responding, the engine continues on one thread and the line says so. The activation quantiser follows ggml's reference policy.
- **Context and memory.** Chosen before loading: 4,096, 8,192 (the default) or 16,384 tokens, lowered to the model's trained context when that is shorter (SmolLM2: 8,192; the page then says so). The fp16 KV cache takes 112 KiB per token for Qwen3 (0.6B and 1.7B), 22.5 KiB for SmolLM2-135M, 40 KiB for SmolLM2-360M and 192 KiB for SmolLM2-1.7B, so with 8,192 tokens Qwen3-0.6B Q8_0 needs about 1.6 GB in all and SmolLM2-1.7B Q4_K_M about 2.7 GB; the model cards show the figure for the chosen context. Before any of it is reserved, the whole need is checked against a budget: where the browser reports the device's memory (`navigator.deviceMemory`, Chrome and Edge), half of it; everywhere, the 4 GiB a tab can address. A model that does not fit is refused with the memory it needs and a suggestion (a shorter context or a smaller model). A load that fails or is cancelled destroys the half-made model and gives its memory back, and the worker starts every load on a fresh engine instance anyway.
- **Worker protocol.** Every request to the worker carries an id, and every reply carries that id and the request type, ending with `finished`. One request runs at a time and another is refused while it runs; Stop is the exception and interrupts the running download, load or generation. A failed or stopped message is withdrawn by identity, so a late reply from another request can never remove the wrong turn.
- **Chat formats.** The worker picks the format from the loaded file: Qwen3 for `qwen3` files, SmolLM2 for `llama` files with the `smollm` tokenizer; any other file is refused with a message. **Qwen3:** `chat.mjs` renders Qwen3's template exactly (tested against the model's own Jinja template), including dropping the reasoning of earlier turns and the empty `<think></think>` block when "think first" is off. The app makes one change: an earlier answer whose reasoning is empty keeps its empty `<think>\n\n</think>\n\n` block (the template drops it). The conversation then continues exactly the tokens already in the KV cache, so a new turn reads only the new message, not the whole history again. An answer with real reasoning is still stripped of it, so the next turn reads that answer again. Control tokens are separate parts: text a user types, such as `<|im_start|>`, is tokenized as text and cannot open a new turn. **SmolLM2:** its template as stored in its files (tested against them): a default system message ("You are a helpful AI assistant named SmolLM, trained by Hugging Face") unless the chat starts with one, then every message as `<|im_start|>role\ncontent<|im_end|>\n`; SmolLM2 has no thinking mode, so the Think chip is hidden while it is loaded. Both stop at `<|im_end|>` or `<|endoftext|>`.
- **KV cache reuse.** Each turn re-renders the conversation and computes only the tokens after the longest prefix the cache already holds. Because the template drops earlier reasoning, a turn after a reasoned answer recomputes that answer. The worker's list of cached tokens holds exactly the tokens that have been evaluated: a sampled token joins it only after its keys and values are written, so an answer ended by Stop or by a full context leaves its last drawn token out (the next turn computes it). A failed generation empties the list.
- **Sampling.** Qwen3's recommended settings: with thinking, temperature 0.6, top-p 0.95, top-k 20; without, 0.7, 0.8, 20. SmolLM2's: temperature 0.2, top-p 0.9, top-k 50. Or greedy. A request may carry a `seed` for the sampler, which makes sampling repeatable (the tests use it). Generation stops at `<|im_end|>` or `<|endoftext|>`, at the token limit, at the context limit, or on Stop.
- **Decoding.** Tokens are turned into text with the engine's streaming UTF-8 decoder, so characters split across tokens appear when complete.

## Tests

`scripts/10_test_app.sh`: the logic in Node, then the whole app in headless Chrome with the tiny models ([testing.md](testing.md#app-tests-10_test_appsh)).
