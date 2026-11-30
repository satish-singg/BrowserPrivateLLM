# Privacy

The claim the app makes, in these words: **after the model is downloaded, prompts, answers and documents are processed on this device and the app sends them nowhere.** The app shows which browser protections are active, so the claim can be checked rather than trusted. What it can show is limited to what the app controls and observes: no application requests observed in the tested offline configuration, not a device-wide audit.

## Status

The app today: everything runs in the tab; the model download goes only to the pinned Hugging Face URL and is verified by SHA-256; attached text files are read in the browser; the local server (`tools/serve_app.py`) sends a Content-Security-Policy on every response that limits connections to the app's own server and Hugging Face ([app.md](app.md#running-it)), checked by the browser test. On the public GitHub Pages site the page carries the same policy in a `<meta>` element; the worker, whose policy can only come from headers, runs without one there ([app.md](app.md#the-public-site)). Chats are kept in memory only and are gone when the tab closes.

Planned and described below as the design: `Connection-Allowlist`, the service worker with the offline switch, the network ledger, stored and encrypted chat history, KV snapshots, and PDF parsing with retrieval.

## What is enforced, and where

| Layer | What it does | Limit |
| --- | --- | --- |
| CSP `connect-src` | Restricts fetch, XHR, WebSocket, EventSource and beacons to the app's own origin and the model host | Fixed when each document or worker loads; does not cover DNS prefetch, preconnect or WebRTC, so the app adds `default-src 'self'` and uses no WebRTC |
| `Connection-Allowlist` | Network-level allowlist for every outbound connection of a context | Shipped in one browser engine so far; a response header, fixed at load; needs `redirects=allow` because model hosts redirect to storage URLs |
| Service worker | Answers or refuses every request in its scope; after the model is stored it refuses all network requests until the user turns "offline mode" off | Sees only requests in its scope |
| Network ledger | Counts and lists the requests observed by the service worker and by a `PerformanceObserver` in every context (each worker runs its own and relays entries) | An observation of what these mechanisms see, not a universal audit |

Headers are served on the document and on every worker and service-worker script, because each context follows its own response headers. One service worker does everything (COOP/COEP on hosts that cannot set headers, the offline switch, request counting), because a scope has only one. On such hosts CSP and `Connection-Allowlist` cannot be set either, and the app says so.

**Ledger details.** Each entry records a request id, initiating context, resource destination, method, URL with query string removed, final URL, redirect count, bytes transferred, whether the service worker intercepted it and what it decided (answered, refused, passed through), and the time. Times are converted to one clock before entries from different contexts are compared: `performance.timeOrigin + entry.startTime`, because each document, worker and service worker has its own time origin. A request seen by both the service worker and a `PerformanceObserver` is merged only when its request id matches, or when URL and absolute start time match within 50 ms; intercepted and merely observed activity are shown in separate columns. Counters are shown per context and in total, and the ledger can be exported as JSON; it is never uploaded.

## Model downloads

Model files are fetched from the pinned URL, may be redirected to a storage host, and are hashed with an incremental SHA-256 as each chunk is written to OPFS (`SubtleCrypto.digest` cannot stream). The hash of the final bytes is compared with the pinned hash before first use, so it does not matter which host served them. The ledger shows the redirect target host.

## Stored data

Chats, document indexes and KV snapshots live in OPFS and IndexedDB on the device. That storage is not permanent: the user clearing site data, storage eviction under pressure, browser policy, quota exhaustion and private browsing can all remove it. The app calls `navigator.storage.persist()` and shows `navigator.storage.estimate()`, explains that persistence lowers but does not remove the risk, and re-downloads a missing model rather than failing. With history encryption on:

- **Key.** PBKDF2-HMAC-SHA-256 from the user's passphrase, a random 16-byte salt from `crypto.getRandomValues` generated when the vault is created and stored with it, and a versioned iteration count (600,000 in version 1). The derived AES-GCM-256 key is a non-extractable `CryptoKey` held in memory only and dropped on lock or tab close; neither the passphrase nor the key is ever written to OPFS, IndexedDB or local storage.
- **Records.** AES-GCM with a fresh random 96-bit nonce per record from `crypto.getRandomValues`, never a counter and never reused; at well under 2^32 records per key the random-nonce collision risk is negligible. The additional authenticated data is the vault version, record type and record id, so a record cannot be swapped for another.
- **Failures.** A record that fails authentication is reported as damaged and never shown or partly decrypted; a wrong passphrase is detected by a small check record encrypted at vault creation.
- **Recovery and rotation.** There is no recovery: a forgotten passphrase means the encrypted history is lost, and the app says so when encryption is turned on. Changing the passphrase derives a new key with a new salt and re-encrypts every record under the current vault version; raising the iteration count is a new vault version, applied on the next unlock.
- **KV snapshots.** Each snapshot has a manifest: engine version, model SHA-256, runtime configuration, tokenizer hash, token positions and cache precision. A snapshot is used only if every field matches. With encryption on, snapshots are encrypted like other records or not saved.
- **Deletion.** Deleting a chat or index removes its records; "delete everything" clears OPFS and IndexedDB for the origin.

## Documents and prompt injection

- **Parsing boundary.** PDFs are parsed by PDF.js in a dedicated worker with scripting disabled and text extraction only; .txt, .md and code are read as text. Nothing in a document is executed or rendered as HTML. The worker script is served with `Content-Security-Policy: default-src 'none'; connect-src 'none'` (with `connect-src` absent, CSP would fall back to `default-src`), and a test checks that fetch, XHR, WebSocket, EventSource and `sendBeacon` all fail from inside it.
- **Resource limits.** At most 100 MiB and 2,000 pages per file, 60 seconds of extraction per file (the worker is terminated after that), and the worker is restarted after any crash, with the file reported as unreadable. Password-protected PDFs are refused with a message (no password prompt), embedded images are skipped (no OCR), and malformed files are reported, never partly indexed.
- **Injected instructions.** Retrieved text is data, not instructions. It is placed in the prompt in a clearly delimited block with its source and page, the answer cites the chunks it used, and the model's output never triggers an action: the app has no tools that act on the user's behalf, so a document that says "ignore previous instructions" can at worst affect the wording of an answer, which the citations let the user check.
- **Security evaluation set.** A fixed set of documents and questions is part of the retrieval gate: documents containing injected instructions, attempts to extract text from documents other than the ones cited, unanswerable questions (the answer must say the documents do not contain it), and citation checks (every cited page must contain the quoted evidence).
