# Privacy

The claim the app makes, in these words: **after the model is downloaded, prompts, answers and documents are processed on this device and the app sends them nowhere.** The app shows which browser protections are active, so the claim can be checked rather than trusted.

## What is enforced, and where

| Layer | What it does | Limit |
| --- | --- | --- |
| CSP `connect-src` | Restricts fetch, XHR, WebSocket, EventSource and beacons to the app's own origin and the model host | Fixed when each document or worker loads; does not cover DNS prefetch, preconnect or WebRTC, so the app adds `default-src 'self'` and uses no WebRTC |
| `Connection-Allowlist` | Network-level allowlist for every outbound connection of a context | Shipped in one browser engine so far; a response header, fixed at load; needs `redirects=allow` because model hosts redirect to storage URLs |
| Service worker | Answers or refuses every request in its scope; after the model is stored it refuses all network requests until the user turns "offline mode" off | Sees only requests in its scope |
| Network ledger | Counts and lists the requests observed by the service worker and by a `PerformanceObserver` in every context (each worker runs its own and relays entries) | An observation of what these mechanisms see, not a universal audit |

Headers are served on the document and on every worker and service-worker script, because each context follows its own response headers. One service worker does everything (COOP/COEP on hosts that cannot set headers, the offline switch, request counting), because a scope has only one. On such hosts CSP and `Connection-Allowlist` cannot be set either, and the app says so.

**Ledger details.** Each entry records time, context, method, URL with query string removed, status and size. A request seen by both the service worker and a `PerformanceObserver` is counted once (matched by URL and start time). Counters are shown per context and in total, and the ledger can be exported as JSON; it is never uploaded.

## Model downloads

Model files are fetched from the pinned URL, may be redirected to a storage host, and are hashed with an incremental SHA-256 as each chunk is written to OPFS (`SubtleCrypto.digest` cannot stream). The hash of the final bytes is compared with the pinned hash before first use, so it does not matter which host served them. The ledger shows the redirect target host.

## Stored data

Chats, document indexes and KV snapshots live in OPFS and IndexedDB on the device. With history encryption on:

- **Key.** PBKDF2-HMAC-SHA-256 from the user's passphrase, a random 16-byte salt stored with the vault, and a versioned iteration count (600,000 in version 1). The derived AES-GCM-256 key is a non-extractable `CryptoKey` held in memory only and dropped on lock or tab close; the passphrase is never stored.
- **Records.** AES-GCM with a fresh random 96-bit nonce per record; the additional authenticated data is the vault version, record type and record id, so a record cannot be swapped for another.
- **KV snapshots.** Each snapshot has a manifest: engine version, model SHA-256, runtime configuration, tokenizer hash, token positions and cache precision. A snapshot is used only if every field matches. With encryption on, snapshots are encrypted like other records or not saved.
- **Deletion.** Deleting a chat or index removes its records; "delete everything" clears OPFS and IndexedDB for the origin.

## Documents and prompt injection

- **Parsing boundary.** PDFs are parsed by PDF.js in a dedicated worker with scripting disabled, no network access (the worker's CSP has no `connect-src`) and text extraction only; .txt, .md and code are read as text. Nothing in a document is executed or rendered as HTML.
- **Injected instructions.** Retrieved text is data, not instructions. It is placed in the prompt in a clearly delimited block with its source and page, the answer cites the chunks it used, and the model's output never triggers an action: the app has no tools that act on the user's behalf, so a document that says "ignore previous instructions" can at worst affect the wording of an answer, which the citations let the user check.
