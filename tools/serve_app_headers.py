"""Response headers of the local server (serve_app.py), the same as the public site's (tools/pages/_headers):
the Content-Security-Policy (scripts and WebAssembly only from this server; connections only to this server
and Hugging Face), cross-origin isolation (COOP and COEP, which WebAssembly threads require), nosniff, no
referrer, and no camera, microphone or location. The browser test serves its own responses with these too."""
CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co",
    "worker-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
])

HEADERS = {
    "Content-Security-Policy": CSP,
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
