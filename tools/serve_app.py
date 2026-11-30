#!/usr/bin/env python3
"""Serve the browser app on this computer only: app/ and build/*.wasm under the project root, nothing else.
Every response carries a Content-Security-Policy: scripts and WebAssembly only from this server, and network
connections only to this server and Hugging Face (the model download), so a page or worker cannot send
anything anywhere else.

  serve_app.py ROOT PORT
"""
import http.server
import os
import sys

ROOT, PORT = os.path.abspath(sys.argv[1]), int(sys.argv[2])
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


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html",
                      ".css": "text/css"}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def allowed(self):
        # decided on the file the request resolves to (after URL decoding and normalisation), not on the
        # text of the URL: a file inside app/, or a .wasm file directly in build/
        p = self.path.split("?", 1)[0].split("#", 1)[0]
        if p in ("/", "/app", "/app/"):
            return True
        real = os.path.realpath(self.translate_path(self.path))
        app, build = os.path.realpath(os.path.join(ROOT, "app")), os.path.realpath(os.path.join(ROOT, "build"))
        return (real.startswith(app + os.sep) and os.path.isfile(real)) or \
            (os.path.dirname(real) == build and real.endswith(".wasm") and os.path.isfile(real))

    def do_GET(self):
        if self.path in ("/", "/app"):
            self.send_response(302); self.send_header("Location", "/app/"); self.end_headers(); return
        if not self.allowed():
            self.send_error(404); return
        super().do_GET()

    def do_HEAD(self):
        if not self.allowed():
            self.send_error(404); return
        super().do_HEAD()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
