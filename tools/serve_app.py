#!/usr/bin/env python3
"""Serve the browser app on this computer only: app/ and build/*.wasm under the project root, nothing else.

  serve_app.py ROOT PORT
"""
import http.server
import os
import sys

ROOT, PORT = os.path.abspath(sys.argv[1]), int(sys.argv[2])


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html"}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def allowed(self):
        p = self.path.split("?", 1)[0]
        return p in ("/", "/app", "/app/") or (p.startswith("/app/") and ".." not in p) or \
            (p.startswith("/build/") and p.endswith(".wasm") and p.count("/") == 2)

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
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
