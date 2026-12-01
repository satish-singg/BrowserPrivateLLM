#!/usr/bin/env python3
"""Offline tests of tools/reference/fetch_models.py against local HTTP servers.

  * an interrupted download resumes with Range, verifies, and a second run skips it
  * a wrong pin is reported with the actual hash and the bytes are quarantined
  * a server that always truncates after 64 KiB (the 3 MiB file would need 49 responses), one that
    ignores Range, and one that sends a wrong Content-Range
    all end in a clear failure after a bounded number of attempts
  * the bearer token reaches the endpoint but not a cross-origin redirect target
  * a verified file modified afterwards (same size) is detected, quarantined and downloaded again
  * the manifest is rebuilt completely even when every file was already verified
"""
import hashlib, http.server, json, os, shutil, subprocess, sys, tempfile, threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.urandom(3 * 1024 * 1024 + 123)
GOOD = hashlib.sha256(DATA).hexdigest()


class Behaviour:
    mode = "ok"          # ok | cut_twice | always_cut | ignore_range | bad_range | redirect
    cuts_left = 0
    redirect_to = None
    auth_seen = {}        # port -> list of Authorization headers seen


def make_handler(port_key):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            B.auth_seen.setdefault(port_key, []).append(self.headers.get("Authorization"))
            if B.mode == "redirect" and port_key == "a":
                self.send_response(302)
                self.send_header("Location", B.redirect_to + self.path)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            start = int(rng.split("=")[1].split("-")[0]) if rng else 0
            if B.mode == "ignore_range":
                start, rng = 0, None
            body = DATA[start:]
            self.send_response(206 if rng else 200)
            if rng:
                cr_start = start + 1 if B.mode == "bad_range" else start
                self.send_header("Content-Range", f"bytes {cr_start}-{len(DATA) - 1}/{len(DATA)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            cut = B.mode in ("always_cut", "ignore_range", "bad_range") or (B.mode == "cut_twice" and B.cuts_left > 0)
            if cut:
                B.cuts_left -= 1
                self.wfile.write(body[: (64 << 10) if B.mode == "always_cut" else (1 << 20)])
                self.wfile.flush()
                self.connection.shutdown(2)
                return
            self.wfile.write(body)
    return H


class QuietServer(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):   # the client hanging up on a cut response is expected
        pass


B = Behaviour()
srv_a = QuietServer(("127.0.0.1", 0), make_handler("a"))
srv_b = QuietServer(("127.0.0.1", 0), make_handler("b"))
for s in (srv_a, srv_b):
    threading.Thread(target=s.serve_forever, daemon=True).start()
failures = 0


def check(ok, label):
    global failures
    print(("PASS  " if ok else "FAIL  ") + label)
    failures += 0 if ok else 1


def run(root, *args, token=None):
    env = dict(os.environ, HF_ENDPOINT=f"http://127.0.0.1:{srv_a.server_port}", no_proxy="127.0.0.1", NO_PROXY="127.0.0.1", BPL_FETCH_BACKOFF="0")
    if token:
        env["HF_TOKEN"] = token
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools/reference/fetch_models.py"), root, *args],
                          env=env, capture_output=True, text=True, timeout=120)


def fresh_root(pin=GOOD, kind="sha256"):
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "config"))
    cfg = {"hf_endpoint": "http://unused", "models": [
        {"id": "m", "enabled": True, "licence": "x", "provenance": "test",
         "files": [{"repo": "o/r", "revision": "0" * 40, "path": "w.bin", "size": len(DATA), kind: pin}]}]}
    json.dump(cfg, open(os.path.join(tmp, "config/models.json"), "w"))
    return tmp


roots = []
try:
    root = fresh_root(); roots.append(root)
    B.mode, B.cuts_left = "cut_twice", 2
    r = run(root)
    check(r.returncode == 0 and open(os.path.join(root, "models/m/w.bin"), "rb").read() == DATA and "resuming" in r.stdout,
          "interrupted download resumed with Range and verified")
    B.mode = "ok"
    r = run(root)
    check(r.returncode == 0 and "already downloaded and verified" in r.stdout and "All selected" in r.stdout,
          "second run skips the verified file and says all work is finished")
    os.remove(os.path.join(root, "models/m/manifest.json"))
    r = run(root)
    man = json.load(open(os.path.join(root, "models/m/manifest.json")))
    check(r.returncode == 0 and man["files"]["w.bin"]["sha256"] == GOOD and man["files"]["w.bin"]["served_by"] == "127.0.0.1",
          "manifest rebuilt with source, serving host and hash when every file was already verified")

    p = os.path.join(root, "models/m/w.bin")
    with open(p, "r+b") as f:
        f.seek(1000); b = f.read(1); f.seek(1000); f.write(bytes([b[0] ^ 1]))
    r = run(root)
    check(r.returncode == 0 and "changed since it was verified" in r.stdout and "MISMATCH" in r.stdout
          and open(p, "rb").read() == DATA and os.path.exists(p + ".bad"),
          "a verified file modified later (same size) is detected, quarantined and downloaded again")

    root = fresh_root("0" * 64); roots.append(root)
    r = run(root)
    check(r.returncode != 0 and "MISMATCH" in r.stdout and GOOD in r.stdout and os.path.exists(os.path.join(root, "models/m/w.bin.bad"))
          and not os.path.exists(os.path.join(root, "models/m/w.bin")),
          "wrong pin is reported with the actual hash and the bytes are quarantined")

    # a file kept in git itself (not Git LFS) is pinned by its git object id
    GIT_OID = hashlib.sha1(f"blob {len(DATA)}\0".encode() + DATA).hexdigest()
    root = fresh_root(GIT_OID, "git_oid"); roots.append(root)
    B.mode = "ok"
    r = run(root)
    r2 = run(root)
    man = json.load(open(os.path.join(root, "models/m/manifest.json")))
    check(r.returncode == 0 and f"verified git_oid {GIT_OID}" in r.stdout and "already downloaded and verified" in r2.stdout
          and man["files"]["w.bin"]["git_oid"] == GIT_OID, "a file pinned by its git object id is verified and then skipped")
    root = fresh_root("1" * 40, "git_oid"); roots.append(root)
    r = run(root)
    check(r.returncode != 0 and "MISMATCH" in r.stdout and GIT_OID in r.stdout, "a wrong git object id pin is reported with the actual one")

    for mode, label in [("always_cut", "a server that truncates every response"), ("ignore_range", "a server that ignores Range"),
                        ("bad_range", "a server that sends a wrong Content-Range")]:
        root = fresh_root(); roots.append(root)
        B.mode = mode
        r = run(root)
        check(r.returncode != 0 and "giving up" in r.stdout + r.stderr, f"{label} ends in a clear failure after a bounded number of attempts")

    root = fresh_root(); roots.append(root)
    B.mode, B.redirect_to, B.auth_seen = "redirect", f"http://127.0.0.1:{srv_b.server_port}", {}
    r = run(root, token="secret-token")
    check(r.returncode == 0 and B.auth_seen.get("a") == ["Bearer secret-token"] and B.auth_seen.get("b") == [None],
          f"token sent to the endpoint and stripped from the cross-origin redirect (endpoint saw {B.auth_seen.get('a')}, target saw {B.auth_seen.get('b')})")
    man = json.load(open(os.path.join(root, "models/m/manifest.json")))
    check(man["files"]["w.bin"]["redirects"] == 1, "manifest records the redirect")
finally:
    for t in roots:
        shutil.rmtree(t, ignore_errors=True)
    srv_a.shutdown(); srv_b.shutdown()

if failures:
    print(f"test_fetch_models: {failures} check(s) FAILED")
    sys.exit(1)
print("test_fetch_models: all checks passed")
