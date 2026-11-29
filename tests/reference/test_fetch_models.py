#!/usr/bin/env python3
"""Offline test of tools/reference/fetch_models.py against a local Range-capable server that drops the
connection part-way: the download must resume, verify, skip on the next run, and report a bad pin."""
import hashlib, http.server, json, os, shutil, subprocess, sys, tempfile, threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.urandom(3 * 1024 * 1024 + 123)
CUT = {"left": 2}  # the first two responses stop after 1 MiB


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if CUT["left"] > 0:
            CUT["left"] -= 1
            self.wfile.write(body[: 1 << 20])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        self.wfile.write(body)


def run(root, *args):
    env = dict(os.environ, HF_ENDPOINT=f"http://127.0.0.1:{srv.server_port}", no_proxy="127.0.0.1", NO_PROXY="127.0.0.1")
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools/reference/fetch_models.py"), root, *args],
                          env=env, capture_output=True, text=True)


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
tmp = tempfile.mkdtemp()
try:
    os.makedirs(os.path.join(tmp, "config"))
    good = hashlib.sha256(DATA).hexdigest()
    cfg = {"hf_endpoint": "http://unused", "models": [
        {"id": "m", "enabled": True, "licence": "x", "provenance": "test",
         "files": [{"repo": "o/r", "revision": "0" * 40, "path": "w.bin", "size": len(DATA), "sha256": good}]},
        {"id": "bad", "enabled": False, "licence": "x", "provenance": "test",
         "files": [{"repo": "o/r", "revision": "0" * 40, "path": "w.bin", "size": len(DATA), "sha256": "0" * 64}]}]}
    json.dump(cfg, open(os.path.join(tmp, "config/models.json"), "w"))
    r = run(tmp)
    assert r.returncode == 0, r.stdout + r.stderr
    assert open(os.path.join(tmp, "models/m/w.bin"), "rb").read() == DATA
    assert "resuming" in r.stdout, r.stdout
    print("PASS  interrupted download resumed with Range and verified")
    r = run(tmp)
    assert r.returncode == 0 and "already downloaded and verified" in r.stdout and "All selected" in r.stdout, r.stdout
    print("PASS  second run skips the verified file and says all work is finished")
    r = run(tmp, "--only", "bad")
    assert r.returncode != 0 and "MISMATCH" in r.stdout and good in r.stdout, r.stdout
    assert os.path.exists(os.path.join(tmp, "models/bad/w.bin.bad")) and not os.path.exists(os.path.join(tmp, "models/bad/w.bin"))
    print("PASS  wrong pin is reported with the actual hash and the bytes are quarantined")
    man = json.load(open(os.path.join(tmp, "models/m/manifest.json")))
    assert man["files"]["w.bin"]["sha256"] == good and man["files"]["w.bin"]["served_by"] == "127.0.0.1"
    print("PASS  manifest records source, serving host and hash")
    print("test_fetch_models: all checks passed")
finally:
    shutil.rmtree(tmp)
    srv.shutdown()
