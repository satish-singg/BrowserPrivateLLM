#!/usr/bin/env python3
"""Download the model files listed in config/models.json into models/<id>/, resumably, and verify them.

Standard library only. Each file is fetched from <hf_endpoint>/<repo>/resolve/<revision>/<path> (a pinned
commit, never a branch), written to <file>.part with HTTP Range resumption, then checked against the
pinned size and SHA-256 before it is renamed into place. A verified file gets a <file>.verified stamp, so
later runs skip it without re-hashing. On a mismatch the bytes are kept as <file>.bad and the actual size
and hash are printed. models/<id>/manifest.json records the source URL, the host that served the bytes,
size, hash and time for every file.

Usage: fetch_models.py ROOT [--only ID[,ID...]] [--include-disabled]
Environment: HF_ENDPOINT overrides the endpoint in the config; HF_TOKEN, if set, is sent as a bearer token.
"""
import argparse, hashlib, json, os, sys, time, urllib.error, urllib.parse, urllib.request

CHUNK = 1 << 20


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def download(url, part, expected_size, token):
    """Append to `part` until it holds the whole file. Returns the host that served the final bytes."""
    attempt, served_by = 0, None
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if expected_size is not None and have == expected_size:
            return served_by
        if expected_size is not None and have > expected_size:
            print(f"    partial file is larger than expected ({have} > {expected_size}); starting again")
            os.remove(part)
            have = 0
        req = urllib.request.Request(url, headers={"User-Agent": "BrowserPrivateLLM-fetch/1"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                served_by = urllib.parse.urlsplit(r.geturl()).hostname
                if have and r.status != 206:
                    print("    server ignored the Range request; starting again from byte 0")
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                total = expected_size
                if total is None:
                    cl = r.headers.get("Content-Length")
                    total = have + int(cl) if cl else None
                t0, got, last = time.time(), 0, 0.0
                with open(part, mode) as f:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        now = time.time()
                        if now - last > 5:
                            last = now
                            done = have + got
                            rate = got / max(now - t0, 1e-6)
                            pct = f"{100 * done / total:5.1f}%" if total else "     "
                            print(f"    {pct} {human(done)} at {human(rate)}/s", flush=True)
            if expected_size is None:
                return served_by
            now_have = os.path.getsize(part)
            if now_have < expected_size:
                attempt = attempt + 1 if got == 0 else 0
                if attempt > 8:
                    raise SystemExit("    the server keeps closing the connection without sending data")
                print(f"    connection ended at {human(now_have)} of {human(expected_size)}; resuming")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416 and have:
                return served_by  # nothing left to send: the size check decides
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                raise SystemExit(f"    HTTP {e.code} for {url}: check the repo, revision and path in config/models.json")
            if "Tunnel connection failed" in str(e) or "Name or service not known" in str(e):
                raise SystemExit(f"    cannot reach {urllib.parse.urlsplit(url).hostname} from this machine ({e}). "
                                 "Run this script on a machine that can reach Hugging Face, then copy models/ here.")
            attempt += 1
            if attempt > 8:
                raise SystemExit(f"    giving up after {attempt - 1} retries: {e}")
            wait = min(60, 2 ** attempt)
            print(f"    network error ({e}); resuming in {wait} s (retry {attempt}/8)")
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="")
    ap.add_argument("--include-disabled", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.root, "config", "models.json")))
    endpoint = os.environ.get("HF_ENDPOINT", cfg["hf_endpoint"]).rstrip("/")
    token = os.environ.get("HF_TOKEN") or None
    only = {s for s in a.only.split(",") if s}
    known = {m["id"] for m in cfg["models"]}
    if only - known:
        raise SystemExit(f"unknown model id(s): {', '.join(sorted(only - known))}; known: {', '.join(sorted(known))}")
    chosen = [m for m in cfg["models"] if m["id"] in only] if only else \
             [m for m in cfg["models"] if m["enabled"] or a.include_disabled]
    fetched = failed = 0
    for m in chosen:
        mdir = os.path.join(a.root, "models", m["id"])
        os.makedirs(mdir, exist_ok=True)
        man_path = os.path.join(mdir, "manifest.json")
        manifest = json.load(open(man_path)) if os.path.exists(man_path) else {"id": m["id"], "files": {}}
        manifest.update({"licence": m["licence"], "provenance": m["provenance"]})
        for f in m["files"]:
            dest = os.path.join(mdir, f["path"])
            stamp = dest + ".verified"
            want = f.get("sha256")
            if os.path.exists(dest) and os.path.exists(stamp) and os.path.getsize(dest) == f["size"] and \
                    (want is None or open(stamp).read().strip() == want):
                print(f"[fetch] {m['id']}/{f['path']}: already downloaded and verified")
                continue
            url = f"{endpoint}/{f['repo']}/resolve/{f['revision']}/{urllib.parse.quote(f['path'])}"
            print(f"[fetch] {m['id']}/{f['path']}: {human(f['size'])} from {url}")
            part = dest + ".part"
            served_by = download(url, part, f["size"], token)
            size = os.path.getsize(part)
            print("    hashing ...", flush=True)
            got = sha256_file(part)
            if size != f["size"] or (want is not None and got != want):
                bad = dest + ".bad"
                os.replace(part, bad)
                print(f"    MISMATCH: expected size {f['size']} sha256 {want}\n"
                      f"              actual   size {size} sha256 {got}\n"
                      f"    bytes kept as {bad}; delete it and re-run, or correct config/models.json if the pin is wrong")
                failed += 1
                continue
            os.replace(part, dest)
            with open(stamp, "w") as s:
                s.write(got + "\n")
            if want is None:
                print(f"    sha256 {got} (no pin in config/models.json; size matched)")
            manifest["files"][f["path"]] = {"url": url, "served_by": served_by, "size": size, "sha256": got,
                                            "pinned_sha256": want, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            fetched += 1
            print(f"    verified sha256 {got}")
        with open(man_path, "w") as out:
            json.dump(manifest, out, indent=1)
    if failed:
        raise SystemExit(f"[fetch] {failed} file(s) failed verification")
    print(f"[fetch] {'Downloaded ' + str(fetched) + ' file(s); all' if fetched else 'All'} selected model files are present and verified.")


if __name__ == "__main__":
    main()
