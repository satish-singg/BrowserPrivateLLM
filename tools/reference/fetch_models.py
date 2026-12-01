#!/usr/bin/env python3
"""Download the model files listed in config/models.json into models/<id>/, resumably, and verify them.

Standard library only. Each file is fetched from <hf_endpoint>/<repo>/resolve/<revision>/<path> (a pinned
commit, never a branch) into <file>.part with HTTP Range resumption, then checked against the pinned size
and SHA-256 before it is renamed into place. Every file in config/models.json has a pinned SHA-256.

Integrity
  * <file>.verified records the hash together with the file's size and modification time; a later run
    skips a file only if those still match, otherwise it is hashed again. scripts/02_build_reference.sh
    hashes every model file again before using it.
  * On a mismatch the bytes are kept as <file>.bad and the actual size and hash are printed.
  * models/<id>/manifest.json is rebuilt on every run from the verified files: source URL, the host that
    served the bytes, number of redirects, size, hash, time.
Network
  * Redirects must stay on HTTPS (plain HTTP only when the endpoint itself is plain HTTP, for local tests).
    HF_TOKEN, if set, is sent only to the endpoint's own origin: it is removed from any redirect that
    leaves that origin.
  * A 206 response must carry a Content-Range "bytes <have>-<size-1>/<size>" for the pinned size (no
    "*" total) and, if it sends Content-Length, a matching body length; anything else restarts the file. Truncated responses, ignored Range requests and bad
    Content-Range headers share a budget of 32 per file and run; network errors get 8 retries with
    backoff. Re-running the script resumes from the partial file.

Usage: fetch_models.py ROOT [--only ID[,ID...]] [--include-disabled]
Environment: HF_ENDPOINT overrides the endpoint in the config; HF_TOKEN is sent as a bearer token.
"""
import argparse, hashlib, json, os, re, time, urllib.error, urllib.parse, urllib.request

CHUNK = 1 << 20
INCOMPLETE_BUDGET = 32
NET_RETRIES = 8
BACKOFF = float(os.environ.get("BPL_FETCH_BACKOFF", "1"))   # 0 in the offline test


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


def git_blob_sha1(path):
    """The git object id of a file (SHA-1 of "blob <size>\\0" and its bytes): how Hugging Face identifies a
    file that is not stored with Git LFS, such as tokenizer.json."""
    h = hashlib.sha1(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def pin_of(f):
    """A file's pin in config/models.json: ("sha256", hex) for Git LFS files, ("git_oid", hex) for files
    kept in git itself. Both identify the exact bytes."""
    if f.get("sha256"):
        return "sha256", f["sha256"]
    if f.get("git_oid"):
        return "git_oid", f["git_oid"]
    return None, None


def digest(path, kind):
    return sha256_file(path) if kind == "sha256" else git_blob_sha1(path)


def origin(url):
    u = urllib.parse.urlsplit(url)
    return (u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80))


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to HTTPS (or plain HTTP when the endpoint is plain HTTP), drop the token
    whenever the redirect leaves the endpoint's origin, and count the hops."""

    def __init__(self, endpoint_origin):
        super().__init__()
        self.endpoint_origin = endpoint_origin
        self.hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        scheme = urllib.parse.urlsplit(new.full_url).scheme
        if scheme != "https" and not (scheme == "http" and self.endpoint_origin[0] == "http"):
            raise urllib.error.HTTPError(newurl, code, f"refusing redirect to non-HTTPS URL {newurl}", headers, fp)
        if origin(new.full_url) != self.endpoint_origin:
            for hdrs in (new.headers, new.unredirected_hdrs):
                for k in list(hdrs):
                    if k.lower() in ("authorization", "cookie"):
                        del hdrs[k]
        self.hops += 1
        return new


def parse_content_range(v):
    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", (v or "").strip())
    return (int(m.group(1)), int(m.group(2)), None if m.group(3) == "*" else int(m.group(3))) if m else None


def download(url, part, expected_size, token, endpoint_origin):
    """Fill `part` up to expected_size bytes. Returns (host that served the last bytes, redirects)."""
    incomplete = net_err = 0
    served_by, hops = None, 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == expected_size:
            return served_by, hops
        if have > expected_size:
            print(f"    partial file is larger than expected ({have} > {expected_size}); starting again")
            os.remove(part)
            continue
        if incomplete >= INCOMPLETE_BUDGET:
            raise SystemExit(f"    giving up: {incomplete} incomplete or inconsistent responses; re-run later to resume from {human(have)}")
        redirect = SafeRedirect(endpoint_origin)
        opener = urllib.request.build_opener(redirect)
        req = urllib.request.Request(url, headers={"User-Agent": "BrowserPrivateLLM-fetch/1"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with opener.open(req, timeout=60) as r:
                served_by, hops = urllib.parse.urlsplit(r.geturl()).hostname, redirect.hops
                mode = "wb"
                if have:
                    cr = parse_content_range(r.headers.get("Content-Range"))
                    if r.status != 206:
                        print("    server ignored the Range request; starting again from byte 0")
                        incomplete += 1
                        have = 0
                    elif cr is None or cr[0] != have or cr[1] != expected_size - 1 or cr[2] != expected_size or \
                            (r.headers.get("Content-Length") is not None and int(r.headers["Content-Length"]) != cr[1] - cr[0] + 1):
                        print(f"    bad Content-Range {r.headers.get('Content-Range')!r} for a resume at {have}; starting again")
                        incomplete += 1
                        os.remove(part)
                        continue
                    else:
                        mode = "ab"
                t0, got, last = time.time(), 0, 0.0
                with open(part, mode) as f:
                    while have + got < expected_size:
                        b = r.read(min(CHUNK, expected_size - have - got))
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        now = time.time()
                        if now - last > 5:
                            last = now
                            print(f"    {100 * (have + got) / expected_size:5.1f}% {human(have + got)} at {human(got / max(now - t0, 1e-6))}/s", flush=True)
            net_err = 0
            now_have = os.path.getsize(part)
            if now_have < expected_size:
                incomplete += 1
                print(f"    connection ended at {human(now_have)} of {human(expected_size)}; resuming ({incomplete}/{INCOMPLETE_BUDGET})")
                time.sleep(BACKOFF * min(30, 0.5 * incomplete))
        except urllib.error.HTTPError as e:
            if "non-HTTPS" in str(e.reason):
                raise SystemExit(f"    {e.reason}")
            if e.code == 416 and have:
                incomplete += 1
                print("    server answered 416 to a resume; starting again from byte 0")
                os.remove(part)
                continue
            if e.code in (401, 403, 404):
                raise SystemExit(f"    HTTP {e.code} for {url}: check the repo, revision and path in config/models.json")
            net_err += 1
            if net_err > NET_RETRIES:
                raise SystemExit(f"    giving up after {NET_RETRIES} retries: HTTP {e.code}")
            print(f"    HTTP {e.code}; retrying in {min(60, 2 ** net_err)} s ({net_err}/{NET_RETRIES})")
            time.sleep(BACKOFF * min(60, 2 ** net_err))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if "Tunnel connection failed" in str(e) or "Name or service not known" in str(e):
                raise SystemExit(f"    cannot reach {urllib.parse.urlsplit(url).hostname} from this machine ({e}). "
                                 "Run this script on a machine that can reach Hugging Face, then copy models/ here.")
            net_err += 1
            if net_err > NET_RETRIES:
                raise SystemExit(f"    giving up after {NET_RETRIES} retries: {e}")
            print(f"    network error ({e}); resuming in {min(60, 2 ** net_err)} s ({net_err}/{NET_RETRIES})")
            time.sleep(BACKOFF * min(60, 2 ** net_err))


def read_stamp(stamp):
    try:
        v = json.load(open(stamp))
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def write_stamp(stamp, path, kind, value, extra):
    st = os.stat(path)
    with open(stamp, "w") as s:
        json.dump({kind: value, "size": st.st_size, "mtime_ns": st.st_mtime_ns, **extra}, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="")
    ap.add_argument("--include-disabled", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.root, "config", "models.json")))
    endpoint = os.environ.get("HF_ENDPOINT", cfg["hf_endpoint"]).rstrip("/")
    ep_origin = origin(endpoint)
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
        manifest = {"id": m["id"], "licence": m["licence"], "provenance": m["provenance"], "files": {}}
        for f in m["files"]:
            kind, want = pin_of(f)
            if not want:
                raise SystemExit(f"{m['id']}/{f['path']}: no sha256 or git_oid pin in config/models.json")
            dest = os.path.join(mdir, f["path"])
            stamp = dest + ".verified"
            url = f"{endpoint}/{f['repo']}/resolve/{f['revision']}/{urllib.parse.quote(f['path'])}"
            info = read_stamp(stamp) if os.path.exists(dest) else None
            if info and info.get(kind) == want:
                st = os.stat(dest)
                if st.st_size == info.get("size") == f["size"] and st.st_mtime_ns == info.get("mtime_ns"):
                    print(f"[fetch] {m['id']}/{f['path']}: already downloaded and verified")
                else:
                    print(f"[fetch] {m['id']}/{f['path']}: changed since it was verified; hashing again", flush=True)
                    got = digest(dest, kind) if st.st_size == f["size"] else None
                    if got != want:
                        os.replace(dest, dest + ".bad")
                        os.remove(stamp)
                        print(f"    MISMATCH: the file no longer has the pinned hash (now {got}); moved to {dest}.bad, downloading again")
                        info = None
                    else:
                        write_stamp(stamp, dest, kind, got, {k: info.get(k) for k in ("served_by", "redirects", "fetched")})
                        info = read_stamp(stamp)
                if info:
                    manifest["files"][f["path"]] = {"url": url, "served_by": info.get("served_by"), "redirects": info.get("redirects"),
                                                    "size": f["size"], kind: want, "fetched": info.get("fetched")}
                    continue
            print(f"[fetch] {m['id']}/{f['path']}: {human(f['size'])} from {url}")
            part = dest + ".part"
            served_by, hops = download(url, part, f["size"], token, ep_origin)
            size = os.path.getsize(part)
            print("    hashing ...", flush=True)
            got = digest(part, kind)
            if size != f["size"] or got != want:
                bad = dest + ".bad"
                os.replace(part, bad)
                print(f"    MISMATCH: expected size {f['size']} {kind} {want}\n"
                      f"              actual   size {size} {kind} {got}\n"
                      f"    bytes kept as {bad}; delete it and re-run, or correct config/models.json if the pin is wrong")
                failed += 1
                continue
            os.replace(part, dest)
            when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            write_stamp(stamp, dest, kind, got, {"served_by": served_by, "redirects": hops, "fetched": when})
            manifest["files"][f["path"]] = {"url": url, "served_by": served_by, "redirects": hops, "size": size, kind: got, "fetched": when}
            fetched += 1
            print(f"    verified {kind} {got} (served by {served_by}, {hops} redirect(s))")
        with open(os.path.join(mdir, "manifest.json"), "w") as out:
            json.dump(manifest, out, indent=1)
    if failed:
        raise SystemExit(f"[fetch] {failed} file(s) failed verification")
    print(f"[fetch] {'Downloaded ' + str(fetched) + ' file(s); all' if fetched else 'All'} selected model files are present and verified.")


if __name__ == "__main__":
    main()
