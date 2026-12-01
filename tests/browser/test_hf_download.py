#!/usr/bin/env python3
"""The real downloads from Hugging Face, under the app's own Content-Security-Policy (needs the internet).

The app is served by tools/serve_app.py with exactly the public site's headers, and every check runs in
the app's page:
  1. for every model in app/models.mjs: a ranged request for the first and the last 64 KiB of the pinned
     URL, following Hugging Face's redirects as the app does; each must answer 206 with the file's size in
     Content-Range, the file must start with "GGUF", and no request may be blocked by the policy. The hosts
     of every redirect are printed, so the policy can be compared with them;
  2. the smallest model downloaded in full through the app itself (the Download button): stored,
     verified by SHA-256 against the pin, loaded at once, and one greedy answer generated;
  3. no Content-Security-Policy violation and no page error anywhere.

  test_hf_download.py ROOT CHROME            CHROME: a Chrome or Chromium binary, or "bundled"
"""
import os
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT, CHROME = sys.argv[1], sys.argv[2]
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "serve_app.py"), ROOT, str(port)])
failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        failures.append(what)


PROBE = r"""async (m) => {
  const part = async (range) => {
    const r = await fetch(m.url, { headers: { Range: range } });
    const b = new Uint8Array(await r.arrayBuffer());
    return { status: r.status, range: r.headers.get('Content-Range'), url: r.url, n: b.length, head: Array.from(b.slice(0, 4)) };
  };
  try { return { first: await part('bytes=0-65535'), last: await part(`bytes=${m.size - 65536}-${m.size - 1}`) }; }
  catch (e) { return { error: String(e) }; }
}"""

try:
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
        except OSError:
            time.sleep(0.1)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True) if CHROME == "bundled" else p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_context().new_page()
        csp, errors, hops = [], [], {}
        page.on("console", lambda m: (csp if "Content Security Policy" in m.text else errors).append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))

        def on_request(r):
            first = r
            while first.redirected_from:
                first = first.redirected_from
            hops.setdefault(first.url, [])
            if urlparse(r.url).hostname not in hops[first.url]:
                hops[first.url].append(urlparse(r.url).hostname)
        page.on("request", on_request)
        page.goto(f"http://127.0.0.1:{port}/app/")
        page.wait_for_function("() => document.getElementById('engineInfo').textContent.includes('Engine:')", timeout=60000)
        check(page.evaluate("self.crossOriginIsolated"), f"the page is cross-origin isolated; {page.text_content('#engineInfo')}")
        models = page.evaluate("async () => (await import('./models.mjs')).MODELS.map(({ id, url, size, sha256, family, quant }) => ({ id, url, size, sha256, family, quant }))")

        # 1. every pinned file: the redirect chain is allowed, the bytes are the file's
        for m in models:
            r = page.evaluate(PROBE, m)
            if "error" in r:
                check(False, f"{m['id']}: the ranged requests failed: {r['error']}")
                continue
            f, l = r["first"], r["last"]
            ok = (f["status"] == 206 and l["status"] == 206 and f["n"] == 65536 and l["n"] == 65536 and f["head"] == [71, 71, 85, 70]
                  and f["range"] == f"bytes 0-65535/{m['size']}" and l["range"] == f"bytes {m['size'] - 65536}-{m['size'] - 1}/{m['size']}")
            check(ok, f"{m['id']}: first and last 64 KiB through {' -> '.join(hops.get(m['url'], ['?']))} "
                      f"(206, Content-Range of {m['size']} bytes, starts with GGUF): {f['status']} {f['range']}, {l['status']} {l['range']}")

        # 2. the smallest model downloaded, verified and run by the app itself
        small = min(models, key=lambda m: m["size"])
        card = page.locator("#storedRow .card").filter(has_text=small["family"]).filter(has_text=small["quant"])
        name = card.locator(".name").text_content()
        t0 = time.time()
        card.locator("button", has_text="Download").click()
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('memory in this browser')", timeout=1800000)
        secs = time.time() - t0
        check(True, f"{name} ({small['size'] / 2 ** 20:.0f} MiB) downloaded, verified by SHA-256 and loaded in {secs:.0f} s "
                    f"({small['size'] / 2 ** 20 / secs:.1f} MiB/s): {page.text_content('#modelInfo')}")
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "24")
        page.fill("#input", "What is the capital of France?")
        page.click("#send")
        page.wait_for_function("() => [...document.querySelectorAll('#chat .assistant .stats')].some((e) => e.textContent.includes('tokens/s'))", timeout=300000)
        answer = page.locator("#chat .assistant .answer").last.text_content()
        stats = page.locator("#chat .assistant .stats").last.text_content()
        check("tokens/s" in stats and len(answer.strip()) > 0, f"an answer from the downloaded model ({page.text_content('#engineInfo')}): {answer.strip()[:120]!r} [{stats}]")

        # 3. nothing blocked, nothing broken
        check(not csp, f"no request blocked by the Content-Security-Policy ({csp})")
        check(not errors, f"no page or console errors ({errors})")
        browser.close()
finally:
    server.terminate()

if failures:
    print(f"test_hf_download: {len(failures)} check(s) failed")
    sys.exit(1)
print("test_hf_download: all checks passed")
