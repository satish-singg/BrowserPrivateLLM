#!/usr/bin/env python3
"""End-to-end test of the browser app in headless Chrome (Playwright), with the tiny model:

  0. the server's Content-Security-Policy is on every response, and a connection to another site is blocked;
  1. download: the model catalog is replaced by the tiny model at a same-origin URL served by the test. The
     first request gets HTTP 404, which must fail at once with a clear message; the next is cut off after a
     third of the file, so the app must resume with a Range request; the stored file is then verified by
     SHA-256 and offered for loading;
  2. load from the browser's storage, chat two turns (the second reuses the KV cache), with thinking off
     and greedy sampling, and check that each turn ends with its statistics;
     attach a text file (it goes into the prompt); refused: a binary file, invalid UTF-8, more than 16
     files; a message too long for the context is refused and its text and file are given back; Stop while
     the prompt is being read withdraws the message and gives back its text and file, and the next message
     works (the worker's pause between steps is lengthened so Stop lands during the prompt); Stop while the
     answer is written leaves in the KV cache bookkeeping only evaluated tokens, and the next turn, reusing the
     cache, matches the same turn from an empty cache (seeded sampling);
  3. reload the page: the stored model is still there; delete it;
  4. a broken model file fails to load and leaves no model loaded; then the same model from a file the
     user picks loads, and a chat works; a tiny model of SmolLM2's layout (Llama architecture, smollm
     tokenizer) picked next hides the Think chip and chats two turns in SmolLM2's format, the second
     reusing the cache;
  5. no errors on the page or in the console (CSP violations included).

  test_app.py ROOT CHROME_EXECUTABLE        exit code 1 on failure
  test_app.py ROOT bundled                  the same with Playwright's own Chromium
"""
import hashlib
import os
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

ROOT, CHROME = sys.argv[1], sys.argv[2]
MODEL = os.path.join(ROOT, "reference", "tiny-qwen3", "tiny-qwen3.gguf")
data = open(MODEL, "rb").read()
sha = hashlib.sha256(data).hexdigest()
URL_PATH = "/models-test/tiny-qwen3.gguf"    # same origin, so the CSP allows it; the test serves it
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
URL = f"http://127.0.0.1:{port}{URL_PATH}"
CATALOG = f"""export const MODELS = [{{ id: 'tiny-qwen3', name: 'Tiny test model', licence: 'test', url: '{URL}',
  size: {len(data)}, sha256: '{sha}' }}];"""
WORKER = open(os.path.join(ROOT, "app", "worker.mjs"), encoding="utf-8").read()
SLOW_TICK = "const tick = () => new Promise((r) => setTimeout(r, 60));"
assert WORKER.count("const tick = () => new Promise((r) => setTimeout(r, 0));") == 1
# a response the test serves itself carries what tools/serve_app.py sends (a worker script needs the same
# embedder policy as its page, or the browser refuses to start it)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from serve_app_headers import HEADERS as _H
SERVER_HEADERS = {"Content-Type": "text/javascript", **_H}
WORKER_SLOW = WORKER.replace("const tick = () => new Promise((r) => setTimeout(r, 0));", SLOW_TICK)
server = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "serve_app.py"), ROOT, str(port)])
failures, served = [], []


# A worker of its own (the app's stays idle): load the stored model, answer and stop after a few tokens,
# then the next turn twice, once reusing the KV cache and once from an empty one (sampled with the same seed,
# so the draws match and any difference in the logits can change the answer).
KV_STOP_PROBE = r"""async () => {
  const w = new Worker(new URL('worker.mjs', location.href), { type: 'module' });
  let rid = 0;
  const run = (msg, onToken) => new Promise((resolve) => {
    const id = ++rid, out = { text: '', tokens: 0, stats: null, error: null };
    const h = (e) => {
      const m = e.data;
      if (m.rid !== id) return;
      if (m.type === 'token') { out.text += m.text; out.tokens++; if (onToken) onToken(out); }
      else if (m.type === 'done') out.stats = m.stats;
      else if (m.type === 'error') out.error = m.message;
      else if (m.type === 'finished') { w.removeEventListener('message', h); resolve(out); }
    };
    w.addEventListener('message', h);
    w.postMessage({ ...msg, rid: id });
  });
  const errors = [];
  errors.push((await run({ type: 'init' })).error);
  errors.push((await run({ type: 'load', from: 'opfs', id: 'tiny-qwen3', nCtx: 4096 })).error);
  const greedy = { temperature: 1.5, topK: 50, topP: 1, seed: 7 }, u1 = { role: 'user', content: 'Tell me a long story about a cat and a dog' };
  let sent = false;
  const a = await run({ type: 'generate', messages: [u1], thinking: false, sampling: greedy, maxTokens: 200 },
    (o) => { if (!sent && o.tokens >= 6) { sent = true; w.postMessage({ type: 'stop' }); } });
  const msgs = [u1, { role: 'assistant', content: a.text }, { role: 'user', content: 'Continue the story' }];
  const b1 = await run({ type: 'generate', messages: msgs, thinking: false, sampling: greedy, maxTokens: 48 });
  errors.push(a.error, b1.error, (await run({ type: 'reset' })).error);
  const b2 = await run({ type: 'generate', messages: msgs, thinking: false, sampling: greedy, maxTokens: 48 });
  errors.push(b2.error);
  w.terminate();
  return { errors, stopped: !!(a.stats && a.stats.stopped), aTokens: a.stats ? a.stats.tokens : -1, aCtx: a.stats ? a.stats.contextUsed : -1,
           prompt1: a.stats ? a.stats.promptTokens : -1, reused: b1.stats ? b1.stats.reused : -1, b1: b1.text, b2: b2.text };
}"""


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


held = []                       # requests left unanswered while hold is set (a download in progress)
hold = [False]


def serve_model(route, request):
    if hold[0]:
        held.append(route)
        return
    if not served:
        served.append("404")
        route.fulfill(status=404, body="not found")
        return
    rng = request.headers.get("range")
    if rng:
        start = int(rng.split("=")[1].split("-")[0])
        served.append(start)
        route.fulfill(status=206, body=data[start:], headers={"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}",
                                                               "Access-Control-Allow-Origin": "*"})
    else:
        served.append(0)
        route.fulfill(status=200, body=data[: len(data) // 3], headers={"Access-Control-Allow-Origin": "*"})   # cut short


def chat(page, text, turn):
    page.fill("#input", text)
    page.click("#send")
    page.wait_for_function(f"() => document.querySelectorAll('#chat .assistant .stats').length >= {turn} && "
                           f"document.querySelectorAll('#chat .assistant .stats')[{turn - 1}].textContent.includes('tokens/s')", timeout=60000)
    return page.locator("#chat .assistant .stats").nth(turn - 1).text_content()


try:
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
        except OSError:
            time.sleep(0.1)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True) if CHROME == "bundled" else p.chromium.launch(executable_path=CHROME, headless=True)
        ctx = browser.new_context()
        errors = []
        ctx.route("**/app/models.mjs", lambda r: r.fulfill(status=200, body=CATALOG, headers=SERVER_HEADERS))
        ctx.route(URL, serve_model)
        slow = {"on": False}
        ctx.route("**/app/worker.mjs", lambda r: r.fulfill(status=200, body=WORKER_SLOW if slow["on"] else WORKER,
                                                          headers=SERVER_HEADERS))
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        base = f"http://127.0.0.1:{port}/app/"
        page.goto(base)
        page.wait_for_function("() => document.getElementById('engineInfo').textContent.includes('Engine:')", timeout=30000)
        check("SIMD128" in page.text_content("#engineInfo"), f"engine started: {page.text_content('#engineInfo')}")

        # 0. CSP
        csp = page.request.get(base).headers.get("content-security-policy", "")
        wcsp = page.request.get(base + "chat.mjs").headers.get("content-security-policy", "")
        check("connect-src 'self' https://huggingface.co" in csp and csp == wcsp and "object-src 'none'" in csp,
              "the Content-Security-Policy is sent with the page and its scripts")
        import http.client
        served_paths = []
        for path in ("/app/../tools/serve_app.py", "/app/%2e%2e/tools/serve_app.py", "/app/..%2fconfig/models.json",
                     "/build/../config/models.json", "/app/%2E%2E%2F%2E%2E%2Fetc%2Fpasswd", "/app//../README.md",
                     "/build/test_dense", "/app/..\\README.md"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", path)
            st = conn.getresponse().status
            conn.close()
            if st != 404: served_paths.append(f"{path}: {st}")
        check(not served_paths, f"the server refuses paths outside app/ and build/*.wasm, however encoded ({served_paths or 'all 404'})")
        # the three copies of the policy agree: the local server, the public site's _headers, the page's <meta>
        pub = {}
        block = None                               # the headers of the "/*" rule (every file)
        for line in open(os.path.join(ROOT, "tools", "pages", "_headers")).read().splitlines():
            if line and not line.startswith((" ", "#")):
                block = line.strip()
            elif block == "/*" and line.startswith("  ") and ": " in line:
                k, v = line.strip().split(": ", 1); pub[k] = v
        meta = page.get_attribute('meta[http-equiv="Content-Security-Policy"]', "content")
        check(pub == _H and meta == _H["Content-Security-Policy"].replace("; frame-ancestors 'none'", ""),
              f"the public site's headers are exactly the local server's, and the page's <meta> policy matches ({sorted(set(pub) ^ set(_H)) or 'same keys'})")
        page_headers = page.request.get(base).headers
        check("frame-ancestors 'none'" in page_headers.get("content-security-policy", "") and
              page_headers.get("permissions-policy") == _H["Permissions-Policy"],
              "framing is refused by the response header (a <meta> policy cannot do that), and camera, microphone and location are off")
        check(page.evaluate("() => self.crossOriginIsolated") is True, "the page is cross-origin isolated (COOP and COEP), as threads require")
        n_err = len(errors)
        blocked = page.evaluate("fetch('https://example.com/').then(() => 'sent', () => 'blocked')")
        check(blocked == "blocked", "the page cannot connect to another site")
        del errors[n_err:]    # the browser logs the blocked connection as an error; that one was expected

        # 1. download: a 404 fails at once; then a cut-off download resumes and is verified
        page.get_by_role("button", name="Download", exact=True).click()
        page.wait_for_function("() => document.getElementById('err').textContent.includes('HTTP 404')", timeout=20000)
        check(served == ["404"], "a permanent HTTP error (404) fails the download at once, without retries")
        page.select_option("#nCtx", "4096")
        page.get_by_role("button", name="Download", exact=True).click()
        where = page.evaluate("document.getElementById('progressBox').closest('.card')?.dataset.id || null")
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        check(where == "tiny-qwen3", f"the download's progress is shown inside the model's own card ({where})")
        check(served[1:2] == [0] and len(served) >= 3 and served[2] == len(data) // 3,
              f"download resumed after being cut off (requests started at {served})")
        check("verified" in page.text_content("#storedRow"), "stored model verified by SHA-256")

        # 2. the downloaded model is loaded at once; chat two turns
        check("memory in this browser" in page.text_content("#modelInfo"), "a finished download is loaded at once")
        cores = page.evaluate("navigator.hardwareConcurrency")
        info = page.text_content("#engineInfo")
        check(cores < 2 or (" threads" in info and "SIMD128" in info), f"the threaded engine runs ({cores} cores): {info}")
        check("context 4096 tokens" in page.text_content("#modelInfo"), "the chosen context size is used")
        check("2 layers" in page.text_content("#modelInfo"), f"model loaded: {page.text_content('#modelInfo')}")
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "32")
        st1 = chat(page, "Hello there", 1)
        st2 = chat(page, "And again", 2)
        check("32 tokens" in st1 and "32 tokens" in st2, f"two turns generated: [{st1}] [{st2}]")
        reused = int(st2.split("prompt ")[1].split(" tokens")[0]) - int(st2.split("(")[1].split(" read in")[0])
        prompt1 = int(st1.split("prompt ")[1].split(" tokens")[0])
        check(reused > prompt1, f"second turn reused {reused} tokens of the KV cache (more than the first prompt's {prompt1}: the answer too)")

        # 2b. attach a text file: it goes into the prompt, the message shows it, the chip is cleared
        notes = os.path.join(ROOT, "build", "tok", "attach_test.txt")
        os.makedirs(os.path.dirname(notes), exist_ok=True)
        open(notes, "w", encoding="utf-8").write("Meeting notes\n- ship the engine\n- test in Chrome and Firefox\n" * 20)
        page.set_input_files("#attach", notes)
        page.wait_for_function("() => document.querySelectorAll('#chips .chip').length === 1")
        st_a = chat(page, "Summarise these notes", 3)
        prompt_a = int(st_a.split("prompt ")[1].split(" tokens")[0])
        check(prompt_a > 300 and page.locator("#chat .user").nth(2).text_content().startswith("Attached: attach_test.txt")
              and page.locator("#chips .chip").count() == 0, f"attached file sent with the message (prompt {prompt_a} tokens)")
        page.set_input_files("#attach", MODEL)   # binary: refused
        page.wait_for_function("() => document.getElementById('err').textContent.includes('not a text file')")
        check(page.locator("#chips .chip").count() == 0, "a binary file is refused as an attachment")
        bad = os.path.join(ROOT, "build", "tok", "attach_latin1.txt")
        open(bad, "wb").write("caf\u00e9 cr\u00e8me\n".encode("latin-1"))
        page.set_input_files("#attach", bad)
        page.wait_for_function("() => document.getElementById('err').textContent.includes('not valid UTF-8')")
        check(page.locator("#chips .chip").count() == 0, "a file that is not valid UTF-8 is refused, not garbled")
        many = []
        for i in range(17):
            many.append(os.path.join(ROOT, "build", "tok", f"attach_many_{i}.txt"))
            open(many[-1], "w").write(f"note {i}\n")
        page.set_input_files("#attach", many)
        page.wait_for_function("() => document.getElementById('err').textContent.includes('at most 16 files')")
        check(page.locator("#chips .chip").count() == 16, "at most 16 files can be attached")
        for _ in range(16):
            page.locator("#chips .chip button").first.click()
        page.fill("#maxTokens", "16")   # too long for the context: the message and its files come back
        page.evaluate("document.getElementById('maxTokens').value = 3000")
        page.set_input_files("#attach", notes)
        page.fill("#input", "again")
        page.click("#send")
        page.wait_for_function("() => document.getElementById('err').textContent.includes('does not fit')", timeout=30000)
        check(page.input_value("#input") == "again" and page.locator("#chips .chip").count() == 1,
              "a message that does not fit is refused and its text and file are restored")
        page.locator("#chips .chip button").click()
        # stress: a 2 MiB single line of 1,048,576 backtick runs and 1.9 MB of ordinary text: the message is
        # built and encoded in bounded pieces (no argument-count limit, no giant tokenizer call), refused as
        # too long for the context, and given back
        ticks = os.path.join(ROOT, "build", "tok", "attach_ticks.txt")
        open(ticks, "w").write("`a" * (1 << 20))
        prose = os.path.join(ROOT, "build", "tok", "attach_prose.txt")
        open(prose, "w").write(("The quick brown fox jumps over the lazy dog. " * 23 + "\n") * 1800)
        page.set_input_files("#attach", [ticks, prose])
        page.wait_for_function("() => document.querySelectorAll('#chips .chip').length === 2", timeout=30000)
        page.evaluate("document.getElementById('err').textContent = ''")
        page.fill("#input", "big")
        page.click("#send")
        page.wait_for_function("() => document.getElementById('err').textContent.includes('does not fit')", timeout=120000)
        check(page.input_value("#input") == "big" and page.locator("#chips .chip").count() == 2,
              f"a 2 MiB single line of a million backtick runs and 1.9 MB of text are encoded and refused as too long, and given back ({page.text_content('#err')[:90]})")
        for _ in range(2):
            page.locator("#chips .chip button").first.click()
        page.fill("#maxTokens", "32")

        # 2c. Stop while the prompt is read: the message is withdrawn and given back; the next one works
        slow["on"] = True
        page.reload()
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        check(True, "the stored model is loaded when the page opens")
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "16")
        page.set_input_files("#attach", notes)
        page.fill("#input", "Stop me")
        page.click("#send")
        page.wait_for_function("() => document.querySelector('#chat .assistant .stats')?.textContent.includes('reading the prompt')", timeout=30000)
        page.click("#stop")
        page.wait_for_function("() => document.querySelectorAll('#chat .msg').length === 0", timeout=30000)
        check(page.input_value("#input") == "Stop me" and page.locator("#chips .chip").count() == 1 and not page.text_content("#err"),
              "Stop while the prompt is read withdraws the message and gives back its text and file")
        page.locator("#chips .chip button").click()
        st_s = chat(page, "Hello after stop", 1)
        check("16 tokens" in st_s and page.locator("#chat .user").count() == 1, f"the next message after a Stop works: [{st_s}]")
        slow["on"] = False

        # 2d. Stop while the answer is written keeps the KV cache true to what it holds: a worker of its own
        #     answers, is stopped after a few tokens, and the next turn (which reuses the cache through the
        #     stopped answer) must be the same as the same turn computed from an empty cache
        kv = page.evaluate(KV_STOP_PROBE)
        check(not any(kv["errors"]) and kv["stopped"] and kv["aTokens"] < 200,
              f"a probe answer was stopped after {kv['aTokens']} tokens ({kv['errors']})")
        check(kv["aCtx"] == kv["prompt1"] + kv["aTokens"] - 1,
              f"after the Stop the cache holds the prompt and the evaluated answer tokens only ({kv['aCtx']} = {kv['prompt1']} + {kv['aTokens']} - 1: the last one drawn was never evaluated)")
        check(kv["reused"] > kv["prompt1"], f"the next turn reused the cache through the stopped answer ({kv['reused']} of its tokens; the first prompt was {kv['prompt1']})")
        check(kv["b1"] == kv["b2"] and kv["b1"] != "", f"after a Stop the next answer (same seed) is the same as from an empty cache: [{kv['b1']!r}] vs [{kv['b2']!r}]")

        # 3. reload: still stored; delete
        page.reload()
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        check("verified" in page.text_content("#storedRow"), "the model is still stored after a reload")
        page.click("#status")                       # the model panel, folded while a model is loaded
        page.get_by_role("button", name="Delete", exact=True).click()
        page.get_by_role("button", name="Download", exact=True).wait_for(timeout=30000)
        check(True, "deleted from the browser's storage")
        # a download started from the model panel while another model is loaded: once it is stored, the new
        # model is loaded and the panel closes by itself
        # while it downloads, the card shows its progress and an active Cancel (and not its own buttons);
        # Cancel stops the download
        hold[0] = True
        page.get_by_role("button", name="Download", exact=True).click()
        page.wait_for_function("() => { const c = document.getElementById('cancel'); return !c.hidden && !c.disabled && c.closest('.card'); }", timeout=30000)
        own = page.locator("#storedRow .card[data-id='tiny-qwen3'] .actions").is_visible()
        page.click("#cancel")
        page.wait_for_function("() => document.getElementById('cancel').hidden", timeout=30000)
        hold[0] = False
        for r in held:
            try: r.abort()
            except Exception: pass
        page.get_by_role("button", name="Download", exact=True).wait_for(timeout=10000)
        check(not own, "while downloading, the model's card shows an active Cancel instead of its own buttons, and Cancel stops the download")
        page.evaluate("document.getElementById('modelInfo').textContent = ''")   # so the next load is seen
        page.get_by_role("button", name="Download", exact=True).click()
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        page.wait_for_timeout(300)
        check(page.is_hidden("#setup") and "verified" in page.text_content("#storedRow"),
              "a model downloaded while another is loaded is loaded at once, and the model panel closes")

        # 4. a broken file fails and leaves nothing loaded; then a file the user picks
        page.set_input_files("#file", MODEL)
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        broken = os.path.join(ROOT, "build", "tok", "broken.gguf")
        open(broken, "wb").write(data[: len(data) // 2])
        page.set_input_files("#file", broken)
        page.wait_for_function("() => document.getElementById('err').textContent.length > 0", timeout=60000)
        check(page.text_content("#modelInfo") == "" and page.is_disabled("#send") and page.is_disabled("#input"),
              f"a failed load leaves no model loaded ({page.text_content('#err')[:80]})")
        page.set_input_files("#file", MODEL)
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "16")
        st3 = chat(page, "From a file", 1)
        check("16 tokens" in st3, f"chat with a model from a picked file: [{st3}]")
        check(page.is_visible(".chip-toggle"), "a Qwen3 model shows the Think chip")

        # 4b. a SmolLM2-layout model (Llama architecture, smollm tokenizer): no Think chip, its own chat format
        smol = os.path.join(ROOT, "reference", "tiny-smollm", "tiny-smollm.gguf")
        page.click("#newChat")
        page.click("#status")
        page.set_input_files("#file", smol)
        page.wait_for_function("() => document.getElementById('modelInfo').textContent.includes('tiny-smollm')", timeout=60000)
        check(not page.is_visible(".chip-toggle"), "a SmolLM2 model (no thinking mode) hides the Think chip")
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "16")
        st4 = chat(page, "Hello 123", 1)
        st5 = chat(page, "And again", 2)
        reused4 = int(st5.split("prompt ")[1].split(" tokens")[0]) - int(st5.split("(")[1].split(" read in")[0])
        prompt4 = int(st4.split("prompt ")[1].split(" tokens")[0])
        # the tiny model answers with line breaks; encoded again with the history, the prompt's last line break
        # and the answer's join into two-line-break tokens, so the cache matches up to the prompt's last token
        check("16 tokens" in st4 and prompt4 > 20 and reused4 >= prompt4 - 1,
              f"two turns with the SmolLM2 chat format (its default system message in the prompt; the second reuses the first prompt: {reused4} of {prompt4}): [{st4}]")

        check(not errors, f"no errors on the page ({errors[:3]})")
        browser.close()
finally:
    server.terminate()
print("test_app: " + ("all checks passed" if not failures else f"{len(failures)} check(s) FAILED"))
sys.exit(1 if failures else 0)
