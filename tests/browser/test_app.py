#!/usr/bin/env python3
"""End-to-end test of the browser app in headless Chrome (Playwright), with the tiny model:

  1. download: the model catalog is replaced by the tiny model, and its "download" is served by the test,
     cut off after a third of the file on the first request, so the app must resume with a Range request;
     the stored file is then verified by SHA-256 and offered for loading;
  2. load from the browser's storage, chat two turns (the second reuses the KV cache), with thinking off
     and greedy sampling, and check that each turn ends with its statistics;
  3. reload the page: the stored model is still there; delete it;
     attach a text file (it goes into the prompt; a binary file is refused; a message too long for the
     context is refused and its text and file are given back);
  4. load the same model from a file the user picks, and chat once more;
  5. no errors on the page or in the console.

  test_app.py ROOT CHROME_EXECUTABLE        exit code 1 on failure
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
URL = "https://models.example.test/tiny-qwen3.gguf"
CATALOG = f"""export const MODELS = [{{ id: 'tiny-qwen3', name: 'Tiny test model', licence: 'test', url: '{URL}',
  size: {len(data)}, sha256: '{sha}' }}];"""

s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "serve_app.py"), ROOT, str(port)])
failures, served = [], []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def serve_model(route, request):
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
    page.wait_for_function(f"document.querySelectorAll('#chat .assistant .stats').length >= {turn} && "
                           f"document.querySelectorAll('#chat .assistant .stats')[{turn - 1}].textContent.includes('tokens/s')", timeout=60000)
    return page.locator("#chat .assistant .stats").nth(turn - 1).text_content()


try:
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); break
        except OSError:
            time.sleep(0.1)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        ctx = browser.new_context()
        errors = []
        ctx.route("**/app/models.mjs", lambda r: r.fulfill(status=200, body=CATALOG, headers={"Content-Type": "text/javascript"}))
        ctx.route(URL, serve_model)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        base = f"http://127.0.0.1:{port}/app/"
        page.goto(base)
        page.wait_for_function("document.getElementById('engineInfo').textContent.includes('engine:')", timeout=30000)
        check("SIMD128" in page.text_content("#engineInfo"), f"engine started: {page.text_content('#engineInfo')}")

        # 1. download with a resume, verified
        page.get_by_role("button", name="Download", exact=True).click()
        page.get_by_role("button", name="Load", exact=True).wait_for(timeout=60000)
        check(served[:1] == [0] and len(served) >= 2 and served[1] == len(data) // 3,
              f"download resumed after being cut off (requests started at {served})")
        check("verified" in page.text_content("#storedRow"), "stored model verified by SHA-256")

        # 2. load from storage and chat two turns
        page.select_option("#nCtx", "4096")
        page.get_by_role("button", name="Load", exact=True).click()
        page.wait_for_function("document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        check("context 4096 tokens" in page.text_content("#modelInfo"), "the chosen context size is used")
        check("2 layers" in page.text_content("#modelInfo"), f"model loaded: {page.text_content('#modelInfo')}")
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "32")
        st1 = chat(page, "Hello there", 1)
        st2 = chat(page, "And again", 2)
        check("32 tokens" in st1 and "32 tokens" in st2, f"two turns generated: [{st1}] [{st2}]")
        reused = int(st2.split("prompt ")[1].split(" tokens")[0]) - int(st2.split("(")[1].split(" computed")[0])
        check(reused > 0, f"second turn reused {reused} tokens of the KV cache")

        # 2b. attach a text file: it goes into the prompt, the message shows it, the chip is cleared
        notes = os.path.join(ROOT, "build", "tok", "attach_test.txt")
        os.makedirs(os.path.dirname(notes), exist_ok=True)
        open(notes, "w", encoding="utf-8").write("Meeting notes\n- ship the engine\n- test in Chrome and Firefox\n" * 20)
        page.set_input_files("#attach", notes)
        page.wait_for_function("document.querySelectorAll('#chips .chip').length === 1")
        st_a = chat(page, "Summarise these notes", 3)
        prompt_a = int(st_a.split("prompt ")[1].split(" tokens")[0])
        check(prompt_a > 300 and page.locator("#chat .user").nth(2).text_content().startswith("Attached: attach_test.txt")
              and page.locator("#chips .chip").count() == 0, f"attached file sent with the message (prompt {prompt_a} tokens)")
        page.set_input_files("#attach", MODEL)   # binary: refused
        page.wait_for_function("document.getElementById('err').textContent.includes('not a text file')")
        check(page.locator("#chips .chip").count() == 0, "a binary file is refused as an attachment")
        page.fill("#maxTokens", "16")   # too long for the context: the message and its files come back
        page.evaluate("document.getElementById('maxTokens').value = 3000")
        page.set_input_files("#attach", notes)
        page.fill("#input", "again")
        page.click("#send")
        page.wait_for_function("document.getElementById('err').textContent.includes('does not fit')", timeout=30000)
        check(page.input_value("#input") == "again" and page.locator("#chips .chip").count() == 1,
              "a message that does not fit is refused and its text and file are restored")
        page.locator("#chips .chip button").click()

        # 3. reload: still stored; delete
        page.reload()
        page.get_by_role("button", name="Load", exact=True).wait_for(timeout=30000)
        check("verified" in page.text_content("#storedRow"), "the model is still stored after a reload")
        page.get_by_role("button", name="Delete", exact=True).click()
        page.get_by_role("button", name="Download", exact=True).wait_for(timeout=30000)
        check(True, "deleted from the browser's storage")

        # 4. a file the user picks
        page.set_input_files("#file", MODEL)
        page.wait_for_function("document.getElementById('modelInfo').textContent.includes('loaded in')", timeout=60000)
        page.select_option("#sampling", "greedy")
        page.fill("#maxTokens", "16")
        st3 = chat(page, "From a file", 1)
        check("16 tokens" in st3, f"chat with a model from a picked file: [{st3}]")

        check(not errors, f"no errors on the page ({errors[:3]})")
        browser.close()
finally:
    server.terminate()
print("test_app: " + ("all checks passed" if not failures else f"{len(failures)} check(s) FAILED"))
sys.exit(1 if failures else 0)
