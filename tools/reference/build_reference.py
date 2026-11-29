#!/usr/bin/env python3
"""Produce the reference data for one or more models (called by scripts/02_build_reference.sh).

For each model, into reference/<id>/:
  inventory.json            GGUF header, metadata and tensor table, with loader checks
  prompts.tsv               the prompts of config/reference_prompts.json as bpl_reference input
  batch/<prompt>.bin        llama.cpp greedy run, whole-prompt prefill, f32 KV cache (the main reference)
  single/<prompt>.bin       same with one-token-at-a-time prefill (the decode-path numerics)
  kv_f16/<prompt>.bin       same as batch with an f16 KV cache, to show what f16 KV changes
  deq/<prompt>.npy          float64 forward pass on dequantized weights, f32 logits for every row
  deq/<prompt>.json         how far llama.cpp is from the float64 reference
  summary.json              versions, machine, prompts, generated text, all metrics
and, per tokenizer, into reference/tokenizer/<tokenizer id>/:
  corpus.tsv, hf.tsv (oracle ids), llama_<model id>.tsv, fixture.jsonl (text + expected ids),
  report_<model id>.json (where llama.cpp's tokenizer disagrees with the oracle)

Every step is skipped when its output exists with a stamp matching its inputs, so the script resumes.
Usage: build_reference.py ROOT BPL_REFERENCE_BIN LLAMA_DIR [--models ID,...] [--tiny] [--threads N]
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def step(stamp, key, label, fn):
    if os.path.exists(stamp) and open(stamp).read() == key:
        print(f"  {label}: already done")
        return False
    t0 = time.time()
    fn()
    with open(stamp, "w") as f:
        f.write(key)
    print(f"  {label}: done in {time.time() - t0:.1f} s")
    return True


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(cmd[:3])} ...")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("bin")
    ap.add_argument("llama_dir")
    ap.add_argument("--models", default="")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    a = ap.parse_args()
    root, py = a.root, sys.executable
    cfg = json.load(open(os.path.join(root, "config", "models.json")))
    pcfg = json.load(open(os.path.join(root, "config", "reference_prompts.json")))
    tool_key = sha_file(a.bin) + sha_file(__file__) + cfg["llama_cpp"]["commit"]
    by_id = {m["id"]: m for m in cfg["models"]}

    jobs = []
    if a.tiny:
        tdir = os.path.join(root, "reference", "tiny-qwen3")
        os.makedirs(tdir, exist_ok=True)
        path = os.path.join(tdir, "tiny-qwen3.gguf")
        step(path + ".stamp", sha_file(os.path.join(HERE, "make_tiny_qwen3.py")), "tiny-qwen3: write synthetic model",
             lambda: run([py, os.path.join(HERE, "make_tiny_qwen3.py"), a.llama_dir, path]))
        jobs.append(("tiny-qwen3", path, path.removesuffix(".gguf") + ".tokenizer.json"))
    wanted = [s for s in a.models.split(",") if s] or ([] if a.tiny else [m["id"] for m in cfg["models"] if m["enabled"] and m["role"] == "chat"])
    for mid in wanted:
        m = by_id.get(mid) or sys.exit(f"unknown model id {mid}")
        f = m["files"][0]
        path = os.path.join(root, "models", mid, f["path"])
        if not (os.path.exists(path) and os.path.exists(path + ".verified")):
            sys.exit(f"{mid}: {path} is missing or unverified. Run: bash {root}/scripts/01_fetch_models.sh --only {mid},{m.get('tokenizer', '')}")
        tok = None
        if m.get("tokenizer"):
            tok = os.path.join(root, "models", m["tokenizer"], "tokenizer.json")
            if not os.path.exists(tok + ".verified"):
                sys.exit(f"{mid}: tokenizer {tok} is missing. Run: bash {root}/scripts/01_fetch_models.sh --only {m['tokenizer']}")
        jobs.append((mid, path, tok))

    for mid, path, tok in jobs:
        print(f"[reference] {mid}")
        out = os.path.join(root, "reference", mid)
        for d in ("batch", "single", "kv_f16", "deq"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        mkey = (by_id[mid]["files"][0]["sha256"] if mid in by_id else sha_file(path)) + tool_key
        step(os.path.join(out, "inventory.stamp"), mkey, "GGUF inventory",
             lambda: run([py, os.path.join(HERE, "gguf_inventory.py"), a.llama_dir, path, os.path.join(out, "inventory.json")]))

        ptsv = os.path.join(out, "prompts.tsv")
        names = []
        with open(ptsv, "w") as f:
            for p in pcfg["prompts"]:
                text = pcfg["chat_template"].replace("{text}", p["text"]) if p["chat"] else p["text"]
                f.write(f"{p['name']}\t{1 if p['chat'] else 0}\t0\t{text.encode().hex()}\n")
                names.append(p["name"])
        first = os.path.join(out, "first_prompt.tsv")
        with open(first, "w") as f:
            f.write(open(ptsv).readline())
        pkey = mkey + hashlib.sha256(open(ptsv, "rb").read()).hexdigest() + json.dumps(pcfg, sort_keys=True)
        gen = [a.bin, "generate", "--model", path, "--steps", str(pcfg["steps"]), "--full", str(pcfg["full_logit_rows"]),
               "--topk", str(pcfg["topk"]), "--threads", str(a.threads)]
        step(os.path.join(out, "batch.stamp"), pkey, f"llama.cpp greedy runs, {len(names)} prompts",
             lambda: run(gen + ["--prompts", ptsv, "--out", os.path.join(out, "batch")]))
        step(os.path.join(out, "single.stamp"), pkey, "single-token prefill run",
             lambda: run(gen + ["--prompts", first, "--out", os.path.join(out, "single"), "--prefill", "single"]))
        step(os.path.join(out, "kv_f16.stamp"), pkey, "f16 KV cache run",
             lambda: run(gen + ["--prompts", first, "--out", os.path.join(out, "kv_f16"), "--kv", "f16"]))

        def deq():
            for n in names:
                run([py, os.path.join(HERE, "qwen3_numpy.py"), a.llama_dir, path, os.path.join(out, "batch", n + ".bin"),
                     os.path.join(out, "deq", n + ".npy"), "--report", os.path.join(out, "deq", n + ".json")])
                print(f"    {n}: {open(os.path.join(out, 'deq', n + '.json')).read().replace(chr(10), ' ')}")
        step(os.path.join(out, "deq.stamp"), pkey, "float64 dequantized reference", deq)

        tdir = os.path.join(root, "reference", "tokenizer", by_id[mid]["tokenizer"] if mid in by_id else "tiny-qwen3")
        os.makedirs(tdir, exist_ok=True)
        corpus = os.path.join(tdir, "corpus.tsv")
        ckey = sha_file(os.path.join(HERE, "tokenizer_corpus.py"))
        step(corpus + ".stamp", ckey, "tokenizer corpus", lambda: run([py, os.path.join(HERE, "tokenizer_corpus.py"), "corpus", corpus]))
        llama_ids = os.path.join(tdir, f"llama_{mid}.tsv")
        step(llama_ids + ".stamp", ckey + mkey, "llama.cpp tokenizer on the corpus",
             lambda: run([a.bin, "tokenize", "--model", path, "--in", corpus, "--out", llama_ids]))
        if tok:
            hf = os.path.join(tdir, "hf.tsv")
            step(hf + ".stamp", ckey + sha_file(tok) + mkey, "Hugging Face tokenizer oracle",
                 lambda: run([py, os.path.join(HERE, "tokenizer_corpus.py"), "oracle", corpus, tok, hf]))
            rep = os.path.join(tdir, f"report_{mid}.json")
            step(rep + ".stamp", ckey + mkey + sha_file(tok), "compare llama.cpp with the oracle",
                 lambda: print("    " + run([py, os.path.join(HERE, "tokenizer_corpus.py"), "compare", corpus, hf, llama_ids,
                                             os.path.join(tdir, "fixture.jsonl"), rep]).stdout.strip()))

        from refbin import read_bplr
        decode = None
        if tok:
            from tokenizers import Tokenizer
            t = Tokenizer.from_file(tok)
            decode = lambda ids: t.decode([int(i) for i in ids], skip_special_tokens=False)  # noqa: E731
        info = dict(line.split("\t", 1) for line in run([a.bin, "info", "--model", path]).stdout.strip().split("\n"))
        summary = {"model": mid, "file": os.path.basename(path), "llama_cpp_commit": cfg["llama_cpp"]["commit"],
                   "bpl_reference_sha256": sha_file(a.bin), "machine": {"platform": platform.platform(), "machine": platform.machine(),
                   "cpus": os.cpu_count(), "threads": a.threads, "ggml_system_info": info.get("system", "").strip()},
                   "python": {"version": platform.python_version(), **{k: __import__(k).__version__ for k in ("numpy",)}},
                   "llama_info": {k: v for k, v in info.items() if k != "system"}, "prompts": {}}
        if tok:
            import tokenizers
            summary["python"]["tokenizers"] = tokenizers.__version__
        for n in names:
            r = read_bplr(os.path.join(out, "batch", n + ".bin"))
            e = {"prompt_tokens": r["prompt"].tolist(), "generated_tokens": r["gen"].tolist(),
                 "fp64_reference": json.load(open(os.path.join(out, "deq", n + ".json")))}
            if decode:
                e["generated_text"] = decode(r["gen"])
            summary["prompts"][n] = e
        r0, r1, r2 = (read_bplr(os.path.join(out, d, names[0] + ".bin")) for d in ("batch", "single", "kv_f16"))
        k = min(len(r0["full"]), len(r1["full"]), len(r2["full"]))
        summary["variants_vs_batch"] = {
            "single_prefill_max_abs_logit_diff": float(abs(r0["full"][:k] - r1["full"][:k]).max()),
            "single_prefill_same_tokens": r0["gen"].tolist() == r1["gen"].tolist(),
            "kv_f16_max_abs_logit_diff": float(abs(r0["full"][:k] - r2["full"][:k]).max()),
            "kv_f16_same_tokens": r0["gen"].tolist() == r2["gen"].tolist()}
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False)
        print(f"  summary: {os.path.join(out, 'summary.json')}")
        for n, e in summary["prompts"].items():
            print(f"    {n}: {len(e['prompt_tokens'])} prompt tokens -> {len(e['generated_tokens'])} generated"
                  + (f": {e['generated_text'][:70]!r}" if 'generated_text' in e else ""))
        print(f"    variants: {json.dumps(summary['variants_vs_batch'])}")
    print("[reference] All reference work is finished.")


if __name__ == "__main__":
    main()
