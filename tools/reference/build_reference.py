#!/usr/bin/env python3
"""Produce the reference data for one or more models (called by scripts/02_build_reference.sh).

For each model, into reference/<id>/:
  inventory.json            GGUF header, metadata and tensor table, with loader checks
  prompts.tsv               the prompts of config/reference_prompts.json as bpl_reference input
  batch/<prompt>.bin        llama.cpp greedy run, whole-prompt prefill, f32 KV cache (the main reference)
  single/<prompt>.bin       same with one-token-at-a-time prefill (the decode-path numerics)
  kv_f16/<prompt>.bin       same as batch with an f16 KV cache, to show what f16 KV changes
  deq/<prompt>.npy          float64 forward pass on dequantized weights, f32 logits for every row
  deq/<prompt>_q8emu.npy    the same with llama.cpp's activation quantisation emulated
  deq/<prompt>.json         how far llama.cpp is from both (whole model, reported)
  deq/<first>_kv_f16.*      the same for the fp16 KV cache run, with K and V rounded to fp16 in the reference
  layers/<prompt>.layers.bin  llama.cpp's output of every sub-layer and the residual after it (bpl_reference layers)
  layers/<prompt>.json      layer-local comparison (the strict cross-check, gated)
  summary.json              versions, machine, quantiser policy, prompts, generated text, all metrics
  chat_template.jinja       the file's tokenizer.chat_template (fetched models only), for the app's template test
  steps/<step>.json         one manifest per step (see below)
and, per tokenizer, into reference/tokenizer/<tokenizer id>/:
  corpus.tsv, corpus_nfc.tsv, hf.tsv (oracle ids), llama_<model>.tsv, llama_nfc_<model>.tsv,
  fixture.jsonl (text + expected ids), report_<model>.json

Integrity and resumption
  * Every model file is hashed again before use and must match its pin in config/models.json.
  * Each step has a manifest with the hashes of its inputs, the scripts and binary that produce it, and
    every output file. A step is skipped only when that key is unchanged AND every recorded output still
    exists with its recorded hash; otherwise it runs again.
Gates
  * A step that fails a gate (the layer-local cross-check, a GGUF inventory problem, a tokenizer
    disagreement that is not explained) is recorded, the remaining steps still run, and the script exits
    with status 1 at the end, listing every failure. Failed steps are not stamped, so they run again.
  * Tokenizer policy: the Hugging Face tokenizer is the oracle. A string on which llama.cpp disagrees is
    "explained" when llama.cpp gives the oracle's ids for the NFC-normalised text (the Hugging Face
    tokenizer normalises to NFC, llama.cpp does not); any other disagreement fails the gate.

Usage: build_reference.py ROOT BPL_REFERENCE_BIN LLAMA_DIR [--models ID,...] [--tiny] [--threads N]
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAILURES = []


class GateFailure(Exception):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def script(name):
    return os.path.join(HERE, name)


def step(sdir, name, inputs, scripts, outputs, fn, extra=""):
    """inputs: {label: sha256 or parameter}; scripts: paths whose content defines the step (this file is
    always included); outputs: paths it writes."""
    scripts = list(scripts) + [os.path.abspath(__file__)]
    key = hashlib.sha256(json.dumps({"inputs": inputs, "scripts": {os.path.basename(s): sha_file(s) for s in scripts},
                                     "extra": extra}, sort_keys=True).encode()).hexdigest()
    man = os.path.join(sdir, name + ".json")
    if os.path.exists(man):
        try:
            m = json.load(open(man))
            if m.get("key") == key and all(os.path.exists(p) and sha_file(p) == h for p, h in m["outputs"].items()):
                print(f"  {name}: already done")
                return
        except (ValueError, KeyError):
            pass
    t0 = time.time()
    try:
        fn()
    except GateFailure as e:
        FAILURES.append(f"{name}: {e}")
        print(f"  {name}: FAILED: {e}")
        if os.path.exists(man):
            os.remove(man)
        return
    missing = [p for p in outputs if not os.path.exists(p)]
    if missing:
        FAILURES.append(f"{name}: outputs missing: {', '.join(missing)}")
        print(f"  {name}: FAILED: outputs missing")
        return
    json.dump({"step": name, "key": key, "inputs": inputs, "outputs": {p: sha_file(p) for p in outputs},
               "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(man, "w"), indent=1)
    print(f"  {name}: done in {time.time() - t0:.1f} s")


def run(cmd, gate=False):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        msg = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or ["(no output)"])[-1]
        if gate:
            raise GateFailure(msg)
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
    if a.threads < 1:
        raise SystemExit("--threads must be at least 1")
    root, py = a.root, sys.executable
    cfg = json.load(open(os.path.join(root, "config", "models.json")))
    pcfg = json.load(open(os.path.join(root, "config", "reference_prompts.json")))
    tool = {"bpl_reference": sha_file(a.bin), "llama_cpp": cfg["llama_cpp"]["commit"]}
    by_id = {m["id"]: m for m in cfg["models"]}

    jobs = []
    if a.tiny:
        tdir = os.path.join(root, "reference", "tiny-qwen3")
        os.makedirs(os.path.join(tdir, "steps"), exist_ok=True)
        path = os.path.join(tdir, "tiny-qwen3.gguf")
        tokj = path.removesuffix(".gguf") + ".tokenizer.json"
        step(os.path.join(tdir, "steps"), "write_tiny_model", {}, [script("make_tiny_model.py")], [path, tokj],
             lambda: run([py, script("make_tiny_model.py"), a.llama_dir, path]))
        jobs.append(("tiny-qwen3", path, tokj, "tiny-qwen3"))
        # The same architecture at width 256 quantised by llama.cpp to Q4_K_M, so the k-quant (Q8_K) path is
        # covered offline too.
        kdir = os.path.join(root, "reference", "tiny-qwen3-k")
        os.makedirs(os.path.join(kdir, "steps"), exist_ok=True)
        kf32, kpath = os.path.join(kdir, "tiny-qwen3-k-f32.gguf"), os.path.join(kdir, "tiny-qwen3-k.gguf")
        step(os.path.join(kdir, "steps"), "write_tiny_k_model", {"bpl_reference": tool["bpl_reference"]}, [script("make_tiny_model.py")], [kf32, kpath],
             lambda: (run([py, script("make_tiny_model.py"), a.llama_dir, kf32, "--width", "256", "--f32"]),
                      run([a.bin, "quantize", "--in", kf32, "--out", kpath, "--ftype", "q4_k_m"])))
        jobs.append(("tiny-qwen3-k", kpath, tokj, "tiny-qwen3"))
        # The Llama layout of SmolLM2 (no QK-Norm, NORM RoPE, the smollm pre-tokenizer), Q8_0.
        sdir_ = os.path.join(root, "reference", "tiny-smollm")
        os.makedirs(os.path.join(sdir_, "steps"), exist_ok=True)
        spath = os.path.join(sdir_, "tiny-smollm.gguf")
        stokj = spath.removesuffix(".gguf") + ".tokenizer.json"
        step(os.path.join(sdir_, "steps"), "write_tiny_model", {}, [script("make_tiny_model.py")], [spath, stokj],
             lambda: run([py, script("make_tiny_model.py"), a.llama_dir, spath, "--arch", "llama"]))
        jobs.append(("tiny-smollm", spath, stokj, "tiny-smollm"))
    wanted = [s for s in a.models.split(",") if s] or ([] if a.tiny else [m["id"] for m in cfg["models"] if m["enabled"] and m["role"] == "chat"])
    for mid in wanted:
        m = by_id.get(mid) or sys.exit(f"unknown model id {mid}")
        f = m["files"][0]
        path = os.path.join(root, "models", mid, f["path"])
        fetch = f"bash {root}/scripts/01_fetch_models.sh --only {mid},{m.get('tokenizer', '')}".rstrip(",")
        if not os.path.exists(path):
            sys.exit(f"{mid}: {path} is missing. Run: {fetch}")
        print(f"[reference] verifying {mid}/{f['path']} ...", flush=True)
        if sha_file(path) != f["sha256"]:
            sys.exit(f"{mid}: {path} does not have the pinned SHA-256 {f['sha256']}. Delete it and run: {fetch}")
        tok = None
        if m.get("tokenizer"):
            tm = by_id[m["tokenizer"]]
            tok = os.path.join(root, "models", m["tokenizer"], "tokenizer.json")
            from fetch_models import pin_of, digest
            kind, tpin = pin_of(next(x for x in tm["files"] if x["path"] == "tokenizer.json"))
            if not os.path.exists(tok) or digest(tok, kind) != tpin:
                sys.exit(f"{mid}: tokenizer {tok} is missing or not the pinned file. Run: bash {root}/scripts/01_fetch_models.sh --only {m['tokenizer']}")
        jobs.append((mid, path, tok, m.get("tokenizer") or mid))

    # the chat template of a model's family (config/models.json "family"; the tiny models by name)
    family_of = lambda mid: "smollm2" if mid == "tiny-smollm" else by_id[mid].get("family", "qwen3") if mid in by_id else "qwen3"  # noqa: E731
    for mid, path, tok, tok_id in jobs:
        print(f"[reference] {mid}")
        out = os.path.join(root, "reference", mid)
        sdir = os.path.join(out, "steps")
        for d in ("batch", "single", "kv_f16", "deq", "layers", "steps"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        model_sha = sha_file(path)
        minp = {"model": model_sha, **tool}

        inv = os.path.join(out, "inventory.json")
        step(sdir, "gguf_inventory", minp, [script("gguf_inventory.py")], [inv],
             lambda: run([py, script("gguf_inventory.py"), a.llama_dir, path, inv], gate=True))

        # the chat template stored in the file (tokenizer.chat_template), for the app's template test
        # (tests/node/test_app_logic.mjs); the tiny models have none
        if not mid.startswith("tiny-"):
            tplf = os.path.join(out, "chat_template.jinja")

            def save_template(tplf=tplf, path=path):
                sys.path.insert(0, os.path.join(a.llama_dir, "gguf-py"))
                import gguf
                f = gguf.GGUFReader(path).fields.get("tokenizer.chat_template")
                if f is None:
                    raise GateFailure("the file has no tokenizer.chat_template")
                open(tplf, "w", encoding="utf-8").write(f.contents())
            step(sdir, "chat_template", minp, [], [tplf], save_template)

        ptsv = os.path.join(out, "prompts.tsv")
        names, lines = [], []
        fam = family_of(mid)
        template = pcfg["family_chat_templates"].get(fam, pcfg["chat_template"])
        for p in pcfg["prompts"]:
            text = template.replace("{text}", p["text"]) if p["chat"] else p["text"]
            lines.append(f"{p['name']}\t{1 if p['chat'] else 0}\t0\t{text.encode().hex()}\n")
            names.append(p["name"])
        open(ptsv, "w").write("".join(lines))
        first = os.path.join(out, "first_prompt.tsv")
        open(first, "w").write(lines[0])
        # the prompts as this model sees them: Qwen3's key is that of the prompts file without the other
        # families' templates, so adding a family does not redo the Qwen3 runs
        pkey = {k: v for k, v in pcfg.items() if k != "family_chat_templates"}
        if fam in pcfg["family_chat_templates"]:
            pkey["chat_template"] = template
        pinp = {**minp, "prompts": hashlib.sha256(json.dumps(pkey, sort_keys=True).encode()).hexdigest(), "threads": a.threads}
        gen = [a.bin, "generate", "--model", path, "--steps", str(pcfg["steps"]), "--full", str(pcfg["full_logit_rows"]),
               "--topk", str(pcfg["topk"]), "--threads", str(a.threads)]
        bins = lambda d, ns: [os.path.join(out, d, n + ".bin") for n in ns]  # noqa: E731
        step(sdir, "llama_batch", pinp, [], bins("batch", names), lambda: run(gen + ["--prompts", ptsv, "--out", os.path.join(out, "batch")]))
        step(sdir, "llama_single_prefill", pinp, [], bins("single", names[:1]),
             lambda: run(gen + ["--prompts", first, "--out", os.path.join(out, "single"), "--prefill", "single"]))
        step(sdir, "llama_kv_f16", pinp, [], bins("kv_f16", names[:1]),
             lambda: run(gen + ["--prompts", first, "--out", os.path.join(out, "kv_f16"), "--kv", "f16"]))

        policy = run([a.bin, "policy"]).stdout.strip()
        os.makedirs(os.path.join(out, "layers"), exist_ok=True)
        lbins = [os.path.join(out, "layers", n + ".layers.bin") for n in names]
        step(sdir, "llama_layers", pinp, [], lbins,
             lambda: run([a.bin, "layers", "--model", path, "--prompts", ptsv, "--out", os.path.join(out, "layers"), "--threads", str(a.threads)]))
        for n, lb in zip(names, lbins):
            bin_n, lj = os.path.join(out, "batch", n + ".bin"), os.path.join(out, "layers", n + ".json")
            if not (os.path.exists(lb) and os.path.exists(bin_n)):
                continue

            def layer_local(lb=lb, bin_n=bin_n, lj=lj, n=n):
                if os.path.exists(lj):
                    os.remove(lj)
                try:
                    run([py, script("dense_layers.py"), a.llama_dir, path, lb, bin_n, lj, "--policy", policy], gate=True)
                finally:
                    if os.path.exists(lj):
                        rep = json.load(open(lj))
                        em, un = rep["emulated"], rep["unquantised"]
                        fl = em["worst_row_flips"]
                        fls = "no activation quantisation" if fl is None else f"{fl['codes']} code / {fl['scales']} scale flips"
                        print(f"    {n}: layer-local max {em['max']:.2e} (median {em['median']:.1e}, worst {em['worst_sublayer']} row {em['worst_row']}: {fls}) "
                              f"| stages max {em['stage_max']:.2e} ({em['worst_stage']}) "
                              f"| without activation quantisation max {un['max']:.2e} ({un['worst_sublayer']})")
            step(sdir, f"layer_local_{n}", {**minp, "layers": sha_file(lb), "llama_output": sha_file(bin_n), "policy": policy},
                 [script("dense_layers.py"), script("dense_model.py"), script("ggml_emul.py"), script("refbin.py")], [lj], layer_local)
        for n in names:
            bin_n = os.path.join(out, "batch", n + ".bin")
            if not os.path.exists(bin_n):
                continue
            npy, rj = os.path.join(out, "deq", n + ".npy"), os.path.join(out, "deq", n + ".json")

            def deq(bin_n=bin_n, npy=npy, rj=rj, n=n):
                if os.path.exists(rj):
                    os.remove(rj)
                try:
                    run([py, script("dense_numpy.py"), a.llama_dir, path, bin_n, npy, "--report", rj, "--policy", policy], gate=True)
                finally:
                    if os.path.exists(rj):
                        rep = json.load(open(rj))
                        ex, em = rep["exact"], rep["emulated"]
                        print(f"    {n}: whole model (reported): exact rel L2 {ex['max_rel_l2']:.4f} cos {ex['min_cosine']:.4f} "
                              f"greedy {ex['greedy_agreement']:.3f} | emulated rel L2 {em['max_rel_l2']:.4f} cos {em['min_cosine']:.5f} "
                              f"greedy {em['greedy_agreement']:.3f}")
            step(sdir, f"float64_reference_{n}", {**minp, "llama_output": sha_file(bin_n), "policy": policy},
                 [script("dense_numpy.py"), script("dense_model.py"), script("ggml_emul.py"), script("refbin.py")],
                 [npy, npy.removesuffix(".npy") + "_q8emu.npy", rj], deq)
        bin_k = os.path.join(out, "kv_f16", names[0] + ".bin")
        if os.path.exists(bin_k):
            npy, rj = os.path.join(out, "deq", names[0] + "_kv_f16.npy"), os.path.join(out, "deq", names[0] + "_kv_f16.json")

            def deq_kv(npy=npy, rj=rj):
                if os.path.exists(rj):
                    os.remove(rj)
                run([py, script("dense_numpy.py"), a.llama_dir, path, bin_k, npy, "--report", rj, "--policy", policy, "--kv-f16"], gate=True)
                em = json.load(open(rj))["emulated"]
                print(f"    {names[0]} (fp16 KV): whole model (reported): emulated rel L2 {em['max_rel_l2']:.4f} cos {em['min_cosine']:.5f}")
            step(sdir, f"float64_reference_kv_f16_{names[0]}", {**minp, "llama_output": sha_file(bin_k), "policy": policy},
                 [script("dense_numpy.py"), script("dense_model.py"), script("ggml_emul.py"), script("refbin.py")],
                 [npy, npy.removesuffix(".npy") + "_q8emu.npy", rj], deq_kv)

        tdir = os.path.join(root, "reference", "tokenizer", tok_id)
        tsdir = os.path.join(tdir, "steps")
        os.makedirs(tsdir, exist_ok=True)
        corpus, corpus_nfc = os.path.join(tdir, "corpus.tsv"), os.path.join(tdir, "corpus_nfc.tsv")

        def make_corpus():
            run([py, script("tokenizer_corpus.py"), "corpus", corpus])
            with open(corpus_nfc, "w") as fo:
                for line in open(corpus):
                    name, ps, add, hx = (line.rstrip("\n").split("\t") + [""])[:4]
                    fo.write(f"{name}\t{ps}\t{add}\t{unicodedata.normalize('NFC', bytes.fromhex(hx).decode()).encode().hex()}\n")
        step(tsdir, "corpus", {}, [script("tokenizer_corpus.py"), script("build_reference.py")], [corpus, corpus_nfc], make_corpus)
        llama_ids, llama_nfc = os.path.join(tdir, f"llama_{mid}.tsv"), os.path.join(tdir, f"llama_nfc_{mid}.tsv")
        cinp = {**minp, "corpus": sha_file(corpus), "corpus_nfc": sha_file(corpus_nfc)}
        step(tsdir, f"llama_tokenize_{mid}", cinp, [], [llama_ids, llama_nfc],
             lambda: (run([a.bin, "tokenize", "--model", path, "--in", corpus, "--out", llama_ids]),
                      run([a.bin, "tokenize", "--model", path, "--in", corpus_nfc, "--out", llama_nfc])))
        if tok:
            hf = os.path.join(tdir, "hf.tsv")
            step(tsdir, "hf_oracle", {"corpus": cinp["corpus"], "tokenizer": sha_file(tok)}, [script("tokenizer_corpus.py")], [hf],
                 lambda: run([py, script("tokenizer_corpus.py"), "oracle", corpus, tok, hf]))
            rep, fixture = os.path.join(tdir, f"report_{mid}.json"), os.path.join(tdir, "fixture.jsonl")

            def compare():
                r = run([py, script("tokenizer_corpus.py"), "compare", corpus, hf, llama_ids, llama_nfc, fixture, rep], gate=True)
                print("    " + r.stdout.strip().splitlines()[-1])
            if os.path.exists(hf):
                step(tsdir, f"tokenizer_compare_{mid}", {**cinp, "hf": sha_file(hf), "llama": sha_file(llama_ids), "llama_nfc": sha_file(llama_nfc)},
                     [script("tokenizer_corpus.py")], [rep, fixture], compare)

        # Summary (always rebuilt: it only reads the outputs above).
        from refbin import read_bplr
        decode = None
        if tok:
            from tokenizers import Tokenizer
            t = Tokenizer.from_file(tok)
            decode = lambda ids: t.decode([int(i) for i in ids], skip_special_tokens=False)  # noqa: E731
        info = dict(line.split("\t", 1) for line in run([a.bin, "info", "--model", path]).stdout.strip().split("\n"))
        summary = {"model": mid, "file": os.path.basename(path), "model_sha256": model_sha, "llama_cpp_commit": cfg["llama_cpp"]["commit"],
                   "bpl_reference_sha256": tool["bpl_reference"], "q8_0_activation_policy": info.get("q8_0_activation_policy"),
                   "machine": {"platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count(), "threads": a.threads,
                               "ggml_system_info": info.get("system", "").strip()},
                   "python": {"version": platform.python_version(), "numpy": __import__("numpy").__version__},
                   "llama_info": {k: v for k, v in info.items() if k not in ("system", "q8_0_activation_policy")}, "prompts": {}}
        if tok:
            import tokenizers
            summary["python"]["tokenizers"] = tokenizers.__version__
        for n in names:
            bin_n = os.path.join(out, "batch", n + ".bin")
            if not os.path.exists(bin_n):
                continue
            r = read_bplr(bin_n)
            rj = os.path.join(out, "deq", n + ".json")
            e = {"prompt_tokens": r["prompt"].tolist(), "generated_tokens": r["gen"].tolist(),
                 "fp64_reference": json.load(open(rj)) if os.path.exists(rj) else None}
            if decode:
                e["generated_text"] = decode(r["gen"])
            summary["prompts"][n] = e
        trep = os.path.join(tdir, f"report_{mid}.json")
        if os.path.exists(trep):
            summary["tokenizer"] = {k: v for k, v in json.load(open(trep)).items() if k != "examples"}
        try:
            r0, r1, r2 = (read_bplr(os.path.join(out, d, names[0] + ".bin")) for d in ("batch", "single", "kv_f16"))
            k = min(len(r0["full"]), len(r1["full"]), len(r2["full"]))
            summary["variants_vs_batch"] = {
                "single_prefill_max_abs_logit_diff": float(abs(r0["full"][:k] - r1["full"][:k]).max()),
                "single_prefill_same_tokens": r0["gen"].tolist() == r1["gen"].tolist(),
                "kv_f16_max_abs_logit_diff": float(abs(r0["full"][:k] - r2["full"][:k]).max()),
                "kv_f16_same_tokens": r0["gen"].tolist() == r2["gen"].tolist()}
        except FileNotFoundError:
            pass
        summary["failures"] = list(FAILURES)
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False)
        print(f"  summary: {os.path.join(out, 'summary.json')} (CPU quantiser policy {summary['q8_0_activation_policy']})")
        for n, e in summary["prompts"].items():
            print(f"    {n}: {len(e['prompt_tokens'])} prompt tokens -> {len(e['generated_tokens'])} generated"
                  + (f": {e['generated_text'][:70]!r}" if 'generated_text' in e else ""))
        if "variants_vs_batch" in summary:
            print(f"    variants: {json.dumps(summary['variants_vs_batch'])}")
    if FAILURES:
        print("[reference] FAILED gates:")
        for f in FAILURES:
            print(f"  - {f}")
        raise SystemExit(1)
    print("[reference] All reference work is finished.")


if __name__ == "__main__":
    main()
