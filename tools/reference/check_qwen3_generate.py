#!/usr/bin/env python3
"""Gates for the engine's whole-model runs (tests/native/test_qwen3.c generate) against llama.cpp.

  check_qwen3_generate.py RESULT.json DEQ.json [--same-as OTHER_RESULT.json LABEL]    exit code 1 if a gate fails

DEQ.json is the reference pipeline's whole-model comparison for the same prompt (reference/<id>/deq/):
how far the independent float64 Qwen3, with llama.cpp's activation quantisation emulated, lands from
llama.cpp. Over 28 layers a last-bit difference in a float32 sum flips a quantised activation now and
then, and the flips grow, so any implementation that does not repeat llama.cpp's float32 summation order
exactly ends up at a prompt-dependent distance from it (the layer-local check shows each operation agrees;
the whole model cannot). That distance, measured on the same prompt by an implementation that shares no
code with the engine, is the scale for the logit gates:

  * KL(P_llama || P_engine) at temperature 1, the largest over the rows with stored logits, at most
    max(1e-3, 3 x the reference's largest KL);
  * the median relative L2 of those rows at most max(1e-3, 2 x the reference's median);
  * teacher-forced top-1 equal to llama.cpp's on every row where llama.cpp's top-1 leads its top-2 by at
    least NEAR_TIE logits (closer rows are counted, not failed);
  * free-running greedy decoding equal to llama.cpp's for every generated token, or diverging only at a
    position where llama.cpp's top-2 were within NEAR_TIE;
  * with --same-as: the teacher-forced logits bit-identical to the other run's (single-token prefill must
    equal batched prefill exactly, as it does in llama.cpp for Q8_0; the scalar WebAssembly build must
    equal the native engine exactly). LABEL names the other run in the output.
"""
import json
import statistics
import sys

NEAR_TIE = 0.1
args = sys.argv[1:]
same = same_label = None
if "--same-as" in args:
    k = args.index("--same-as"); same, same_label = args[k + 1], args[k + 2]; del args[k:k + 3]
d, ref = json.load(open(args[0])), json.load(open(args[1]))["emulated"]
tf, problems = d["teacher_forced"], []
full = [r for r in tf if "kl" in r]
kl_max = max((r["kl"] for r in full), default=0.0)
rel = [r["rel_l2"] for r in full]
rel_med = statistics.median(rel) if rel else 0.0
kl_bound, rel_bound = max(1e-3, 3 * ref["max_kl"]), max(1e-3, 2 * ref["median_rel_l2"])
if kl_max > kl_bound:
    problems.append(f"KL {kl_max:.2e} above {kl_bound:.2e}")
if rel_med > rel_bound:
    problems.append(f"median relative L2 {rel_med:.2e} above {rel_bound:.2e}")
dis = [(i, r) for i, r in enumerate(tf) if r["top1_ours"] != r["top1_llama"]]
hard = [(i, r) for i, r in dis if r["llama_margin"] >= NEAR_TIE]
if hard:
    problems.append(f"teacher-forced top-1 differs on {len(hard)} row(s) with a clear llama.cpp margin, first row {hard[0][0]} "
                    f"(margin {hard[0][1]['llama_margin']:.3f})")
agree, n_gen = d["greedy_agree_prefix"], d["n_gen"]
greedy_note = f"{agree}/{n_gen}"
if agree < n_gen:
    row = d["n_prompt"] - 1 + agree
    margin = tf[row]["llama_margin"] if row < len(tf) else None
    if margin is None or margin >= NEAR_TIE:
        problems.append(f"greedy diverges at token {agree} where llama.cpp's margin is {margin}")
    else:
        greedy_note += f" (diverges at a near-tie, margin {margin:.3f})"
same_note = ""
if same:
    if json.load(open(same))["logits_hash"] != d["logits_hash"]:
        problems.append(f"logits not bit-identical to {same_label}")
    else:
        same_note = f"; logits bit-identical to {same_label}"
print(f"greedy {greedy_note}; teacher-forced top-1 {len(tf) - len(dis)}/{len(tf)}"
      f"{f' ({len(dis)} near-tie)' if dis and not hard else ''}; KL max {kl_max:.1e} (reference {ref['max_kl']:.1e}, bound {kl_bound:.1e}); "
      f"rel L2 median {rel_med:.1e} (reference {ref['median_rel_l2']:.1e}){same_note}"
      f"{'; ' + d['tokenizer'] if 'tokenizer' in d else ''}; {d['seconds_teacher_forced'] + d['seconds_greedy']:.1f} s"
      + ("" if not problems else " - FAILED: " + "; ".join(problems)))
sys.exit(1 if problems else 0)
