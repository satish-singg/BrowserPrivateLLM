#!/usr/bin/env python3
"""Gates for the engine's whole-model runs (tests/native/test_qwen3.c generate) against llama.cpp.

  check_qwen3_generate.py RESULT.json        exit code 1 if a gate fails

Gates (KL and top-1 agreement, not relative L2: one quantisation flip early in a row moves its logits by
up to about 1e-2 in relative L2 while leaving the distribution and the top token unchanged, as the
layer-local check shows):
  * KL(P_llama || P_engine) at temperature 1 at most 1e-3 on every row with stored full logits;
  * teacher-forced top-1 equal to llama.cpp's on every row where llama.cpp's top-1 leads its top-2 by at
    least NEAR_TIE logits (rows closer than that are counted and listed, not failed);
  * free-running greedy decoding equal to llama.cpp's for every generated token, or diverging only at a
    position where llama.cpp's own top-2 were within NEAR_TIE (after which the texts legitimately differ).
"""
import json
import statistics
import sys

KL_MAX, NEAR_TIE = 1e-3, 0.1
d = json.load(open(sys.argv[1]))
tf, problems = d["teacher_forced"], []
full = [r for r in tf if "kl" in r]
kl_max = max((r["kl"] for r in full), default=0.0)
if kl_max > KL_MAX:
    problems.append(f"KL {kl_max:.2e} above {KL_MAX:g}")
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
rel = [r["rel_l2"] for r in full]
print(f"greedy {greedy_note}; teacher-forced top-1 {len(tf) - len(dis)}/{len(tf)}"
      f"{f' ({len(dis)} near-tie)' if dis and not hard else ''}; KL max {kl_max:.1e}; rel L2 median {statistics.median(rel) if rel else 0:.1e} "
      f"max {max(rel, default=0):.1e} (reported); {d['seconds_teacher_forced'] + d['seconds_greedy']:.1f} s"
      + ("" if not problems else " - FAILED: " + "; ".join(problems)))
sys.exit(1 if problems else 0)
