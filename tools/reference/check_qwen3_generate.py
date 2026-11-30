#!/usr/bin/env python3
"""Gates for the engine's whole-model runs (tests/native/test_qwen3.c generate) against llama.cpp.

  check_qwen3_generate.py RESULT.json DEQ.json [--same-as OTHER_RESULT.json LABEL]    exit code 1 if a gate fails

DEQ.json is the reference pipeline's whole-model comparison for the same prompt (reference/<id>/deq/):
how far the independent float64 Qwen3, with llama.cpp's activation quantisation emulated, lands from
llama.cpp. Over 28 layers a last-bit difference in a float32 sum flips a quantised activation now and
then, and the flips grow, so any implementation that does not repeat llama.cpp's float32 summation order
exactly ends up at a prompt-dependent distance from it; the engine's scalar and SIMD builds, which differ
only in the order of additions inside the matmul kernel, land at different distances too. Correctness of
every operation is established by the layer-local check; these gates catch integration errors (positions,
the KV cache, batching, decoding), which move the logits far more than rounding does:

  * the median relative L2 of the rows with stored logits at most max(1e-3, 2 x the reference's median)
    (the tight gate: the engine, scalar or SIMD, measures 0.87 to 1.1 times the reference);
  * the largest KL(P_llama || P_engine) at temperature 1 at most max(1e-3, 10 x the reference's largest)
    (a gross-error gate: the largest KL comes from one row and varies by a factor of 2 with summation
    order alone);
  * top-1 equal to llama.cpp's on every teacher-forced row unless the disagreement is within the row's
    own rounding noise: llama.cpp's gap between the two tokens plus ours is at most K * sqrt(2) * sd,
    where sd is the standard deviation over the vocabulary of (ours - llama.cpp) on that row (on rows
    without stored logits, the median sd of the run); K = 4, so a disagreement needs a 4-sigma
    excursion of the difference of two tokens' noise to be excused;
  * free-running greedy decoding equal to llama.cpp's for every generated token, or diverging only at a
    position whose teacher-forced row meets that same condition;
  * with --same-as: the teacher-forced logits bit-identical to the other run's (single-token prefill must
    equal batched prefill exactly, as it does in llama.cpp for Q8_0; the scalar WebAssembly build must
    equal the native engine exactly). LABEL names the other run in the output.
"""
import json
import statistics
import sys

K_SIGMA = 4.0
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
kl_bound, rel_bound = max(1e-3, 10 * ref["max_kl"]), max(1e-3, 2 * ref["median_rel_l2"])
sds = [r["noise_sd"] for r in full]
sd_med = statistics.median(sds) if sds else 0.0


def excused(r):
    """A top-1 disagreement within the row's own rounding noise."""
    sd = r.get("noise_sd", sd_med)
    return r["llama_gap"] + r["ours_gap"] <= K_SIGMA * 2 ** 0.5 * sd
if kl_max > kl_bound:
    problems.append(f"KL {kl_max:.2e} above {kl_bound:.2e}")
if rel_med > rel_bound:
    problems.append(f"median relative L2 {rel_med:.2e} above {rel_bound:.2e}")
dis = [(i, r) for i, r in enumerate(tf) if r["top1_ours"] != r["top1_llama"]]
hard = [(i, r) for i, r in dis if not excused(r)]
if hard:
    i0, r0 = hard[0]
    problems.append(f"teacher-forced top-1 differs on {len(hard)} row(s) beyond the rounding noise, first row {i0} "
                    f"(gaps {r0['llama_gap']:.3f} + {r0['ours_gap']:.3f}, noise sd {r0.get('noise_sd', sd_med):.3f})")
agree, n_gen = d["greedy_agree_prefix"], d["n_gen"]
greedy_note = f"{agree}/{n_gen}"
if agree < n_gen:
    row = d["n_prompt"] - 1 + agree
    rr = tf[row] if row < len(tf) else None
    # the engine computes the same logits batched or token by token, so the divergence shows as a
    # teacher-forced disagreement on that row
    if rr is None or rr["top1_ours"] == rr["top1_llama"] or not excused(rr):
        problems.append(f"greedy diverges at token {agree}, which is not within the rounding noise")
    else:
        greedy_note += f" (diverges within the rounding noise: gaps {rr['llama_gap']:.3f} + {rr['ours_gap']:.3f})"
same_note = ""
if same:
    if json.load(open(same))["logits_hash"] != d["logits_hash"]:
        problems.append(f"logits not bit-identical to {same_label}")
    else:
        same_note = f"; logits bit-identical to {same_label}"
print(f"greedy {greedy_note}; teacher-forced top-1 {len(tf) - len(dis)}/{len(tf)}"
      f"{f' ({len(dis)} within noise)' if dis and not hard else ''}; noise sd {sd_med:.3f}; KL max {kl_max:.1e} (reference {ref['max_kl']:.1e}, bound {kl_bound:.1e}); "
      f"rel L2 median {rel_med:.1e} (reference {ref['median_rel_l2']:.1e}){same_note}"
      f"{'; ' + d['tokenizer'] if 'tokenizer' in d else ''}; {d['seconds_teacher_forced'] + d['seconds_greedy']:.1f} s"
      + ("" if not problems else " - FAILED: " + "; ".join(problems)))
sys.exit(1 if problems else 0)
