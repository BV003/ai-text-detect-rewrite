"""Rewriter results on the test set: detection, meaning kept, and the two together. EVALUATION ONLY.

    python src/main.py rewriter-eval        # -> results/rewriter/summary.json and a printed table

Inputs (all in the repository):
  results/stress_test/deberta/pred.jsonl     frozen-detector P(AI) for every original and rewrite (`stress-test`)
  results/rewriter/meaning_review/*.jsonl    blind meaning verdict ("same" / "different") for every rewrite
  results/rewriter/test_v1/*.jsonl           the rewrites themselves (300 AI test passages x 5 methods)

Definitions:
  still flagged   rewrite P(AI) >= THRESHOLD (0.997), over all 300 passages
  evades          the original is flagged (271 of 300) and its rewrite is not
  meaning kept    the blind review judged the rewrite to mean the same as the original
  evade + keep    evades and meaning kept: the main success count
Best-of-N only selects candidates the review judged "same", so all its picks count as meaning kept; a second blind
review of 50 of its picks (meaning_review/best_of_n_recheck.jsonl) checks that. Paired comparisons use an exact
McNemar test on the same 300 passages.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

from model import THRESHOLD

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "rewriter"
PRED = ROOT / "results" / "stress_test" / "deberta" / "pred.jsonl"
METHODS = ["prompt", "prompt_sampled", "best_of_n", "sft", "sft_dpo"]


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def mcnemar(a, b):
    """Exact McNemar p-value for two paired boolean lists."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0   # two-sided exact binomial
    return {"only_first": only_a, "only_second": only_b, "p": p}


def main():
    p_ai = defaultdict(dict)
    for r in jsonl(PRED):
        if r["method"] in ["original"] + METHODS:
            p_ai[r["method"]][r.get("original_id") or r["id"]] = r["p_ai"]
    ids = sorted(p_ai["original"])
    flagged = {i for i in ids if p_ai["original"][i] >= THRESHOLD}

    summary, success, kept = {"threshold": THRESHOLD, "passages": len(ids), "originals_flagged": len(flagged),
                              "methods": {}}, {}, {}
    for m in METHODS:
        review = RES / "meaning_review" / f"{m}.jsonl"
        verdict = {r["id"]: r["verdict"] for r in jsonl(review)} if review.exists() else {}
        kept[m] = [verdict.get(i, "same") == "same" for i in ids]   # best_of_n: "same" by construction
        evades = [i in flagged and p_ai[m][i] < THRESHOLD for i in ids]
        success[m] = [e and k for e, k in zip(evades, kept[m])]
        summary["methods"][m] = {
            "still_flagged": round(sum(p_ai[m][i] >= THRESHOLD for i in ids) / len(ids), 4),
            "evades": sum(evades),
            "meaning_kept": round(sum(kept[m]) / len(ids), 4) if verdict else None,
            "evade_and_keep": sum(success[m]),
        }
    recheck = jsonl(RES / "meaning_review" / "best_of_n_recheck.jsonl")
    summary["best_of_n_recheck"] = {"n": len(recheck), "same": sum(r["verdict"] == "same" for r in recheck)}
    summary["sft_vs_sft_dpo"] = {"meaning_kept": mcnemar(kept["sft"], kept["sft_dpo"]),
                                 "evade_and_keep": mcnemar(success["sft"], success["sft_dpo"])}
    summary["prompt_vs_sft_dpo"] = {"evade_and_keep": mcnemar(success["prompt"], success["sft_dpo"])}

    print(f"originals flagged: {len(flagged)}/{len(ids)} (threshold {THRESHOLD})\n")
    print(f"{'method':15s} {'still flagged':>13s} {'evades':>7s} {'meaning kept':>13s} {'evade+keep':>11s}")
    for m, s in summary["methods"].items():
        mk = f"{s['meaning_kept']:.0%}" if s["meaning_kept"] is not None else "by design"
        print(f"{m:15s} {s['still_flagged']:13.1%} {s['evades']:7d} {mk:>13s} {s['evade_and_keep']:11d}")
    print(f"\nbest-of-N recheck: {summary['best_of_n_recheck']['same']}/{len(recheck)} picks judged 'same' again")
    for k, v in summary["sft_vs_sft_dpo"].items():
        print(f"SFT vs SFT+DPO, {k}: only SFT {v['only_first']}, only SFT+DPO {v['only_second']}, "
              f"McNemar p = {v['p']:.2g}")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nwrote", RES / "summary.json")


if __name__ == "__main__":
    main()
