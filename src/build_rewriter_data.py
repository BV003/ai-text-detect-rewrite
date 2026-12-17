"""AI source passages for training the rewriter, kept apart from the stress test.

    python src/main.py rewriter-data [--per-domain 500 --dev 300]

  data/rewriter/train.jsonl  AI rows from the detector's train split  -> rewriter training (SFT / DPO prompts)
  data/rewriter/dev.jsonl    AI rows from the detector's valid split  -> rewriter checkpoint / prompt selection

Evaluation uses data/stress_test/detector_stress_test_v1 (test_v1), whose sources come only from the
evaluation splits (test, test_ood_gpt, raid_ood), so the three sets never share a passage.
Filters match test_v1: 70-200 words, ends like a complete sentence, not repetitive, no tiny generators.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from utils import load

OUT = Path(__file__).resolve().parent.parent / "data" / "rewriter"
SMALL = {"opt_125m", "opt_350m", "opt_1.3b", "opt_iml_max_1.3b", "flan_t5_small", "flan_t5_base", "flan_t5_large"}


def keep(r):
    words = r["text"].split()
    if r["label"] != 1 or r["generator"] in SMALL or not 70 <= len(words) <= 200:
        return False
    if not r["text"].rstrip().endswith((".", "!", "?", '"', "'", ")")):
        return False
    trigrams = list(zip(words, words[1:], words[2:]))
    return len(set(trigrams)) / len(trigrams) >= 0.9


def sample(rows, per_domain, total, rng):
    by_dom = defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    if total:  # spread `total` evenly over domains
        per_domain = -(-total // len(by_dom))
    out = []
    for d in sorted(by_dom):
        rng.shuffle(by_dom[d])
        out += by_dom[d][:per_domain]
    rng.shuffle(out)
    return out[:total] if total else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=500, help="max train rows per domain")
    ap.add_argument("--dev", type=int, default=300)
    ap.add_argument("--seed", type=int, default=596)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, split, kw in [("train", "train", {"per_domain": args.per_domain, "total": 0}),
                            ("dev", "valid", {"per_domain": 0, "total": args.dev})]:
        rows = [r for r in load(split) if keep(r)]
        picked = sample(rows, rng=rng, **kw)
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in picked:
                f.write(json.dumps({**r, "split": split}, ensure_ascii=False) + "\n")
        doms = defaultdict(int)
        for r in picked:
            doms[r["domain"]] += 1
        print(f"{name}: {len(picked)} of {len(rows)} passing rows from {split} -> {OUT / name}.jsonl  {dict(doms)}")


if __name__ == "__main__":
    main()
