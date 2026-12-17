"""Score the rewriter stress test (test_v1) with a frozen detector and compare against RAID paraphrase.

    python src/main.py stress-test --detector deberta
    python src/main.py stress-test --detector roberta

Reads data/stress_test/detector_eval_test_v1/ (Zhelin's delivery: prompt, prompt_sampled, best_of_n, sft, sft_dpo);
every <method>.jsonl there is picked up automatically. The AI sources and the 300 human negatives are looked up
in data/processed by id and scored once. The older detector_stress_test_v1 layout still works via --data.

Reports, per method (original and every rewrite batch) against the same human rows:
  detection rate = TPR at the detector's threshold, AUROC, TPR@1%FPR (overall and per subset);
  paired change P(AI)(rewrite) - P(AI)(original) with a bootstrap 95% CI;
  paired comparison between batches (e.g. DPO vs prompt-only).
Reference: RAID's own paraphrase attack (raid_attack, attack=paraphrase) against unattacked RAID text
(a fixed sample of raid_ood), with the same detector and threshold.

The stress test is evaluation only: nothing here picks thresholds or checkpoints.
"""
import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from model import DETECTORS, Detector
from utils import DATA, tpr_at_fpr

ROOT = Path(__file__).resolve().parent.parent
STRESS = ROOT / "data" / "stress_test" / "detector_eval_test_v1"
SOURCE_SPLITS = {"mage_test": "test", "mage_test_ood_gpt": "test_ood_gpt", "raid_ood": "raid_ood"}
SHARED = ("original", "human")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_stress(root):
    """Rows as dicts with id, text, label, subset, method, original_id; plus the rewrite methods.
    Two layouts are read: detector_eval_test_v1 (test_v1_index.jsonl + one <method>.jsonl per rewriter, keyed by
    source id; sources and human negatives are looked up in data/processed) and the older stress-test layout."""
    root = Path(root)
    if (root / "test_v1_index.jsonl").exists():
        return load_eval_v1(root)
    return load_stress_old(root)


def load_eval_v1(root):
    index = load_jsonl(root / "test_v1_index.jsonl")
    want = {r["id"] for r in index}
    text = {}
    for split in set(SOURCE_SPLITS.values()):
        for r in load_jsonl(DATA / f"{split}.jsonl"):
            if r["id"] in want:
                text[r["id"]] = r["text"]
    rows = [{"id": r["id"], "text": text[r["id"]], "label": r["label"], "subset": r["subset"],
             "method": "original" if r["label"] == 1 else "human", "original_id": r["id"]} for r in index]
    subset = {r["id"]: r["subset"] for r in index}
    order = ["prompt", "prompt_sampled", "best_of_n", "sft", "sft_dpo"]
    files = sorted((p for p in root.glob("*.jsonl") if p.name != "test_v1_index.jsonl"),
                   key=lambda p: (order.index(p.stem) if p.stem in order else len(order), p.stem))
    methods = []
    for f in files:
        for r in load_jsonl(f):
            if r["method"] not in methods:
                methods.append(r["method"])
            rows.append({"id": f"{r['id']}:{r['method']}", "text": r["text"], "label": 1,
                         "subset": subset[r["id"]], "method": r["method"], "original_id": r["id"]})
    return rows, methods


def load_stress_old(root):
    """All rows, deduplicated by (id, method), plus the list of rewrite methods in folder order.
    (Two batches can produce the same rewrite text and therefore the same id.)"""
    rows, methods = {}, []
    for f in sorted(root.glob("*/*_detector_eval.jsonl")):
        for r in load_jsonl(f):
            if r["method"] not in SHARED and r["method"] not in methods:
                methods.append(r["method"])
            rows.setdefault((r["id"], r["method"]), r)
    return list(rows.values()), methods


def load_raid(n_clean, seed=0):
    para = [r for r in load_jsonl(DATA / "raid_attack.jsonl") if r["attack"] == "paraphrase"]
    clean_ai = [r for r in load_jsonl(DATA / "raid_ood.jsonl") if r["label"] == 1]
    clean_ai = random.Random(seed).sample(clean_ai, min(n_clean, len(clean_ai)))
    return [{**r, "method": "raid_paraphrase"} for r in para] + [{**r, "method": "raid_clean"} for r in clean_ai]


def binary(pos, neg, thr):
    """Detection metrics for AI scores `pos` against human scores `neg`."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    p = np.r_[pos, neg]
    return {
        "n_ai": int(len(pos)),
        "n_human": int(len(neg)),
        "detect_rate": float((pos >= thr).mean()),
        "human_fpr": float((neg >= thr).mean()),
        "auroc": float(roc_auc_score(y, p)),
        "tpr@1%fpr": tpr_at_fpr(y, p),
        "mean_p_ai": float(pos.mean()),
    }


def bootstrap_mean(d, n_boot=2000, seed=0):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"n": int(len(d)), "mean": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def paired(a, b, rows_by_subset, thr):
    """Change from scores `a` to `b` (both dicts keyed by original_id), overall and per subset."""
    out = {}
    for name, keys in rows_by_subset.items():
        keys = [k for k in keys if k in a and k in b]
        pa, pb = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
        out[name] = {**bootstrap_mean(pb - pa),
                     "evaded": float(((pa >= thr) & (pb < thr)).mean()),   # detected before, missed after
                     "caught": float(((pa < thr) & (pb >= thr)).mean())}   # missed before, detected after
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="deberta", help="deberta, roberta, or an HF repo id / local path")
    ap.add_argument("--threshold", type=float, help="default: the detector's own cutoff")
    ap.add_argument("--data", default=str(STRESS))
    ap.add_argument("--raid-clean", type=int, default=1000, help="unattacked RAID AI rows to sample")
    ap.add_argument("--out", help="default: results/stress_test/<detector>")
    ap.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    args = ap.parse_args()

    path, thr = DETECTORS.get(args.detector, (args.detector, 0.5))
    thr = args.threshold if args.threshold is not None else thr
    name = args.detector if args.detector in DETECTORS else Path(args.detector).name
    out = Path(args.out or ROOT / "results" / "stress_test" / name)
    out.mkdir(parents=True, exist_ok=True)

    rows, methods = load_stress(Path(args.data))
    raid = load_raid(args.raid_clean)
    det = Detector(path, device=args.device)
    print(f"{name}: scoring {len(rows)} stress-test rows ({', '.join(methods)}) + {len(raid)} RAID rows, thr={thr}")
    probs = det.score([r["text"] for r in rows + raid])
    for r, p in zip(rows + raid, probs):
        r["p_ai"] = p
    with open(out / "pred.jsonl", "w") as f:
        for r in rows + raid:
            f.write(json.dumps({k: r.get(k) for k in ("id", "method", "subset", "attack", "label",
                                                     "original_id", "p_ai")}) + "\n")

    subsets = ["all"] + sorted({r["subset"] for r in rows})
    pick = lambda m, s: [r["p_ai"] for r in rows if r["method"] == m and s in ("all", r["subset"])]

    res = {"detector": path, "threshold": thr, "methods": methods, "detection": {}, "paired_vs_original": {},
           "paired_between_methods": {}}
    for m in ["original", *methods]:
        res["detection"][m] = {s: binary(pick(m, s), pick("human", s), thr) for s in subsets}

    # paired by source: original id -> score
    orig = {r["id"]: r["p_ai"] for r in rows if r["method"] == "original"}
    by_subset = {s: [r["id"] for r in rows if r["method"] == "original" and s in ("all", r["subset"])]
                 for s in subsets}
    rewrites = {m: {r["original_id"]: r["p_ai"] for r in rows if r["method"] == m} for m in methods}
    for m in methods:
        res["paired_vs_original"][m] = paired(orig, rewrites[m], by_subset, thr)
    for a, b in combinations(methods, 2):
        res["paired_between_methods"][f"{b} - {a}"] = paired(rewrites[a], rewrites[b], by_subset, thr)

    # RAID reference: unattacked AI -> paraphrased AI, both against RAID paraphrase-attack human rows
    raid_h = [r["p_ai"] for r in raid if r["method"] == "raid_paraphrase" and r["label"] == 0]
    raid_ai = lambda m: [r["p_ai"] for r in raid if r["method"] == m and r["label"] == 1]
    res["raid_reference"] = {"clean": binary(raid_ai("raid_clean"), raid_h, thr),
                             "paraphrase": binary(raid_ai("raid_paraphrase"), raid_h, thr)}

    with open(out / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    report(res)
    print("wrote", out)


def report(res):
    thr = res["threshold"]
    print(f"\nDetection vs the same 300 human rows (thr {thr})")
    print(f"{'method':26s} {'subset':18s} {'detect':>7s} {'auroc':>6s} {'tpr@1%':>7s} {'mean_p':>7s}")
    for m, d in res["detection"].items():
        for s, v in d.items():
            print(f"{m:26s} {s:18s} {v['detect_rate']:7.3f} {v['auroc']:6.3f} {v['tpr@1%fpr']:7.3f} {v['mean_p_ai']:7.3f}")
    h = res["detection"]["original"]["all"]
    print(f"human false-positive rate: {h['human_fpr']:.3f}")

    print("\nPaired change in P(AI), rewrite - original (all sources)")
    for m, d in res["paired_vs_original"].items():
        v = d["all"]
        print(f"{m:26s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  evaded {v['evaded']:.3f}")
    for k, d in res["paired_between_methods"].items():
        v = d["all"]
        print(f"{k:52s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")

    r = res["raid_reference"]
    print(f"\nRAID reference: detect {r['clean']['detect_rate']:.3f} -> {r['paraphrase']['detect_rate']:.3f}"
          f" (paraphrase AUROC {r['paraphrase']['auroc']:.3f}, n_ai {r['paraphrase']['n_ai']})")
    o = res["detection"]["original"]["all"]["detect_rate"]
    for m in res["methods"]:
        print(f"test_v1 {m}: detect {o:.3f} -> {res['detection'][m]['all']['detect_rate']:.3f}")


if __name__ == "__main__":
    main()
