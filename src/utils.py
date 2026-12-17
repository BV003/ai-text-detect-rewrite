"""Shared data loading and metrics for detector experiments."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
EVAL_SPLITS = ["test", "test_ood_gpt", "test_ood_gpt_para", "raid_ood", "raid_attack"]


def load(split):
    with open(DATA / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def tpr_at_fpr(y, p, target=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(target, fpr, tpr))


def compute(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    return {
        "n": int(len(y)),
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "auroc": float(roc_auc_score(y, p)),
        "tpr@1%fpr": tpr_at_fpr(y, p),
    }


def by_group(rows, p, key):
    """AUROC-free per-group accuracy (groups may be single-class)."""
    out = {}
    for g in sorted({r[key] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r[key] == g]
        y = np.array([rows[i]["label"] for i in idx])
        pred = (np.asarray(p)[idx] >= 0.5).astype(int)
        out[g] = {"n": len(idx), "acc": float((pred == y).mean())}
    return out


def print_table(results):
    print(f"{'split':20s} {'n':>6s} {'acc':>6s} {'f1':>6s} {'auroc':>6s} {'tpr@1%':>7s}")
    for s, m in results.items():
        print(f"{s:20s} {m['n']:6d} {m['acc']:6.3f} {m['f1']:6.3f} {m['auroc']:6.3f} {m['tpr@1%fpr']:7.3f}")
