"""Baseline: perplexity features from a small causal LM (default GPT-2).

Per text: mean token NLL and std of token NLL (burstiness). A 2-feature logistic
regression is fit on a train subset to turn them into P(AI) and a threshold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import EVAL_SPLITS, compute, load, print_table

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2")
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--n_fit", type=int, default=5000)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = ROOT / "results" / f"baseline_ppl_{args.model.split('/')[-1]}"
OUT.mkdir(parents=True, exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "right"
lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev == "cuda" else None).to(dev).eval()


@torch.no_grad()
def feats(texts):
    out = []
    order = np.argsort([len(t) for t in texts])
    res = [None] * len(texts)
    for i in range(0, len(texts), args.bs):
        idx = order[i:i + args.bs]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len).to(dev)
        logits = lm(**enc).logits[:, :-1].float()
        tgt = enc.input_ids[:, 1:]
        mask = enc.attention_mask[:, 1:].float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none") * mask
        n = mask.sum(1).clamp(min=1)
        mean = nll.sum(1) / n
        std = (((nll - mean[:, None]) ** 2 * mask).sum(1) / n).sqrt()
        for k, j in enumerate(idx):
            res[j] = (mean[k].item(), std[k].item())
    return np.array(res)


rng = np.random.default_rng(0)
train = load("train")
fit_rows = [train[i] for i in rng.permutation(len(train))[: args.n_fit]]
Xf = feats([r["text"] for r in fit_rows])
clf = LogisticRegression().fit(Xf, [r["label"] for r in fit_rows])
print("coef (mean_nll, std_nll):", clf.coef_[0], "intercept:", clf.intercept_[0])

results = {}
for s in ["valid"] + EVAL_SPLITS:
    rows = load(s)
    if args.limit:
        rows = rows[: args.limit]
    X = feats([r["text"] for r in rows])
    p = clf.predict_proba(X)[:, 1]
    results[s] = compute([r["label"] for r in rows], p)
    results[s]["auroc_neg_ppl_only"] = compute([r["label"] for r in rows], -X[:, 0])["auroc"]
    print(s, results[s])
print_table(results)
(OUT / "results.json").write_text(json.dumps(
    {"args": vars(args), "coef": clf.coef_[0].tolist(), "results": results}, indent=2))
