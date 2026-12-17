"""Baseline: TF-IDF (word 1-2gram + char 3-5gram) + logistic regression."""
import json
from pathlib import Path

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from utils import EVAL_SPLITS, compute, load, print_table

OUT = Path(__file__).resolve().parent.parent / "results" / "baseline_tfidf"
OUT.mkdir(parents=True, exist_ok=True)

train, valid = load("train"), load("valid")
word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=200_000,
                       sublinear_tf=True)
texts = [r["text"] for r in train]
X = hstack([word.fit_transform(texts), char.fit_transform(texts)]).tocsr()
y = [r["label"] for r in train]


def feats(rows):
    t = [r["text"] for r in rows]
    return hstack([word.transform(t), char.transform(t)]).tocsr()


# pick C on valid
Xv, yv = feats(valid), [r["label"] for r in valid]
best = None
for C in (0.5, 2.0, 8.0):
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
    clf.fit(X, y)
    m = compute(yv, clf.predict_proba(Xv)[:, 1])
    print(f"C={C}: valid auroc={m['auroc']:.4f} acc={m['acc']:.4f}")
    if best is None or m["auroc"] > best[0]:
        best = (m["auroc"], C, clf)
_, C, clf = best
print("best C =", C)

results = {"valid": compute(yv, clf.predict_proba(Xv)[:, 1])}
for s in EVAL_SPLITS:
    rows = load(s)
    results[s] = compute([r["label"] for r in rows], clf.predict_proba(feats(rows))[:, 1])
print_table(results)
(OUT / "results.json").write_text(json.dumps({"C": C, "results": results}, indent=2))
