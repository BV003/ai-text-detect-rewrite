"""Off-the-shelf detector baseline: Hello-SimpleAI/chatgpt-detector-roberta (trained on HC3), no fine-tuning.

    python src/main.py baseline-roberta [--device cpu]

Scores every evaluation split with the public checkpoint at its own cutoff (0.5) and writes
results/baseline_roberta/{results.json, pred_<split>.jsonl}. A split whose predictions already exist is reused,
so an interrupted run resumes.
"""
import argparse
import json
from pathlib import Path

from model import ROBERTA, Detector
from utils import EVAL_SPLITS, compute, load, print_table

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--out", default=str(ROOT / "results" / "baseline_roberta"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    det = None
    results = {}
    for split in EVAL_SPLITS:
        rows = load(split)
        pred_file = out / f"pred_{split}.jsonl"
        if pred_file.exists():
            probs = [json.loads(l)["p_ai"] for l in open(pred_file)]
        else:
            det = det or Detector(ROBERTA, device=args.device)
            print(f"scoring {split} ({len(rows)})", flush=True)
            probs = det.score([r["text"] for r in rows])
            with open(pred_file, "w") as f:
                for r, p in zip(rows, probs):
                    f.write(json.dumps({"id": r["id"], "label": r["label"], "p_ai": p}) + "\n")
        results[split] = compute([r["label"] for r in rows], probs, thr=0.5)
        print_table({split: results[split]})

    with open(out / "results.json", "w") as f:
        json.dump({"model": ROBERTA, "threshold": 0.5, "results": results}, f, indent=2)
    print_table(results)


if __name__ == "__main__":
    main()
