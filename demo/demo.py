"""Demo: load the trained detector and score the sample texts in demo/samples.jsonl.

    python demo/demo.py                                    # model from Hugging Face Hub
    python demo/demo.py --model checkpoints/deberta_v2/best  # local copy

Writes results/demo/predictions.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import THRESHOLD, Detector  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="eep596-ai-text/deberta-v3-ai-detector")
ap.add_argument("--samples", default=str(ROOT / "demo" / "samples.jsonl"))
ap.add_argument("--out", default=str(ROOT / "results" / "demo" / "predictions.jsonl"))
args = ap.parse_args()

rows = [json.loads(line) for line in open(args.samples) if line.strip()]
det = Detector(args.model)
probs = det.score([r["text"] for r in rows])

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
correct = 0
with open(args.out, "w") as f:
    print(f"{'id':16s} {'label':6s} {'pred':6s} {'P(AI)':>7s}")
    for r, p in zip(rows, probs):
        pred = "AI" if p >= THRESHOLD else "human"
        correct += pred == r.get("label")
        print(f"{r['id']:16s} {r.get('label', '?'):6s} {pred:6s} {p:7.4f}")
        f.write(json.dumps({"id": r["id"], "label": r.get("label"), "pred": pred, "p_ai": round(p, 4)}) + "\n")
print(f"\n{correct}/{len(rows)} correct (threshold {THRESHOLD}); wrote {args.out}")
