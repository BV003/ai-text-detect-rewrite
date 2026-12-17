"""Demo: rewrite the AI samples in demo/samples.jsonl with the trained rewriter, then score before and after.

    python demo/rewriter_demo.py                                  # adapters from the Hugging Face Hub
    python demo/rewriter_demo.py --adapters checkpoints/rewriter  # local copy with sft_v3/ and dpo_v2/
    python demo/rewriter_demo.py --method prompt                  # prompt-only baseline for comparison

Loads Qwen3.5-2B with the SFT + DPO LoRA adapters, rewrites every sample labeled "AI", scores the original and the
rewrite with the frozen detector, and writes results/demo/rewrites.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import THRESHOLD, Detector, Rewriter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="sft_dpo", choices=["prompt", "sft", "sft_dpo"])
ap.add_argument("--adapters", default=None, help="HF repo id or local folder (default: rewriter_config.ADAPTER_REPO)")
ap.add_argument("--detector", default="eep596-ai-text/deberta-v3-ai-detector")
ap.add_argument("--samples", default=str(ROOT / "demo" / "samples.jsonl"))
ap.add_argument("--out", default=str(ROOT / "results" / "demo" / "rewrites.jsonl"))
args = ap.parse_args()

rows = [r for r in map(json.loads, open(args.samples)) if r.get("label") == "AI"]
rewriter = Rewriter(args.method, adapters=args.adapters)
rewrites = rewriter.rewrite([r["text"] for r in rows])
del rewriter

det = Detector(args.detector)
before = det.score([r["text"] for r in rows])
after = det.score(rewrites)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for r, t, b, a in zip(rows, rewrites, before, after):
        print(f"=== {r['id']}\n--- original  (P(AI) {b:.4f}, {'AI' if b >= THRESHOLD else 'human'})\n{r['text']}\n"
              f"--- rewrite   (P(AI) {a:.4f}, {'AI' if a >= THRESHOLD else 'human'})\n{t}\n")
        f.write(json.dumps({"id": r["id"], "method": args.method, "orig": r["text"], "rewrite": t,
                            "p_ai_orig": round(b, 4), "p_ai_rewrite": round(a, 4)}, ensure_ascii=False) + "\n")
print(f"{'id':16s} {'P(AI) before':>12s} {'P(AI) after':>12s}")
for r, b, a in zip(rows, before, after):
    print(f"{r['id']:16s} {b:12.4f} {a:12.4f}")
print(f"\nflagged before: {sum(b >= THRESHOLD for b in before)}/{len(rows)}, "
      f"after: {sum(a >= THRESHOLD for a in after)}/{len(rows)} (threshold {THRESHOLD}); wrote {args.out}")
