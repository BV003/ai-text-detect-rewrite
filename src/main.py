"""Entry point for the AI-text detector and the rewriter.

    python src/main.py predict "some text" "another text"     # score texts
    python src/main.py predict --file demo/samples.jsonl       # score a jsonl file ({"text": ...} per line)
    python src/main.py data                                     # build data/processed and splits/
    python src/main.py train [--epochs 2 ...]                   # fine-tune DeBERTa (GPU)
    python src/main.py baseline-tfidf
    python src/main.py baseline-ppl [--model gpt2]
    python src/main.py baseline-roberta                         # off-the-shelf HC3 RoBERTa detector
    python src/main.py rewriter-data                            # AI sources for training the rewriter
    python src/main.py stress-test [--detector deberta|roberta] # score rewrites in data/stress_test/

    python src/main.py rewrite "some AI text" [--method sft_dpo]   # rewrite texts with the trained rewriter
    python src/main.py rewriter-sft                             # stage 1: LoRA SFT of Qwen3.5-2B (GPU or MPS)
    python src/main.py rewriter-dpo --no-grad-ckpt              # stage 2: DPO on top of the SFT adapter
    python src/main.py rewriter-generate --method sft_dpo --input X.jsonl --out Y.jsonl
    python src/main.py rewriter-eval                            # test-set table -> results/rewriter/summary.json

Arguments after the command are passed to the underlying script.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
SCRIPTS = {
    "data": "build_dataset.py",
    "train": "train_detector.py",
    "baseline-tfidf": "baseline_tfidf.py",
    "baseline-ppl": "baseline_ppl.py",
    "baseline-roberta": "baseline_roberta.py",
    "rewriter-data": "build_rewriter_data.py",
    "stress-test": "eval_stress.py",
    "rewriter-sft": "rewriter_train_sft.py",
    "rewriter-dpo": "rewriter_train_dpo.py",
    "rewriter-generate": "rewriter_generate.py",
    "rewriter-eval": "rewriter_eval.py",
}
DEFAULT_MODEL = "eep596-ai-text/deberta-v3-ai-detector"


def predict(argv):
    from model import THRESHOLD, Detector

    ap = argparse.ArgumentParser(prog="main.py predict")
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--file", help="jsonl with a 'text' field per line")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF repo id or local path")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--out", help="write predictions to this jsonl")
    args = ap.parse_args(argv)

    rows = [{"text": t} for t in args.texts]
    if args.file:
        rows += [json.loads(line) for line in open(args.file) if line.strip()]
    if not rows:
        ap.error("give some texts or --file")

    det = Detector(args.model)
    probs = det.score([r["text"] for r in rows])
    out = []
    for r, p in zip(rows, probs):
        r = {**r, "p_ai": round(p, 4), "pred": "AI" if p >= args.threshold else "human"}
        out.append(r)
        print(f"{r['pred']:5s}  p_ai={p:.4f}  {r['text'][:70]!r}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", args.out)
    return out


def rewrite(argv):
    sys.path.insert(0, str(SRC))
    from model import Rewriter

    ap = argparse.ArgumentParser(prog="main.py rewrite")
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--file", help="jsonl with a 'text' field per line")
    ap.add_argument("--method", default="sft_dpo", choices=["prompt", "sft", "sft_dpo"])
    ap.add_argument("--adapters", default=None, help="HF repo id or local folder with sft_v3/ and dpo_v2/")
    ap.add_argument("--out", help="write rewrites to this jsonl")
    args = ap.parse_args(argv)

    rows = [{"text": t} for t in args.texts]
    if args.file:
        rows += [json.loads(line) for line in open(args.file) if line.strip()]
    if not rows:
        ap.error("give some texts or --file")
    outs = Rewriter(args.method, adapters=args.adapters).rewrite([r["text"] for r in rows])
    for r, t in zip(rows, outs):
        r["rewrite"] = t
        print(f"--- original:\n{r['text']}\n--- rewrite ({args.method}):\n{t}\n")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", args.out)
    return rows


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ["predict", "rewrite", *SCRIPTS]:
        print(__doc__)
        sys.exit(1)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "predict":
        predict(rest)
        return
    if cmd == "rewrite":
        rewrite(rest)
        return
    sys.path.insert(0, str(SRC))
    sys.argv = [SCRIPTS[cmd], *rest]
    runpy.run_path(str(SRC / SCRIPTS[cmd]), run_name="__main__")


if __name__ == "__main__":
    main()
