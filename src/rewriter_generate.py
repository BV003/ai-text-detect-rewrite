"""Rewrite a file of AI passages with one rewriter method.

    python src/main.py rewriter-generate --method sft_dpo --input demo/samples.jsonl --out results/my_rewrites.jsonl
    python src/main.py rewriter-generate --method best_of_n --input ... --out ...   # 8 sampled candidates + P(AI)

Input: jsonl with "id" and "text" (or the field given by --text-field). Output: one line per input,
{"id", "method", "orig", "text"} like results/rewriter/test_v1/<method>.jsonl.

Methods (all Qwen3.5-2B with the prompt in rewriter_config.py):
  prompt          base model, greedy
  prompt_sampled  base model, one sampled rewrite (temperature 0.7, top-p 0.8, top-k 20)
  sft             SFT LoRA, greedy
  sft_dpo         SFT merged + DPO LoRA, greedy (the final rewriter)
  best_of_n       N sampled base-model candidates, each scored by the frozen detector. Writes every candidate,
                  sorted by P(AI). The released best_of_n.jsonl then took, per passage, the lowest-P(AI)
                  candidate that a blind meaning review judged "same" (see results/rewriter/README.md); pass
                  --verdicts to apply that selection here.

To reproduce the released test rewrites, use --input results/rewriter/test_v1/prompt.jsonl --text-field orig.
Greedy outputs can differ slightly across devices and dtypes (released: float16 on Apple MPS, batch 8).
"""
import argparse
import json
import sys
from pathlib import Path

import rewriter_config as C
from model import THRESHOLD, Detector, Rewriter

DETECTOR = "eep596-ai-text/deberta-v3-ai-detector"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="main.py rewriter-generate")
    ap.add_argument("--method", required=True, choices=["prompt", "prompt_sampled", "sft", "sft_dpo", "best_of_n"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--adapters", default=None, help="Hub repo or local folder with sft_v3/ and dpo_v2/")
    ap.add_argument("--n", type=int, default=C.BEST_OF_N, help="candidates per passage for best_of_n")
    ap.add_argument("--verdicts", default=None,
                    help="best_of_n only: jsonl of {id, k, verdict}; picks the lowest-P(AI) 'same' candidate")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    texts = [r[args.text_field] for r in rows]
    base_method = {"prompt_sampled": "prompt", "best_of_n": "prompt"}.get(args.method, args.method)
    rw = Rewriter(base_method, adapters=args.adapters)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.method in ("prompt", "sft", "sft_dpo"):
        outs = rw.rewrite(texts, batch_size=args.batch_size)
    elif args.method == "prompt_sampled":
        outs = [c[0] for c in rw.rewrite(texts, sample=True, n=1, batch_size=args.batch_size)]
    else:
        cands = rw.rewrite(texts, sample=True, n=args.n, batch_size=max(1, args.batch_size // args.n))
        del rw
        det = Detector(DETECTOR)
        flat = det.score([c for cs in cands for c in cs])
        verdict = {}
        if args.verdicts:
            for v in map(json.loads, open(args.verdicts, encoding="utf-8")):
                verdict[(v["id"], v["k"])] = v["verdict"]
        outs, cand_path = [], Path(args.out).with_suffix(".candidates.jsonl")
        with open(cand_path, "w", encoding="utf-8") as f:
            for i, (r, cs) in enumerate(zip(rows, cands)):
                scored = sorted(({"k": k, "text": c, "p_ai": flat[i * args.n + k]} for k, c in enumerate(cs)),
                                key=lambda c: c["p_ai"])
                f.write(json.dumps({"id": r["id"], "orig": r[args.text_field], "candidates": scored},
                                   ensure_ascii=False) + "\n")
                keep = [c for c in scored if c["text"].strip() == r[args.text_field].strip()
                        or verdict.get((r["id"], c["k"])) == "same"]
                # Without verdicts, fall back to the lowest-P(AI) candidate (not meaning-checked).
                outs.append((keep or (scored if not args.verdicts else [{"text": r[args.text_field]}]))[0]["text"])
        print(f"wrote {cand_path} (all candidates with P(AI); flagged at >= {THRESHOLD})")

    with open(args.out, "w", encoding="utf-8") as f:
        for r, t in zip(rows, outs):
            f.write(json.dumps({"id": r["id"], "method": args.method, "orig": r[args.text_field], "text": t},
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(outs)} rewrites to {args.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
