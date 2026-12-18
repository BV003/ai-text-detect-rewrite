"""Stage 1 of the rewriter: LoRA SFT of Qwen3.5-2B on (AI text -> meaning-preserving rewrite) pairs.

    python src/main.py rewriter-sft                     # defaults reproduce the released sft_v3 adapter
    python src/main.py rewriter-sft --pairs my.jsonl --out checkpoints/rewriter/my_sft

Each pair row: {"source_id", "input", "target", ...}; see data/rewriter_pairs/README.md.
- Runs on CUDA (bf16 if supported, else fp32 base) or Apple MPS (bf16). fp16 training gives NaNs with this model.
- Loss is computed on the target tokens only. A dev split (by a hash of source_id) gives a dev loss each epoch;
  the adapter with the lowest dev loss is saved to <out>/best, the final one to <out>/last.
- Hyperparameters, prompt and LoRA targets come from rewriter_config.py.
- The test set (data/stress_test/, results/rewriter/test_v1/) is evaluation-only and must never be used here.
"""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

import rewriter_config as C

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID, MODEL_REVISION, PROMPT, LORA_TARGETS, GENERATION = (
    C.MODEL_ID, C.MODEL_REVISION, C.PROMPT, C.LORA_TARGETS, C.GREEDY)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=[str(ROOT / "data/rewriter_pairs/sft_pairs.jsonl")])
    ap.add_argument("--out", default=str(ROOT / "checkpoints/rewriter/sft_v3"))
    ap.add_argument("--epochs", type=float, default=C.SFT["epochs"])
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; 0 = use epochs")
    ap.add_argument("--lr", type=float, default=C.SFT["lr"])
    ap.add_argument("--grad-accum", type=int, default=C.SFT["grad_accum"])
    ap.add_argument("--warmup-frac", type=float, default=C.SFT["warmup_frac"])
    ap.add_argument("--lora-r", type=int, default=C.SFT["lora_r"])
    ap.add_argument("--lora-alpha", type=int, default=C.SFT["lora_alpha"])
    ap.add_argument("--lora-dropout", type=float, default=C.SFT["lora_dropout"])
    ap.add_argument("--dev-frac", type=float, default=C.SFT["dev_frac"])
    ap.add_argument("--max-len", type=int, default=C.SFT["max_len"])
    ap.add_argument("--seed", type=int, default=C.SFT["seed"])
    ap.add_argument("--sample", type=int, default=4, help="greedy-generate this many dev inputs after training")
    return ap.parse_args()


def main():
    args = parse_args()
    if any("test_v1" in p or "stress_test" in p for p in args.pairs):
        raise SystemExit("the test set is evaluation-only")
    random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if torch.backends.mps.is_available():
        device, dtype = torch.device("mps"), torch.bfloat16
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    else:
        raise SystemExit("needs MPS or CUDA")

    pairs = [json.loads(l) for p in args.pairs for l in open(p, encoding="utf-8") if l.strip()]
    def is_dev(sid):
        return int(hashlib.sha256(f"{args.seed}:dev:{sid}".encode()).hexdigest()[:8], 16) / 2**32 < args.dev_frac
    dev = [p for p in pairs if is_dev(p["source_id"])]
    train = [p for p in pairs if not is_dev(p["source_id"])]
    if not dev:
        dev, train = train[:1], train[1:]

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tok = processor.tokenizer
    end_id = tok.convert_tokens_to_ids("<|im_end|>")

    def prompt_ids(text):
        rendered = processor.apply_chat_template(
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": f"<passage>\n{text}\n</passage>"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok(rendered, add_special_tokens=False)["input_ids"]

    def encode(p):
        a = prompt_ids(p["input"])
        b = tok(p["target"], add_special_tokens=False)["input_ids"] + [end_id]
        ids, labels = (a + b)[:args.max_len], ([-100] * len(a) + b)[:args.max_len]
        return torch.tensor([ids], device=device), torch.tensor([labels], device=device)

    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype).to(device)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    total = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    warmup = max(1, int(total * args.warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (total - s) / max(1, total - warmup)) if s >= warmup
        else (s + 1) / warmup)
    sync = torch.mps.synchronize if device.type == "mps" else torch.cuda.synchronize

    @torch.no_grad()
    def dev_loss():
        model.eval(); tot = n = 0
        for p in dev:
            ids, lab = encode(p)
            loss = model(input_ids=ids, labels=lab).loss
            k = int((lab != -100).sum()); tot += loss.item() * k; n += k
        model.train(); return tot / n

    config = {**vars(args), "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": device.type,
              "dtype": str(dtype), "prompt": PROMPT, "lora_targets": LORA_TARGETS, "train_pairs": len(train),
              "dev_pairs": len(dev), "total_steps": total, "warmup_steps": warmup,
              "dev_source_ids": [p["source_id"] for p in dev]}
    (out / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")
    log = open(out / "train_log.jsonl", "w")
    best = dev_loss()
    print(f"train {len(train)} dev {len(dev)} steps {total}; initial dev loss {best:.4f}", flush=True)
    log.write(json.dumps({"step": 0, "dev_loss": best}) + "\n")
    best = float("inf")
    model.train(); step, micro, started = 0, 0, time.perf_counter()
    order = []
    while step < total:
        if not order:
            order = list(range(len(train))); random.shuffle(order)
        ids, lab = encode(train[order.pop()])
        loss = model(input_ids=ids, labels=lab).loss / args.grad_accum
        loss.backward(); micro += 1
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            row = {"step": step, "train_loss": round(loss.item() * args.grad_accum, 4), "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.perf_counter() - started, 1)}
            if step % max(1, steps_per_epoch) == 0 or step == total:
                row["dev_loss"] = round(dev_loss(), 4)
                if row["dev_loss"] < best:
                    best = row["dev_loss"]; model.save_pretrained(out / "best")
            log.write(json.dumps(row) + "\n"); log.flush()
            print(row, flush=True)
    sync()
    model.save_pretrained(out / "last")
    print(f"best dev loss {best:.4f}; adapters in {out}", flush=True)

    if args.sample:
        model.eval()
        tok.padding_side = "left"
        with open(out / "dev_samples.jsonl", "w") as f:
            for p in dev[:args.sample]:
                ids = torch.tensor([prompt_ids(p["input"])], device=device)
                with torch.inference_mode():
                    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **GENERATION,
                                         eos_token_id=[end_id], pad_token_id=tok.pad_token_id)
                text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({"source_id": p["source_id"], "input": p["input"], "output": text,
                                    "target": p["target"]}, ensure_ascii=False) + "\n")
                print("\n--- INPUT:", p["input"][:300], "\n--- OUTPUT:", text[:300], flush=True)


if __name__ == "__main__":
    main()
