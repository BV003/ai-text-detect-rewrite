"""Fine-tune DeBERTa-v3-base as a binary AI-text detector, then evaluate on all splits.

Resumes automatically from the last checkpoint in --out (safe on preemptible partitions).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint

from utils import EVAL_SPLITS, by_group, compute, load, print_table

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="microsoft/deberta-v3-base")
ap.add_argument("--out", default=str(ROOT / "checkpoints" / "deberta_v2"),
                help="checkpoints and best model; metrics/predictions go to results/<same name>")
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--limit", type=int, default=0, help="debug: use only N train/valid rows")
ap.add_argument("--report_to", default="none")
ap.add_argument("--precision", choices=["fp32", "bf16"], default="bf16",
                help="bf16 autocast with fp32 master weights; fp32 uses TF32 matmuls")
args = ap.parse_args()

bf16 = args.precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
tok = AutoTokenizer.from_pretrained(args.model)


def to_ds(rows):
    ds = Dataset.from_dict({"text": [r["text"] for r in rows],
                            "label": [r["label"] for r in rows]})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                  batched=True, remove_columns=["text"])


train_rows, valid_rows = load("train"), load("valid")
if args.limit:
    rng = np.random.default_rng(0)
    train_rows = [train_rows[i] for i in rng.permutation(len(train_rows))[:args.limit]]
    valid_rows = [valid_rows[i] for i in rng.permutation(len(valid_rows))[:max(200, args.limit // 5)]]
train_ds, valid_ds = to_ds(train_rows), to_ds(valid_rows)


def metrics_fn(ev):
    logits, y = ev
    p = torch.softmax(torch.tensor(logits, dtype=torch.float32), -1)[:, 1].numpy()
    if not np.isfinite(p).all():
        print(f"WARNING: {np.sum(~np.isfinite(p))} non-finite predictions")
        return {"auroc": 0.0, "nan": 1.0}
    return compute(y, p)


# transformers 5 loads the checkpoint dtype (fp16 for deberta-v3) by default; AdamW eps underflows -> NaN
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, dtype=torch.float32)
steps_per_epoch = max(1, len(train_ds) // args.bs)
eval_steps = max(50, steps_per_epoch // 4)
targs = TrainingArguments(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    per_device_train_batch_size=args.bs,
    per_device_eval_batch_size=args.bs * 2,
    warmup_steps=int(0.06 * steps_per_epoch * args.epochs),
    lr_scheduler_type="linear",
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=bf16,
    eval_strategy="steps",
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=eval_steps,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="auroc",
    logging_steps=50,
    dataloader_num_workers=4,
    report_to=args.report_to,
    seed=42,
)
trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=valid_ds,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics_fn)

last = get_last_checkpoint(args.out) if Path(args.out).exists() else None
print("resume from:", last)
trainer.train(resume_from_checkpoint=last)

best_dir = Path(args.out) / "best"
trainer.save_model(best_dir)
tok.save_pretrained(best_dir)

# ---- evaluation ----
res_dir = ROOT / "results" / Path(args.out).name
res_dir.mkdir(parents=True, exist_ok=True)
results, groups = {}, {}
splits = ["valid"] + EVAL_SPLITS
for s in splits:
    rows = valid_rows if s == "valid" else load(s)
    if args.limit and s != "valid":
        rows = rows[: args.limit]
    pred = trainer.predict(to_ds(rows))
    p = torch.softmax(torch.tensor(pred.predictions, dtype=torch.float32), -1)[:, 1].numpy()
    results[s] = compute([r["label"] for r in rows], p)
    groups[s] = {k: by_group(rows, p, k) for k in ("generator", "domain", "attack")}
    with open(res_dir / f"pred_{s}.jsonl", "w") as f:
        for r, pi in zip(rows, p):
            f.write(json.dumps({"id": r["id"], "label": r["label"], "p_ai": float(pi)}) + "\n")
print_table(results)
(res_dir / "results.json").write_text(
    json.dumps({"args": vars(args), "bf16": bf16, "results": results, "groups": groups}, indent=2))
