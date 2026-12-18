"""Stage 2 of the rewriter: DPO on top of the SFT LoRA adapter.

    python src/main.py rewriter-dpo --no-grad-ckpt     # defaults reproduce the released dpo_v2 adapter (needs ~24 GB)
    python src/main.py rewriter-dpo --sft-adapter checkpoints/rewriter/sft_v3/best

Each pair row: {"pair_id", "source_id", "input", "chosen", "rejected", ...}. "input" is the AI passage given to the
rewriter; "chosen"/"rejected" are two rewrites of it (see data/rewriter_pairs/README.md).

- The SFT adapter is merged into the base weights; that merged model is both the starting policy and the frozen
  reference. A fresh LoRA is trained on top, and the reference log-probs are computed with that LoRA disabled,
  so only one copy of the model is in memory.
- Speed: the reference log-probs are computed once before training (the reference is frozen), logits are
  computed only from the first response position (logits_to_keep), pairs can be batched (--micro-batch, right
  padding, exact for a causal model) and gradient checkpointing can be disabled (--no-grad-ckpt).
  On CUDA, installing flash-linear-attention and causal-conv1d makes Qwen3.5's linear attention ~4x faster.
- Loss: standard DPO, -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))), with sequence log-probs summed
  over the response tokens only. --sft-weight adds a length-normalized NLL term on the chosen response.
- A dev split (by source_id hash) reports DPO loss, preference accuracy and reward margin each epoch; the LoRA
  with the lowest dev loss is saved to <out>/best. Load it on top of the merged SFT model (see model.Rewriter).
- Hyperparameters come from rewriter_config.py. The test set must never be passed as --pairs.
"""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

import rewriter_config as C

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "data/rewriter_pairs/dpo_pairs.jsonl"))
    ap.add_argument("--sft-adapter", default=None,
                    help="SFT LoRA folder; default: the released sft_v3 adapter from the Hub")
    ap.add_argument("--out", default=str(ROOT / "checkpoints/rewriter/dpo_v2"))
    ap.add_argument("--epochs", type=float, default=C.DPO["epochs"])
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=C.DPO["lr"])
    ap.add_argument("--beta", type=float, default=C.DPO["beta"])
    ap.add_argument("--sft-weight", type=float, default=C.DPO["sft_weight"])
    ap.add_argument("--grad-accum", type=int, default=C.DPO["grad_accum"], help="pairs per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=C.DPO["micro_batch"],
                    help="pairs per forward pass (must divide --grad-accum)")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing (faster, more memory)")
    ap.add_argument("--empty-cache-every", type=int, default=0,
                    help="free the MPS/CUDA allocator cache every N optimizer steps (avoids memory creep on a Mac)")
    ap.add_argument("--warmup-frac", type=float, default=C.DPO["warmup_frac"])
    ap.add_argument("--lora-r", type=int, default=C.DPO["lora_r"])
    ap.add_argument("--lora-alpha", type=int, default=C.DPO["lora_alpha"])
    ap.add_argument("--dev-frac", type=float, default=C.DPO["dev_frac"])
    ap.add_argument("--max-len", type=int, default=C.DPO["max_len"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N pairs")
    ap.add_argument("--seed", type=int, default=C.DPO["seed"])
    return ap.parse_args()


def main():
    args = parse_args()
    if args.grad_accum % args.micro_batch:
        raise SystemExit("--micro-batch must divide --grad-accum")
    if "test_v1" in args.pairs or "stress_test" in args.pairs:
        raise SystemExit("the test set is evaluation-only")
    if args.sft_adapter is None:
        from huggingface_hub import snapshot_download
        args.sft_adapter = snapshot_download(C.ADAPTER_REPO, allow_patterns=[f"{C.SFT_SUBFOLDER}/*"]) + "/" + C.SFT_SUBFOLDER
    random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "mps")
    dtype = torch.bfloat16

    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    if args.limit:
        pairs = pairs[:args.limit]
    is_dev = lambda sid: int(hashlib.sha256(f"{args.seed}:dpo-dev:{sid}".encode()).hexdigest()[:8], 16) / 2**32 < args.dev_frac
    dev = [p for p in pairs if is_dev(p["source_id"])] or pairs[:1]
    train = [p for p in pairs if p not in dev]

    processor = AutoProcessor.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    tok = processor.tokenizer
    end_id = tok.convert_tokens_to_ids("<|im_end|>")

    def prompt_ids(text):
        rendered = processor.apply_chat_template(
            [{"role": "system", "content": C.PROMPT}, {"role": "user", "content": f"<passage>\n{text}\n</passage>"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok(rendered, add_special_tokens=False)["input_ids"]

    def encode(items):
        """items: list of (prompt, response). Right-padded ids, labels (-100 outside the response), mask."""
        rows = []
        for prompt, response in items:
            a = prompt_ids(prompt)
            b = tok(response, add_special_tokens=False)["input_ids"] + [end_id]
            rows.append(((a + b)[:args.max_len], ([-100] * len(a) + b)[:args.max_len]))
        L = max(len(i) for i, _ in rows)
        ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(rows), L), -100, dtype=torch.long)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for k, (i, l) in enumerate(rows):
            ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); att[k, :len(i)] = 1
        return ids.to(device), lab.to(device), att.to(device)

    base = AutoModelForImageTextToText.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=dtype).to(device)
    base = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()
    model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                            task_type="CAUSAL_LM", target_modules=C.LORA_TARGETS))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def seq_logp(ids, labels, att):
        """Sum of log-probs of the response tokens. Logits are computed only from the first position that
        predicts a response token (logits_to_keep), which is exact but avoids the full-vocabulary output
        for the prompt part of the sequence."""
        first = int((labels != -100).float().argmax(1).min())      # earliest response token in the batch
        start, L = max(first - 1, 0), ids.shape[1]
        keep = torch.arange(start, L - 1, device=ids.device)
        logits = model(input_ids=ids, attention_mask=att, logits_to_keep=keep).logits.float()
        tgt = labels[:, start + 1:L]
        mask = tgt != -100
        lp = logits.gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
        return (lp * mask).sum(-1), mask.sum(-1)

    @torch.no_grad()
    def reference_logps(items):
        """Reference (adapter disabled) log-probs of chosen and rejected for every pair, computed once."""
        model.eval(); refs = []
        for i in range(0, len(items), args.micro_batch):
            group = items[i:i + args.micro_batch]
            with model.disable_adapter():
                rc, _ = seq_logp(*encode([(p["input"], p["chosen"]) for p in group]))
                rr, _ = seq_logp(*encode([(p["input"], p["rejected"]) for p in group]))
            refs += list(zip(rc.tolist(), rr.tolist()))
        model.train()
        return refs

    def pair_terms(group):
        """group: list of pairs, processed in one forward pass per side. Returns mean loss, per-pair margins."""
        c = encode([(p["input"], p["chosen"]) for p in group])
        r = encode([(p["input"], p["rejected"]) for p in group])
        ref_c = torch.tensor([p["_ref"][0] for p in group], device=device)
        ref_r = torch.tensor([p["_ref"][1] for p in group], device=device)
        pi_c, n_c = seq_logp(*c)
        pi_r, _ = seq_logp(*r)
        margin = args.beta * ((pi_c - ref_c) - (pi_r - ref_r))
        loss = -F.logsigmoid(margin).mean()
        if args.sft_weight:
            loss = loss + args.sft_weight * (-pi_c / n_c).mean()
        return loss, margin.detach()

    @torch.no_grad()
    def evaluate():
        model.eval(); losses, margins = [], []
        for i in range(0, len(dev), args.micro_batch):
            group = dev[i:i + args.micro_batch]
            loss, m = pair_terms(group)
            losses += [loss.item()] * len(group); margins += m.tolist()
        model.train()
        return {"dev_loss": round(sum(losses) / len(losses), 4),
                "dev_acc": round(sum(m > 0 for m in margins) / len(margins), 4),
                "dev_margin": round(sum(margins) / len(margins), 4)}

    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    total = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    warmup = max(1, int(total * args.warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    config = {**vars(args), "train_pairs": len(train), "dev_pairs": len(dev), "total_steps": total,
              "dev_source_ids": [p["source_id"] for p in dev], "prompt": C.PROMPT,
              "model_id": C.MODEL_ID, "model_revision": C.MODEL_REVISION}
    (out / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")

    t_ref = time.time()
    for items in (train, dev):
        for p, ref in zip(items, reference_logps(items)):
            p["_ref"] = ref
    print(f"reference log-probs for {len(train) + len(dev)} pairs in {time.time() - t_ref:.0f}s", flush=True)
    first = evaluate()
    print(f"train {len(train)} dev {len(dev)} steps {total}; initial {first}", flush=True)
    log = open(out / "train_log.jsonl", "w")
    log.write(json.dumps({"step": 0, **first}) + "\n")
    best = float("inf"); step = 0; t0 = time.time(); order = []
    model.train()
    while step < total:
        if not order:
            order = random.sample(range(len(train)), len(train))
        accum_loss, accum_acc = 0.0, 0
        for _ in range(args.grad_accum // args.micro_batch):
            group = [train[order.pop()] for _ in range(min(args.micro_batch, len(order)))]
            if not group:
                break
            loss, m = pair_terms(group)
            (loss * len(group) / args.grad_accum).backward()
            accum_loss += loss.item() * len(group); accum_acc += int((m > 0).sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if args.empty_cache_every and step % args.empty_cache_every == 0:
            (torch.mps.empty_cache if device.type == "mps" else torch.cuda.empty_cache)()
        row = {"step": step, "train_loss": round(accum_loss / args.grad_accum, 4),
               "train_acc": round(accum_acc / args.grad_accum, 4), "lr": sched.get_last_lr()[0],
               "elapsed_s": round(time.time() - t0, 1)}
        if step % steps_per_epoch == 0 or step == total:
            row.update(evaluate())
            if row["dev_loss"] < best:
                best = row["dev_loss"]; model.save_pretrained(out / "best")
        log.write(json.dumps(row) + "\n"); log.flush()
        print(row, flush=True)
    model.save_pretrained(out / "last")
    (out / "README.md").write_text(
        "DPO LoRA trained on top of the merged SFT adapter.\n\n"
        f"Load: base {C.MODEL_ID}@{C.MODEL_REVISION} -> PeftModel.from_pretrained(base, '{args.sft_adapter}')"
        ".merge_and_unload() -> PeftModel.from_pretrained(merged, '<this dir>/best').\n")
    print(f"best dev loss {best:.4f}; adapters in {out}", flush=True)


if __name__ == "__main__":
    main()
