"""Rewriter configuration: base model, prompt, decoding, and the hyperparameters of the released adapters.

Every value here is the one used for the results in the README. The training scripts take these as defaults,
so `python src/main.py rewriter-sft` and `python src/main.py rewriter-dpo` reproduce the released runs.
"""

# Base model (pinned revision) and the released LoRA adapters on the Hugging Face Hub.
MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
ADAPTER_REPO = "eep596-ai-text/qwen3.5-2b-rewriter-lora"
SFT_SUBFOLDER = "sft_v3"   # LoRA on the base model
DPO_SUBFOLDER = "dpo_v2"   # LoRA on the base model with the SFT adapter merged in

# One system prompt for every method (prompt-only, best-of-N, SFT, SFT + DPO, training and inference).
# The user turn is f"<passage>\n{text}\n</passage>"; Qwen's thinking mode is off.
PROMPT = (
    "Paraphrase the paragraph so that it reads like a person wrote it. Vary sentence length and structure, "
    "and replace stock phrases with plain wording. Keep one sentence in your version for each sentence in the original. "
    "Keep every fact: the same people, places, numbers, dates, quotations (word for word), negations and who said what. "
    "Do not add, explain, or leave out information. Keep the same paragraph and line breaks as the original. "
    "Return only the paraphrased paragraph."
)

# LoRA is applied to attention, linear-attention and MLP projections of every language-model layer.
LORA_TARGETS = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
                r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)")

# Decoding. Greedy for prompt-only, SFT and SFT + DPO; sampled for the prompt_sampled baseline and best-of-N.
GREEDY = {"max_new_tokens": 512, "do_sample": False, "repetition_penalty": 1.05}
SAMPLED = {"max_new_tokens": 512, "do_sample": True, "repetition_penalty": 1.05,
           "temperature": 0.7, "top_p": 0.8, "top_k": 20}
BEST_OF_N = 8
SEED = 596

# Stage 1: supervised fine-tuning on data/rewriter_pairs/sft_pairs.jsonl (494 pairs; 444 train / 50 dev).
# Trained on a Mac (Apple MPS, bf16) in about 28 minutes. The adapter with the lowest dev loss is kept
# (released: end of epoch 1, dev loss 0.794).
SFT = {
    "epochs": 2,             # 56 optimizer steps
    "lr": 2e-4,              # LoRA learning rate; linear decay after warmup
    "grad_accum": 16,        # 1 pair per forward pass, 16 pairs per optimizer step
    "warmup_frac": 0.06,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "dev_frac": 0.1,         # dev split by a hash of source_id, so a source never spans train and dev
    "max_len": 1024,         # prompt + response tokens
    "seed": SEED,
}

# Stage 2: DPO on data/rewriter_pairs/dpo_pairs.jsonl (555 pairs; 497 train / 58 dev).
# The SFT adapter is merged into the base model, which is both the starting policy and the frozen reference.
# Trained on a Colab L4 (bf16) in about 9 minutes with the flash-linear-attention and causal-conv1d kernels.
# Released: end of epoch 2, dev DPO loss 1.12, dev preference accuracy 0.90.
DPO = {
    "epochs": 2,             # 126 optimizer steps
    "lr": 2e-5,
    "beta": 0.1,             # DPO temperature
    "sft_weight": 1.0,       # adds NLL on the chosen rewrite; without it DPO collapsed into copying the input
    "grad_accum": 8,         # pairs per optimizer step
    "micro_batch": 1,
    "warmup_frac": 0.1,
    "lora_r": 16,
    "lora_alpha": 32,
    "dev_frac": 0.1,
    "max_len": 1024,
    "seed": SEED,
}
