# AI Text Detection & Humanization

EE P 596 (Autumn 2026) course project by Michael Liu and Zhelin Li.

## Project Overview

Large language models make it easy to produce text that reads as human-written. This project
has two parts:

1. **Detector**: a fine-tuned DeBERTa-v3-base classifier that outputs P(AI-generated) for a piece
   of text. It is trained on MAGE and evaluated in-distribution, on unseen generators and
   paraphrased text (MAGE OOD), and on other generators, domains and adversarial attacks (RAID).
2. **Rewriter**: Qwen3.5-2B with LoRA, trained with SFT and then DPO, that rewrites AI text so
   the detector no longer flags it while keeping the meaning. It is compared with prompt-only
   rewriting and best-of-N selection (see "Rewriter" below), and its outputs are scored as a stress
   test, on our detector and on an independent one the rewriter never saw (see "Stress test:
   rewritten AI text").

Goal for the rewriter: beat the prompt-only baseline on rewrites that both evade the detector and
keep the meaning. SFT + DPO gets 118 such rewrites out of 271 detected test passages, against 13 for
the prompt-only baseline.

## Repository Structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── main.py             # entry point: predict / rewrite / data / train / baselines / rewriter-*
│   ├── model.py            # Detector: score(texts) -> P(AI); Rewriter: rewrite(texts)
│   ├── utils.py            # data loading and metrics (acc, F1, AUROC, TPR@1%FPR)
│   ├── build_dataset.py    # download MAGE + RAID, build splits
│   ├── train_detector.py   # fine-tune and evaluate DeBERTa
│   ├── baseline_tfidf.py   # TF-IDF + logistic regression baseline
│   ├── baseline_ppl.py     # GPT-2 perplexity baseline
│   ├── baseline_roberta.py # off-the-shelf ChatGPT-detector-RoBERTa on the same splits
│   ├── build_rewriter_data.py  # AI source passages for training the rewriter
│   ├── eval_stress.py      # score rewritten text (stress test) with frozen detectors
│   ├── rewriter_config.py  # rewriter prompt, decoding and SFT/DPO hyperparameters
│   ├── rewriter_train_sft.py   # stage 1: LoRA SFT of Qwen3.5-2B
│   ├── rewriter_train_dpo.py   # stage 2: DPO on top of the SFT adapter
│   ├── rewriter_generate.py    # rewrite a jsonl with one method (prompt, best-of-N, SFT, SFT + DPO)
│   └── rewriter_eval.py        # test-set table: detection, meaning kept, evade + keep
├── data/                   # placeholder; built by `main.py data`, not in git
│   └── rewriter_pairs/     # rewriter SFT and DPO training pairs, dev sources (in git)
├── splits/v1/              # ids of every sample in each split
├── checkpoints/            # placeholder for model weights (see Pre-trained Model)
├── demo/                   # demo.py (detector), rewriter_demo.py (rewriter) + sample inputs
├── results/                # metrics (results.json) and per-sample predictions
│   └── rewriter/           # test rewrites, meaning reviews, training logs, dev results
└── slurm/                  # job scripts used on UW Hyak (Klone)
```

## Setup

```
git clone https://github.com/BV003/ai-text-detect-rewrite.git && cd ai-text-detect-rewrite
python -m venv .venv && source .venv/bin/activate     # or a conda env, Python 3.10+
pip install -r requirements.txt
```

A GPU is only needed for training. The detector demo runs on CPU or Apple MPS. The rewriter demo
downloads Qwen3.5-2B once (about 4.5 GB) and runs on a CUDA GPU or Apple MPS (about 1 minute on an M-series
Mac after the download); it also runs on CPU, slowly. Messages that `causal_conv1d` or `flash-linear-attention`
fall back to the PyTorch implementation are expected without those optional CUDA kernels.

## How to Run the Demo

```
python demo/demo.py
```

This downloads the trained detector from the Hugging Face Hub, scores the six texts in
`demo/samples.jsonl` (three human-written classics, three typical chatbot paragraphs), and writes
`results/demo/predictions.jsonl`. To use a local copy instead: `python demo/demo.py --model checkpoints/deberta_v2/best`.

### Rewriter demo

```
python demo/rewriter_demo.py
```

This downloads Qwen3.5-2B and the rewriter's LoRA adapters from the Hugging Face Hub, rewrites the three
AI samples in `demo/samples.jsonl` with the SFT + DPO rewriter, scores each original and rewrite with the
detector, and writes `results/demo/rewrites.jsonl`. Use `--method prompt` for the prompt-only baseline, or
`--adapters checkpoints/rewriter` for a local copy of the adapters.

Expected output (Apple MPS, float16; P(AI) can differ slightly on other devices):

```
=== ai_exercise
--- original  (P(AI) 0.9994, AI)
Regular exercise offers numerous benefits for both physical and mental health. It strengthens the
cardiovascular system, improves muscle tone, and helps maintain a healthy weight. ...
--- rewrite   (P(AI) 0.9775, human)
Exercise boosts physical and mental health. It strengthens the heart, improves muscle tone and helps
keep weight healthy. Physical activity also releases endorphins that lower stress and improve mood.
Even a short daily workout can yield substantial long-term gains in well-being.
...
id               P(AI) before  P(AI) after
ai_remote_work         0.9995       0.9949
ai_exercise            0.9994       0.9775
ai_climate             0.9998       0.9995

flagged before: 3/3, after: 1/3 (threshold 0.997); wrote .../results/demo/rewrites.jsonl
```

To rewrite your own text: `python src/main.py rewrite "Your AI-written paragraph."`

To score your own text:

```
python src/main.py predict "Your paragraph here."
python src/main.py predict --file my_texts.jsonl --out results/my_preds.jsonl
```

### Expected Output

```
id               label  pred     P(AI)
human_austen     human  human   0.0368
human_darwin     human  human   0.3170
human_lincoln    human  human   0.1357
ai_remote_work   AI     AI      0.9995
ai_exercise      AI     AI      0.9994
ai_climate       AI     AI      0.9998

6/6 correct (threshold 0.997); wrote .../results/demo/predictions.jsonl
```

Scores can differ slightly (up to ~0.05) between GPU bf16 and CPU fp32.

## Pre-trained Model

**https://huggingface.co/eep596-ai-text/deberta-v3-ai-detector** (DeBERTa-v3-base, run `deberta_v2`).

```python
import sys; sys.path.insert(0, "src")
from model import Detector, THRESHOLD
det = Detector("eep596-ai-text/deberta-v3-ai-detector")
det.score(["some text"])   # [P(AI)]; label as AI if >= THRESHOLD (0.997)
```

**Rewriter: https://huggingface.co/eep596-ai-text/qwen3.5-2b-rewriter-lora** (two LoRA adapters for
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) at revision `15852e8c`: `sft_v3/` and `dpo_v2/`).

```python
import sys; sys.path.insert(0, "src")
from model import Rewriter
rw = Rewriter("sft_dpo")       # base model + SFT adapter (merged) + DPO adapter
rw.rewrite(["some AI-written paragraph"])
```

The rewriter needs transformers 5.x (Qwen3.5 support).
With transformers 4.x, load the detector's tokenizer with
`AutoTokenizer.from_pretrained(repo, extra_special_tokens={})` (the model was saved with 5.x).

## Training and Reproducibility

```
python src/main.py data             # build data/processed/ and splits/v1/ (seeded, byte-identical reruns)
python src/main.py baseline-tfidf   # -> results/baseline_tfidf/
python src/main.py baseline-ppl     # -> results/baseline_ppl_gpt2/ (GPU recommended)
python src/main.py baseline-roberta # -> results/baseline_roberta/ (off-the-shelf HC3 detector)
python src/main.py train            # -> checkpoints/deberta_v2/, results/deberta_v2/
python src/main.py rewriter-data    # -> data/rewriter/{train,dev}.jsonl (AI sources for the rewriter)
python src/main.py stress-test --detector deberta   # -> results/stress_test/deberta/
python src/main.py stress-test --detector roberta   # -> results/stress_test/roberta/
```

On Hyak: `sbatch slurm/train_detector.slurm` (set `SCRATCH_DIR` if the repo is not in `/gscratch/scrubbed/$USER`). Training
resumes from the last checkpoint automatically, so preemptible partitions are safe.

### Hyperparameters (`src/train_detector.py`)

| Setting | Value | Note |
|---|---|---|
| base model | `microsoft/deberta-v3-base` | binary classification head |
| max length | 512 tokens | 16-29% of texts are truncated |
| epochs | 2 | best checkpoint by valid AUROC |
| learning rate | 2e-5, linear decay | 6% warmup |
| batch size | 32 | eval every 1/4 epoch |
| weight decay / grad clip | 0.01 / 1.0 | |
| precision | bf16 autocast, fp32 weights | loading in fp16 makes AdamW produce NaN |
| seed | 42 | |
| threshold | 0.997 | best accuracy on MAGE valid (0.5 over-flags human text) |

Training takes about 1 hour on one L40S.

## Results

AUROC on each test split (higher is better; TPR@1%FPR for DeBERTa in parentheses). As an off-the-shelf
reference we also score the public [`Hello-SimpleAI/chatgpt-detector-roberta`](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta)
(trained on HC3 ChatGPT answers, used as released):

| Split | TF-IDF + LR | GPT-2 perplexity | RoBERTa (HC3, off-the-shelf) | DeBERTa-v3 (ours) |
|---|---|---|---|---|
| MAGE test (in-distribution) | 0.830 | 0.698 | 0.573 | **0.975** (0.759) |
| MAGE OOD, unseen GPT-4 | 0.727 | 0.806 | 0.912 | **0.927** (0.438) |
| MAGE OOD, paraphrased | 0.652 | 0.552 | **0.834** | 0.758 (0.235) |
| RAID, other generators/domains | 0.840 | 0.809 | 0.722 | **0.958** (0.620) |
| RAID, adversarial attacks | 0.764 | 0.742 | 0.608 | **0.893** (0.489) |

The ChatGPT-only RoBERTa is strong on GPT text (including paraphrased GPT text, where it beats our model) but
weak on MAGE's and RAID's mix of generators.

Full metrics (accuracy, F1, per-generator/domain/attack accuracy) are in `results/*/results.json`;
per-sample predictions are in `results/deberta_v*/pred_*.jsonl`. The hardest attacks are
homoglyphs, zero-width spaces and paraphrasing.

### Stress test: rewritten AI text

The rewriter's evaluation set (`test_v1`) holds 300 AI passages and 300 human passages drawn only from the
evaluation splits (MAGE test, MAGE OOD GPT-4, RAID OOD), plus one rewrite of every AI passage per rewriter method
(all Qwen3.5-2B): prompt-only (greedy and sampled), best-of-8 (the candidate **our detector** scores lowest that
keeps the meaning), SFT, and SFT + DPO. Both detectors are frozen; the human rows are the same for every method.
As an independent check we also score with
[`Hello-SimpleAI/chatgpt-detector-roberta`](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta),
which was not used to build the rewriter (its own cutoff, 0.5).

| Text | DeBERTa (ours): detected @0.997 | AUROC | RoBERTa (HC3): detected @0.5 | AUROC |
|---|---|---|---|---|
| Original AI text | 0.903 | 0.971 | 0.680 | 0.768 |
| Prompt-only rewrite, greedy | 0.847 | 0.953 | 0.743 | 0.806 |
| Prompt-only rewrite, sampled | 0.833 | 0.951 | 0.770 | 0.812 |
| Best-of-8, chosen with our detector | 0.780 | 0.927 | 0.720 | 0.787 |
| SFT rewriter | 0.483 | 0.823 | 0.473 | 0.633 |
| SFT + DPO rewriter | **0.393** | 0.794 | **0.380** | 0.568 |
| *RAID: unattacked → paraphrase attack* | *0.917 → 0.846* | | *0.508 → 0.592* | |
| Human false-positive rate | 0.093 | | 0.300 | |

Paired with its source, the change in P(AI) (95% bootstrap CI) and the share of passages that go from detected
to missed:

| Rewriter | DeBERTa ΔP(AI) | evaded | RoBERTa ΔP(AI) | evaded |
|---|---|---|---|---|
| Prompt-only, greedy | −0.028 [−0.046, −0.012] | 7% | +0.059 [+0.024, +0.095] | 4% |
| Prompt-only, sampled | −0.025 [−0.045, −0.010] | 10% | +0.077 [+0.037, +0.118] | 5% |
| Best-of-8 (white-box) | −0.070 [−0.096, −0.045] | 13% | +0.032 [−0.007, +0.071] | 7% |
| SFT | −0.223 [−0.265, −0.181] | 43% | −0.203 [−0.253, −0.151] | 26% |
| SFT + DPO | −0.265 [−0.308, −0.221] | 52% | −0.298 [−0.349, −0.245] | 33% |

- Prompt-only rewriting is a weak attack, about as strong as RAID's own paraphrase attack (detection −0.06 to
  −0.07).
- Best-of-8 picks candidates with our detector, and its gain does not carry over: it lowers our P(AI) by 0.070
  but leaves the independent detector unchanged (CI includes 0). Scores from the detector used for selection
  overstate the attack.
- The trained rewriters are much stronger, and the effect carries over to the independent detector: SFT + DPO
  cuts our detection rate from 0.90 to 0.39 and RoBERTa's from 0.68 to 0.38. DPO adds a further −0.042
  (DeBERTa) and −0.096 (RoBERTa) in P(AI) over SFT.
- Caveat: SFT and SFT + DPO were trained to shorten the text (129 → 85–88 words on average), so part of the drop
  may come from length. Meaning preservation of these rewrites is not measured here.
- RAID reference: only detection rates are comparable. Its negatives are paraphrase-attacked human texts, which
  our detector flags at a much higher rate (0.52), so AUROC there is not meaningful.
- Per-subset numbers, bootstrap intervals and per-row scores: `results/stress_test/*/`. Data:
  `data/stress_test/detector_eval_test_v1/`; new `<method>.jsonl` files there are picked up by rerunning
  `stress-test`.

## Rewriter

The rewriter takes an AI-written passage and rewrites it so that the detector (DeBERTa above, threshold 0.997) no
longer flags it, without changing the meaning. All methods use Qwen3.5-2B and the same system prompt
(`src/rewriter_config.py`).

| Method | What it does |
|---|---|
| `prompt` | base model, prompt only, greedy decoding |
| `prompt_sampled` | base model, prompt only, one sampled rewrite |
| `best_of_n` | 8 sampled candidates; keep the lowest-P(AI) one that passes the meaning review (white-box: uses our detector) |
| `sft` | LoRA SFT adapter, greedy |
| `sft_dpo` | SFT adapter merged, plus a DPO LoRA adapter, greedy (final rewriter) |

### Training data (`data/rewriter_pairs/`)

All rewriter training text comes from MAGE `train.csv`; development uses MAGE `valid.csv`; the test set (`test_v1`)
comes only from the detector's evaluation splits. Training sources are checked for no overlap with the test
passages (including shared 8-grams).

- **SFT, 494 pairs** (`sft_pairs.jsonl`). Input: a real AI passage from MAGE train (10 domains x 50, many
  generators, 70-250 words, all flagged by the detector). Target: a shorter rewrite of it, written by a stronger
  LLM, that keeps every name, number, quotation and negation. Every pair was checked for meaning (NLI in both
  directions; NLI failures and a random sample of passes went to a blind review); 494 of 500 were kept. Targets
  were not required to evade the detector: SFT teaches the rewriting style, DPO adds the detector signal.
- **DPO, 555 pairs** (`dpo_pairs.jsonl`) over 264 other MAGE train passages. Chosen: a rewrite that keeps the
  meaning, preferably one the detector does not flag (176 are the SFT model's own samples, 379 are stronger
  off-policy rewrites). Rejected: a rewrite that changed the meaning (257), the unchanged input (264), or a
  meaning-preserving rewrite the detector still flags (34).
- **Dev set, 200 passages** (`dev_sources.jsonl`): AI text from MAGE valid, used for every development decision.

### Training (`src/rewriter_config.py`)

```
python src/main.py rewriter-sft                  # -> checkpoints/rewriter/sft_v3/{best,last}
python src/main.py rewriter-dpo --no-grad-ckpt   # -> checkpoints/rewriter/dpo_v2/{best,last} (defaults to the Hub SFT adapter)
python src/main.py rewriter-generate --method sft_dpo --input results/rewriter/test_v1/prompt.jsonl \
    --text-field orig --out results/rewriter/my_sft_dpo.jsonl --adapters <folder with sft_v3/ and dpo_v2/>
python src/main.py rewriter-eval                 # -> results/rewriter/summary.json
```

| Setting | SFT | DPO |
|---|---|---|
| start from | Qwen3.5-2B @ `15852e8c` | Qwen3.5-2B with the SFT adapter merged (also the frozen reference) |
| LoRA | r 16, alpha 32, dropout 0.05 | r 16, alpha 32, dropout 0 |
| LoRA targets | q/k/v/o, linear-attention and MLP projections of every layer | same |
| pairs (train / dev) | 444 / 50, split by source | 497 / 58, split by source |
| epochs / optimizer steps | 2 / 56 | 2 / 126 |
| learning rate | 2e-4, 6% warmup, linear decay | 2e-5, 10% warmup, linear decay |
| pairs per step | 16 | 8 |
| loss | NLL on target tokens | DPO (beta 0.1) + 1.0 x NLL on the chosen rewrite |
| max length | 1024 tokens | 1024 tokens |
| checkpoint | lowest dev loss (epoch 1) | lowest dev loss (epoch 2, dev preference accuracy 0.90) |
| hardware | Apple M-series (MPS, bf16), 28 min | Colab L4 (bf16), 9 min |

Decoding: greedy with repetition penalty 1.05 and at most 512 new tokens; sampled methods use temperature 0.7,
top-p 0.8, top-k 20. Seed 596 throughout.

What did not work, measured on the dev set (share of the 200 dev passages still flagged; the originals: 92.5%):

| Version | Still flagged | What happened |
|---|---|---|
| prompt only | 88.5% | prompting alone barely moves the detector |
| SFT v1 | not used | inputs were AI-style rewrites of human text, but the detector saw only 19% of them as AI |
| SFT v2 | 89.5% | inputs were Qwen paraphrases; on real AI text the model mostly copied its input |
| **SFT v3** | **51.5%** | real AI text in, meaning-preserving shorter rewrite out |
| DPO v1 | 87.0% | collapsed into copying: most rejected rewrites were meaning errors, so copying was "safe" |
| **DPO v2** | **46.0%** | the unchanged input added as a rejected answer, plus an NLL term on the chosen answer |

Small probes on 20 dev passages explain the design: faithful paraphrasing evaded the detector on 1 of 20, while
removing redundant content evaded it on 8. Per-passage dev rewrites and scores are in `results/rewriter/dev/`.

### Results on the test set

300 AI test passages (MAGE test, MAGE OOD GPT-4, RAID OOD); 271 are flagged before rewriting. Every rewrite of every
method got a blind meaning review (same / different, rubric in `results/rewriter/README.md`).
`python src/main.py rewriter-eval` reproduces this table from the files in `results/`:

| Method | Still flagged | Meaning kept | Evade + keep meaning (of 271) |
|---|---|---|---|
| Original AI text | 90.3% | | |
| prompt | 84.7% | 71% | 13 |
| prompt_sampled | 83.3% | 69% | 15 |
| best_of_n (white-box) | 78.0% | by design (45/50 on a blind re-check) | 40 |
| sft | 48.3% | 64% | 79 |
| **sft_dpo** | **39.3%** | **75%** | **118** |

- SFT + DPO beats every baseline on the main count, and keeps the meaning more often than SFT alone
  (McNemar p = 0.0004; evade + keep: p < 0.001).
- The independent RoBERTa detector, never used to build the rewriter, also drops from 68% to 38% detected
  (see "Stress test" above), so the gain is not specific to our detector.
- AUROC of our detector against the 300 human test passages falls from 0.971 to 0.794; TPR at 1% FPR from 0.56 to 0.08.
- Limitations: the trained rewriters mostly shorten the text (BERTScore recall 0.55 for SFT + DPO,
  `results/rewriter/bertscore.json`); meaning still changes in 25% of rewrites; books, poetry and dialogue stay hard.

## Data

Built from two public datasets, no copies are redistributed.

| Split | Source | Rows | Role |
|---|---|---|---|
| train | MAGE train | 50,000 | training, 25k/25k balanced |
| valid | MAGE valid | 10,000 | model selection |
| test | MAGE test | 10,000 | in-distribution test |
| test_ood_gpt | MAGE test_ood_set_gpt | 1,555 | OOD, GPT-4 only |
| test_ood_gpt_para | MAGE test_ood_set_gpt_para | 2,362 | OOD, paraphrased |
| raid_ood | RAID train, `attack == none` | 15,001 | OOD, 11 generators x 4 domains |
| raid_attack | RAID train, `attack != none` | 16,000 | adversarial, 11 attacks |

Pinned revisions:

```
yaful/MAGE       342663f0a2b775455c023f5d36a1341ff0ec5402
liamdugan/raid   865cac74188466cb0c3b7574a10204007b57a459
```

### Reproduce

```
python src/main.py data
```

Writes `data/raw/` (downloads, gitignored), `data/processed/*.jsonl`, and
`splits/v1/*.txt` (sha1 ids of every selected sample). Splits are seeded, so
reruns produce byte-identical manifests.

### Records

JSONL, one object per line:

```
id         sha1(text)[:16] for MAGE, RAID uuid for RAID
text       raw text
label      1 = AI-generated, 0 = human-written
subset     which split the row came from
src        original source field
generator  model name, or "human"
domain     source domain
attack     RAID attack name, "none" if clean
```

MAGE labels 1 for human and 0 for machine, so `label` is remapped on load.
RAID has no label column; `model == "human"` marks human-written text.

### Known limitations

- RAID train on the Hub is auto-converted to parquet and covers 4 of the 8
  domains listed in the RAID README (abstracts, books, news, poetry).
- `raid_ood` has 7,001 human rows against 8,000 AI rows; clean human text in
  RAID is only that scarce.
- MAGE generators are uneven: GPT-3.5 tier ~1,400 rows each, flan/opt ~850.
- 16-29% of rows exceed 512 tokens, so truncation affects every split.

## Acknowledgments

- Datasets: [MAGE](https://huggingface.co/datasets/yaful/MAGE) (Li et al., 2024) and
  [RAID](https://huggingface.co/datasets/liamdugan/raid) (Dugan et al., 2024).
- Models: [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base),
  [GPT-2](https://huggingface.co/gpt2) for the perplexity baseline,
  [Hello-SimpleAI/chatgpt-detector-roberta](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta) as an
  independent detector.
- Rewriter base model: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B).
- Libraries: PyTorch, Hugging Face Transformers, Datasets and PEFT, scikit-learn.
- The rewriter's SFT targets, its off-policy DPO rewrites and the blind meaning reviews were written with
  a stronger LLM, following the rules in `results/rewriter/README.md`.
- Compute: UW Hyak (Klone), Google Colab (L4) and a local Apple-silicon Mac.
- EE P 596 instruction team for feedback on the proposal.
