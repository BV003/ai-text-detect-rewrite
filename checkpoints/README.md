# checkpoints/

Model weights are not stored in git. The trained detector is on the Hugging Face Hub:

**https://huggingface.co/eep596-ai-text/deberta-v3-ai-detector**

`Detector("eep596-ai-text/deberta-v3-ai-detector")` downloads it automatically. To keep a local copy:

```
huggingface-cli download eep596-ai-text/deberta-v3-ai-detector --local-dir checkpoints/deberta_v2/best
```

`python src/main.py train` writes its checkpoints and `best/` model here (`checkpoints/deberta_v2/` by default).

## Rewriter

The rewriter's LoRA adapters are on the Hugging Face Hub:

**https://huggingface.co/eep596-ai-text/qwen3.5-2b-rewriter-lora** (`sft_v3/` and `dpo_v2/`)

`Rewriter("sft_dpo")` downloads them, and the base model Qwen/Qwen3.5-2B, automatically. To keep a local copy:

```
huggingface-cli download eep596-ai-text/qwen3.5-2b-rewriter-lora --local-dir checkpoints/rewriter
python demo/rewriter_demo.py --adapters checkpoints/rewriter
```

`python src/main.py rewriter-sft` and `rewriter-dpo` write their adapters to `checkpoints/rewriter/{sft_v3,dpo_v2}/`.
