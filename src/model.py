"""Model definitions: the Detector (DeBERTa-v3) and the Rewriter (Qwen3.5-2B + LoRA).

Detector interface for the rewriter pipeline.

    from model import Detector
    det = Detector("eep596-ai-text/deberta-v3-ai-detector")  # or checkpoints/deberta_v2/best
    probs = det.score(["some text", ...])   # list[float], P(AI-generated)

Use the raw probability as the reward signal (lower = more human-like). For hard
labels, the 0.5 cutoff over-flags humans; THRESHOLD (picked on MAGE valid) is better.
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


THRESHOLD = 0.997  # best accuracy on MAGE valid for checkpoints/deberta_v2 (HF: eep596-ai-text/deberta-v3-ai-detector)

# Third-party detector used as a second judge (trained on HC3; its own cutoff is 0.5).
ROBERTA = "Hello-SimpleAI/chatgpt-detector-roberta"
DETECTORS = {"deberta": ("eep596-ai-text/deberta-v3-ai-detector", THRESHOLD), "roberta": (ROBERTA, 0.5)}


def _ai_index(config):
    """Index of the AI class: a label named like ChatGPT/AI/fake/machine, else 1 (LABEL_0/LABEL_1)."""
    for i, name in (config.id2label or {}).items():
        if any(k in str(name).lower() for k in ("chatgpt", "gpt", "ai", "fake", "machine")):
            return int(i)
    return 1


class Detector:
    def __init__(self, path, device=None, max_len=512):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(path)
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=dtype)
        self.model.to(self.device).eval()
        self.ai_index = _ai_index(self.model.config)
        self.max_len = max_len

    @torch.no_grad()
    def score(self, texts, batch_size=32):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths -> less padding
        probs = [0.0] * len(texts)
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            for j, p in zip(idx, torch.softmax(logits, -1)[:, self.ai_index].tolist()):
                probs[j] = p
        return probs


class Rewriter:
    """Qwen3.5-2B rewriter: rewrites AI-generated text so detectors stop flagging it, keeping the meaning.

        from model import Rewriter
        rw = Rewriter("sft_dpo")                 # adapters from the Hub (rewriter_config.ADAPTER_REPO)
        rw.rewrite(["An AI-written paragraph ..."])

    method: "prompt" (base model, prompt only), "sft" (SFT LoRA) or "sft_dpo" (SFT merged, plus the DPO LoRA).
    adapters: Hub repo id or a local folder holding the sft_v3/ and dpo_v2/ subfolders.
    """

    def __init__(self, method="sft_dpo", adapters=None, device=None):
        import rewriter_config as C
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if method not in ("prompt", "sft", "sft_dpo"):
            raise ValueError(f"unknown method {method!r}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        # The released test rewrites were generated in float16 on Apple MPS; bf16 on CUDA; fp32 on CPU (slow).
        dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device, torch.float32)
        self.C, self.method, self.device = C, method, device
        self.processor = AutoProcessor.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        model = AutoModelForImageTextToText.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=dtype)
        model = model.to(device)
        if method != "prompt":
            root = self._adapter_root(adapters or C.ADAPTER_REPO, method)
            model = PeftModel.from_pretrained(model, f"{root}/{C.SFT_SUBFOLDER}")
            if method == "sft_dpo":
                model = model.merge_and_unload()
                model = PeftModel.from_pretrained(model, f"{root}/{C.DPO_SUBFOLDER}")
        self.model = model.eval()

    def _adapter_root(self, adapters, method):
        from pathlib import Path
        if Path(adapters).is_dir():
            return str(adapters)
        from huggingface_hub import snapshot_download
        subs = [self.C.SFT_SUBFOLDER] + ([self.C.DPO_SUBFOLDER] if method == "sft_dpo" else [])
        return snapshot_download(adapters, allow_patterns=[f"{s}/*" for s in subs])

    def _prompt(self, text):
        messages = [{"role": "system", "content": self.C.PROMPT},
                    {"role": "user", "content": f"<passage>\n{text}\n</passage>"}]
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)

    @torch.no_grad()
    def rewrite(self, texts, sample=False, n=1, batch_size=8, seed=None):
        """Greedy rewrite of each text (list[str]); with sample=True, n sampled rewrites each (list[list[str]])."""
        gen = dict(self.C.SAMPLED if sample else self.C.GREEDY)
        if sample:
            gen["num_return_sequences"] = n
            torch.manual_seed(self.C.SEED if seed is None else seed)
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            enc = self.tok([self._prompt(t) for t in chunk], add_special_tokens=False, padding=True,
                           return_tensors="pt").to(self.device)
            ids = self.model.generate(**enc, **gen, eos_token_id=[self.end_id], pad_token_id=self.tok.pad_token_id)
            dec = [self.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in ids]
            out += [dec[j * n:(j + 1) * n] for j in range(len(chunk))] if sample else dec
        return out


if __name__ == "__main__":
    import sys
    det = Detector(sys.argv[1])
    print(det.score(["The quick brown fox jumps over the lazy dog.",
                     "As an AI language model, I can provide a comprehensive overview of this topic."]))
