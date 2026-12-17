"""Detector interface for the rewriter pipeline.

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


if __name__ == "__main__":
    import sys
    det = Detector(sys.argv[1])
    print(det.score(["The quick brown fox jumps over the lazy dog.",
                     "As an AI language model, I can provide a comprehensive overview of this topic."]))
