# checkpoints/

Model weights are not stored in git. The trained detector is on the Hugging Face Hub:

**https://huggingface.co/eep596-ai-text/deberta-v3-ai-detector**

`Detector("eep596-ai-text/deberta-v3-ai-detector")` downloads it automatically. To keep a local copy:

```
huggingface-cli download eep596-ai-text/deberta-v3-ai-detector --local-dir checkpoints/deberta_v2/best
```

`python src/main.py train` writes its checkpoints and `best/` model here (`checkpoints/deberta_v2/` by default).
