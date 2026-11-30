---
library_name: onnxruntime
language: [bn]
tags: [text-classification, sentiment-analysis, bangla, banglabert, knowledge-distillation, quantization, onnx, mobile]
datasets: [khondoker/SentNoB]
license: cc-by-nc-sa-4.0   # follows BanglaBERT's licence; check the SentNoB data licence (CC BY-ND 4.0) before any use
---
# BanglaBERT sentiment — distilled + int8 for mobile

Three-class sentiment (neutral / positive / negative) on noisy Bangla social-media text. For research and education:
BanglaBERT is CC BY-NC-SA 4.0 and the SentNoB data CC BY-ND 4.0.

- **Teacher:** `csebuetnlp/banglabert`, fine-tuned.
- **Students:** distilled from the teacher's soft targets:
  - a 6-layer BanglaBERT initialised from every other teacher layer;
  - `csebuetnlp/banglabert_small` (13 M).
- **Compression:** ONNX Runtime dynamic int8 quantization, with ORT format for ONNX Runtime Mobile (Android / iOS).

Files:
- `mobile/model_int8.ort`: the best int8 student in ORT format, together with its tokenizer files and `labels.json`.
- `mobile/model_int8.onnx`: the same model as plain ONNX.
- `onnx/*_int8.onnx`: int8 versions of every model.
- `teacher.pth`, `student6_kd.pth`, `small_kd.pth`, `small_ce.pth`: PyTorch state dicts with their configs.

Normalize input text with the csebuetnlp normalizer, as in pre-training. Size, latency and accuracy for every variant
are in `results/REPORT.md` of the GitHub repo.
