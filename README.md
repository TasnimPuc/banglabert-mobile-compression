# BanglaBERT on Mobile — distillation + int8 📱

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/banglabert-mobile-compression/main/.github/health/badge.json)

How much smaller and faster can BanglaBERT get, and how much accuracy does that cost? This repo fine-tunes
**BanglaBERT** for Bangla sentiment (SentNoB), compresses it with **knowledge distillation** and **int8
quantization**, exports it for **ONNX Runtime Mobile**, and benchmarks every step.

| step | what happens |
|---|---|
| Teacher | `csebuetnlp/banglabert` (ELECTRA-base, 110 M) fine-tuned on SentNoB (neutral / positive / negative) |
| Distillation | two students learn from the teacher's soft targets (temperature 2) plus the labels: a **6-layer** BanglaBERT initialised from every other teacher layer, and **BanglaBERT-small** (13 M). A labels-only BanglaBERT-small is trained as a control. |
| Quantization | ONNX Runtime dynamic **int8** (weights int8, activations quantized at run time); PyTorch dynamic int8 for comparison |
| Mobile | `.ort` format (ONNX Runtime Mobile, Android / iOS) + tokenizer + `labels.json` in `mobile_package.zip` |
| Benchmark | file size, parameter count, CPU latency for one comment (1 thread ≈ one phone core, and 4 threads), test accuracy / macro-F1, agreement with the teacher |

- **All of SentNoB** with its official train / val / test split. The text is normalised with the csebuetnlp
  normalizer, as in BanglaBERT's pre-training.
- **Checked export.** A test confirms that ONNX outputs equal PyTorch's on padded batches and at other sequence lengths.
- **Resume anywhere.** Every model is checkpointed to your GCS bucket (created on first use). The batch order and
  dropout stream are deterministic, so a resumed run matches an uninterrupted one exactly.

## Run on Kaggle (~40–60 min on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On.
2. Optional:
   - **Checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/`. `mobile_package.zip` is the
   on-device model.

## Streamlit demo (CPU, ORT int8 model)
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/banglabert-sentiment-mobile streamlit run app/streamlit_app.py   # or MODEL_ID=<unzipped mobile_package>
```

## On a phone
- **Android:** add `com.microsoft.onnxruntime:onnxruntime-android`, then load `model_int8.ort` with an
  `OrtSession`.
- **iOS:** use the `onnxruntime-objc` pod.
- **Inputs:** `input_ids` and `attention_mask` (int64, shape `[1, seq]`). The output is `logits` `[1, 3]`, in the
  label order from `labels.json`.
- **Tokenizer:** tokenization must match `tokenizer.json` (WordPiece). Normalise the text first.

## Model files
- `teacher.pth`, `student6_kd.pth`, `small_kd.pth`, `small_ce.pth`: state dicts + configs.
- `onnx/*_fp32.onnx`, `onnx/*_int8.onnx`.
- `mobile/model_int8.ort` + tokenizer + labels.

## Results
See **[results/REPORT.md](results/REPORT.md)**. The size, speed and accuracy table gives ×-smaller, ×-faster and
macro-F1 drop for every variant. There is also an accuracy-vs-latency chart and the training curves.

## Local / CI
```bash
python -m pytest -q             # tiny ELECTRA: data, layer student, exact resume, ONNX == PyTorch, int8 + ORT, pipeline + notebook
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Data, models & licences
- **SentNoB:** Islam et al., *SentNoB: A Dataset for Analysing Sentiment on Noisy Bangla Texts*, Findings of EMNLP
  2021 (HF `khondoker/SentNoB`, CC BY-ND 4.0). The data is not redistributed here.
- **BanglaBERT / BanglaBERT-small:** csebuetnlp, CC BY-NC-SA 4.0 (non-commercial research). The compressed models
  inherit this licence.
- **ONNX Runtime:** MIT.

**Limitations**
- Latency is measured on the notebook's server CPU, so absolute times on phones differ (the ranking holds).
- Dynamic int8 quantizes only the weights ahead of time. Static int8 (with calibration) or 4-bit could shrink the
  models further.
