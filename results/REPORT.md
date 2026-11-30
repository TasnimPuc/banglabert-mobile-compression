# BanglaBERT on Mobile — distillation + int8 — results

Task: SentNoB sentiment (neutral / positive / negative), official test split. Latency = median of
100 single-comment runs on the notebook CPU (ONNX Runtime / PyTorch), 1 thread ≈ one phone
core. *x_smaller* / *x_faster_1t* are relative to the PyTorch fp32 teacher. Runtime 7.2 min (cuda).

## Data
| split   |     n |   neutral |   positive |   negative |   mean_words |
|:--------|------:|----------:|-----------:|-----------:|-------------:|
| train   | 12575 |      2894 |       5133 |       4548 |         15.3 |
| val     |  1567 |       354 |        623 |        590 |         16   |
| test    |  1586 |       361 |        654 |        571 |         15.2 |

## Size · speed · accuracy
| variant                                      |   params_m |   size_mb |   accuracy |   macro_f1 |   f1_drop_pts |   agree_with_teacher |   ms_1t_seq64 |   ms_1t_seq128 |   ms_4t_seq64 |   ms_4t_seq128 |   x_smaller |   x_faster_1t |
|:---------------------------------------------|-----------:|----------:|-----------:|-----------:|--------------:|---------------------:|--------------:|---------------:|--------------:|---------------:|------------:|--------------:|
| BanglaBERT teacher (PyTorch fp32)            |    110.62  |   422.058 |      0.744 |      0.708 |         0     |                1     |       139.453 |        251.776 |        86.393 |        130.978 |       1     |         1     |
| BanglaBERT teacher (PyTorch int8)            |    110.62  |   177.42  |      0.654 |      0.649 |         5.821 |                0.773 |        84.462 |        156.567 |        56.58  |         97.515 |       2.379 |         1.608 |
| BanglaBERT teacher (ONNX fp32)               |    110.62  |   422.19  |      0.744 |      0.708 |         0     |                1     |       109.41  |        206.299 |        57.009 |        104.393 |       1     |         1.22  |
| BanglaBERT teacher (ONNX int8)               |    110.62  |   106.144 |      0.228 |      0.125 |        58.283 |                0.192 |        72.927 |        144.801 |        39.275 |         74.653 |       3.976 |         1.739 |
| 6-layer student, KD (ONNX fp32)              |     68.092 |   259.869 |      0.738 |      0.705 |         0.281 |                0.839 |        55.087 |        103.567 |        28.389 |         53.14  |       1.624 |         2.431 |
| 6-layer student, KD (ONNX int8)              |     68.092 |    65.278 |      0.72  |      0.695 |         1.242 |                0.824 |        37.064 |         74.931 |        19.848 |         37.421 |       6.466 |         3.36  |
| BanglaBERT-small, KD (ONNX fp32)             |     13.739 |    52.619 |      0.736 |      0.701 |         0.621 |                0.83  |        14.882 |         29.021 |         9.576 |         17.897 |       8.021 |         8.676 |
| BanglaBERT-small, KD (ONNX int8)             |     13.739 |    13.52  |      0.735 |      0.7   |         0.725 |                0.821 |        11.703 |         24.134 |         8.146 |         14.395 |      31.218 |        10.432 |
| BanglaBERT-small, labels only (PyTorch fp32) |     13.739 |    52.49  |      0.731 |      0.701 |         0.648 |                0.805 |       nan     |        nan     |       nan     |        nan     |       8.041 |       nan     |

![tradeoff](figures/tradeoff.png)
![training](figures/training.png)

**Mobile package:** BanglaBERT-small, KD (ONNX int8) → `model_int8.ort` (ONNX Runtime Mobile) + tokenizer + `labels.json`.

## Notes
- int8 = ONNX Runtime dynamic quantization (int8 weights, activations quantized at run time); no calibration data needed.
- Latency is measured on a server CPU; phone numbers differ in absolute terms, but the ranking holds.
- The 6-layer student keeps the teacher's embeddings and every other encoder layer before distillation.
