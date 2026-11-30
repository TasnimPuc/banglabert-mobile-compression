"""Figures + results/REPORT.md."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def history_plot(hists: dict, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for k, h in hists.items():
        if "val_macro_f1" in h:
            ax.plot(h["epoch"], 100 * h["val_macro_f1"], marker=".", lw=1.2, label=k)
    ax.set_xlabel("epoch"); ax.set_ylabel("val macro-F1, %"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Fine-tuning and distillation", loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def tradeoff_plot(b, lat, path):
    d = b[b[lat].notna()] if lat in b else b
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for _, r in d.iterrows():
        ax.scatter(r[lat], 100 * r.macro_f1, s=max(20, r.size_mb), alpha=0.6)
        ax.annotate(f"{r.variant}\n{r.size_mb:.0f} MB", (r[lat], 100 * r.macro_f1), fontsize=6, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel(f"CPU latency, 1 thread, {lat.split('seq')[-1]} tokens (ms, log)"); ax.set_ylabel("test macro-F1, %")
    ax.set_title("Accuracy vs speed (bubble = file size)", loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def build(out: Path, s, data_tab, bench, lat):
    rep = Path(out) / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in Path(out, "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    cols = [c for c in ["variant", "params_m", "size_mb", "accuracy", "macro_f1", "f1_drop_pts", "agree_with_teacher"] if c in bench] + \
           [c for c in bench.columns if c.startswith("ms_")] + ["x_smaller", "x_faster_1t"]
    md = f"""# BanglaBERT on Mobile — distillation + int8 — results

Task: SentNoB sentiment (neutral / positive / negative), official test split. Latency = median of
{s['config']['bench_runs']} single-comment runs on the notebook CPU (ONNX Runtime / PyTorch), 1 thread ≈ one phone
core. *x_smaller* / *x_faster_1t* are relative to the PyTorch fp32 teacher. Runtime {s['runtime_min']} min ({s['device']}).

## Data
{data_tab.to_markdown(index=False)}

## Size · speed · accuracy
{bench[cols].round(3).to_markdown(index=False)}

![tradeoff](figures/tradeoff.png)
![training](figures/training.png)

**Mobile package:** {s['mobile_model']} → `model_int8.ort` (ONNX Runtime Mobile) + tokenizer + `labels.json`.

## Notes
- int8 = ONNX Runtime dynamic quantization (int8 weights, activations quantized at run time); no calibration data needed.
- Latency is measured on a server CPU; phone numbers differ in absolute terms, but the ranking holds.
- The 6-layer student keeps the teacher's embeddings and every other encoder layer before distillation.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
