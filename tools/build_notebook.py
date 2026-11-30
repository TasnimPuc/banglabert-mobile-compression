"""Builds notebooks/kaggle_run.ipynb from the repo (self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# BanglaBERT on Mobile — distillation + int8 + ONNX Runtime Mobile (Kaggle)

**Before Run All:** GPU **T4** · Internet **On** (SentNoB + models from Hugging Face; or attach SentNoB's
`Train.csv / Val.csv / Test.csv` as an input). Optional: Add-ons → Google Cloud Services → tick **Cloud Storage**
(training checkpoints → resume), and the secret `HF_TOKEN` to publish the models and a demo Space.

Pipeline (~40–60 min on a T4, resumable): SentNoB → BanglaBERT teacher → distilled 6-layer student and
BanglaBERT-small → ONNX fp32 / int8 / ORT → size, CPU latency and accuracy benchmark → `.pth` + mobile package + report."""

INSTALL = """!pip install -q onnx onnxruntime onnxscript git+https://github.com/csebuetnlp/normalizer "huggingface_hub>=1.3,<2.0" 2>&1 | tail -1
import importlib.metadata as md, torch
print({p: md.version(p) for p in ("torch", "transformers", "onnx", "onnxruntime")},
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

HF_USER = "YOUR_HF_USERNAME"          # <-- set to publish models + demo (needs HF_TOKEN secret)
publish = HF_USER != "YOUR_HF_USERNAME"
cfg = Config(
    work_dir="/kaggle/working/compress",
    project_id="mimic-cxr-training",   # GCS bucket for checkpoints ("" to skip); created if missing
    teacher_epochs=4, student_epochs=6,
    hub_model_repo=f"{HF_USER}/banglabert-sentiment-mobile" if publish else "",
    hub_space_repo=f"{HF_USER}/banglabert-mobile-demo" if publish else "",
)
if cfg.project_id:
    from src.gcp import check_access
    check_access(cfg.project_id, ("gcs",))"""

SHOW = """import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")) + sorted(glob.glob(f"{rep}/figures/*.jpg")):
    display(Image(filename=f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
print("Results zip  : /kaggle/working/results_for_github.zip -> unzip into the repo as results/")
print("Model files  :", sorted(glob.glob(f"{cfg.work_dir}/model/*")))"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/app /kaggle/working/repo/space")]
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "space").glob("*"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/{rel}\n" + f.read_text(encoding="utf-8")))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nbf.write(nb, ROOT / "notebooks" / "kaggle_run.ipynb")
    print("wrote notebooks/kaggle_run.ipynb")


if __name__ == "__main__":
    main()
