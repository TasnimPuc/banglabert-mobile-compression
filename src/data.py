"""SentNoB: Train / Val / Test CSV (columns Data, Label) from /kaggle/input or the Hugging Face Hub; text normalised
the way BanglaBERT was pre-trained (csebuetnlp normalizer) when it is installed."""
from __future__ import annotations

import logging
import unicodedata
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
FILES = {"train": "Train.csv", "val": "Val.csv", "test": "Test.csv"}


def normalizer(enabled=True):
    if enabled:
        try:
            from normalizer import normalize                     # pip install git+https://github.com/csebuetnlp/normalizer
            return normalize
        except Exception:
            log.warning("csebuetnlp normalizer not installed -> Unicode NFC only")
    return lambda s: unicodedata.normalize("NFC", s)


def _find(cfg, name):
    for d in cfg.local_dirs:
        d = Path(d)
        if d.exists():
            hit = next((p for p in d.rglob("*") if p.is_file() and p.name.lower() == name.lower()), None)
            if hit:
                return hit
    return None


def load(cfg, out) -> dict:
    norm = normalizer(cfg.normalize)
    res = {}
    for split, name in FILES.items():
        p = _find(cfg, name)
        if p is None:
            from huggingface_hub import hf_hub_download
            p = Path(hf_hub_download(cfg.hf_repo, name, repo_type="dataset", cache_dir=str(Path(out) / "hf")))
        df = pd.read_csv(p)
        tcol = next(c for c in df.columns if c.lower() in ("data", "text", "sentence", "comment"))
        lcol = next(c for c in df.columns if c.lower() in ("label", "labels", "sentiment"))
        df = df[[tcol, lcol]].dropna()
        df.columns = ["text", "label"]
        df["text"] = df["text"].astype(str).map(norm).str.strip()
        df["label"] = df["label"].astype(int)
        res[split] = df[df.text.str.len() > 0].reset_index(drop=True)
    return res


def summary(d, labels) -> pd.DataFrame:
    rows = []
    for k, v in d.items():
        c = v.label.value_counts()
        rows.append(dict(split=k, n=len(v), **{labels[i]: int(c.get(i, 0)) for i in range(len(labels))},
                         mean_words=round(v.text.str.split().str.len().mean(), 1)))
    return pd.DataFrame(rows)
