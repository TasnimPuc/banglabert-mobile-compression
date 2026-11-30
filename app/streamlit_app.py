"""Streamlit: the int8 ORT (mobile) model classifies Bangla comments on CPU, with per-comment latency.

    MODEL_ID=your-hf-user/banglabert-sentiment-mobile streamlit run app/streamlit_app.py    # or MODEL_ID=<local mobile/package dir>
"""
import json
import os
import sys
import time
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import numpy as np
import streamlit as st

from src.data import normalizer
from src.export import OrtClassifier

MODEL_ID = os.environ.get("MODEL_ID", "mobile/package")
st.set_page_config(page_title="BanglaBERT on mobile", page_icon="📱", layout="centered")


@st.cache_resource
def load():
    from transformers import AutoTokenizer
    d = Path(MODEL_ID)
    if not d.exists():
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(MODEL_ID, allow_patterns=["mobile/*"])) / "mobile"
    meta = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    return AutoTokenizer.from_pretrained(d), OrtClassifier(d / "model_int8.ort", threads=1), meta, normalizer(True)


tok, clf, meta, norm = load()
st.title("📱 বাংলা মন্তব্যের সেন্টিমেন্ট — মোবাইল মডেল")
st.caption(f"{meta['model']} · ONNX Runtime (ORT ফরম্যাট, int8) · ১টি CPU থ্রেড")
txt = st.text_area("মন্তব্য লিখুন (প্রতি লাইনে একটি)", "খেলাটা অসাধারণ হয়েছে, দারুণ লাগলো!\nএই সার্ভিস একদম বাজে, টাকা নষ্ট।\nকাল সকালে মিটিং আছে।")
names = {"neutral": "নিরপেক্ষ 😐", "positive": "ইতিবাচক 😊", "negative": "নেতিবাচক 😠"}
for line in [l.strip() for l in txt.splitlines() if l.strip()]:
    enc = tok([norm(line)], truncation=True, max_length=meta["max_len"], return_tensors="np")
    t0 = time.perf_counter()
    lg = clf(enc["input_ids"], enc["attention_mask"])[0]
    ms = (time.perf_counter() - t0) * 1000
    p = np.exp(lg - lg.max()); p /= p.sum()
    lab = meta["labels"][int(p.argmax())]
    st.markdown(f"**{names.get(lab, lab)}** ({p.max():.0%}) · {ms:.1f} ms — {line}")
