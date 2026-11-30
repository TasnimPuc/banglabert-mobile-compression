"""ONNX export, ONNX Runtime dynamic int8 quantization, ORT-format conversion (what ONNX Runtime Mobile loads),
PyTorch dynamic int8, and CPU latency / size / accuracy benchmarks."""
from __future__ import annotations

import glob
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)


class _Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def to_onnx(model, tok, path: Path, opset=17) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = _Logits(model.float().cpu().eval())
    enc = tok(["এটি একটি নমুনা বাক্য", "ভালো"], padding=True, return_tensors="pt")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(m, (enc["input_ids"], enc["attention_mask"]), str(path), input_names=["input_ids", "attention_mask"],
                          output_names=["logits"], opset_version=opset, dynamo=False,
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}})
    return path


def quantize_int8(src: Path, dst: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    src, dst = Path(src), Path(dst)
    pre = dst.with_name(dst.stem + "_pre.onnx")
    try:
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        inp = pre
    except Exception as e:                                       # pre-processing is optional
        log.warning("quant_pre_process skipped (%s)", e)
        inp = src
    quantize_dynamic(str(inp), str(dst), weight_type=QuantType.QInt8)
    if pre.exists():
        pre.unlink()
    return dst


def to_ort(onnx_path: Path, out_dir: Path) -> Path:
    """ORT format for ONNX Runtime Mobile (Android / iOS)."""
    out_dir = Path(out_dir)
    r = subprocess.run([sys.executable, "-m", "onnxruntime.tools.convert_onnx_models_to_ort", str(onnx_path), "--output_dir", str(out_dir)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    hits = [p for p in glob.glob(str(out_dir / (Path(onnx_path).stem + "*.ort"))) if "with_runtime_opt" not in p]
    return Path(hits[0])


class OrtClassifier:
    def __init__(self, path, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def __call__(self, ids: np.ndarray, am: np.ndarray) -> np.ndarray:
        return self.s.run(None, {"input_ids": ids.astype(np.int64), "attention_mask": am.astype(np.int64)})[0]


class TorchClassifier:
    def __init__(self, model, threads=4):
        self.m, self.threads = model.cpu().eval(), threads

    @torch.no_grad()
    def __call__(self, ids, am):
        torch.set_num_threads(self.threads)
        return self.m(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(am)).logits.float().numpy()


def torch_int8(model):
    return torch.ao.quantization.quantize_dynamic(model.float().cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8)


def size_mb(path_or_model) -> float:
    if isinstance(path_or_model, (str, Path)):
        p = Path(path_or_model)
        return sum(f.stat().st_size for f in [p, *p.parent.glob(p.name + ".data")] if f.exists()) / 2 ** 20
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(path_or_model.state_dict(), f.name)
        return os.path.getsize(f.name) / 2 ** 20


def predict(clf, ids_list, pad_id, batch=64) -> np.ndarray:
    order = np.argsort([len(i) for i in ids_list])
    out = None
    for s in range(0, len(ids_list), batch):
        idx = order[s:s + batch]
        L = max(len(ids_list[i]) for i in idx)
        x = np.full((len(idx), L), pad_id, np.int64)
        for r, i in enumerate(idx):
            x[r, :len(ids_list[i])] = ids_list[i]
        lg = clf(x, (x != pad_id).astype(np.int64))
        if out is None:
            out = np.zeros((len(ids_list), lg.shape[1]), np.float32)
        out[idx] = lg
    return out


def latency(clf, seq, runs=100, warmup=10, vocab=1000) -> dict:
    rng = np.random.default_rng(0)
    x = rng.integers(5, vocab, (1, seq)).astype(np.int64)
    am = np.ones_like(x)
    for _ in range(warmup):
        clf(x, am)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        clf(x, am)
        t.append((time.perf_counter() - t0) * 1000)
    return dict(p50_ms=float(np.percentile(t, 50)), p95_ms=float(np.percentile(t, 95)))
