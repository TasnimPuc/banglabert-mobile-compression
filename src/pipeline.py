"""SentNoB -> BanglaBERT teacher (resumable) -> distilled students (6-layer from the teacher, BanglaBERT-small) ->
ONNX fp32 / int8 / ORT (mobile) -> size, CPU latency and accuracy benchmark -> .pth + mobile package + report."""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from . import data, export, report
from .config import Config
from .train import encode, fit, layer_student, load_model, logits

log = logging.getLogger("compress")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def run(cfg: Config) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "onnxruntime"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d_ in ("figures", "model", "report", "tables", "onnx", "mobile"):
        (out / d_).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    n_lab = len(cfg.labels)

    # %% SentNoB | ~15.7 k noisy Bangla social-media comments (neutral / positive / negative) with the official train / val / test split; normalised like BanglaBERT's pre-training text.
    # show: data_tab
    d = data.load(cfg, out)
    data_tab = data.summary(d, cfg.labels)
    y_test = d["test"].label.values
    tok_t = AutoTokenizer.from_pretrained(cfg.teacher_model)
    tok_s = AutoTokenizer.from_pretrained(cfg.small_model)

    # %% Teacher: BanglaBERT fine-tune (resumable) | Full fine-tune of ELECTRA-base BanglaBERT; validation macro-F1 after every epoch (best kept); checkpoints in the bucket.
    # show: hist_t
    got = fit(cfg, "teacher", lambda: load_model(cfg.teacher_model, n_lab), tok_t, d["train"], d["val"], cfg.teacher_lr,
              cfg.teacher_epochs, out / "ckpt" / "teacher", store, device)
    if got is None:
        return {"status": "paused: teacher checkpoint saved to the bucket - Run All again to continue"}
    teacher, hist_t = got
    hists = {"teacher": hist_t}

    # %% Teacher logits | Soft targets on every training comment (cached in the bucket) for distillation.
    # show: pd.DataFrame({"split": ["train"], "teacher_acc_on_train": [float((T_train.argmax(1) == d["train"].label.values).mean())]})
    tl = out / "ckpt" / "teacher_logits_train.npy"
    if not tl.exists() and store is not None:
        store.get(f"ckpt/{cfg.run_name}-teacher_logits_train.npy", tl)
    if tl.exists() and len(np.load(tl)) == len(d["train"]):
        T_train = np.load(tl)
    else:
        T_train = logits(teacher, encode(tok_t, d["train"].text, cfg.max_len), tok_t.pad_token_id, device, cfg.eval_batch)
        np.save(tl, T_train)
        if store is not None:
            store.put(tl, f"ckpt/{cfg.run_name}-teacher_logits_train.npy")

    # %% Distil the students (resumable) | 6-layer BanglaBERT initialised from every other teacher layer, and BanglaBERT-small (13 M), both trained on soft teacher targets + labels; BanglaBERT-small on labels only as a control.
    # show: pd.DataFrame([dict(model=k, best_val_macro_f1=float(h.val_macro_f1.max())) for k, h in hists.items()])
    keep = [i for i in cfg.student_layers if i < teacher.config.num_hidden_layers]
    teacher_cpu = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}

    def student6():
        t = load_model(cfg.teacher_model, n_lab)
        t.load_state_dict(teacher_cpu)
        return layer_student(t, keep)
    plan = [("student6_kd", student6, tok_t, cfg.student_lr, T_train), ("small_kd", lambda: load_model(cfg.small_model, n_lab), tok_s, cfg.small_lr, T_train)]
    if cfg.small_without_kd:
        plan.append(("small_ce", lambda: load_model(cfg.small_model, n_lab), tok_s, cfg.small_lr, None))
    students = {}
    for name, fn, tk, lr, T in plan:
        got = fit(cfg, name, fn, tk, d["train"], d["val"], lr, cfg.student_epochs, out / "ckpt" / name, store, device, T)
        if got is None:
            return {"status": f"paused while training {name}: checkpoint saved to the bucket - Run All again to continue"}
        students[name], hists[name] = got
    report.history_plot(hists, out / "figures" / "training.png")

    # %% Export: ONNX fp32 → int8 → ORT | Every model to ONNX; dynamic int8 weight quantization with ONNX Runtime; ORT format for ONNX Runtime Mobile; PyTorch dynamic int8 of the teacher for comparison.
    # show: pd.DataFrame([dict(file=p.name, MB=round(export.size_mb(p), 1)) for p in sorted((out / "onnx").glob("*.*"))])
    models = {"teacher": (teacher, tok_t), **{k: (v, tok_t if k == "student6_kd" else tok_s) for k, v in students.items()}}
    files = {}
    for k in ("teacher", "student6_kd", "small_kd"):
        m, tk = models[k]
        f32 = export.to_onnx(m, tk, out / "onnx" / f"{k}_fp32.onnx", cfg.opset)
        i8 = export.quantize_int8(f32, out / "onnx" / f"{k}_int8.onnx")
        files[k] = dict(fp32=f32, int8=i8, ort=export.to_ort(i8, out / "mobile" / k))

    # %% Benchmark | Test accuracy / macro-F1 (official test split), agreement with the teacher, file size, and CPU latency for one comment (1 thread ≈ one phone core, and 4 threads).
    # show: bench.drop(columns=["key"]).round(3)
    variants = [("teacher", "BanglaBERT teacher (PyTorch fp32)", "torch"), ("teacher", "BanglaBERT teacher (PyTorch int8)", "torch8"),
                ("teacher", "BanglaBERT teacher (ONNX fp32)", "fp32"), ("teacher", "BanglaBERT teacher (ONNX int8)", "int8"),
                ("student6_kd", "6-layer student, KD (ONNX fp32)", "fp32"), ("student6_kd", "6-layer student, KD (ONNX int8)", "int8"),
                ("small_kd", "BanglaBERT-small, KD (ONNX fp32)", "fp32"), ("small_kd", "BanglaBERT-small, KD (ONNX int8)", "int8")]
    rows, ref_pred = [], None
    try:
        t8 = export.torch_int8(models["teacher"][0])
    except Exception as e:                                         # torch.ao quantization is deprecated in newer PyTorch
        log.warning("PyTorch dynamic int8 unavailable (%s) - skipped", e)
        t8 = None
        variants = [v for v in variants if v[2] != "torch8"]
    for key, label, kind in variants:
        m, tk = models[key]
        ids = encode(tk, d["test"].text, cfg.max_len)
        mk = (lambda th: export.TorchClassifier(m, th)) if kind == "torch" else (lambda th: export.TorchClassifier(t8, th)) if kind == "torch8" \
            else (lambda th, f=files[key][kind]: export.OrtClassifier(f, th))
        lg = export.predict(mk(4), ids, tk.pad_token_id, cfg.eval_batch)
        pred = lg.argmax(1)
        ref_pred = pred if ref_pred is None else ref_pred
        size = export.size_mb(m) if kind == "torch" else export.size_mb(t8) if kind == "torch8" else export.size_mb(files[key][kind])
        r = dict(key=key, variant=label, params_m=sum(p.numel() for p in m.parameters()) / 1e6, size_mb=size,
                 accuracy=accuracy_score(y_test, pred), macro_f1=f1_score(y_test, pred, average="macro"),
                 agree_with_teacher=float((pred == ref_pred).mean()))
        for th in cfg.bench_threads:
            clf = mk(th)
            for sq in cfg.bench_seq:
                r[f"ms_{th}t_seq{sq}"] = export.latency(clf, sq, cfg.bench_runs, vocab=min(tk.vocab_size, 30000))["p50_ms"]
        rows.append(r)
        log.info("%s: macro-F1 %.4f, %.1f MB", label, r["macro_f1"], size)
    if "small_ce" in students:
        m, tk = models["small_ce"]
        pred = logits(m.to(device), encode(tk, d["test"].text, cfg.max_len), tk.pad_token_id, device, cfg.eval_batch).argmax(1)
        rows.append(dict(key="small_ce", variant="BanglaBERT-small, labels only (PyTorch fp32)", params_m=sum(p.numel() for p in m.parameters()) / 1e6,
                         size_mb=export.size_mb(m), accuracy=accuracy_score(y_test, pred), macro_f1=f1_score(y_test, pred, average="macro"),
                         agree_with_teacher=float((pred == ref_pred).mean())))
    bench = pd.DataFrame(rows)
    base = bench.iloc[0]
    lat = f"ms_1t_seq{max(cfg.bench_seq)}"
    bench["x_smaller"] = base.size_mb / bench.size_mb
    bench["x_faster_1t"] = base[lat] / bench[lat]
    bench["f1_drop_pts"] = 100 * (base.macro_f1 - bench.macro_f1)
    bench.to_csv(out / "tables" / "benchmark.csv", index=False)
    report.tradeoff_plot(bench, lat, out / "figures" / "tradeoff.png")

    # %% Export + report | `.pth` state dicts, the int8 ORT mobile package (model + tokenizer + labels), report; optional Hub upload; copy to the bucket.
    for k, (m, tk) in models.items():
        torch.save(dict(state_dict={a: b.cpu() for a, b in m.state_dict().items()}, config=m.config.to_dict(), labels=list(cfg.labels)),
                   out / "model" / f"{k}.pth")
    best = bench[bench.variant.str.contains("int8") & ~bench.key.eq("teacher")].sort_values("macro_f1").iloc[-1]
    mob = out / "mobile" / "package"
    mob.mkdir(parents=True, exist_ok=True)
    shutil.copy(files[best.key]["ort"], mob / "model_int8.ort")
    shutil.copy(files[best.key]["int8"], mob / "model_int8.onnx")
    models[best.key][1].save_pretrained(mob)
    (mob / "labels.json").write_text(json.dumps(dict(labels=list(cfg.labels), max_len=cfg.max_len, model=best.variant,
                                                     normalizer="csebuetnlp/normalizer (NFC fallback)"), ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.make_archive(str(out / "mobile_package"), "zip", mob)
    s = dict(data=data_tab.to_dict("records"), benchmark=bench.drop(columns=["key"]).to_dict("records"), mobile_model=best.variant,
             device=str(device), runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    report.build(out, s, data_tab, bench, lat)
    shutil.copy(out / "tables" / "benchmark.csv", out / "report" / "benchmark.csv")
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        s["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(out / "mobile_package.zip", f"runs/{cfg.run_name}/mobile_package.zip")
    log.info("DONE in %.1f min | mobile model: %s", s["runtime_min"], best.variant)
    return s
