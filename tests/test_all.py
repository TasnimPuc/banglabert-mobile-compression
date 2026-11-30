"""Offline tests with tiny random ELECTRA models and a synthetic 3-class Bangla dataset: data loading, layer-dropped
student, exact training resume, ONNX export == PyTorch (padded batches, other lengths), int8 + ORT conversion, and
the full pipeline / notebook."""
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config

POS = ["দারুণ", "অসাধারণ", "চমৎকার", "ভালো", "সুন্দর", "ধন্যবাদ"]
NEG = ["বাজে", "খারাপ", "জঘন্য", "বিরক্তিকর", "ফালতু", "লজ্জা"]
NEU = ["আজ", "কাল", "খবর", "মিটিং", "বাজার", "অফিস", "রাস্তা", "বাসা", "সময়", "দেখা"]


def write_data(root: Path, n=(900, 150, 150)):
    root.mkdir(parents=True, exist_ok=True)
    r = random.Random(0)
    for name, k in zip(("Train.csv", "Val.csv", "Test.csv"), n):
        rows = []
        for _ in range(k):
            lab = r.randrange(3)
            w = [r.choice(NEU) for _ in range(r.randint(3, 8))]
            if lab:
                w.insert(r.randrange(len(w)), r.choice(POS if lab == 1 else NEG))
            rows.append(dict(Data=" ".join(w), Label=lab))
        pd.DataFrame(rows).to_csv(root / name, index=False)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import BertTokenizerFast, ElectraConfig, ElectraForSequenceClassification
    d = tmp_path_factory.mktemp("tiny")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + POS + NEG + NEU + list("অআইউএওকখগ")
    tk = Tokenizer(models.WordPiece(vocab={w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = BertTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    import torch
    torch.manual_seed(0)
    paths = {}
    for name, layers, h in (("teacher", 4, 64), ("small", 2, 32)):
        p = d / name
        ElectraForSequenceClassification(ElectraConfig(vocab_size=len(tok), embedding_size=h, hidden_size=h, num_hidden_layers=layers,
                                                       num_attention_heads=4, intermediate_size=2 * h, num_labels=3,
                                                       max_position_embeddings=256)).save_pretrained(p)
        tok.save_pretrained(p)
        paths[name] = str(p)
    return paths


def _cfg(tmp, tiny, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "data")], teacher_model=tiny["teacher"], small_model=tiny["small"],
                student_layers=(0, 2), teacher_epochs=8, student_epochs=4, teacher_lr=1e-3, student_lr=1e-3, small_lr=1e-3,
                batch_size=32, ckpt_every=10, bench_seq=(16,), bench_threads=(1,), bench_runs=5, eval_batch=32, normalize=False,
                local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


def test_data_and_student(tmp_path, tiny):
    from src import data
    from src.train import layer_student, load_model
    write_data(tmp_path / "data")
    d = data.load(_cfg(tmp_path, tiny), tmp_path)
    assert [len(d[k]) for k in ("train", "val", "test")] == [900, 150, 150] and set(d["train"].label) == {0, 1, 2}
    t = load_model(tiny["teacher"], 3)
    s = layer_student(t, [0, 2])
    assert s.config.num_hidden_layers == 2 and len(s.electra.encoder.layer) == 2
    import torch
    assert torch.equal(s.electra.encoder.layer[1].output.dense.weight, t.electra.encoder.layer[2].output.dense.weight)


def test_resume_is_exact(tmp_path, tiny):
    import torch
    from transformers import AutoTokenizer
    from src import data
    from src.store import LocalStore
    from src.train import fit, load_model
    write_data(tmp_path / "data")
    cfg = _cfg(tmp_path, tiny, teacher_epochs=2)
    d = data.load(cfg, tmp_path)
    tok = AutoTokenizer.from_pretrained(tiny["teacher"])
    fn = lambda: load_model(tiny["teacher"], 3)
    full = fit(cfg, "t", fn, tok, d["train"], d["val"], 3e-3, 2, tmp_path / "a", LocalStore(tmp_path / "b1"))
    cfg.stop_after_steps = 25
    st = LocalStore(tmp_path / "b2")
    assert fit(cfg, "t", fn, tok, d["train"], d["val"], 3e-3, 2, tmp_path / "c", st) is None
    shutil.rmtree(tmp_path / "c")
    cfg.stop_after_steps = 0
    res = fit(cfg, "t", fn, tok, d["train"], d["val"], 3e-3, 2, tmp_path / "c", st)
    a, b = full[0].state_dict(), res[0].state_dict()
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-5) for k in a)


def test_onnx_matches_pytorch_and_int8(tmp_path, tiny):
    from transformers import AutoTokenizer
    from src import export
    from src.train import load_model
    m = load_model(tiny["teacher"], 3).eval()
    tok = AutoTokenizer.from_pretrained(tiny["teacher"])
    f = export.to_onnx(m, tok, tmp_path / "m.onnx")
    texts = ["দারুণ খবর আজ", "বাজে", "অফিস বাসা রাস্তা সময় দেখা কাল আজ খবর মিটিং বাজার অফিস"]
    ids = [tok(t)["input_ids"] for t in texts]
    ref = export.predict(export.TorchClassifier(m, 1), ids, tok.pad_token_id)
    got = export.predict(export.OrtClassifier(f, 1), ids, tok.pad_token_id)
    assert np.allclose(ref, got, atol=1e-4)                                         # padded batch, longer sequence than export
    q = export.quantize_int8(f, tmp_path / "q.onnx")
    o = export.to_ort(q, tmp_path / "ort")
    g8 = export.predict(export.OrtClassifier(o, 1), ids, tok.pad_token_id)
    assert g8.shape == ref.shape and np.abs(g8 - ref).max() < 0.5
    assert export.latency(export.OrtClassifier(o, 1), 16, runs=3, vocab=len(tok))["p50_ms"] > 0


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(tmp_path, tiny, mode):
    write_data(tmp_path / "data")
    cfg = _cfg(tmp_path, tiny)
    if mode == "run":
        from src.pipeline import run
        s = run(cfg)
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from nbsteps import exec_steps
        cfg.stop_after_steps = 40
        with pytest.raises(Exception, match="paused"):
            exec_steps(Path(__file__).resolve().parents[1] / "src" / "pipeline.py", cfg)
        cfg.stop_after_steps = 0
        s = exec_steps(Path(__file__).resolve().parents[1] / "src" / "pipeline.py", cfg)["result"]
    b = pd.DataFrame(s["benchmark"]).set_index("variant")
    assert len(b) == 9 and b.loc["BanglaBERT teacher (PyTorch fp32)", "macro_f1"] > 0.5
    assert b.loc["BanglaBERT teacher (ONNX int8)", "size_mb"] < b.loc["BanglaBERT teacher (ONNX fp32)", "size_mb"]
    assert abs(b.loc["BanglaBERT teacher (ONNX fp32)", "macro_f1"] - b.loc["BanglaBERT teacher (PyTorch fp32)", "macro_f1"]) < 1e-6
    out = Path(cfg.work_dir)
    for f in ("model/teacher.pth", "model/small_kd.pth", "mobile/package/model_int8.ort", "mobile/package/labels.json",
              "mobile_package.zip", "report/REPORT.md", "report/figures/tradeoff.png"):
        assert (out / f).exists(), f
