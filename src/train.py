"""Fine-tuning and knowledge distillation (Hinton et al. 2015: soft teacher targets at temperature T + hard labels)
for sequence classification, with deterministic batches + dropout stream (exact resume) and bucket checkpoints."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

log = logging.getLogger(__name__)


def load_model(path, n_labels):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(path, num_labels=n_labels, attn_implementation="eager")


def layer_student(teacher, keep):
    """Copy of the teacher that keeps only the given encoder layers (BERT / ELECTRA)."""
    s = copy.deepcopy(teacher).cpu()
    base = getattr(s, s.base_model_prefix)
    base.encoder.layer = torch.nn.ModuleList([base.encoder.layer[i] for i in keep])
    s.config.num_hidden_layers = len(keep)
    return s


def encode(tok, texts, max_len):
    return tok(list(texts), truncation=True, max_length=max_len)["input_ids"]


def _batch(ids, idx, pad_id, device):
    L = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), L), pad_id, dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, :len(ids[i])] = torch.tensor(ids[i])
    return x.to(device), (x != pad_id).long().to(device)


@torch.no_grad()
def logits(model, ids, pad_id, device, batch=64):
    model.eval()
    order = np.argsort([len(i) for i in ids])
    out = np.zeros((len(ids), model.config.num_labels), np.float32)
    for s in range(0, len(ids), batch):
        idx = order[s:s + batch]
        x, am = _batch(ids, idx, pad_id, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            out[idx] = model(input_ids=x, attention_mask=am).logits.float().cpu().numpy()
    return out


def macro_f1(y, lg):
    return float(f1_score(y, np.asarray(lg).argmax(1), average="macro"))


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(cfg, name, model_fn, tok, tr, va, lr, epochs, out_dir, store=None, device="cpu", teacher_logits=None):
    """-> (model with the best validation macro-F1, history DataFrame) or None when paused."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cuda = str(device).startswith("cuda")
    tr_ids, va_ids = encode(tok, tr.text, cfg.max_len), encode(tok, va.text, cfg.max_len)
    y, yv = torch.tensor(tr.label.values), va.label.values
    T = None if teacher_logits is None else torch.tensor(teacher_logits)
    per_ep = math.ceil(len(tr_ids) / cfg.batch_size)
    total = per_ep * epochs
    torch.manual_seed(cfg.seed)
    model = model_fn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, int(cfg.warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=cuda)
    fp = hashlib.sha1(json.dumps(dict(n=name, lr=lr, e=epochs, bs=cfg.batch_size, L=cfg.max_len, s=cfg.seed, N=len(tr_ids),
                                      kd=None if T is None else [cfg.kd_alpha, cfg.kd_temperature, float(T.sum())],
                                      p=sum(p.numel() for p in model.parameters()), y=int(y.sum())),
                                 sort_keys=True).encode()).hexdigest()[:8]
    key = f"ckpt/{cfg.run_name}-{name}-{fp}/last.pt"
    local = out_dir / "last.pt"
    st = dict(step=0, best=-1.0, best_step=0, hist=[], best_state=None)
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: %s checkpoint from %s", name, store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        for h in st["hist"]:
            h["source"] = "checkpoint"
        log.info("%s: resumed at step %d / %d (best val macro-F1 %.4f)", name, st["step"], total, st["best"])

    def save():
        _save(local, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), state=st))
        if store is not None:
            store.put(local, key)

    here, run, nb, t0 = 0, 0.0, 0, time.time()
    model.train()
    while st["step"] < total:
        ep, bi = divmod(st["step"], per_ep)
        perm = np.random.default_rng(cfg.seed + ep).permutation(len(tr_ids))
        idx = perm[bi * cfg.batch_size:(bi + 1) * cfg.batch_size]
        x, am = _batch(tr_ids, idx, tok.pad_token_id, device)
        torch.manual_seed(cfg.seed + 7919 * st["step"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            lg = model(input_ids=x, attention_mask=am).logits.float()
        yy = y[idx].to(device)
        loss = F.cross_entropy(lg, yy)
        if T is not None:
            t = cfg.kd_temperature
            kd = F.kl_div(F.log_softmax(lg / t, -1), F.softmax(T[idx].to(device) / t, -1), reduction="batchmean") * t * t
            loss = cfg.kd_alpha * kd + (1 - cfg.kd_alpha) * loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        st["step"] += 1; here += 1; run += loss.item(); nb += 1
        last = st["step"] >= total
        pause = bool(cfg.stop_after_steps) and here >= cfg.stop_after_steps and not last
        if st["step"] % per_ep == 0 or last:                  # not at a pause: the best-epoch choice must not depend on it
            f1 = macro_f1(yv, logits(model, va_ids, tok.pad_token_id, device, cfg.eval_batch))
            model.train()
            if f1 > st["best"]:
                st.update(best=f1, best_step=st["step"], best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            st["hist"].append(dict(step=st["step"], epoch=round(st["step"] / per_ep, 2), train_loss=run / max(nb, 1), val_macro_f1=f1,
                                   sec=round(time.time() - t0, 1), source="this session"))
            log.info("%s step %d/%d (epoch %.2f) loss %.4f val macro-F1 %.4f", name, st["step"], total, st["step"] / per_ep, run / max(nb, 1), f1)
            run, nb, t0 = 0.0, 0, time.time()
        if st["step"] % cfg.ckpt_every == 0 or last or pause:
            save()
        if pause:
            pd.DataFrame(st["hist"]).to_csv(out_dir / "history.csv", index=False)
            log.info("%s paused after %d steps this session (%d/%d); run again to continue", name, here, st["step"], total)
            return None
    pd.DataFrame(st["hist"]).to_csv(out_dir / "history.csv", index=False)
    if st["best_state"] is not None:
        model.load_state_dict(st["best_state"])
    return model.eval(), pd.DataFrame(st["hist"])
