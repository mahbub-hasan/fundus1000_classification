import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pandas.core import frame
from sklearn.metrics import f1_score, recall_score, matthews_corrcoef, roc_auc_score

from config import CLASS_GROUP, MODEL_SPECS, DEVICE


def compute_metrics(y, p):
    y = np.asarray(y)
    pred = p.argmax(1)
    K = p.shape[1]
    present = np.unique(y)

    f1 = f1_score(y, pred, labels=np.arange(K), average=None, zero_division=0)
    rec = recall_score(y, pred, labels=present, average=None, zero_division=0)
    aucs = [roc_auc_score(y == c, p[:, c]) for c in present if 0 < (y == c).sum() < len(y)]

    m = {
        "accuracy": float((pred == y).mean()),
        "balanced_acc": float(rec.mean()),
        "macro_f1": float(f1[present].mean()),
        "mcc": float(matthews_corrcoef(y, pred)),
        "macro_auc": float(np.mean(aucs)),
        "top3_acc": float((np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean())
    }

    for g in ("head", "medium", "tail"):
        cls = [c for c in present if CLASS_GROUP[c] == g]
        m[f"f1_{g}"] = float(f1[cls].mean()) if cls else float("nan")
    return m

def head_param_ids(model):
    ids = {id(p) for p in model.get_classifier().parameter()}
    if isinstance(getattr(model, "fc_norm", None), nn.LayerNorm):
        ids |= {id(p) for p in model.fc_norm.parameters()}
    return ids

def param_groups(model, name, weight_decay):
    _spacs = MODEL_SPECS[name]
    _head_ids = head_param_ids(model) # extract model classification head ids
    _num_layers = len(model.blocks)+1 if _spacs["layer_decay"] else None
    groups = {}
    for n, p in model.named_parameters():
        is_head = id(p) in _head_ids
        no_decay = p.ndim <= 1 or n in ("cls_token", "pos_embed")
        if is_head:
            lr = _spacs["lr_head"]
        elif _spacs["layer_decay"]:
            if n.startswith(("patch_embed", "cls_token", "pos_embed")):
                layer = 0
            elif n.startswith("blocks."):
                layer = int(n.split(".")[1]) + 1
            else:
                layer = _num_layers
            lr = _spacs["lr_backbone"] * _spacs["layer_decay"] ** (_num_layers - layer)
        else:
            lr = _spacs["lr_backbone"]
        key = (is_head, round(lr, 12), no_decay)
        g = groups.setdefault(key, {
            "params": [],
            "base_lr": lr,
            "is_head": is_head,
            "weight_decay": 0.0 if no_decay else weight_decay
        })
        g["params"].append(p)
    return list(groups.values())

@torch.no_grad()
def predict_probs(model, loader, tta=True):
    model.eval(); out = []
    for x, _ in loader:
        x = x.to(DEVICE, non_blocking=True)
        views = [x, x.flip(3), x.flip(2)] if tta else [x]       # original, horizontal, vertical flip
        with autocast():
            p = sum(torch.softmax(model(v).float(), 1) for v in views) / len(views)
        out.append(p.cpu())
    return torch.cat(out).numpy()

def lr_factor(epoch_pos, cfg):
    # epoch_pos = fractional epoch. Returns (head factor, backbone factor)
    fz, wu, E = cfg["freeze_epochs"], cfg["warmup_epochs"], cfg["epochs"]
    if epoch_pos < fz:
        return 1.0, 0.0
    t = epoch_pos - fz
    if t < wu:
        f = (t + 1e-3) / wu
    else:
        f = 0.5 * (1 + math.cos(math.pi * min(1.0, (t - wu) / max(1, E - fz - wu))))
    return f, f


def save_prob(f_pred, valid, pred_prob):
    out = valid[["filepath", "label"]].copy()
    if "fold" in valid:
        out["fold"] = valid.fold.values
    out = pd.concat([out.reset_index(drop=True),
                     pd.DataFrame(pred_prob, columns=[f"p{c}" for c in range(pred_prob.shape[1])])], axis=1)
    out.to_csv(f_pred, index=False)