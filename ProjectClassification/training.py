import os
from time import time
import math, json

import gc
import numpy as np
import pandas as pd
import timm
from huggingface_hub import hf_hub_download
import torch
import torch.nn as nn
from pandas.core import frame
from sklearn.metrics import f1_score, recall_score, matthews_corrcoef, roc_auc_score
from torch import autocast

from build_dataset import build_loader
from loss_fn import _losses

from config import CLASSES, USE_PRETRAINED_MODEL, MODEL_SPECS, hf_login, CLASS_GROUP, TRAIN_CONF, WORK_PATH, EXP_DIR, \
    seed_everything, SEED, DEVICE, AMP_DTYPE


def build_model(model_name, number_of_classes=39, pretrained=None):
    n_classes = number_of_classes or CLASSES
    pretrained = USE_PRETRAINED_MODEL if pretrained is None else False
    model_specs = MODEL_SPECS[model_name]

    if model_name != "retfound":
        return timm.create_model(model_specs["timm_name"], pretrained=pretrained, num_classes=n_classes
                                 , drop_rate=0.3, drop_path_rate=model_specs["drop_path"])
    model = timm.create_model(model_specs["timm_name"], pretrained=False, num_classes=n_classes, global_pool="avg",
                              img_size=224, drop_rate=0.3, drop_path_rate=model_specs["drop_path"])
    if pretrained:
        hf_login()
        path = hf_hub_download("YukunZhou/RETFound_mae_natureCFP", "RETFound_mae_natureCFP.pth")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)[model]
        model_state_dict = model.state_dict()
        ckpt = {k: v for k, v in ckpt.items() if k in model_state_dict and v.shape == model_state_dict[k].shape}
        missing = model.load_state_dict(ckpt, strict=False).missing_keys
        assert set(missing) <= {"head.weight","head.bias","fc_norm.weight","fc_norm.bias"}, missing
    nn.init.trunc_normal_(model.head.weight, std=2e-5)
    return model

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


def train_fold(exp_name, cfg, fold, train_cfg=None):
    train_configuration = dict(TRAIN_CONF, **(train_cfg or {}))

    destination_to_save = f"{EXP_DIR}/{exp_name}"
    os.makedirs(destination_to_save, exist_ok=True)
    f_pred = f"{destination_to_save}/fold{fold}_val_pred.csv"
    f_ckpt = f"{destination_to_save}/fold{fold}.pt"
    f_mat = f"{destination_to_save}/fold{fold}_metrics.json"

    seed_everything(SEED + fold)

    model_specs = MODEL_SPECS[cfg["model"]]
    _loader = build_loader(fold, method=cfg["method"], size=model_specs["size"],
                           batch_size=train_configuration["batch_size"],
                           num_workers=train_configuration["num_workers"],
                           sampler=cfg["sampler"], weight_mode="inv_sqrt")
    _train_labels = _loader["frames"]["train"].label.to_numpy()

    _model = build_model(cfg["model"]).to(DEVICE)
    _criterion = _losses(cfg["loss"], _train_labels, _loader["class_weight"]).to(DEVICE)

    groups = param_groups(_model, cfg["model"], train_configuration["weight_decay"])

    opt = torch.optim.AdamW(groups, lr=1e-3)

    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda" and AMP_DTYPE == torch.float16)
    head_ids = head_param_ids(_model)

    # stage-1: backbone frozen
    for p in _model.parameters():
        p.requires_grad = id(p) in head_ids

    internal_validator_frame = _loader["frames"]["inner_valid"]
    iv_y = internal_validator_frame.label.to_numpy()

    best, best_state, best_epoch, bad, hist = (-1.0, float("inf")), None, -1, 0, []

    steps = len(_loader["train"])
    t0 = time()

    for epoch in range(train_configuration["epochs"]):
        if epoch == train_configuration["freeze_epochs"]:
            for p in _model.parameters():
                p.requires_grad = True
        _model.train()
        total = 0.0
        n = 0.0
        for it, (x,y) in enumerate(_loader["train"]):
            # head factor, backbone factor
            hf, bf = lr_factor(epoch+it/steps, train_configuration)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * (hf if g["is_head"] else bf)
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with autocast():
                logits = _model(x)

            loss = _criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()*len(y)
            n += len(y)

        pred_iv = predict_probs(_model, _loader["inner_valid"], tta=False)
        iv_f1 = compute_metrics(iv_y, pred_iv)["macro_f1"]
        iv_loss = float(-np.log(pred_iv[np.arange(len(iv_y)), iv_y] + 1e-8)).mean()
        hist.append({
            "epoch": epoch+1,
            "train_loss": total/n,
            "inner_val_loss": iv_loss,
            "innter_val_macro_f1": iv_f1,
            "minutes": (time() - t0)/60
        })
        print(f"  ep {epoch + 1:2d}  loss {total / n:.3f}  inner-val F1 {iv_f1:.3f}  ({(time() - t0) / 60:.1f} min)")
        if epoch >= train_configuration["freeze_epochs"] -1:
            if(iv_f1, -iv_loss) > best:
                best, best_epoch, bad = (iv_f1, -iv_loss), epoch+1, 0
                best_state = {k: v for k, v in _model.state_dict().items()}
            else:
                bad += 1
                if bad >= train_configuration["patience"]:
                    print(f"early stop: no improvement for {train_configuration['patience']} epochs")
                    break

    _model.load_state_dict(best_state)
    valid = _loader["frames"]["valid"]
    pred_prob = predict_probs(model=_model, loader=_loader["valid"], tta=True)
    save_prob(f_pred, valid, pred_prob)
    pd.DataFrame(hist).to_csv(f"{destination_to_save}/fold{fold}_history.csv", index=False)
    mat = dict(compute_metrics(valid.label.to_numpy(), pred_prob), best_epoch=best_epoch,
               epoch_run=len(hist), minutes=round((time()-t0)/60, 1))
    if cfg["keep_ckpt"]:
        torch.save({k: (v.half() if v.is_floating_point() else v) for k,v in best_state.items()}, f_ckpt)
    json.dump(mat, open(f_mat, "w"), indent=1)
    del _model, opt, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return mat
