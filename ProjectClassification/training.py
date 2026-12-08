import gc
import json
import os
from time import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from torch import autocast

from build_dataset import build_loader
from config import CLASSES, USE_PRETRAINED_MODEL, MODEL_SPECS, hf_login, TRAIN_CONF, EXP_DIR, \
    seed_everything, SEED, DEVICE, AMP_DTYPE
from loss_fn import _losses
from training_conf import param_groups, head_param_ids, lr_factor, predict_probs, compute_metrics, save_prob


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
