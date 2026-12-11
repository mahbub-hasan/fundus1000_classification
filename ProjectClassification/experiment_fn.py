import json
import os
import pandas as pd

from config import EXP_DIR, N_FOLDS
from experiment import EXPERIMENTS, METRICS
from training_fn import compute_metrics


def summary_experiment(name):
    d = f"{EXP_DIR}/{name}"
    completed = [k for k in range(N_FOLDS) if os.path.exists(f"{d}/fold{k}_metrics.json")]
    if not completed:
        return None
    fm = pd.DataFrame([json.load(open(f"{d}/fold{k}_metrics.json")) for k in completed], index=completed)
    oof = pd.concat([pd.read_csv(f"{d}/fold{k}_val_pred.csv") for k in completed], ignore_index=True)
    oof.to_csv(f"{d}/oof_pred.csv", index=False)
    pooled = compute_metrics(oof.label.to_numpy(), oof.filter(regex="^p\d+$").to_numpy())
    s = {
        "name": name,
        **EXPERIMENTS,
        "fold_completed": completed,
        "mean": fm[METRICS].mean().to_dict(),
        "std": fm[METRICS].std(ddof=1).to_dict(),
        "pooled_oof": pooled,
        "mean_minuted_per_fold": float(fm.minutes.mean())
    }
    json.dump(s, open(f"{d}/cv_summary.json", "w"), indent=1)
    return s


def results_table(name=None):
    rows = []
    for name in (name or EXPERIMENTS):
        f = f"{EXP_DIR}/{name}/cv_summary.json"
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        r = {
            "experiment_name": name,
            "folds": len(s["folds_done"])
        }
        for m in ["macro_f1","balanced_acc","mcc","macro_auc","f1_head","f1_medium","f1_tail"]:
            r[m] = f"{s["mean"][m]:.3f ± {s["std"][m]:.3f}}" if len(s["fold_completed"])>1 else f"{s["mean"][m]:.3f}"
        rows.append(r)
    return pd.DataFrame(rows)