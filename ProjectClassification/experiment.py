from config import RUN_FOLDS
from experiment_fn import summary_experiment
from training import train_fold

EXPERIMENTS = {
    # Main Comparison
    "resnet50_Clahe_wce": dict(model="resnet50", method = "clahe", loss="wce", sampler="none", keep_ckpt=True),
    "convnext_tiny_clahe_wce": dict(model="convnext_tiny", method = "clahe", loss="wce", sampler="none", keep_ckpt=True),
    "retfound_clahe_wce": dict(model="retfound", method = "clahe", loss="wce", sampler="none", keep_ckpt=True),
}

METRICS = ["macro_f1", "balanced_acc", "mcc", "macro_auc", "top3_acc", "accuracy", "f1_head", "f1_medium", "f1_tail"]


def run_experiment(name, fold=None, train_cfg=None):
    cfg = EXPERIMENTS[name]
    for k in (RUN_FOLDS if fold is None else fold):
        print(f"=== {name} | fold {k} ===")
        train_fold(exp_name=name, cfg=cfg, fold=k, train_cfg=train_cfg)
    s = summary_experiment(name)
    print(f"\n{name}: macro-F1 {s['mean']['macro_f1']:.3f} ± {s['std']['macro_f1']:.3f}  "
          f"balanced acc {s['mean']['balanced_acc']:.3f} ± {s['std']['balanced_acc']:.3f}  "
          f"(folds {s['folds_done']})")
    return s
