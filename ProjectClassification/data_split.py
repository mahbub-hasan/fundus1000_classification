from config import SEED, TEST_FOLD, CLASSES, N_FOLDS
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

def train_test_split(audit_df):
    global test_idx, split_seed
    splits = audit_df[["filepath","class_name","label","group_id"]].copy()

    for split_seed in range(SEED, SEED+100):
        skf = StratifiedGroupKFold(n_splits=TEST_FOLD, shuffle=True, random_state=split_seed)
        _, test_idx = next(skf.split(splits, splits.label, groups=splits.group_id))
        if np.bincount(splits.label.iloc[test_idx], minlength=CLASSES).min()>=2:
            break
    splits["split"] = "dev"
    splits.loc[test_idx, "split"] = "test"
    splits["fold"] = -1

    # train split
    dev = splits[splits["split"] == "dev"]
    skf = StratifiedGroupKFold(n_splits=TEST_FOLD, shuffle=True, random_state=split_seed)
    for k, (_, val_idx) in enumerate(skf.split(dev, dev.label, groups=dev.group_id)):
        splits.loc[dev.index[val_idx], "fold"] = k

    return splits

