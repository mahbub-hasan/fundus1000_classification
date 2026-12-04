from random import random

import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, WeightedRandomSampler, DataLoader

from augmentation import retina_brightness_contrast, get_transforms
from config import IMG_SIZE, BATCH_SIZE, SEED, CLASSES
from preprocessing_func import cache_path


class FundusDataset(Dataset):
    def __init__(self, frame, method="clahe", transform=None, train=False):
        self.paths = [cache_path(f, method) for f in frame.filepath]
        self.label = frame.label.to_numpy()
        self.transform = transform
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img = cv2.cvtColor(cv2.imread(self.paths[index]), cv2.COLOR_BGR2RGB)
        if self.train:
            img = retina_brightness_contrast(img)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, int(self.label[index])


def fold_frames(fold, df):
    dev = df[df.split == "dev"]
    val = dev[dev.fold == fold].reset_index(drop=True)
    trn = dev[dev.fold != fold].reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED+fold)
    tr_idx, iv_idx = next(skf.split(trn, trn.label, groups=trn.group_id))
    return trn.iloc[tr_idx].reset_index(drop=True), trn.iloc[iv_idx].reset_index(drop=True), val

def make_sampler(labels, power=0.5, seed=SEED):
    w = (1.0 / np.bincount(labels)[labels]) ** power
    return WeightedRandomSampler(
        torch.as_tensor(w, dtype=torch.double),
        len(labels),
        replacement=True,
        generator=torch.Generator().manual_seed(seed)
    )

def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def class_weight(labels, n_classes, mode="inv_sqrt"):
    counts = np.maximum(np.bincount(labels, minlength=n_classes), 1).astype(float)
    weight = {"none": np.ones(n_classes), "inv": 1/counts, "inv_sqrt": 1/np.sqrt(counts)}[mode]
    return torch.tensor(weight / weight.mean(), dtype=torch.float32)


def build_loader(fold, split_df, method="clahe", size=IMG_SIZE, batch_size = BATCH_SIZE,
                 num_workers=2, sampler="none", weight_mode="inv_sqrt"):
    # sampler: 'none' | 'sqrt' | 'balanced'
    tr, iv, va = fold_frames(fold, split_df)
    smp = None if sampler == "none" else make_sampler(tr.lable.to_numpy(), 0.5 if sampler == "sqrt" else 1.0, SEED+fold)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker)

    return {
        "train": DataLoader(FundusDataset(tr, method, get_transforms(True, size), train=True), sampler=smp, shuffle=smp is None, drop_last=True, generator=torch.Generator().manual_seed(SEED + fold), **kw),
        "inner_valid": DataLoader(FundusDataset(iv, method, get_transforms(False, size)), shuffle=False, **kw),
        "valid": DataLoader(FundusDataset(va, method, get_transforms(False, size)), shuffle=False, **kw),
        "class_weight": class_weight(tr.label.to_numpy(), len(CLASSES), weight_mode),
        "frames": {"train": tr, "inner_valid": iv, "valid": va}
    }

def build_test_loader(split_df, method="clahe", size=IMG_SIZE, batch_size=BATCH_SIZE, num_workers=2):
    ts = split_df.query("split == 'test'").reset_index(drop=True)
    return DataLoader(FundusDataset(ts, method, get_transforms(False, size)), shuffle=False, batch_size=batch_size, num_workers=num_workers), ts
