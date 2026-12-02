import cv2
import numpy as np

from config import CACHE_PATH, IMG_SIZE, BATCH_SIZE, SEED
from augmentation import get_transforms, retina_brightness_contrast
import torch
from preprocessing_func import cache_path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedGroupKFold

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


def build_loader(fold, split_df, method="clahe", size=IMG_SIZE, batch_size = BATCH_SIZE,
                 num_workers=2, sampler="none", weight_mode="inv_sqrt"):
    # sampler: 'none' | 'sqrt' | 'balanced'
    tr, iv, va = fold_frames(fold, split_df)
    smp = None if sampler == "none" else make_sampler(tr.lable.to_numpy(), 0.5 if sampler == "sqrt" else 1.0, SEED+fold)
