import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CLASSES


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
    def forward(self, logits, y):
        log_p = F.log_softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
        return (-(1 - log_p.exp()) ** self.gamma * log_p).mean()

class LogitAdjustedCrossEntropy(nn.Module):
    def __init__(self, class_counts, tau=1.0, label_smoothing=0.1):
        super().__init__()
        prior = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1)
        self.register_buffer("log_prior", tau * torch.log(prior/prior.sum()))
        self.ls = label_smoothing

    def forward(self, logits, y):
        return F.cross_entropy(logits + self.log_prior, y, label_smoothing=self.ls)

def _losses(kind, train_labels, class_w):
    if kind == "ce":
        return nn.CrossEntropyLoss(label_smoothing=0.1)
    if kind == "wce":
        return nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.1)
    if kind == "focal":
        return FocalLoss(gamma=2.0)
    if kind == "la":
        return LogitAdjustedCrossEntropy(class_counts=np.bincount(train_labels, minlength=CLASSES), tau=1.0)
    raise ValueError(kind)