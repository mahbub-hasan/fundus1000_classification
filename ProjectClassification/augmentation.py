import random

import albumentations as A
import cv2
import numpy as np

from config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def retina_brightness_contrast(img, limit=0.1, p=0.5):
    if random.random() > p:
        return img
    fg = img.max(axis=2) > 0
    if not fg.any():
        return img
    alpha = 1 + random.uniform(-limit, limit)
    beta = random.uniform(-limit, limit) * 255
    mean = img[fg].mean()
    out = np.clip((img.astype(np.float32) - mean) * alpha + mean + beta, 0, 255)
    out[~fg] = 0
    return out

def get_transforms(train, size):
    resize = [A.Resize(size, size, interpolation=cv2.INTER_AREA)] if size != IMG_SIZE else []
    tail = resize + [A.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return A.Compose(tail)
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(rotate=(-30, 30), scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.9)
    ]+tail)