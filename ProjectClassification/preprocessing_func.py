import cv2
import numpy as np
from config import BG_THRESHOLD, FOV_RADIUS, IMG_SIZE

def read_img(filepath):
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)
    if img is None:
        return IOError(filepath)
    return img


def remove_white_bands(img, frac: float = 0.5):
    white = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 245
    img = img.copy()
    img[white.mean(1) > frac] = 0 # rows that are mostly white
    img[:, white.mean(0) > frac] = 0 # cols that are mostly white
    return img

def crop_to_retina(img):
    y, x = np.where(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > BG_THRESHOLD)
    return img if len(y)==0 else img[y.min():y.max()+1, x.min():x.max()+1]

def pad_to_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros(shape=(s, s, 3), dtype=np.uint8)
    out[(s-h)//2 : (s-h)//2+h, (s-w)//2:(s-w)//2+w] = img
    return out

def fov_mask(img):
    size = img.shape[0]
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size//2, size//2), int(size * FOV_RADIUS), 1, -1)
    mask &= (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)> BG_THRESHOLD).astype(np.uint8)
    return cv2.erode(mask, np.ones((5, 5)), np.uint8)

def enhance(img, method, mask):
    if method == "none":
        return img
    if method == "clahe":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[...,0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if method == "graham":
        sigma = img.shape[0] / 30
        mask = mask.astype(np.float32)[..., None]
        num = cv2.GaussianBlur(img.astype(np.float32) * mask, (0, 0), sigma)
        den = cv2.GaussianBlur(mask, (0, 0), sigma)[..., None]
        bg = np.clip(num/ np.maximum(den, 1e-3), 0, 255).astype(np.uint8)
        return cv2.addWeighted(img, 4, bg, -4, 128)

def preprocess(img, method="None", size=IMG_SIZE):
    img = pad_to_square(crop_to_retina(remove_white_bands(img)))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = fov_mask(img)
    return enhance(img, method, mask) * mask[...,None]