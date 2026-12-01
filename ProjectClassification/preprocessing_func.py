import cv2
import numpy as np
from config import BG_THRESHOLD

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
    return None