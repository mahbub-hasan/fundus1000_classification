import cv2
import numpy as np
import os
import shutil
import zipfile
from config import BG_THRESHOLD, FOV_RADIUS, IMG_SIZE, CACHE_ZIP_PATH, CACHE_PATH, METHODS, get_data_root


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
    return cv2.erode(mask, np.ones((5, 5), dtype=np.uint8))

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
    return None


def preprocess(img, method="None", size=IMG_SIZE):
    img = pad_to_square(crop_to_retina(remove_white_bands(img)))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = fov_mask(img)
    return enhance(img, method, mask) * mask[...,None]

def cache_path(filepath, method):
    return os.path.join(CACHE_PATH, method, os.path.splitext(filepath)[0]+".png")

def upload_to_cache_zip():
    if os.path.exists(CACHE_ZIP_PATH):
        print(f"Cache Zip file already exists...")
        return
    shutil.make_archive(CACHE_ZIP_PATH[:-4], "zip", CACHE_PATH)
    print(f"Save cache to {CACHE_ZIP_PATH}")

def check_cache_file(df):
    if (os.path.exists(cache_path(df.filepath.iloc[-1], "none"))
            and os.path.exists(cache_path(df.filepath.iloc[-1], "clahe"))
            and os.path.exists(cache_path(df.filepath.iloc[-1], "graham"))):
        print(f"Cache file already exists, skip upload")
        return True
    return False

def check_cacheZip():
    if os.path.exists(CACHE_ZIP_PATH):
        # print(f"Restoring cache from Drive...")
        # with zipfile.ZipFile(CACHE_ZIP_PATH, "r") as z:
        #     z.extractall(CACHE_PATH)
        return True
    return False

def restore_from_cacheZip():
    if os.path.exists(CACHE_ZIP_PATH):
        print(f"Restoring cache from Drive...")
        with zipfile.ZipFile(CACHE_ZIP_PATH, "r") as z:
            z.extractall(CACHE_PATH)
        print(f"Restoration process completed...")

def store_in_cache(filepath):
    img = read_img(os.path.join(get_data_root(), filepath))
    for m in METHODS:
        out = cache_path(filepath, m)
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cv2.imwrite(out, preprocess(img, m))