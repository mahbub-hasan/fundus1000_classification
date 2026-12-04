import os
from concurrent.futures.thread import ThreadPoolExecutor
from tqdm import tqdm

from PIL import Image
import imagehash
import hashlib
import cv2
import numpy as np
import pandas as pd

from config import get_data_root, BG_THRESHOLD, PHASH_REVIEW_DIST, PHASH_GROUP_DIST
from preprocessing_func import read_img, pad_to_square, crop_to_retina

def audit_img(filepath):
    root = get_data_root()
    path = os.path.join(root, filepath)
    img = read_img(path)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(cv2.resize(img, (256, 256)), cv2.COLOR_BGR2GRAY)
    foreground = gray > BG_THRESHOLD
    white = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 245
    retina = cv2.resize(pad_to_square(crop_to_retina(img)), (256, 256))
    ph = imagehash.phash(Image.fromarray(cv2.cvtColor(retina, cv2.COLOR_BGR2GRAY)), hash_size=32)
    return {
        "width": w,
        "height": h,
        "ext": os.path.splitext(filepath)[1].lower(),
        "md5": hashlib.md5(open(path, "rb").read()).hexdigest(),
        "phash_bits": ph.hash.flatten(),
        "brightness": float(gray[foreground].mean()) if foreground.any() else 0.0,
        "fg_fraction": float(foreground.mean()),
        "white_band": int((white.mean(1)>0.5).sum() + (white.mean(0)>0.5).sum())>0
    }

def find_duplicate(audit_df):
    bits = np.stack(audit_df.phash_bits.values).astype(np.int32)
    hamming_distance = bits.shape[1] - (bits @ bits.T + (1-bits) @ (1-bits).T)
    upper_triangle = np.triu_indices(len(audit_df), k=1)
    all_distance = hamming_distance[upper_triangle]

    pairs = []
    for i, j in zip(*upper_triangle):
        exact = audit_df.md5[i] == audit_df.md5[j]
        if exact or hamming_distance[i, j] <= PHASH_REVIEW_DIST:
            pairs.append({
                "file_a": audit_df.filepath[i],
                "file_b": audit_df.filepath[j],
                "class_a": audit_df.class_name[i],
                "class_b": audit_df.class_name[j],
                "phash_distance": int(hamming_distance[i, j]),
                "type": "exact" if exact else ("near" if hamming_distance[i, j] <= PHASH_GROUP_DIST else "review")
            })

    duplicates_df = pd.DataFrame(pairs, columns=["file_a", "file_b", "class_a", "class_b", "phash_distance", "type"])
    return duplicates_df

def duplicate_groups(audit_df, duplicate_df):
    parent = list(range(len(audit_df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    idx = {file: k for k, file in enumerate(audit_df.filepath)}
    for a, b in duplicate_df.loc[duplicate_df.type.isin(["exact", "near"]), ["file_a", "file_b"]].values:
        parent[find(idx[a])] = find(idx[b])
    audit_df["group_id"] = pd.factorize(np.array([find(k) for k in range(len(audit_df))]))[0]

    return audit_df

def audit_and_duplicate(df):
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        recs = list(tqdm(ex.map(audit_img, df.filepath), total=len(df), desc="Auditing..."))
    audit_df = pd.concat([df, pd.DataFrame(recs)], axis=1)
    dup_df = find_duplicate(audit_df)
    audit_group = duplicate_groups(audit_df, dup_df)
    return audit_group
