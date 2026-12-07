from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from tqdm import tqdm

from config import set_configuration, WORK_PATH, HEAD_MIN, TAIL_MAX
from audit import audit_and_duplicate
from data_split import train_test_split
from preprocessing_func import store_in_cache, check_cache_file, check_cacheZip, restore_from_cacheZip, upload_to_cache_zip

def preprocessing_service():
    df = set_configuration()
    audit_df = audit_and_duplicate(df)
    split_df = train_test_split(audit_df)

    if not check_cache_file(split_df):
        if check_cacheZip():
            restore_from_cacheZip()
        else:
            with ThreadPoolExecutor(os.cpu_count()) as ext:
                list(tqdm(ext.map(store_in_cache, split_df.filepath), total=len(split_df), desc="PreProcessing"))
    upload_to_cache_zip()

    counts = split_df.class_name.value_counts().rename_axis("class_name").reset_index(names="count")
    counts["group"] = np.where(counts["count"] >= HEAD_MIN, "head", np.where(counts["count"] <= TAIL_MAX, "tail", "medium"))
    split_df = split_df.marge(counts[["class_name", "group"]], on="class_name")
    split_df.to_csv(f"{WORK_PATH}/split.csv", index=False)
