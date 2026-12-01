import os
import numpy as np
import zipfile
import torch
import random
import matplotlib.pyplot as plt

# Path configuration
ZIP_PATH = os.environ.get("ZIP_PATH", "") # ORIGINAL IMAGE DIR (WHERE ZIP FILE LOCATED)
WORK_PATH = os.environ.get("WORKING_DIR", "") # DRIVE LOCATION WHERE IMAGES (PREPROCESSED), FIGURES ARE STORED
LOCAL_PATH = os.environ.get("LOCAL_DIR", "/content/sample_data") # SHARED LOCATION IN COLAB
CACHE_PATH = f"{LOCAL_PATH}/cache"
FIGURE_PATH = f"{WORK_PATH}/figures"


# Image Config
IMG_SIZE = 512
FOV_RADIUS = 12
BG_THRESHOLD = 12
PHASH_GROUP_DIST = 8
PHASH_REVIEW_DIST = 20
HEAD_MIN, TAIL_MAX = 40, 14

# Fold Config
TEST_FOLD = 5
N_FOLDS = 5

# SEED CONFIG
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def set_config():
    for d in (WORK_PATH, CACHE_PATH, FIGURE_PATH):
        os.makedirs(d, exist_ok=True)

    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e3df", "axes.axisbelow": True})
    BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"

def save_figure(fig, name):
    fig.savefig(f"{FIGURE_PATH}/{name}.png")
    fig.savefig(f"{FIGURE_PATH}/{name}.pdf")
    plt.show()



