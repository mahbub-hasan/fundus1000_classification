import os
import numpy as np
import pandas as pd
import zipfile
import torch
import random
import matplotlib.pyplot as plt

# Path configuration
ZIP_PATH = os.environ.get("ZIP_PATH", "/content/drive/MyDrive/Datasets/Unet_Transformer/dataset/Classification/1000images.zip") # ORIGINAL IMAGE DIR (WHERE ZIP FILE LOCATED)
WORK_PATH = os.environ.get("WORKING_DIR", "/content/drive/MyDrive/Datasets/Unet_Transformer/dataset/Classification/WorkingDir") # DRIVE LOCATION WHERE IMAGES (PREPROCESSED), FIGURES ARE STORED
LOCAL_PATH = os.environ.get("LOCAL_DIR", "/content/sample_data") # SHARED LOCATION IN COLAB
CACHE_PATH = f"{LOCAL_PATH}/cache"
CACHE_ZIP_PATH = f"{WORK_PATH}/cache_img_512.zip"
FIGURE_PATH = f"{WORK_PATH}/figures"
DATA_EXTRACT = f"{LOCAL_PATH}/data"


# Image Config
METHODS = ("none", "clahe", "graham")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
IMG_SIZE = 512
FOV_RADIUS = 0.46
BG_THRESHOLD = 12
PHASH_GROUP_DIST = 8
PHASH_REVIEW_DIST = 20
HEAD_MIN, TAIL_MAX = 40, 14
CLASSES = 39
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Fold Config
TEST_FOLD = 5
N_FOLDS = 5

# Model Config
BATCH_SIZE = 16
CLASS_GROUP = (pd.read_csv(f"{WORK_PATH}/split.csv").drop_duplicates("label").
               set_index("label").group.sort_index().to_numpy())
TRAIN_CONF = dict(epochs=60, freeze_epochs=5, warmp_epochs=5, patience=10, batch_size=16, weight_decay=0.05, num_workers=2)
RUN_FOLDS = list(range(N_FOLDS))


# SEED CONFIG
SEED = 42
def seed_everything(seed = SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

# Device Information
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    AMP_DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    print("GPU: ", torch.cuda.get_device_name(0), "| AMP Dtype: ", AMP_DTYPE)
    torch.backends.cudnn.benchmark = True
else:
    AMP_DTYPE = torch.float32
    print("WARNING: no GPU available, use CPU instead or switch to GPU before training")
USE_PRETRAINED_MODEL = True
EXP_DIR = f"{WORK_PATH}/experiments"
MODEL_SPECS = {
    "resnet50": dict(timm_name="resnet50.a1_in1k", size=IMG_SIZE, lr_backbone=1e-4, lr_head=1e-3,
                     layer_decay=None, drop_path=0.0),
    "convnext_tiny": dict(timm_name="convnext_tiny.fb_in1k", size=IMG_SIZE, lr_backbone=1e-4, lr_head=1e-3,
                     layer_decay=None, drop_path=0.1),
    "retfound": dict(timm_name="vit_large_patch16_224", size=224, lr_backbone=3e-4, lr_head=1e-3,
                          layer_decay=0.65, drop_path=0.2)
}

def get_autocast():
    return torch.autocast(device_type="cuda", dtype=get_device_info(), enabled=DEVICE.type == "cuda")

def hf_login():
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)


# PLOT CONFIG
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
def set_config():
    seed_everything(42)
    for d in (WORK_PATH, CACHE_PATH, FIGURE_PATH, DATA_EXTRACT, EXP_DIR):
        os.makedirs(d, exist_ok=True)

    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e3df", "axes.axisbelow": True})


def save_figure(fig, name):
    fig.savefig(f"{FIGURE_PATH}/{name}.png")
    fig.savefig(f"{FIGURE_PATH}/{name}.pdf")
    plt.show()

def unzip_file():
    if os.path.isdir(DATA_EXTRACT):
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(DATA_EXTRACT)


def get_data_root():
    def n_class_dirs(p):
        return sum(os.path.isdir(os.path.join(p, d)) and not d.startswith(("__MACOSX",".")) for d in os.listdir(p))
    candidates = [r for r, ds, _ in os.walk(DATA_EXTRACT) if "__MACOSX" not in r]
    DATA_ROOT = max(candidates, key=n_class_dirs)
    return DATA_ROOT

def image_to_CSV(data_root):
    rows = []
    for cls in os.listdir(data_root):
        d = os.path.join(data_root, cls)
        if not os.path.isdir(d) or cls.startswith(("__MACOSX",".")):
            continue
        for f in sorted(os.listdir(d)):
            if not f.startswith(".") and f.lower().endswith(IMG_EXTS):
                rows.append({"filepath": f"{cls}/{f}", "class_name": cls})
    df = pd.DataFrame(data=rows) # store row information (image path and class name)
    # add labels
    def class_sort_key(name):
        a, b = name.split(".")[:2]
        return int(a), int(b) if b.isdigit() else 0

    IMG_CLASSES = sorted(df.class_name.unique(), key=class_sort_key)
    df['label'] = df.class_name.map({c: i for i, c in enumerate(IMG_CLASSES)})
    df = df.sort_values(["label", "filepath"]).reset_index(drop=True)
    return df

def set_configuration():
    set_config()
    unzip_file()
    return image_to_CSV(get_data_root())



