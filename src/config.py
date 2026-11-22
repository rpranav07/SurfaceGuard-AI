"""All settings of the project are in this one file.

"""
import os
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ON_KAGGLE = os.path.exists("/kaggle/working")

# if this is None the data folder is searched automatically (see data.find_data_dir)
DATA_DIR = os.environ.get("SURFACEGUARD_DATA_DIR")

WEIGHTS_DIR = PROJECT_ROOT / "models"          # checkpoints (.pth) and training history
OUTPUT_DIR = PROJECT_ROOT / "outputs"          # csv tables
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SETTINGS_PATH = WEIGHTS_DIR / "ensemble_settings.json"   # written by tune.py, read by inference.py

# Kaggle only accepts the submission from /kaggle/working
SUBMISSION_PATH = (Path("/kaggle/working/submission.csv") if ON_KAGGLE
                   else OUTPUT_DIR / "submission.csv")

# ---------------------------------------------------------------- data
SEED = 42
H, W = 128, 800
CROP_W = 512
VAL_FRAC = 0.15
EXPECTED_TEST_IMAGES = int(os.environ.get("SURFACEGUARD_EXPECTED_TEST_IMAGES", 3000))
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]

# ---------------------------------------------------------------- training
BATCH_SIZE = 16
VAL_BATCH_SIZE = 8
NUM_WORKERS = 4
LR_DECODER = 3e-4
LR_ENCODER = 1e-4          # the pretrained encoder is changed more slowly
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 1
GRAD_CLIP = 1.0
USE_SAMPLER = True         # show images with defect_a and defect_b more often

MODEL_NAMES = ["scratch_unet", "unet_effb3", "unetplusplus_effb4", "segformer_b3"]
EPOCHS = {
    "scratch_unet": 30,
    "unet_effb3": 25,
    "unetplusplus_effb4": 20,
    "segformer_b3": 20,
}
TRAIN_BUDGET_HOURS = 6.5
RUN_TIMING_CHECK = True

# "imagenet" for the real run. Set SURFACEGUARD_PRETRAINED=none for offline smoke tests.
PRETRAINED = None if os.environ.get("SURFACEGUARD_PRETRAINED", "imagenet").lower() == "none" else "imagenet"

# ---------------------------------------------------------------- threshold search
THRESHOLD_GRID = [round(float(x), 2) for x in np.arange(0.20, 0.91, 0.05)]
MIN_AREA_GRID = [0, 25, 50, 100, 200, 400, 600, 800, 1000]

# ---------------------------------------------------------------- logging
WANDB_PROJECT = "surfaceguard-ai-v7"

# ---------------------------------------------------------------- device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"     # mixed precision only works on the GPU


def ensure_dirs():
    """Create the output folders if they are missing."""
    for folder in (WEIGHTS_DIR, OUTPUT_DIR, FIGURES_DIR):
        os.makedirs(folder, exist_ok=True)
