"""Loading the data, checks, train/validation split, Dataset classes and DataLoaders."""
import glob
import os
import random
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src import config
from src.config import (BATCH_SIZE, CROP_W, DEFECTS, DEVICE, EXPECTED_TEST_IMAGES, H,
                        NUM_WORKERS, PROJECT_ROOT, SEED, USE_SAMPLER, VAL_BATCH_SIZE,
                        VAL_FRAC, W)
from src.rle import rle_decode

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ------------------------------------------------------------------ loading
@dataclass
class SurfaceData:
    """Everything the other scripts need to know about the data."""
    train_df: pd.DataFrame
    sample_sub: pd.DataFrame
    train_paths: dict
    test_paths: dict
    test_ids: list
    per_image: pd.DataFrame
    mask_lookup: dict
    train_ids: list = field(default_factory=list)
    val_ids: list = field(default_factory=list)


def find_data_dir():
    """Folder that holds train.csv. Kaggle input is searched first, then ./data."""
    if config.DATA_DIR:
        return config.DATA_DIR
    found = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if not found:
        found = glob.glob(str(PROJECT_ROOT / "data" / "**" / "train.csv"), recursive=True)
    if not found:
        raise FileNotFoundError(
            "train.csv not found. Put the competition files in ./data or set SURFACEGUARD_DATA_DIR."
        )
    return os.path.dirname(found[0])


def find_images(folder):
    files = glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True)
    return {os.path.splitext(os.path.basename(path))[0]: path for path in files}


def add_mask_columns(train_df):
    """has_mask and mask_area for every (image, defect) row."""
    train_df["has_mask"] = train_df["mask_rle"].map(lambda value: str(value).strip() != "")
    train_df["mask_area"] = train_df["mask_rle"].map(
        lambda value: int(sum(map(int, str(value).split()[1::2]))) if str(value).strip() else 0
    )
    return train_df


def make_per_image_table(train_df):
    """One row per image, one 0/1 column per defect."""
    return train_df.pivot_table(
        index="image_id", columns="defect_type", values="has_mask", aggfunc="max"
    ).reindex(columns=DEFECTS).fillna(False).astype(int)


def check_data(train_df, sample_sub, train_paths, test_paths, test_ids, check_sizes=True):
    """The basic checks from the notebook: columns, defect names, missing files, image size."""
    print("train.csv shape:", train_df.shape)
    print("sample submission shape:", sample_sub.shape)
    print("train columns:", list(train_df.columns))
    print("submission columns:", list(sample_sub.columns))
    print("training images:", train_df["image_id"].nunique())
    print("test images:", sample_sub["image_id"].nunique())
    print("defect types:", sorted(train_df["defect_type"].unique()))

    assert set(train_df["defect_type"].unique()) == set(DEFECTS)
    assert set(sample_sub["defect_type"].unique()) == set(DEFECTS)
    assert len(sample_sub) == 4 * EXPECTED_TEST_IMAGES
    assert sample_sub["image_id"].nunique() == EXPECTED_TEST_IMAGES

    missing_train = [i for i in train_df["image_id"].unique() if i not in train_paths]
    missing_test = [i for i in test_ids if i not in test_paths]
    print("missing train images:", len(missing_train))
    print("missing test images:", len(missing_test))
    assert len(missing_train) == 0
    assert len(missing_test) == 0

    if check_sizes:
        image_sizes = set()
        for path in list(train_paths.values()) + list(test_paths.values()):
            with Image.open(path) as image:
                image_sizes.add(image.size)
        print("image sizes (width, height):", image_sizes)
        assert image_sizes == {(W, H)}

    print("rows per training image:", train_df.groupby("image_id").size().value_counts().to_dict())


def load_data(check_sizes=True):
    """Read the csv files, find the images and run the checks."""
    data_dir = find_data_dir()
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    sample_sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    train_paths = find_images(os.path.join(data_dir, "train"))
    test_paths = find_images(os.path.join(data_dir, "test"))
    test_ids = list(dict.fromkeys(sample_sub["image_id"].tolist()))

    check_data(train_df, sample_sub, train_paths, test_paths, test_ids, check_sizes)

    train_df = add_mask_columns(train_df)
    per_image = make_per_image_table(train_df)
    mask_lookup = {(row.image_id, row.defect_type): row.mask_rle for row in train_df.itertuples()}
    return SurfaceData(train_df, sample_sub, train_paths, test_paths, test_ids, per_image, mask_lookup)


# ------------------------------------------------------------------ split
def split_ids(per_image):
    """Split by image (not by csv row) and stratify on the pattern of defects.

    The seed and the code did not change since V6, so the validation set is the same.
    """
    all_ids = per_image.index.tolist()
    patterns = per_image[DEFECTS].astype(str).agg("".join, axis=1)
    pattern_counts = patterns.value_counts()
    stratify_labels = patterns.where(patterns.map(pattern_counts) >= 2, "rare")

    train_ids, val_ids = train_test_split(
        all_ids, test_size=VAL_FRAC, random_state=SEED, stratify=stratify_labels.loc[all_ids]
    )
    print("training images:", len(train_ids))
    print("validation images:", len(val_ids))
    print("train defect rates:")
    print((100 * per_image.loc[train_ids, DEFECTS].mean()).round(2))
    print("validation defect rates:")
    print((100 * per_image.loc[val_ids, DEFECTS].mean()).round(2))
    assert set(train_ids).isdisjoint(set(val_ids))
    return train_ids, val_ids


def prepare_data(check_sizes=True):
    """load_data + split. This is what train.py and tune.py call."""
    data = load_data(check_sizes)
    data.train_ids, data.val_ids = split_ids(data.per_image)
    return data


# ------------------------------------------------------------------ datasets
def augment_sample(image, mask):
    """Random crop of width CROP_W, flips (images and masks together), small brightness change."""
    start = np.random.randint(0, W - CROP_W + 1)
    image = image[:, start:start + CROP_W]
    mask = mask[:, :, start:start + CROP_W]
    if random.random() < 0.5:
        image, mask = np.fliplr(image), np.flip(mask, axis=2)
    if random.random() < 0.5:
        image, mask = np.flipud(image), np.flip(mask, axis=1)
    if random.random() < 0.4:
        factor = random.uniform(0.9, 1.1)
        image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return image, mask


def normalise(image):
    """uint8 RGB image (H, W, 3) -> float32 tensor array (3, H, W)."""
    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


class SurfaceDataset(Dataset):
    def __init__(self, image_ids, image_paths, mask_lookup, training=False):
        self.image_ids = list(image_ids)
        self.image_paths = image_paths
        self.mask_lookup = mask_lookup
        self.training = training

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image = cv2.cvtColor(cv2.imread(self.image_paths[image_id]), cv2.COLOR_BGR2RGB)
        mask = np.stack([rle_decode(self.mask_lookup.get((image_id, defect), "")) for defect in DEFECTS])
        if self.training:
            image, mask = augment_sample(image, mask)
        image = normalise(image)
        mask = np.ascontiguousarray(mask.astype(np.float32))
        return torch.from_numpy(image), torch.from_numpy(mask)


class TestDataset(Dataset):
    def __init__(self, image_ids, image_paths):
        self.image_ids = list(image_ids)
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image = cv2.cvtColor(cv2.imread(self.image_paths[image_id]), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(normalise(image))


# ------------------------------------------------------------------ loaders
def _loader_args():
    return dict(num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
                persistent_workers=NUM_WORKERS > 0)


def build_train_loader(data):
    dataset = SurfaceDataset(data.train_ids, data.train_paths, data.mask_lookup, training=True)
    if USE_SAMPLER:
        # images with defect_a get 4x and images with defect_b get 7x the normal weight
        labels = data.per_image.loc[data.train_ids, DEFECTS].values
        weights = 1.0 + 3.0 * labels[:, 0] + 6.0 * labels[:, 1]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True, **_loader_args())
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **_loader_args())


def build_val_loader(data):
    dataset = SurfaceDataset(data.val_ids, data.train_paths, data.mask_lookup, training=False)
    return DataLoader(dataset, batch_size=VAL_BATCH_SIZE, shuffle=False, **_loader_args())


def build_test_loader(data):
    dataset = TestDataset(data.test_ids, data.test_paths)
    return DataLoader(dataset, batch_size=VAL_BATCH_SIZE, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))
