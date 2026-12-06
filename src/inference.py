"""Predict the test images and create submission.csv.

Run after tune.py:
    python -m src.inference
    python -m src.inference --output /kaggle/working/submission.csv

It reads models/ensemble_settings.json (selected models, TTA mode, thresholds, minimum areas),
averages the probability maps of the selected models, applies the threshold of each defect,
removes predictions smaller than the minimum area and encodes the masks as RLE.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from src.config import (DEFECTS, DEVICE, EXPECTED_TEST_IMAGES, SETTINGS_PATH, SUBMISSION_PATH,
                        VAL_BATCH_SIZE, WANDB_PROJECT, ensure_dirs)
from src.data import build_test_loader, load_data
from src.models import load_best
from src.predict import predict_probs
from src.rle import rle_decode, rle_encode, rle_is_valid
from src.utils import free_gpu_memory, load_json, seed_everything, setup_wandb


def load_settings(path=SETTINGS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python -m src.tune` first.")
    return load_json(path)


@torch.no_grad()
def predict_test(settings, test_loader, test_ids):
    """Returns a dict {(image_id, defect): rle string}."""
    names = settings["models"]
    tta_mode = settings["tta_mode"]
    models = {name: load_best(name) for name in names}
    print("loaded models:", list(models.keys()))

    threshold_tensor = torch.tensor(settings["thresholds"], device=DEVICE).view(1, 4, 1, 1)
    min_area_tensor = torch.tensor(settings["min_areas"], device=DEVICE, dtype=torch.float32).view(1, 4)

    rle_by_pair = {}
    position = 0
    for image in test_loader:
        image = image.to(DEVICE, non_blocking=True)
        probability = None
        for name in names:
            p = predict_probs(models[name], image, tta_mode)
            probability = p if probability is None else probability + p
        probability = probability / len(names)

        prediction = probability >= threshold_tensor
        areas = prediction.sum(dim=(2, 3)).float()
        keep = (areas > 0) & (areas >= min_area_tensor)
        prediction = prediction & keep.view(len(image), 4, 1, 1)
        prediction = prediction.cpu().numpy().astype(np.uint8)

        for i in range(len(image)):
            image_id = test_ids[position]
            for channel, defect in enumerate(DEFECTS):
                rle_by_pair[(image_id, defect)] = rle_encode(prediction[i, channel])
            position += 1
        if position % 400 < VAL_BATCH_SIZE:
            print("test images completed:", position, "/", len(test_ids))

    print("total test images predicted:", position)
    assert position == EXPECTED_TEST_IMAGES
    models.clear()
    free_gpu_memory()
    return rle_by_pair


def write_submission(sample_sub, rle_by_pair, path):
    """Start from sample_submission.csv and only replace the RLE column (keeps the row order)."""
    submission = sample_sub.copy()
    submission["mask_rle"] = [
        rle_by_pair[(image_id, defect)]
        for image_id, defect in zip(submission["image_id"], submission["defect_type"])
    ]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    submission.to_csv(path, index=False)
    return submission


def check_submission(path, sample_sub):
    """Read the file again and check it. Returns the percent of empty rows."""
    check = pd.read_csv(path, keep_default_na=False)
    assert list(check.columns) == list(sample_sub.columns)
    assert len(check) == 4 * EXPECTED_TEST_IMAGES
    assert check["image_id"].nunique() == EXPECTED_TEST_IMAGES
    for column in sample_sub.columns:
        if column != "mask_rle":
            assert (check[column].values == sample_sub[column].values).all()

    assert check["mask_rle"].map(rle_is_valid).all()
    not_empty = check["mask_rle"].map(lambda value: str(value).strip() != "")
    for rle in check[not_empty]["mask_rle"].head(50):
        assert rle_encode(rle_decode(rle)) == rle

    empty_rows = int((~not_empty).sum())
    empty_percent = 100 * empty_rows / len(check)
    print("submission saved:", path)
    print("rows:", len(check), "| images:", check["image_id"].nunique())
    print("columns:", list(check.columns))
    print("empty mask rows:", empty_rows, "(", round(empty_percent, 1), "% )")
    print("non-empty rows for each defect:")
    print(check[not_empty]["defect_type"].value_counts().reindex(DEFECTS).fillna(0).astype(int).to_string())
    print("all submission checks passed")
    # about half of the training images have no defect, so almost all empty or almost all
    # filled rows would mean that something is wrong
    return empty_percent


def parse_args():
    parser = argparse.ArgumentParser(description="Create submission.csv from the tuned ensemble.")
    parser.add_argument("--output", default=str(SUBMISSION_PATH), help="where to save submission.csv")
    parser.add_argument("--wandb", action="store_true", help="log the share of empty rows to W&B")
    parser.add_argument("--skip-size-check", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dirs()
    seed_everything()
    settings = load_settings()
    print("settings:", settings)

    data = load_data(check_sizes=not args.skip_size_check)
    test_loader = build_test_loader(data)

    rle_by_pair = predict_test(settings, test_loader, data.test_ids)
    write_submission(data.sample_sub, rle_by_pair, args.output)
    empty_percent = check_submission(args.output, data.sample_sub)

    if args.wandb:
        import wandb
        run = wandb.init(project=WANDB_PROJECT, name="submission", mode=setup_wandb(), config=settings)
        run.summary["empty_rows_percent"] = empty_percent
        run.finish()


if __name__ == "__main__":
    main()
