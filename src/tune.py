"""Compare the models on the validation set and choose the final settings.

Run after train.py:
    python -m src.tune

What it does (same steps as the notebook):
  1. best checkpoint of every model -> validation probabilities
  2. best threshold and minimum area for each defect (simple @0.5 score and tuned score)
  3. TTA check (none / h / hv) on the best single model
  4. try every combination of models as an ensemble
  5. save the choice to models/ensemble_settings.json (inference.py reads this file)

The tuning and the choice use the same validation images, so the validation score is a bit
optimistic. The Kaggle score is the real test.
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
import torch

from src.config import (DEFECTS, DEVICE, H, MIN_AREA_GRID, MODEL_NAMES, OUTPUT_DIR, SETTINGS_PATH,
                        THRESHOLD_GRID, W, WANDB_PROJECT, ensure_dirs)
from src.data import build_val_loader, prepare_data
from src.metrics import competition_style_score, v6_proxy_score
from src.models import load_best
from src.predict import predict_probs
from src.utils import free_gpu_memory, save_json, seed_everything, setup_wandb

# numbers recorded in the V6 notebook, used only for the comparison table
V6_TUNED_PROXY = {"scratch_unet": 0.4102, "unetplusplus_effb4": 0.6008, "segformer_b3": 0.4232}
V6_ENSEMBLE_PROXY = 0.5685


class ValTruth:
    """True masks and counts of the validation set (kept on the device as booleans)."""

    def __init__(self, val_loader):
        count = len(val_loader.dataset)
        self.mask = torch.zeros((count, 4, H, W), dtype=torch.bool, device=DEVICE)
        start = 0
        for _, target in val_loader:
            self.mask[start:start + len(target)] = target.to(DEVICE) > 0.5
            start += len(target)
        self.area = self.mask.sum(dim=(2, 3)).float()
        self.num_pos = int((self.area > 0).sum())
        self.num_empty = int((self.area == 0).sum())
        self.num_pos_per_class = (self.area > 0).sum(dim=0)
        print("positive validation pairs:", self.num_pos, "| empty validation pairs:", self.num_empty)


@torch.no_grad()
def compute_val_probs(model, val_loader, mode):
    """Probability maps of all validation images. Kept as fp16 to save memory."""
    out = torch.empty((len(val_loader.dataset), 4, H, W), dtype=torch.float16, device=DEVICE)
    start = 0
    for image, _ in val_loader:
        probability = predict_probs(model, image.to(DEVICE), mode)
        out[start:start + len(image)] = probability.half()
        start += len(image)
    return out


def pair_stats(pred_area, inter, true_area, min_area):
    # a prediction is kept only if it has pixels and is at least min_area pixels big
    keep = (pred_area > 0) & (pred_area >= min_area)
    positive = true_area > 0
    both = positive & keep
    dice_sum = (2 * inter[both] / (pred_area[both] + true_area[both])).sum().item()
    fp_sum = (pred_area[(~positive) & keep] / (H * W)).sum().item()
    empty_ok = int(((~positive) & (~keep)).sum().item())
    return dice_sum, fp_sum, empty_ok


def evaluate_settings(prob_fn, thresholds, min_areas, truth):
    # prob_fn(c) returns the probability maps of class c for all validation images
    dice_sum, fp_sum, empty_ok, per_class = 0.0, 0.0, 0, []
    for c in range(4):
        prob_c = prob_fn(c)
        pred = prob_c >= thresholds[c]
        pred_area = pred.sum(dim=(1, 2)).float()
        inter = (pred & truth.mask[:, c]).sum(dim=(1, 2)).float()
        d, f, e = pair_stats(pred_area, inter, truth.area[:, c], min_areas[c])
        dice_sum, fp_sum, empty_ok = dice_sum + d, fp_sum + f, empty_ok + e
        per_class.append(d / max(int(truth.num_pos_per_class[c]), 1))
        del prob_c, pred
    dice = dice_sum / truth.num_pos
    fp_score = 1.0 - fp_sum / truth.num_empty
    empty_acc = empty_ok / truth.num_empty
    return {"dice": dice, "fp_score": fp_score, "empty_acc": empty_acc,
            "score": competition_style_score(dice, fp_score, empty_acc),
            "v6_proxy": v6_proxy_score(dice, empty_acc), "dice_per_class": per_class}


def tune_settings(prob_fn, truth):
    # the score is a sum over classes (the divisors are fixed), so each class can be tuned on its own
    thresholds, min_areas = [], []
    for c in range(4):
        prob_c = prob_fn(c)
        best = (-1e9, 0.5, 0)
        for threshold in THRESHOLD_GRID:
            pred = prob_c >= threshold
            pred_area = pred.sum(dim=(1, 2)).float()
            inter = (pred & truth.mask[:, c]).sum(dim=(1, 2)).float()
            for min_area in MIN_AREA_GRID:
                d, f, e = pair_stats(pred_area, inter, truth.area[:, c], min_area)
                gain = 0.7 * d / truth.num_pos - 0.2 * f / truth.num_empty + 0.1 * e / truth.num_empty
                if gain > best[0]:
                    best = (gain, threshold, min_area)
            del pred
        thresholds.append(best[1])
        min_areas.append(best[2])
        del prob_c
    return thresholds, min_areas, evaluate_settings(prob_fn, thresholds, min_areas, truth)


def single_prob_fn(probs):
    return lambda c: probs[:, c].float()


def mean_prob_fn(prob_dict, names):
    return lambda c: sum(prob_dict[n][:, c].float() for n in names) / len(names)


# ------------------------------------------------------------------ the steps
def compare_single_models(model_names, val_loader, truth):
    """Step 1 and 2: validation probabilities and the tuned score of every model."""
    val_probs, single_rows = {}, []
    for name in model_names:
        model = load_best(name)
        val_probs[name] = compute_val_probs(model, val_loader, "none")
        del model
        free_gpu_memory()
        simple = evaluate_settings(single_prob_fn(val_probs[name]), [0.5] * 4, [0] * 4, truth)
        _, _, tuned = tune_settings(single_prob_fn(val_probs[name]), truth)
        row = {"model": name,
               "score @0.5": simple["score"], "dice @0.5": simple["dice"], "empty acc @0.5": simple["empty_acc"],
               "tuned score": tuned["score"], "tuned dice": tuned["dice"], "tuned V6-style proxy": tuned["v6_proxy"]}
        for defect, value in zip(DEFECTS, tuned["dice_per_class"]):
            row["tuned dice " + defect] = value
        single_rows.append(row)
        print(name, "done")

    single_table = pd.DataFrame(single_rows).sort_values("tuned score", ascending=False)
    print(single_table.round(4).to_string(index=False))
    single_table.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    best_single = single_table.iloc[0]["model"]
    print("best single model (tuned score):", best_single)
    return val_probs, single_table, best_single


def check_tta(best_single, val_probs, val_loader, truth):
    """Step 3: is flip TTA worth it? Only switch if the gain is more than 0.002."""
    tta_rows = []
    model = load_best(best_single)
    for mode in ["none", "h", "hv"]:
        probs_mode = val_probs[best_single] if mode == "none" else compute_val_probs(model, val_loader, mode)
        _, _, tuned = tune_settings(single_prob_fn(probs_mode), truth)
        tta_rows.append({"tta mode": mode, "tuned score": tuned["score"], "tuned dice": tuned["dice"]})
        if mode != "none":
            del probs_mode
        free_gpu_memory()
    del model

    tta_table = pd.DataFrame(tta_rows)
    print(tta_table.round(4).to_string(index=False))

    best_tta = "none"
    best_so_far = tta_table.loc[tta_table["tta mode"] == "none", "tuned score"].iloc[0]
    for mode in ["h", "hv"]:
        score_mode = tta_table.loc[tta_table["tta mode"] == mode, "tuned score"].iloc[0]
        if score_mode > best_so_far + 0.002:
            best_tta, best_so_far = mode, score_mode
    print("selected TTA mode:", best_tta)
    return best_tta, tta_table


def choose_ensemble(model_names, val_probs, truth):
    """Step 4: try every non-empty combination of models."""
    subset_rows, subset_results = [], {}
    for k in range(1, len(model_names) + 1):
        for subset in itertools.combinations(model_names, k):
            thresholds, min_areas, tuned = tune_settings(mean_prob_fn(val_probs, subset), truth)
            subset_results[subset] = (thresholds, min_areas, tuned)
            subset_rows.append({"models": " + ".join(subset), "n_models": k,
                                "tuned score": tuned["score"], "tuned dice": tuned["dice"],
                                "empty acc": tuned["empty_acc"], "V6-style proxy": tuned["v6_proxy"]})
    subset_table = pd.DataFrame(subset_rows).sort_values("tuned score", ascending=False).reset_index(drop=True)
    print(subset_table.round(4).to_string(index=False))

    best_subset = max(subset_results, key=lambda s: subset_results[s][2]["score"])
    thresholds, min_areas, final_result = subset_results[best_subset]
    return best_subset, thresholds, min_areas, final_result, subset_table


def print_final_choice(best_subset, best_tta, thresholds, min_areas, final_result):
    print("\nselected models:", best_subset)
    print("selected TTA mode:", best_tta)
    settings_table = pd.DataFrame({"defect": DEFECTS, "threshold": thresholds, "min_area": min_areas,
                                   "val dice": final_result["dice_per_class"]})
    print(settings_table.round(4).to_string(index=False))
    print("final validation: score", round(final_result["score"], 4), "| dice", round(final_result["dice"], 4),
          "| empty acc", round(final_result["empty_acc"], 4), "| V6-style proxy", round(final_result["v6_proxy"], 4))

    # did any tuned value land on the edge of its grid? (this was a problem in V6 for min_area)
    for defect, threshold, min_area in zip(DEFECTS, thresholds, min_areas):
        notes = []
        if threshold in (THRESHOLD_GRID[0], THRESHOLD_GRID[-1]):
            notes.append("threshold is at the edge of the grid")
        if min_area == MIN_AREA_GRID[-1]:
            notes.append("min_area is at the edge of the grid")
        print(defect, "| threshold", threshold, "| min_area", min_area, "|",
              "; ".join(notes) if notes else "inside the grid")


def build_final_table(single_table, best_subset, final_result):
    """Step 5 table: V7 numbers next to the V6 numbers I recorded."""
    final_rows = []
    for _, row in single_table.iterrows():
        final_rows.append({"model": row["model"],
                           "V7 tuned (V6-style proxy)": row["tuned V6-style proxy"],
                           "V6 tuned proxy": V6_TUNED_PROXY.get(row["model"], np.nan),
                           "V7 tuned (competition-style)": row["tuned score"]})
    final_rows.append({"model": "ensemble: " + " + ".join(best_subset),
                       "V7 tuned (V6-style proxy)": final_result["v6_proxy"],
                       "V6 tuned proxy": V6_ENSEMBLE_PROXY,
                       "V7 tuned (competition-style)": final_result["score"]})
    final_table = pd.DataFrame(final_rows)
    print(final_table.round(4).to_string(index=False))
    return final_table


def log_to_wandb(wandb_mode, best_subset, best_tta, thresholds, min_areas, final_result,
                 single_table, tta_table, subset_table, final_table):
    import wandb
    run = wandb.init(project=WANDB_PROJECT, name="tuning", mode=wandb_mode,
                     config={"selected_models": list(best_subset), "tta_mode": best_tta,
                             "thresholds": thresholds, "min_areas": min_areas})
    run.log({"single_models": wandb.Table(dataframe=single_table),
             "tta_check": wandb.Table(dataframe=tta_table),
             "ensemble_subsets": wandb.Table(dataframe=subset_table),
             "final_comparison": wandb.Table(dataframe=final_table)})
    run.summary["final_val_score"] = final_result["score"]
    run.summary["final_val_dice"] = final_result["dice"]
    run.finish()


def parse_args():
    parser = argparse.ArgumentParser(description="Tune thresholds, TTA and the ensemble on the validation set.")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                        help="models to compare (default: all, each needs a trained *_best.pth)")
    parser.add_argument("--skip-size-check", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dirs()
    seed_everything()

    wandb_mode = setup_wandb()
    data = prepare_data(check_sizes=not args.skip_size_check)
    val_loader = build_val_loader(data)
    truth = ValTruth(val_loader)

    val_probs, single_table, best_single = compare_single_models(args.models, val_loader, truth)
    best_tta, tta_table = check_tta(best_single, val_probs, val_loader, truth)

    # recompute the validation probabilities of all models with the chosen TTA mode
    if best_tta != "none":
        for name in args.models:
            model = load_best(name)
            val_probs[name] = compute_val_probs(model, val_loader, best_tta)
            del model
            free_gpu_memory()
        print("validation probabilities recomputed with TTA mode:", best_tta)
    else:
        print("no TTA selected, keeping the single-pass probabilities")

    best_subset, thresholds, min_areas, final_result, subset_table = choose_ensemble(
        args.models, val_probs, truth)
    print_final_choice(best_subset, best_tta, thresholds, min_areas, final_result)
    subset_table.to_csv(os.path.join(OUTPUT_DIR, "ensemble_subsets.csv"), index=False)

    final_table = build_final_table(single_table, best_subset, final_result)
    log_to_wandb(wandb_mode, best_subset, best_tta, thresholds, min_areas, final_result,
                 single_table, tta_table, subset_table, final_table)

    # inference.py reads this file
    save_json({"models": list(best_subset), "tta_mode": best_tta,
               "thresholds": thresholds, "min_areas": min_areas,
               "val_score": final_result["score"], "val_dice": final_result["dice"],
               "val_empty_acc": final_result["empty_acc"], "val_v6_proxy": final_result["v6_proxy"]},
              SETTINGS_PATH)
    print("saved:", SETTINGS_PATH)

    best_row = single_table.iloc[0]
    print("\nbest single model:", best_row["model"], "| tuned score", round(float(best_row["tuned score"]), 4))
    weakest = DEFECTS[int(np.argmin(final_result["dice_per_class"]))]
    print("weakest defect class on validation:", weakest,
          "| dice", round(float(min(final_result["dice_per_class"])), 4))


if __name__ == "__main__":
    main()
