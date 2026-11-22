"""Validation metric.

competition-style score = 0.7 * foreground Dice + 0.2 * FP score + 0.1 * empty accuracy

The exact FP-score formula is not given, so this follows the definition from my Milestone 1
notebook. It is my assumption, so it is a competition-style score and not the official one.
- Foreground Dice: average Dice over the (image, defect) pairs that have a real defect.
- FP score: for pairs without a defect, 1 - (predicted pixels / 102400), averaged.
- Empty accuracy: fraction of pairs without a defect where the model predicts zero pixels.
A model that predicts nothing everywhere gets 0 + 0.2 + 0.1 = 0.3.
"""
import numpy as np
import torch

from src.config import DEVICE, H, USE_AMP, W
from src.losses import compound_loss
from src.models import model_forward


def competition_style_score(dice, fp_score, empty_acc):
    return 0.7 * dice + 0.2 * fp_score + 0.1 * empty_acc


def v6_proxy_score(dice, empty_acc):
    return 0.7 * dice + 0.3 * empty_acc


@torch.no_grad()
def validate_model(model, loader):
    """Quick check used during training: threshold 0.5 and no minimum area."""
    model.eval()
    losses = []
    dice_sum = torch.zeros(4, device=DEVICE)
    pos_count = torch.zeros(4, device=DEVICE)
    fp_sum = torch.zeros(4, device=DEVICE)
    empty_count = torch.zeros(4, device=DEVICE)
    empty_ok = torch.zeros(4, device=DEVICE)
    for image, target in loader:
        image, target = image.to(DEVICE), target.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model_forward(model, image)
        logits = logits.float()
        losses.append(compound_loss(logits, target).item())
        prediction = (torch.sigmoid(logits) >= 0.5).float()
        pred_area = prediction.sum(dim=(2, 3))
        true_area = target.sum(dim=(2, 3))
        intersection = (prediction * target).sum(dim=(2, 3))
        positive = (true_area > 0).float()
        empty = 1.0 - positive
        dice = 2 * intersection / (pred_area + true_area + 1e-7)
        dice_sum += (dice * positive).sum(dim=0)
        pos_count += positive.sum(dim=0)
        fp_sum += (pred_area / (H * W) * empty).sum(dim=0)
        empty_count += empty.sum(dim=0)
        empty_ok += ((pred_area == 0).float() * empty).sum(dim=0)
    dice = (dice_sum.sum() / pos_count.sum().clamp(min=1)).item()
    fp_score = 1.0 - (fp_sum.sum() / empty_count.sum().clamp(min=1)).item()
    empty_acc = (empty_ok.sum() / empty_count.sum().clamp(min=1)).item()
    per_class = (dice_sum / pos_count.clamp(min=1)).tolist()
    return {
        "val_loss": float(np.mean(losses)),
        "dice": dice,
        "fp_score": fp_score,
        "empty_acc": empty_acc,
        "score": competition_style_score(dice, fp_score, empty_acc),
        "v6_proxy": v6_proxy_score(dice, empty_acc),
        "dice_per_class": per_class,
    }
