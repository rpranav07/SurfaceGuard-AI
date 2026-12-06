"""Prediction with optional test-time augmentation (TTA). Used by tune.py and inference.py."""
import torch

from src.config import DEVICE, USE_AMP
from src.models import model_forward


@torch.no_grad()
def predict_probs(model, image, mode="none"):
    """Probability maps for a batch of images.

    mode: "none" = one pass
          "h"    = + horizontal flip
          "hv"   = + horizontal, vertical and both flips
    """
    def run(x):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model_forward(model, x)
        return torch.sigmoid(logits.float())

    total = run(image)
    count = 1
    if mode in ("h", "hv"):
        total = total + torch.flip(run(torch.flip(image, dims=[3])), dims=[3])
        count += 1
    if mode == "hv":
        total = total + torch.flip(run(torch.flip(image, dims=[2])), dims=[2])
        total = total + torch.flip(run(torch.flip(image, dims=[2, 3])), dims=[2, 3])
        count += 2
    return total / count
