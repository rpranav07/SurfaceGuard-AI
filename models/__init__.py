"""All models. Every model lives in its own file, this file only connects them.

To add a new model: create a file with a build_<name>(pretrained) function,
add it to MODEL_BUILDERS below and add the name to MODEL_NAMES and EPOCHS in config.py.
"""
import os

import torch
import torch.nn.functional as F

from src.config import DEVICE, PRETRAINED, WEIGHTS_DIR
from src.models.scratch_unet import build_scratch_unet
from src.models.segformer_b3 import build_segformer_b3
from src.models.unet_effb3 import build_unet_effb3
from src.models.unetplusplus_effb4 import build_unetplusplus_effb4

MODEL_BUILDERS = {
    "scratch_unet": build_scratch_unet,
    "unet_effb3": build_unet_effb3,
    "unetplusplus_effb4": build_unetplusplus_effb4,
    "segformer_b3": build_segformer_b3,
}


def build_model(name, pretrained=PRETRAINED):
    if name not in MODEL_BUILDERS:
        raise ValueError("unknown model name: " + name)
    return MODEL_BUILDERS[name](pretrained=pretrained)


def model_forward(model, image):
    """Run the model and resize the output to the input size if it is smaller."""
    logits = model(image)
    if logits.shape[-2:] != image.shape[-2:]:
        logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
    return logits


def best_weights_path(name):
    return os.path.join(WEIGHTS_DIR, name + "_best.pth")


def load_best(name):
    """Build the model and load its best checkpoint."""
    # the weights come from the checkpoint, so no need to download the pretrained ones again
    model = build_model(name, pretrained=None).to(DEVICE).eval()
    model.load_state_dict(torch.load(best_weights_path(name), map_location=DEVICE))
    return model
