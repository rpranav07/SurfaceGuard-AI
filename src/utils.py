"""Small helper functions used by several scripts."""
import json
import os
import random

import numpy as np
import torch

from src.config import SEED


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(obj, path):
    with open(path, "w") as file:
        json.dump(obj, file, indent=2)


def load_json(path):
    with open(path) as file:
        return json.load(file)


def setup_wandb():
    """Log in to Weights & Biases and return the mode ("online" or "offline").

    The key is read from the Kaggle secret WANDB_API_KEY, or from the environment
    variable WANDB_API_KEY when I run outside Kaggle. If both fail, the code
    switches to offline mode, so the logging never stops the training.
    """
    import wandb

    mode = "offline"
    try:
        try:
            from kaggle_secrets import UserSecretsClient
            key = UserSecretsClient().get_secret("WANDB_API_KEY")
        except ImportError:
            key = os.environ["WANDB_API_KEY"]
        wandb.login(key=key)
        mode = "online"
    except Exception as error:
        print("could not log in to W&B, using offline mode. reason:", repr(error)[:120])
    print("W&B mode:", mode)
    return mode
