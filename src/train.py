"""Train the models.

Run from the project folder:
    python -m src.train                              # all four models
    python -m src.train --models unet_effb3          # only one model
    python -m src.train --epochs 2 --skip-timing-check   # quick test run

If the best checkpoint of a model already exists in models/, that model is not trained again.
"""



import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import wandb



from src.config import (BATCH_SIZE, CROP_W, DEFECTS, DEVICE, EPOCHS, FIGURES_DIR, GRAD_CLIP,
                        LR_DECODER, LR_ENCODER, MODEL_NAMES, RUN_TIMING_CHECK, SEED, TRAIN_BUDGET_HOURS,
                        USE_AMP, USE_SAMPLER, WANDB_PROJECT, WARMUP_EPOCHS, WEIGHT_DECAY, WEIGHTS_DIR,
                        ensure_dirs)



from src.data import build_train_loader, build_val_loader, prepare_data
from src.losses import compound_loss
from src.metrics import validate_model
from src.models import build_model, model_forward
from src.plots import plot_training_curves, report_collapsed_epochs
from src.utils import free_gpu_memory, load_json, save_json, seed_everything, setup_wandb


def make_optimizer(model):
    """Pretrained encoder gets LR_ENCODER, everything else LR_DECODER."""
    if hasattr(model, "encoder"):
        encoder_params = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_params}
        other_params = [p for p in model.parameters() if id(p) not in encoder_ids]
        groups = [{"params": encoder_params, "lr": LR_ENCODER},
                  {"params": other_params, "lr": LR_DECODER}]
    else:
        groups = [{"params": model.parameters(), "lr": LR_DECODER}]
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def make_scheduler(optimizer, epochs, steps_per_epoch):
    """Linear warm-up in the first epoch, then cosine down to 1% of the starting rate."""
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, WARMUP_EPOCHS * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_step(model, optimizer, scheduler, scaler, image, target):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
        logits = model_forward(model, image)
    loss = compound_loss(logits.float(), target)      # the loss is calculated in fp32
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return loss.item()


def train_one_epoch(model, optimizer, scheduler, scaler, train_loader):
    model.train()
    total_loss = 0.0
    for image, target in train_loader:
        image = image.to(DEVICE, non_blocking=True)
        target = target.to(DEVICE, non_blocking=True)
        total_loss += train_step(model, optimizer, scheduler, scaler, image, target)
    return total_loss / len(train_loader)


def train_model(name, train_loader, val_loader, epochs, wandb_mode):
    best_path = os.path.join(WEIGHTS_DIR, name + "_best.pth")
    last_path = os.path.join(WEIGHTS_DIR, name + "_last.pth")
    history_path = os.path.join(WEIGHTS_DIR, "history_" + name + ".json")
    if os.path.exists(best_path):
        print(name, "| best checkpoint exists, skipping training")
        return load_json(history_path) if os.path.exists(history_path) else []

    model = build_model(name).to(DEVICE)
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer, epochs, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    config = {"model": name, "epochs": epochs, "batch_size": BATCH_SIZE, "crop_width": CROP_W,
              "lr_decoder": LR_DECODER, "lr_encoder": LR_ENCODER, "weight_decay": WEIGHT_DECAY,
              "warmup_epochs": WARMUP_EPOCHS, "grad_clip": GRAD_CLIP, "use_sampler": USE_SAMPLER,
              "amp": USE_AMP, "seed": SEED, "train_images": len(train_loader.dataset),
              "val_images": len(val_loader.dataset)}
    run = wandb.init(project=WANDB_PROJECT, name=name, config=config, mode=wandb_mode)

    history, best_score, best_epoch = [], -1.0, 0
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, optimizer, scheduler, scaler, train_loader)
        result = validate_model(model, val_loader)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": result["val_loss"],
               "dice": result["dice"], "fp_score": result["fp_score"],
               "empty_acc": result["empty_acc"], "score": result["score"],
               "v6_proxy": result["v6_proxy"], "lr": optimizer.param_groups[-1]["lr"],
               "epoch_minutes": (time.time() - epoch_start) / 60}
        for defect, value in zip(DEFECTS, result["dice_per_class"]):
            row["dice_" + defect] = value
        history.append(row)
        run.log(row, step=epoch)

        torch.save(model.state_dict(), last_path)
        if result["score"] > best_score:
            best_score, best_epoch = result["score"], epoch
            torch.save(model.state_dict(), best_path)
        save_json(history, history_path)
        print(f"{name} | epoch {epoch}/{epochs} | train {train_loss:.4f} | val {result['val_loss']:.4f} "
              f"| dice {result['dice']:.4f} | empty acc {result['empty_acc']:.3f} | score {result['score']:.4f} "
              f"| {row['epoch_minutes']:.1f} min")

    run.summary["best_score"] = best_score
    run.summary["best_epoch"] = best_epoch
    run.summary["train_minutes"] = (time.time() - start_time) / 60
    run.finish()
    del model, optimizer
    return history


def time_check(name, train_loader, epochs, n_batches=25, skip=5):
    """Time a few training steps of one model (seconds per batch)."""
    model = build_model(name).to(DEVICE)
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer, epochs, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    model.train()
    times = []
    iterator = iter(train_loader)
    for i in range(n_batches):
        start = time.time()
        image, target = next(iterator)
        image, target = image.to(DEVICE), target.to(DEVICE)
        train_step(model, optimizer, scheduler, scaler, image, target)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        if i >= skip:
            times.append(time.time() - start)
    del iterator, model, optimizer
    free_gpu_memory()
    return float(np.mean(times))


def run_timing_check(model_names, epochs_per_model, train_loader):
    """Print the estimated training time. It only warns, it does not change EPOCHS."""
    timing_rows = []
    for name in model_names:
        seconds = time_check(name, train_loader, epochs_per_model[name])
        epoch_minutes = seconds * len(train_loader) / 60
        timing_rows.append({"model": name, "sec per batch": round(seconds, 3),
                            "est. min per epoch": round(epoch_minutes, 1),
                            "planned epochs": epochs_per_model[name],
                            "est. total min": round(epoch_minutes * epochs_per_model[name], 1)})
    timing_table = pd.DataFrame(timing_rows)
    print(timing_table.to_string(index=False))
    total_hours = timing_table["est. total min"].sum() / 60
    print("estimated training time (without validation):", round(total_hours, 2), "hours")
    if total_hours > TRAIN_BUDGET_HOURS:
        print("WARNING: this is more than my budget of", TRAIN_BUDGET_HOURS, "hours. I should lower EPOCHS in config.py.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the SurfaceGuard models.")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                        help="which models to train (default: all)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="same number of epochs for every model (default: EPOCHS in config.py)")
    parser.add_argument("--skip-timing-check", action="store_true")
    parser.add_argument("--skip-size-check", action="store_true",
                        help="do not open every image to check its size")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dirs()
    seed_everything()
    print("device:", DEVICE, "| mixed precision:", USE_AMP)
    print("torch:", torch.__version__)

    epochs_per_model = {name: args.epochs or EPOCHS[name] for name in args.models}
    print("epochs per model:", epochs_per_model)

    wandb_mode = setup_wandb()
    data = prepare_data(check_sizes=not args.skip_size_check)
    train_loader = build_train_loader(data)
    val_loader = build_val_loader(data)

    images, masks = next(iter(train_loader))
    print("image batch:", tuple(images.shape), images.dtype)
    print("mask batch:", tuple(masks.shape), masks.dtype)
    print("steps per epoch:", len(train_loader))

    if RUN_TIMING_CHECK and not args.skip_timing_check:
        run_timing_check(args.models, epochs_per_model, train_loader)

    histories = {}
    for name in args.models:
        histories[name] = train_model(name, train_loader, val_loader, epochs_per_model[name], wandb_mode)
        free_gpu_memory()

    plot_training_curves(histories, save_path=FIGURES_DIR / "training_curves.png")
    report_collapsed_epochs(histories)


if __name__ == "__main__":
    main()
