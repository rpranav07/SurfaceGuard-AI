"""Loss functions.

compound_loss is the V7 loss: BCE + a Dice loss that is calculated per defect class over the
whole batch and only for the classes that are present in the batch.
"""
import pandas as pd
import torch
import torch.nn as nn

bce_loss = nn.BCEWithLogitsLoss()


def v6_compound_loss(logits, target):
    # the V6 loss, only kept here for the demo below
    bce = bce_loss(logits, target)
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(2, 3))
    total = probability.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * intersection + 1.0) / (total + 1.0)
    return 0.5 * bce + 0.5 * (1.0 - dice.mean())


def compound_loss(logits, target):
    bce = bce_loss(logits, target)
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(0, 2, 3))
    total = probability.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
    dice = (2 * intersection + 1.0) / (total + 1.0)
    present = target.sum(dim=(0, 2, 3)) > 0
    if present.any():
        dice_loss = 1.0 - dice[present].mean()
    else:
        dice_loss = logits.sum() * 0.0
    return 0.5 * bce + 0.5 * dice_loss


def loss_demo():
    """Toy example: 8 images, 4 classes, small 32 x 100 masks. Only two classes have defects."""
    toy_target = torch.zeros(8, 4, 32, 100)
    toy_target[0:3, 0, 10:20, 30:50] = 1
    toy_target[0:2, 2, 5:25, 60:62] = 1

    predict_nothing = torch.full_like(toy_target, -10.0)
    predict_perfect = toy_target * 20 - 10
    blurry_prob = torch.where(toy_target > 0, torch.tensor(0.6), torch.tensor(0.02))
    predict_blurry = torch.logit(blurry_prob)

    rows = []
    for label, logits in [("predict nothing", predict_nothing),
                          ("perfect", predict_perfect),
                          ("blurry (0.6 on defects, 0.02 everywhere else)", predict_blurry)]:
        rows.append({"prediction": label,
                     "V6 loss": round(v6_compound_loss(logits, toy_target).item(), 3),
                     "V7 loss": round(compound_loss(logits, toy_target).item(), 3)})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    loss_demo()
