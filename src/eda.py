"""Exploratory data analysis. Saves the figures in reports/figures/.

    python -m src.eda
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config import DEFECTS, FIGURES_DIR, SEED, ensure_dirs
from src.data import load_data
from src.rle import rle_decode, run_rle_tests

# numbers recorded in the V6 notebook, to check that the data did not change
V6_PERCENT = {"defect_a": 9.5, "defect_b": 2.7, "defect_c": 36.0, "defect_d": 15.0}
V6_NO_DEFECT = 5516


def defect_frequency(per_image):
    frequency = per_image.sum().rename("images_with_defect").to_frame()
    frequency["percent_of_images"] = 100 * frequency["images_with_defect"] / len(per_image)
    return frequency


def plot_overview(train_df, per_image, frequency, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    frequency["percent_of_images"].plot.bar(ax=axes[0], rot=0, title="Images with each defect (%)")
    per_image.sum(axis=1).value_counts().sort_index().plot.bar(ax=axes[1], rot=0, title="Defect types per image")
    train_df[train_df["mask_area"] > 0].boxplot(column="mask_area", by="defect_type", ax=axes[2], showfliers=False)
    axes[2].set_title("Defect mask area")
    axes[2].set_xlabel("defect type")
    axes[2].set_ylabel("pixels")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_examples(data, save_path):
    """One positive example for each defect."""
    fig, axes = plt.subplots(4, 1, figsize=(13, 8))
    for axis, defect in zip(axes, DEFECTS):
        row = data.train_df[(data.train_df["defect_type"] == defect) & (data.train_df["has_mask"])].iloc[0]
        image = cv2.cvtColor(cv2.imread(data.train_paths[row.image_id]), cv2.COLOR_BGR2RGB)
        mask = rle_decode(row.mask_rle)
        axis.imshow(image)
        axis.imshow(np.ma.masked_equal(mask, 0), cmap="autumn", alpha=0.55)
        axis.set_title(defect + " | " + row.image_id)
        axis.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_brightness(data, save_path, sample_size=300):
    """Compare brightness of a small sample of train and test images."""
    rng = np.random.RandomState(SEED)
    train_sample = rng.choice(list(data.train_paths.keys()), size=min(sample_size, len(data.train_paths)), replace=False)
    test_sample = rng.choice(data.test_ids, size=min(sample_size, len(data.test_ids)), replace=False)
    train_means = [cv2.imread(data.train_paths[i], cv2.IMREAD_GRAYSCALE).mean() for i in train_sample]
    test_means = [cv2.imread(data.test_paths[i], cv2.IMREAD_GRAYSCALE).mean() for i in test_sample]

    fig = plt.figure(figsize=(8, 3))
    plt.hist(train_means, bins=30, alpha=0.6, label="train")
    plt.hist(test_means, bins=30, alpha=0.6, label="test")
    plt.title("Average image brightness")
    plt.xlabel("mean pixel value")
    plt.ylabel("number of images")
    plt.legend()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print("train mean brightness:", round(float(np.mean(train_means)), 2))
    print("test mean brightness:", round(float(np.mean(test_means)), 2))


def main():
    ensure_dirs()
    data = load_data()

    frequency = defect_frequency(data.per_image)
    print(frequency.round(1).to_string())
    no_defect_now = int((data.per_image.sum(axis=1) == 0).sum())
    print("images with no defect:", no_defect_now)

    # compare with the numbers of the V6 notebook
    for defect, old_value in V6_PERCENT.items():
        new_value = round(float(frequency.loc[defect, "percent_of_images"]), 1)
        status = "same" if abs(new_value - old_value) < 0.1 else "CHANGED"
        print(defect, "| V6:", old_value, "| now:", new_value, "|", status)
    print("images without defect | V6:", V6_NO_DEFECT, "| now:", no_defect_now)

    run_rle_tests(data.train_df)

    plot_overview(data.train_df, data.per_image, frequency, FIGURES_DIR / "eda_overview.png")
    plot_examples(data, FIGURES_DIR / "defect_examples.png")
    plot_brightness(data, FIGURES_DIR / "brightness_comparison.png")
    print("figures saved in", FIGURES_DIR)


if __name__ == "__main__":
    main()
