"""Plots for the training history."""
import matplotlib.pyplot as plt


def plot_training_curves(histories, save_path=None, show=False):
    fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
    for name, history in histories.items():
        if not history:
            continue
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history], label=name + " train")
        axes[0].plot(epochs, [row["val_loss"] for row in history], linestyle="--", label=name + " val")
        axes[1].plot(epochs, [row["score"] for row in history], label=name)
        axes[2].plot(epochs, [row["lr"] for row in history], label=name)
    axes[0].set_title("Training and validation loss")
    axes[1].set_title("Validation score (threshold 0.5)")
    axes[2].set_title("Learning rate (decoder group)")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.legend(fontsize=7)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print("saved figure:", save_path)
    if show:
        plt.show()
    plt.close(fig)


def report_collapsed_epochs(histories):
    """Did a model collapse to "predict nothing" """
    for name, history in histories.items():
        if not history:
            continue
        collapsed = [row["epoch"] for row in history if abs(row["score"] - 0.3) < 1e-3]
        best_row = max(history, key=lambda row: row["score"])
        print(f"{name}: epochs with score 0.30: {len(collapsed)} of {len(history)} {collapsed} "
              f"| best epoch {best_row['epoch']} with score {best_row['score']:.4f}")
