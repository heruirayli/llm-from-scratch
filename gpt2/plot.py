import argparse
import glob
import json
import os
import matplotlib.pyplot as plt


def plot_training_curves(curve_path=None, curves_dir="training_curves"):
    # Set curve_path to a specific "training_curves/loss_curve_*.json" path to plot
    # or leave as None to plot the most recent one
    if curve_path is None:
        saved_curves = sorted(glob.glob(os.path.join(curves_dir, "loss_curve_*.json")))
        if not saved_curves:
            raise FileNotFoundError(f"No saved training curve files found in '{curves_dir}/'.")
        curve_path = saved_curves[-1]

    with open(curve_path, "r") as f:
        loaded_curve_data = json.load(f)

    loaded_train_losses = loaded_curve_data["train_losses"]
    loaded_val_losses = loaded_curve_data["val_losses"]
    loaded_train_accuracies = loaded_curve_data["train_accuracies"]
    loaded_val_accuracies = loaded_curve_data["val_accuracies"]
    loaded_steps_per_epoch = loaded_curve_data["steps_per_epoch"]

    loaded_steps = range(len(loaded_train_losses))
    loaded_epochs_seen = [step / loaded_steps_per_epoch for step in loaded_steps]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(loaded_epochs_seen, loaded_train_losses, label="Train loss")
    axes[0, 0].plot(loaded_epochs_seen, loaded_val_losses, label="Val loss", linestyle="--")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title(f"Loss vs Epoch ({os.path.basename(curve_path)})")
    axes[0, 0].legend()

    axes[0, 1].plot(loaded_steps, loaded_train_losses, label="Train loss")
    axes[0, 1].plot(loaded_steps, loaded_val_losses, label="Val loss", linestyle="--")
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].set_title(f"Loss vs Step ({os.path.basename(curve_path)})")
    axes[0, 1].legend()

    axes[1, 0].plot(loaded_epochs_seen, loaded_train_accuracies, label="Train accuracy")
    axes[1, 0].plot(loaded_epochs_seen, loaded_val_accuracies, label="Val accuracy", linestyle="--")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title(f"Accuracy vs Epoch ({os.path.basename(curve_path)})")
    axes[1, 0].legend()

    axes[1, 1].plot(loaded_steps, loaded_train_accuracies, label="Train accuracy")
    axes[1, 1].plot(loaded_steps, loaded_val_accuracies, label="Val accuracy", linestyle="--")
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].set_title(f"Accuracy vs Step ({os.path.basename(curve_path)})")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()

    return fig, axes


def main():
    parser = argparse.ArgumentParser(description="Plot saved training curves")
    parser.add_argument("--curve-path", default=None,
                         help="Specific training_curves/loss_curve_*.json file; defaults to the most recent")
    parser.add_argument("--curves-dir", default="training_curves")
    args = parser.parse_args()

    plot_training_curves(args.curve_path, args.curves_dir)


if __name__ == "__main__":
    main()
