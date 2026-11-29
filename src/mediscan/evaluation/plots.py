"""Plots for model comparison and training curves."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from mediscan import config as C
from mediscan.eda.plots import save_figure


def plot_model_comparison(rows):
    """Grouped bars of ID / OOD-1 / OOD-2 accuracy for every model."""
    x = np.arange(len(rows))
    width = 0.27
    keys = [("acc_test_id", f"ID (rho={C.RHO_TRAIN})"), ("acc_test_ood1", "OOD-1 (rho=0.5)"),
            ("acc_test_ood2", "OOD-2 (rho=0.1)")]
    fig, ax = plt.subplots(figsize=(max(7, 1.7 * len(rows)), 4.5))
    for i, (key, label) in enumerate(keys):
        bars = ax.bar(x + (i - 1) * width, [100 * r[key] for r in rows], width, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([r["display"] for r in rows], rotation=20, ha="right")
    ax.set(title="Test accuracy by model (y-axis starts at 80%)", ylabel="Accuracy (%)",
           ylim=(80, 108))
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    return save_figure(fig, "model_comparison.png")


def plot_training_curves(histories):
    """Validation average and worst-group accuracy per epoch for each model."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, history) in enumerate(histories.items()):
        epochs = [h["epoch"] for h in history]
        color = f"C{i}"
        ax.plot(epochs, [100 * h["val_acc"] for h in history], "--", color=color,
                label=f"{name} (avg)")
        ax.plot(epochs, [100 * h["val_worst_group_acc"] for h in history], "-o",
                color=color, label=f"{name} (worst group)")
    ax.set(title="Validation accuracy during training", xlabel="Epoch",
           ylabel="Accuracy (%)")
    ax.legend()
    return save_figure(fig, "training_curves.png")