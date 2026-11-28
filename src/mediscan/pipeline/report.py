"""Figures describing the data preparation stage."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import torch

from mediscan.eda.plots import save_figure


def plot_rho_by_version(records):
    """Bar chart of the raw and effective (weighted) rho for every data version."""
    versions = [r["version"] for r in records]
    raw = [r["rho_train"] for r in records]
    eff = [r["rho_effective"] for r in records]
    x = range(len(versions))
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar([i - 0.2 for i in x], raw, 0.4, label="raw rho", color="#4c72b0")
    b2 = ax.bar([i + 0.2 for i in x], eff, 0.4, label="effective rho (weighted)",
                color="#dd8452")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
    ax.axhline(0.5, ls=":", color="gray")
    ax.set(title="Color-label correlation of the training set by data version",
           xticks=list(x), xticklabels=versions, ylabel="rho", ylim=(0, 1.1))
    ax.legend(loc="lower left")
    return save_figure(fig, "prep_rho_by_version.png")


def plot_weight_table(data):
    """Heatmap of the mean sample weight in each (color, digit) cell."""
    table = torch.zeros(2, 10)
    for c in range(2):
        for d in range(10):
            mask = (data["colors"] == c) & (data["labels"] == d)
            table[c, d] = data["weights"][mask].mean()
    fig, ax = plt.subplots(figsize=(9, 3))
    sns.heatmap(table.numpy(), annot=True, fmt=".2f", cmap="magma_r", ax=ax,
                yticklabels=["red", "green"], xticklabels=range(10))
    ax.set(title="Bias-aware sample weights (v1.2 train)", xlabel="Digit", ylabel="Color")
    return save_figure(fig, "prep_sample_weights.png")


def plot_augmentation_examples(data, n=10):
    """Show original training images (top) next to their unbiased copies (bottom)."""
    syn = torch.nonzero(data["synthetic"]).flatten()[:n]
    src = data["source"][syn]
    fig, axes = plt.subplots(2, len(syn), figsize=(1.2 * len(syn), 3))
    for j in range(len(syn)):
        axes[0, j].imshow(data["images"][src[j]].permute(1, 2, 0).numpy())
        axes[1, j].imshow(data["images"][syn[j]].permute(1, 2, 0).numpy())
        axes[0, j].set_title(str(data["labels"][syn[j]].item()), fontsize=9)
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle("Original (top) vs unbiased augmented copy (bottom)")
    return save_figure(fig, "prep_augmentation_examples.png")