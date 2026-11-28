"""Plotting functions for the exploratory data analysis (EDA)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from mediscan import config as C

COLOR_NAMES = ["red", "green"]
PALETTE = {"red": "#d62728", "green": "#2ca02c"}


def save_figure(fig, name, tight=True):
    """Save a figure into the reports directory and close it.

    Args:
        fig: A matplotlib figure.
        name: File name inside the figures directory.
        tight: Whether to call tight_layout (disable for constrained layouts).

    Returns:
        The path of the saved file.
    """
    path = C.FIGURES_DIR / name
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def measured_rho(ds):
    """Fraction of samples whose color matches their label's majority color."""
    return ds.aligned.float().mean().item()


def digit_stats(ds, threshold=0.1):
    """Compute active area and bounding-box aspect ratio for every image.

    Args:
        ds: A ColoredMNIST dataset.
        threshold: Pixel intensity above which a pixel counts as active.

    Returns:
        Tuple (area, aspect_ratio) of numpy arrays, aspect = width / height.
    """
    mask = ds.images.max(dim=1).values > threshold  # (N, H, W)

    def span(m):
        first = m.float().argmax(1)
        last = m.shape[1] - 1 - m.flip(1).float().argmax(1)
        return (last - first + 1).clamp(min=1).numpy()

    height = span(mask.any(2))
    width = span(mask.any(1))
    return mask.sum((1, 2)).numpy(), width / height


def plot_class_distribution(ds):
    """Figure 1: number of samples per digit, with the mean as reference."""
    counts = torch.bincount(ds.labels, minlength=10).numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(10), counts, color="#4c72b0")
    ax.bar_label(bars, padding=2, fontsize=8)
    ax.axhline(counts.mean(), ls="--", color="gray", label=f"mean = {counts.mean():.0f}")
    ax.set(title=f"Class distribution (train), min/max = {counts.min() / counts.max():.2f}",
           xlabel="Digit", ylabel="Samples", xticks=range(10),
           ylim=(0, counts.max() * 1.12))
    ax.legend()
    return save_figure(fig, "01_class_distribution.png")


def plot_color_distribution(ds):
    """Figure 2: number of red vs green samples with percentages."""
    counts = torch.bincount(ds.colors, minlength=2).numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    bars = ax.bar(COLOR_NAMES, counts, color=[PALETTE[c] for c in COLOR_NAMES])
    ax.bar_label(bars, labels=[f"{c} ({c / counts.sum():.1%})" for c in counts], padding=2)
    ax.set(title="Color distribution (train)", ylabel="Samples",
           ylim=(0, counts.max() * 1.12))
    return save_figure(fig, "02_color_distribution.png")


def plot_color_shape_matrix(ds):
    """Figure 3: 2x10 table of (color, digit) counts."""
    matrix = np.zeros((2, 10), dtype=int)
    for c in range(2):
        matrix[c] = torch.bincount(ds.labels[ds.colors == c], minlength=10).numpy()
    fig, ax = plt.subplots(figsize=(9, 3))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="viridis", ax=ax,
                yticklabels=COLOR_NAMES, xticklabels=range(10))
    ax.set(title="Color-shape matrix (train)", xlabel="Digit", ylabel="Color")
    return save_figure(fig, "03_color_shape_matrix.png")


def plot_sample_images(ds):
    """Figure 4: one example per (color, digit): 10 red and 10 green."""
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for c in range(2):
        for d in range(10):
            idx = torch.nonzero((ds.colors == c) & (ds.labels == d))[0].item()
            axes[c, d].imshow(ds.images[idx].permute(1, 2, 0).numpy())
            axes[c, d].axis("off")
            if c == 0:
                axes[c, d].set_title(str(d))
    fig.suptitle("Sample images (top: red, bottom: green)")
    return save_figure(fig, "04_sample_images.png")


def plot_brightness(ds):
    """Figure 5: histogram of non-zero pixel intensities (log scale)."""
    gray = ds.images.max(dim=1).values.flatten()
    vals = gray[gray > 0]
    vals = vals[torch.randperm(len(vals))[:2_000_000]].numpy()
    saturated = (vals >= 0.99).mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=50, color="#4c72b0")
    ax.set_yscale("log")
    ax.text(0.5, 0.92, f"{saturated:.0%} of ink pixels are saturated (>= 0.99)",
            transform=ax.transAxes, ha="center")
    ax.set(title="Pixel brightness (non-zero pixels, train)",
           xlabel="Intensity", ylabel="Pixels (log scale)")
    return save_figure(fig, "05_brightness_distribution.png")


def _stat_figure(ds, values, xlabel, bins, title, name):
    """Two panels: density by ink color, and boxplot per digit."""
    colors = ds.colors.numpy()
    labels = ds.labels.numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4),
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    for c, cname in enumerate(COLOR_NAMES):
        sel = values[colors == c]
        ax1.hist(sel, bins=bins, density=True, alpha=0.5, color=PALETTE[cname],
                 label=f"{cname} (mean {sel.mean():.2f})")
    ax1.set(title=f"{title} by ink color", xlabel=xlabel, ylabel="Density")
    ax1.legend()

    box = ax2.boxplot([values[labels == d] for d in range(10)], patch_artist=True,
                      showfliers=False)
    for d, patch in enumerate(box["boxes"]):
        patch.set_facecolor(PALETTE["red" if d < 5 else "green"])
        patch.set_alpha(0.6)
    ax2.set_xticks(range(1, 11))
    ax2.set_xticklabels(range(10))
    ax2.set(title=f"{title} per digit (box color = majority ink color)",
            xlabel="Digit", ylabel=xlabel)
    return save_figure(fig, name)


def plot_digit_size(ds):
    """Figure 6: active area (pixels above threshold) per image."""
    area, _ = digit_stats(ds)
    bins = np.linspace(0, np.percentile(area, 99.5), 40)
    return _stat_figure(ds, area, "Active pixels", bins, "Digit size",
                        "06_digit_size_distribution.png")


def plot_aspect_ratio(ds):
    """Figure 7: bounding-box width / height per image."""
    _, aspect = digit_stats(ds)
    bins = np.linspace(0, 2, 31)
    return _stat_figure(ds, aspect, "Width / height", bins, "Aspect ratio",
                        "07_aspect_ratio_distribution.png")


def plot_off_diagonal(ds):
    """Figure 8: off-diagonal (color-label mismatched) samples."""
    off = ~ds.aligned
    counts = torch.bincount(ds.labels[off], minlength=10).numpy()
    fig = plt.figure(figsize=(12, 5), layout="constrained")
    grid = fig.add_gridspec(2, 10, height_ratios=[3, 1.4])
    ax = fig.add_subplot(grid[0, :])
    bars = ax.bar(range(10), counts, color="#dd8452")
    ax.bar_label(bars, padding=2, fontsize=8)
    ax.set(title=f"Off-diagonal samples per digit (train, {int(off.sum())} total, "
                 f"{off.float().mean():.1%} of train)",
           xlabel="Digit", ylabel="Samples", xticks=range(10),
           ylim=(0, counts.max() * 1.15))
    for d in range(10):
        sub = fig.add_subplot(grid[1, d])
        idx = torch.nonzero(off & (ds.labels == d))[0].item()
        sub.imshow(ds.images[idx].permute(1, 2, 0).numpy())
        sub.set_title(f"{d} in {COLOR_NAMES[ds.colors[idx].item()]}", fontsize=8)
        sub.axis("off")
    return save_figure(fig, "08_off_diagonal_analysis.png", tight=False)


def plot_rho_across_sets(splits):
    """Figure 9: measured color-label correlation vs. target for each dataset."""
    targets = {"train": C.RHO_TRAIN, "val": C.RHO_TRAIN, **C.TEST_SETS}
    names = list(splits)
    values = [measured_rho(splits[n]) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values, color="#4c72b0")
    ax.scatter(range(len(names)), [targets[n] for n in names], marker="_", s=2500,
               color="black", zorder=3, label="target rho")
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax.set(title="Measured rho per dataset", ylabel="rho", ylim=(0, 1.1))
    ax.legend()
    return save_figure(fig, "09_rho_across_sets.png")


def plot_drift_stream(stream):
    """Figure 10: scheduled vs measured rho over the 6 deployment months."""
    months = [m["month"] for m in stream]
    scheduled = [m["rho"] for m in stream]
    measured = [measured_rho(m["data"]) for m in stream]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhspan(0, 0.5, color="#d62728", alpha=0.08)
    ax.axhline(0.5, ls=":", color="gray")
    ax.text(5, 0.52, "no correlation", ha="right", color="gray", fontsize=9)
    ax.text(5, 0.04, "reversed correlation", ha="right", color="#d62728", fontsize=9)
    ax.plot(months, scheduled, "--o", label="scheduled")
    ax.plot(months, measured, "-s", label="measured")
    ax.set(title="Concept drift in the deployment stream", ylabel="rho", ylim=(0, 1.05))
    ax.legend()
    return save_figure(fig, "10_drift_stream.png")


def plot_shortcut_strength(ds):
    """Figure 11: P(red | digit), the strength of the color shortcut per class."""
    p_red = np.array([(ds.colors[ds.labels == d] == 0).float().mean().item()
                      for d in range(10)])
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(10), p_red,
                  color=[PALETTE["red" if d < 5 else "green"] for d in range(10)],
                  alpha=0.75)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in p_red], padding=2, fontsize=8)
    ax.axhline(0.5, ls="--", color="gray", label="no shortcut (0.5)")
    ax.set(title="Shortcut strength per digit (train)", xlabel="Digit",
           ylabel="P(red | digit)", xticks=range(10), ylim=(0, 1.1))
    ax.legend(loc="center right")
    return save_figure(fig, "11_shortcut_strength.png")


def plot_class_balance_across_splits(splits):
    """Figure 12: class proportions in train / val / test, to check consistency."""
    names = list(splits)
    width = 0.8 / len(names)
    x = np.arange(10)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, name in enumerate(names):
        counts = torch.bincount(splits[name].labels, minlength=10).float()
        ax.bar(x + (i - (len(names) - 1) / 2) * width, (counts / counts.sum()).numpy(),
               width, label=name)
    ax.axhline(0.1, ls="--", color="gray")
    ax.set(title="Class proportions per split", xlabel="Digit", ylabel="Proportion",
           xticks=range(10))
    ax.legend()
    return save_figure(fig, "12_class_balance_across_splits.png")