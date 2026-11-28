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


def _save(fig, name):
    """Save a figure into the reports directory and close it."""
    path = C.FIGURES_DIR / name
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
    """Figure 1: number of samples per digit."""
    counts = torch.bincount(ds.labels, minlength=10).numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=list(range(10)), y=counts, color="#4c72b0", ax=ax)
    ax.set(title="Class distribution (train)", xlabel="Digit", ylabel="Samples")
    return _save(fig, "01_class_distribution.png")


def plot_color_distribution(ds):
    """Figure 2: number of red vs green samples."""
    counts = torch.bincount(ds.colors, minlength=2).numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(COLOR_NAMES, counts, color=[PALETTE[c] for c in COLOR_NAMES])
    ax.set(title="Color distribution (train)", ylabel="Samples")
    return _save(fig, "02_color_distribution.png")


def plot_color_shape_matrix(ds):
    """Figure 3: 2x10 table of (color, digit) counts."""
    matrix = np.zeros((2, 10), dtype=int)
    for c in range(2):
        matrix[c] = torch.bincount(ds.labels[ds.colors == c], minlength=10).numpy()
    fig, ax = plt.subplots(figsize=(9, 3))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="viridis", ax=ax,
                yticklabels=COLOR_NAMES, xticklabels=range(10))
    ax.set(title="Color-shape matrix (train)", xlabel="Digit", ylabel="Color")
    return _save(fig, "03_color_shape_matrix.png")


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
    return _save(fig, "04_sample_images.png")


def plot_brightness(ds):
    """Figure 5: histogram of non-zero pixel intensities."""
    gray = ds.images.max(dim=1).values.flatten()
    vals = gray[gray > 0]
    vals = vals[torch.randperm(len(vals))[:2_000_000]].numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=50, color="#4c72b0")
    ax.set(title="Pixel brightness (non-zero pixels, train)",
           xlabel="Intensity", ylabel="Pixels")
    return _save(fig, "05_brightness_distribution.png")


def _hist_by_color(ds, values, title, xlabel, name):
    """Shared histogram of a per-image statistic, split by color."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, cname in enumerate(COLOR_NAMES):
        ax.hist(values[(ds.colors == c).numpy()], bins=40, alpha=0.6,
                color=PALETTE[cname], label=cname)
    ax.set(title=title, xlabel=xlabel, ylabel="Images")
    ax.legend()
    return _save(fig, name)


def plot_digit_size(ds):
    """Figure 6: active area (pixels above threshold) per image."""
    area, _ = digit_stats(ds)
    return _hist_by_color(ds, area, "Digit size (train)", "Active pixels",
                          "06_digit_size_distribution.png")


def plot_aspect_ratio(ds):
    """Figure 7: bounding-box width / height per image."""
    _, aspect = digit_stats(ds)
    return _hist_by_color(ds, aspect, "Aspect ratio (train)", "Width / height",
                          "07_aspect_ratio_distribution.png")


def plot_off_diagonal(ds):
    """Figure 8: off-diagonal (color-label mismatched) samples."""
    off = ~ds.aligned
    counts = torch.bincount(ds.labels[off], minlength=10).numpy()
    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(2, 10)
    ax = fig.add_subplot(grid[0, :])
    sns.barplot(x=list(range(10)), y=counts, color="#dd8452", ax=ax)
    ax.set(title=f"Off-diagonal samples per digit (train, {int(off.sum())} total)",
           xlabel="Digit", ylabel="Samples")
    for d in range(10):
        sub = fig.add_subplot(grid[1, d])
        idx = torch.nonzero(off & (ds.labels == d))[0].item()
        sub.imshow(ds.images[idx].permute(1, 2, 0).numpy())
        sub.axis("off")
    return _save(fig, "08_off_diagonal_analysis.png")


def plot_rho_across_sets(splits):
    """Figure 9: measured color-label correlation of each dataset."""
    names = list(splits)
    values = [measured_rho(splits[n]) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values, color="#4c72b0")
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center")
    ax.set(title="Measured rho per dataset", ylabel="rho", ylim=(0, 1.05))
    return _save(fig, "09_rho_across_sets.png")


def plot_drift_stream(stream):
    """Figure 10: scheduled vs measured rho over the 6 deployment months."""
    months = [m["month"] for m in stream]
    scheduled = [m["rho"] for m in stream]
    measured = [measured_rho(m["data"]) for m in stream]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(months, scheduled, "--o", label="scheduled")
    ax.plot(months, measured, "-s", label="measured")
    ax.set(title="Concept drift in the deployment stream", ylabel="rho",
           ylim=(0, 1.05))
    ax.legend()
    return _save(fig, "10_drift_stream.png")