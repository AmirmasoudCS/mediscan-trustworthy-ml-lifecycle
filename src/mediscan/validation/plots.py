"""Figures for the independent validation."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from mediscan.eda.plots import save_figure
from mediscan.validation.report import TITLES


def _title(name):
    return TITLES.get(name, name)


def plot_ood_stress(all_results):
    """Accuracy of every model as the color-label correlation rho changes."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, res in all_results.items():
        rhos = [float(r) for r in res["ood_stress"]]
        accs = [100 * a for a in res["ood_stress"].values()]
        ax.plot(rhos, accs, "-o", label=_title(name))
    ax.axhline(85, ls="--", color="gray", lw=1, label="OOD-1 threshold (85%)")
    ax.set(title="OOD stress test", xlabel="rho of the test set", ylabel="Accuracy (%)",
           ylim=(0, 102))
    ax.invert_xaxis()
    ax.legend(loc="lower left", fontsize=8)
    return save_figure(fig, "val_ood_stress.png")


def plot_noise_sweep(all_results):
    """Accuracy of every model under increasing Gaussian noise."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, res in all_results.items():
        sigmas = [float(s) for s in res["noise_sweep"]]
        accs = [100 * a for a in res["noise_sweep"].values()]
        ax.plot(sigmas, accs, "-o", label=_title(name))
    ax.axhline(80, ls="--", color="gray", lw=1, label="threshold (80%)")
    ax.set(title="Robustness to Gaussian noise (rho = 0.5 set)", xlabel="Noise sigma",
           ylabel="Accuracy (%)", ylim=(0, 102))
    ax.legend(loc="lower left", fontsize=8)
    return save_figure(fig, "val_noise_sweep.png")


def plot_calibration(all_results):
    """Reliability diagrams before and after temperature scaling (ID test set)."""
    n = len(all_results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False)
    for ax, (name, res) in zip(axes[0], all_results.items()):
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
        ax.plot(res["reliability_raw"]["conf"], res["reliability_raw"]["acc"], "-o",
                label=f"raw (ECE {res['ece_raw']:.3f})")
        ax.plot(res["reliability_cal"]["conf"], res["reliability_cal"]["acc"], "-s",
                label=f"calibrated (ECE {res['ece']:.3f})")
        ax.set(title=_title(name), xlabel="Confidence", ylabel="Accuracy",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="upper left", fontsize=8)
    return save_figure(fig, "val_calibration.png")


def plot_saliency(images, attrs_by_model):
    """Attribution maps (gradient x input) of each model for the same images."""
    n = len(images)
    rows = 1 + len(attrs_by_model)
    fig, axes = plt.subplots(rows, n, figsize=(1.5 * n, 1.6 * rows), squeeze=False)
    for j in range(n):
        axes[0, j].imshow(images[j].permute(1, 2, 0).numpy())
    axes[0, 0].set_ylabel("input")
    for i, (name, attrs) in enumerate(attrs_by_model.items(), start=1):
        for j in range(n):
            a = attrs[j].abs()
            axes[i, j].imshow((a / (a.max() + 1e-8)).numpy(), cmap="inferno")
        axes[i, 0].set_ylabel(name, fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Attribution maps (|gradient x input|)")
    return save_figure(fig, "val_saliency.png")