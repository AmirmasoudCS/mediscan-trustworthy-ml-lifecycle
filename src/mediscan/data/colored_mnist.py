"""Colored MNIST construction and the simulated deployment stream."""

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from mediscan.config import RED, GREEN


class ColoredMNIST(Dataset):
    """MNIST digits tinted red or green with a controlled color-label correlation.

    Attributes:
        images: Float tensor of shape (N, 3, 28, 28) with values in [0, 1].
        labels: Long tensor of digit labels, shape (N,).
        colors: Long tensor, 0 = red, 1 = green.
        aligned: Bool tensor, True where color matches the label's majority color.
    """

    def __init__(self, images, labels, colors, aligned):
        self.images = images
        self.labels = labels
        self.colors = colors
        self.aligned = aligned

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def _extract(dataset):
    """Return (grayscale images in [0, 1], labels) from an MNIST dataset or Subset."""
    if isinstance(dataset, Subset):
        base, idx = dataset.dataset, torch.as_tensor(np.asarray(dataset.indices))
    else:
        base, idx = dataset, torch.arange(len(dataset))
    return base.data[idx].float() / 255.0, base.targets[idx].long()


def make_colored_mnist(dataset, rho, seed=0):
    """Color an MNIST dataset so that P(color matches label group) = rho.

    Digits 0-4 are associated with red, 5-9 with green. With probability rho a
    sample receives its associated color, otherwise the opposite one.

    Args:
        dataset: An MNIST dataset or a torch Subset of one.
        rho: Color-label correlation in [0, 1].
        seed: Random seed for reproducibility.

    Returns:
        A ColoredMNIST dataset.
    """
    gray, labels = _extract(dataset)
    rng = np.random.default_rng(seed)

    majority = (labels >= 5).long()  # 0 -> red, 1 -> green
    keep = torch.from_numpy(rng.random(len(labels)) < rho)
    colors = torch.where(keep, majority, 1 - majority)

    images = torch.zeros(len(labels), 3, 28, 28)
    red, green = colors == RED, colors == GREEN
    images[red, 0] = gray[red]
    images[green, 1] = gray[green]
    return ColoredMNIST(images, labels, colors, keep)


def make_deployment_stream(mnist_dataset, drift_schedule, seed=100):
    """Build the 6-month deployment stream with gradually drifting rho.

    Each month is sampled without replacement from the pool; months may overlap
    in underlying digits (the pool is only 10k images) but differ in coloring.

    Args:
        mnist_dataset: MNIST dataset used as the image pool.
        drift_schedule: List of (count, rho, month_label) tuples.
        seed: Base random seed.

    Returns:
        A list of dicts with keys month, rho, data.
    """
    rng = np.random.default_rng(seed)
    stream = []
    for i, (count, rho, label) in enumerate(drift_schedule):
        idx = rng.choice(len(mnist_dataset), size=count, replace=False)
        subset = Subset(mnist_dataset, idx.tolist())
        stream.append({
            "month": label,
            "rho": rho,
            "data": make_colored_mnist(subset, rho, seed=seed + i),
        })
    return stream