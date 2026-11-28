"""Vectorized image augmentations for Colored MNIST (all operate on batches)."""

import math

import torch
import torch.nn.functional as F

from mediscan.config import RED, GREEN


def make_generator(seed):
    """Create a seeded torch random generator."""
    return torch.Generator().manual_seed(seed)


def to_gray(images):
    """Collapse red/green ink images (N, 3, H, W) to intensity (N, H, W)."""
    return images.max(dim=1).values


def recolor(gray, colors):
    """Paint grayscale digits (N, H, W) with red or green ink given per sample."""
    images = torch.zeros(gray.shape[0], 3, *gray.shape[1:])
    red, green = colors == RED, colors == GREEN
    images[red, 0] = gray[red]
    images[green, 1] = gray[green]
    return images


def grayscale(images):
    """Remove color information: intensity replicated over 3 channels."""
    return to_gray(images).unsqueeze(1).repeat(1, 3, 1, 1)


def random_recolor(images, colors, p=1.0, generator=None):
    """Re-assign the ink color of a random subset independently of the label.

    Args:
        images: Tensor (N, 3, H, W) with pure red/green ink (apply before noise).
        colors: Long tensor (N,) with current colors.
        p: Probability that a sample gets a fresh random color.
        generator: Optional torch.Generator for reproducibility.

    Returns:
        Tuple (new_images, new_colors).
    """
    n = len(colors)
    pick = torch.rand(n, generator=generator) < p
    fresh = torch.randint(0, 2, (n,), generator=generator)
    new_colors = torch.where(pick, fresh, colors)
    return recolor(to_gray(images), new_colors), new_colors


def random_rotation(images, max_degrees, generator=None):
    """Rotate every image by an angle drawn uniformly from [-max, max] degrees."""
    n = images.shape[0]
    angles = (torch.rand(n, generator=generator) * 2 - 1) * max_degrees * math.pi / 180.0
    cos, sin = torch.cos(angles), torch.sin(angles)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False)


def add_gaussian_noise(images, std, generator=None):
    """Add Gaussian noise and clamp to [0, 1]."""
    noise = torch.randn(images.shape, generator=generator) * std
    return (images + noise).clamp(0, 1)


def jitter_intensity(images, strength, generator=None):
    """Randomly dim each image by a factor in [1 - strength, 1]."""
    factor = 1 - strength * torch.rand(images.shape[0], 1, 1, 1, generator=generator)
    return images * factor