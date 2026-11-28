"""Preparation steps: each step is fitted on train and applied to every split."""

import torch

from mediscan.pipeline import augmentations as aug
from mediscan.pipeline.data_dict import compute_aligned, concat_dicts


class Step:
    """Base class: fit() learns parameters from train data, transform() applies them.

    Attributes:
        name: Step name used in logs.
        train_only: If True, the step is skipped for validation and test splits.
    """

    name = "step"
    train_only = False

    def fit(self, data):
        """Learn parameters from the (already transformed) training data."""
        return self

    def transform(self, data):
        """Return a new data dict; must not modify the input in place."""
        raise NotImplementedError


class IntegrityCheck(Step):
    """Validate shapes, label range and finiteness of the data."""

    name = "integrity_check"

    def transform(self, data):
        images, labels = data["images"], data["labels"]
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 28, 28):
            raise ValueError(f"Unexpected image shape {tuple(images.shape)}")
        if len(images) != len(labels):
            raise ValueError("images and labels differ in length")
        if labels.min() < 0 or labels.max() > 9:
            raise ValueError("labels outside 0-9")
        if not torch.isfinite(images).all():
            raise ValueError("images contain NaN or inf")
        return data


class Normalize(Step):
    """Min-max scale images to [0, 1] using the range observed on train."""

    name = "normalization"

    def __init__(self):
        self.low, self.high = 0.0, 1.0

    def fit(self, data):
        self.low = data["images"].min().item()
        self.high = data["images"].max().item()
        return self

    def transform(self, data):
        scale = max(self.high - self.low, 1e-8)
        out = dict(data)
        out["images"] = ((data["images"] - self.low) / scale).clamp(0, 1)
        return out


class UnbiasedAugmentation(Step):
    """Append recolored, slightly rotated copies of training images (rho ~ 0.5).

    The copies reuse existing training shapes; only the ink color is re-drawn
    independently of the label. This is counterfactual color augmentation, not new
    images. Applied to the training split only.
    """

    name = "unbiased_augmentation"
    train_only = True

    def __init__(self, fraction=0.1, max_rotation=10.0, noise_std=0.0, seed=0):
        self.fraction = fraction
        self.max_rotation = max_rotation
        self.noise_std = noise_std
        self.seed = seed

    def transform(self, data):
        gen = aug.make_generator(self.seed)
        n_orig = len(data["labels"])
        n_new = int(round(self.fraction * n_orig))
        src = torch.randperm(n_orig, generator=gen)[:n_new]

        images = aug.random_rotation(data["images"][src], self.max_rotation, gen)
        images, colors = aug.random_recolor(images, data["colors"][src], 1.0, gen)
        if self.noise_std > 0:
            images = aug.add_gaussian_noise(images, self.noise_std, gen)
        labels = data["labels"][src]
        new = {
            "images": images,
            "labels": labels,
            "colors": colors,
            "aligned": compute_aligned(labels, colors),
            "synthetic": torch.ones(n_new, dtype=torch.bool),
            "source": src.clone(),
        }
        return concat_dicts(data, new)


class GroupAnnotation(Step):
    """Add group ids (label * 2 + color) and uniform default sample weights."""

    name = "group_annotation"

    def transform(self, data):
        out = dict(data)
        out["groups"] = data["labels"] * 2 + data["colors"]
        out["weights"] = torch.ones(len(data["labels"]))
        return out


class BiasAwareWeights(Step):
    """Weight samples inversely to the size of their (color, digit) cell.

    Every one of the 20 cells then carries equal total weight, so the weighted
    color-label correlation becomes ~0.5. Weights have mean 1 on the train split.
    """

    name = "bias_aware_weights"

    def __init__(self):
        self.table = None

    def fit(self, data):
        cell = data["colors"] * 10 + data["labels"]
        counts = torch.bincount(cell, minlength=20).float()
        self.table = len(cell) / (20.0 * counts.clamp(min=1.0))
        return self

    def transform(self, data):
        out = dict(data)
        out["weights"] = self.table[data["colors"] * 10 + data["labels"]]
        return out


class AuxFeatures(Step):
    """Optional feature engineering: [red ink mass, green ink mass, active area]."""

    name = "aux_features"

    def transform(self, data):
        images = data["images"]
        red = images[:, 0].sum((1, 2))
        green = images[:, 1].sum((1, 2))
        area = (images.max(dim=1).values > 0.1).sum((1, 2)).float()
        out = dict(data)
        out["aux"] = torch.stack([red, green, area], dim=1)
        return out