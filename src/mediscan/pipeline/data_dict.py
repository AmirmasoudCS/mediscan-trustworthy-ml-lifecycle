"""Helpers for the dict-of-tensors representation used by the preparation pipeline."""

import torch

# Keys that every sample carries; derived keys (groups, weights, aux) are recomputed.
KEYS = ("images", "labels", "colors", "aligned", "synthetic", "source")


def compute_aligned(labels, colors):
    """Return True where the ink color matches the label's majority color."""
    return colors == (labels >= 5).long()


def dataset_to_dict(ds):
    """Convert a ColoredMNIST dataset into the pipeline's dict representation.

    Args:
        ds: A ColoredMNIST dataset.

    Returns:
        Dict with images, labels, colors, aligned, synthetic (False everywhere)
        and source (-1 everywhere, meaning "original sample").
    """
    n = len(ds)
    return {
        "images": ds.images.clone(),
        "labels": ds.labels.clone(),
        "colors": ds.colors.clone(),
        "aligned": ds.aligned.clone(),
        "synthetic": torch.zeros(n, dtype=torch.bool),
        "source": torch.full((n,), -1, dtype=torch.long),
    }


def concat_dicts(a, b):
    """Concatenate the per-sample keys of two data dicts (derived keys are dropped)."""
    return {k: torch.cat([a[k], b[k]]) for k in KEYS}


def rho_of(data, weighted=False):
    """Color-label correlation of a data dict, optionally weighted by sample weights."""
    aligned = data["aligned"].float()
    if weighted and "weights" in data:
        w = data["weights"]
        return ((w * aligned).sum() / w.sum()).item()
    return aligned.mean().item()


def describe(data):
    """Short summary (size, shape, rho) used in pipeline logs."""
    return {
        "n": len(data["labels"]),
        "shape": list(data["images"].shape),
        "rho": round(rho_of(data), 4),
    }


def image_hashes(images):
    """Hash the grayscale content of every image (for exact-duplicate detection)."""
    gray = (images.max(dim=1).values * 255).round().to(torch.uint8).numpy()
    return {hash(g.tobytes()) for g in gray}