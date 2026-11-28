"""Evaluation metrics shared by training, model comparison, and validation."""

import torch
import torch.nn.functional as F


def accuracy(logits, labels):
    """Fraction of correct argmax predictions."""
    return (logits.argmax(1) == labels).float().mean().item()


def group_accuracy(preds, labels, groups, num_groups=20):
    """Per-group accuracy.

    Args:
        preds: Predicted labels, shape (N,).
        labels: True labels, shape (N,).
        groups: Group ids in [0, num_groups), shape (N,).
        num_groups: Number of groups.

    Returns:
        Tuple (accuracy per group with NaN for empty groups, sample count per group).
    """
    correct = (preds == labels).float()
    sums = torch.zeros(num_groups).index_add(0, groups, correct)
    counts = torch.bincount(groups, minlength=num_groups).float()
    acc = sums / counts.clamp(min=1.0)
    acc[counts == 0] = float("nan")
    return acc, counts


def worst_group_accuracy(preds, labels, groups, num_groups=20, min_count=1):
    """Lowest accuracy over groups with at least min_count samples."""
    acc, counts = group_accuracy(preds, labels, groups, num_groups)
    return acc[counts >= min_count].min().item()


def expected_calibration_error(probs, labels, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf, pred = probs.max(1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            gap = (correct[mask].mean() - conf[mask].mean()).abs()
            ece += mask.float().mean() * gap
    return float(ece)


def fit_temperature(logits, labels, sample_weights=None):
    """Fit a temperature T by minimizing the (weighted) negative log-likelihood.

    Args:
        logits: Validation logits, shape (N, C).
        labels: Validation labels, shape (N,).
        sample_weights: Optional per-sample weights, e.g. group-balancing weights.

    Returns:
        The fitted temperature as a float. Accuracy is unchanged by temperature scaling.
    """
    weights = torch.ones(len(labels)) if sample_weights is None else sample_weights
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        nll = F.cross_entropy(logits / log_t.exp(), labels, reduction="none")
        loss = (nll * weights).sum() / weights.sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return log_t.exp().item()