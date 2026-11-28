"""Deployment simulation on the 6-month stream, with label-free drift signals."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from mediscan.data.colored_mnist import make_colored_mnist
from mediscan.training.trainer import predict_logits


def reproduce_stream_indices(pool_size, schedule, seed):
    """Recompute which pool images each stream month was drawn from.

    This mirrors make_deployment_stream, which draws every month without replacement
    from the pool using one seeded generator.
    """
    rng = np.random.default_rng(seed)
    return [rng.choice(pool_size, size=count, replace=False) for count, _, _ in schedule]


def verify_indices(stream, pool, indices, seed):
    """Check that the recomputed indices rebuild the saved stream exactly."""
    for i, (month, idx) in enumerate(zip(stream, indices)):
        rebuilt = make_colored_mnist(Subset(pool, idx.tolist()), month["rho"], seed=seed + i)
        if not torch.equal(rebuilt.images, month["data"].images):
            raise RuntimeError(f"Stream month {i + 1} does not match the recomputed indices")


def evaluate_month(model, data, device, mask=None):
    """Accuracy and two label-free signals for one month of the stream.

    Label-free signals: mean confidence, and rho_hat, the fraction of samples whose ink
    color matches the majority color of the *predicted* digit group. For a model that
    reads shape, rho_hat estimates the true color-label correlation without labels.

    Args:
        model: Deployed model.
        data: ColoredMNIST dataset for the month.
        device: Torch device.
        mask: Optional bool tensor selecting the samples to evaluate.
    """
    images, labels, colors = data.images, data.labels, data.colors
    if mask is not None:
        images, labels, colors = images[mask], labels[mask], colors[mask]
    probs = F.softmax(predict_logits(model, images, device), 1)
    conf, pred = probs.max(1)
    return {
        "n_eval": len(labels),
        "accuracy": (pred == labels).float().mean().item(),
        "mean_confidence": conf.mean().item(),
        "rho_hat": (colors == (pred >= 5).long()).float().mean().item(),
    }


class DeploymentSimulator:
    """Run a fixed model over the stream month by month and feed the monitor."""

    def __init__(self, model, stream_data, monitor, device):
        self.model = model
        self.stream_data = stream_data
        self.monitor = monitor
        self.device = device
        self.results = []

    def run(self):
        """Evaluate every month and return the list of result dicts."""
        for month in self.stream_data:
            metrics = evaluate_month(self.model, month["data"], self.device)
            status, action = self.monitor.check(month["month"], metrics["accuracy"])
            self.results.append({"month": month["month"], "rho": month["rho"],
                                 **metrics, "status": status, "action": action})
        return self.results