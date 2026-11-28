"""Retraining policies and the fine-tuning step used to simulate them."""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from mediscan.monitoring.monitor import DriftMonitor
from mediscan.monitoring.simulator import evaluate_month


class StaticPolicy:
    """Never retrain (reference)."""

    name = "static"

    def should_retrain(self, month_index, status, n_months):
        return False


class PeriodicPolicy:
    """Retrain at the end of every `every` months, whatever the monitor says."""

    def __init__(self, every=3):
        self.every = every
        self.name = f"periodic_{every}m"

    def should_retrain(self, month_index, status, n_months):
        return (month_index + 1) % self.every == 0 and month_index + 1 < n_months


class TriggerPolicy:
    """Retrain at the end of any month in which the monitor raised an alert."""

    name = "trigger_based"

    def should_retrain(self, month_index, status, n_months):
        return status != "OK" and month_index + 1 < n_months


def fine_tune(model, recent, replay, device, epochs=2, lr=1e-4, batch_size=128, seed=0):
    """Fine-tune a copy of the model on recent labeled data plus a replay sample.

    The replay sample of original training data limits catastrophic forgetting.

    Args:
        model: Model to adapt (not modified).
        recent: ColoredMNIST dataset of the month used for retraining.
        replay: Tuple (images, labels) sampled from the original training data.
        device: Torch device.

    Returns:
        The adapted model in eval mode.
    """
    torch.manual_seed(seed)
    tuned = copy.deepcopy(model).to(device)
    images = torch.cat([recent.images, replay[0]])
    labels = torch.cat([recent.labels, replay[1]])
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(tuned.parameters(), lr=lr)
    tuned.train()
    for _ in range(epochs):
        for x, y in loader:
            loss = F.cross_entropy(tuned(x.to(device)), y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return tuned.eval()


def run_policy(base_model, policy, stream, indices, replay, device, monitor_kwargs):
    """Simulate the stream under a retraining policy.

    After a retraining, the images used for it are excluded from later evaluation, so
    accuracy is never measured on shapes the model was just trained on (the stream
    months are drawn from the same 10k MNIST test pool).

    Returns:
        Dict with "months" (per-month results) and "report" (monitor report).
    """
    model = copy.deepcopy(base_model)
    monitor = DriftMonitor(**monitor_kwargs)
    used = np.array([], dtype=int)
    months = []
    for t, month in enumerate(stream):
        keep = torch.from_numpy(~np.isin(indices[t], used))
        metrics = evaluate_month(model, month["data"], device, mask=keep)
        status, action = monitor.check(month["month"], metrics["accuracy"])
        retrain = policy.should_retrain(t, status, len(stream))
        months.append({"month": month["month"], "rho": month["rho"], **metrics,
                       "status": status, "action": action, "retrained_after": retrain})
        if retrain:
            model = fine_tune(model, month["data"], replay, device)
            used = np.union1d(used, indices[t])
            monitor.rebaseline()
    return {"policy": policy.name, "months": months, "report": monitor.get_report()}