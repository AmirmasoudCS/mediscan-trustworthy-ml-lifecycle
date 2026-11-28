"""Loading helpers for the processed Colored MNIST artifacts."""

import torch

from mediscan import config as C


def load_split(name):
    """Load a processed Colored MNIST split.

    Args:
        name: One of "train", "val", "test_id", "test_ood1", "test_ood2".

    Returns:
        The saved ColoredMNIST dataset.
    """
    path = C.PROCESSED_DIR / f"colored_mnist_{name}.pt"
    return torch.load(path, weights_only=False)


def load_stream():
    """Load the simulated 6-month deployment stream.

    Returns:
        A list of dicts with keys month, rho, data.
    """
    return torch.load(C.PROCESSED_DIR / "deployment_stream.pt", weights_only=False)