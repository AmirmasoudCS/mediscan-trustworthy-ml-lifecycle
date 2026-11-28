"""Loading helpers for the processed and prepared Colored MNIST artifacts."""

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


def load_prepared(version):
    """Load a prepared dataset version produced by the preparation pipeline.

    Args:
        version: One of "v1.0", "v1.1", "v1.2".

    Returns:
        A dict mapping split name to a dict of tensors (images are float32).
    """
    prepared = torch.load(C.PREPARED_DIR / f"colored_mnist_{version}.pt")
    for data in prepared.values():
        data["images"] = data["images"].float()
    return prepared