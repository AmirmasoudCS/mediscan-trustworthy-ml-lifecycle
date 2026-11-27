"""Stage 01: build Colored MNIST splits, OOD test sets, and the deployment stream."""

import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset

from mediscan import config as C
from mediscan.data.colored_mnist import make_colored_mnist, make_deployment_stream
from mediscan.utils.factflow import FactFlow


def main():
    """Create and save all datasets, logging the key facts."""
    flow = FactFlow(C.FACTFLOW_PATH)
    tf = transforms.ToTensor()
    mnist_train = datasets.MNIST(C.DATA_DIR, train=True, download=True, transform=tf)
    mnist_test = datasets.MNIST(C.DATA_DIR, train=False, download=True, transform=tf)

    perm = torch.randperm(len(mnist_train), generator=torch.Generator().manual_seed(C.SEED))
    train_idx = perm[: C.N_TRAIN].tolist()
    val_idx = perm[C.N_TRAIN : C.N_TRAIN + C.N_VAL].tolist()

    splits = {
        "train": make_colored_mnist(Subset(mnist_train, train_idx), C.RHO_TRAIN, C.SEED),
        "val": make_colored_mnist(Subset(mnist_train, val_idx), C.RHO_TRAIN, C.SEED + 1),
    }
    for i, (name, rho) in enumerate(C.TEST_SETS.items()):
        splits[name] = make_colored_mnist(mnist_test, rho, C.SEED + 10 + i)

    for name, ds in splits.items():
        torch.save(ds, C.PROCESSED_DIR / f"colored_mnist_{name}.pt")
        measured = ds.aligned.float().mean().item()
        print(f"{name}: n={len(ds)}, measured rho={measured:.3f}")

    stream = make_deployment_stream(mnist_test, C.DRIFT_SCHEDULE, C.STREAM_SEED)
    torch.save(stream, C.PROCESSED_DIR / "deployment_stream.pt")

    flow.log_fact("data_understanding", "bias_detected", {
        "bias_type": "social",
        "description": "Ink color correlates with digit group (patient type)",
        "rho_train": C.RHO_TRAIN,
        "severity": "high",
    })
    flow.log_fact("data_preparation", "datasets_built", {
        "sizes": {k: len(v) for k, v in splits.items()},
        "note": "Tests and stream drawn from the 10k MNIST test pool (see README).",
    })


if __name__ == "__main__":
    main()