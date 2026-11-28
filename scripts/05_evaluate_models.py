"""Stage 04: train models (baseline A, debiased B, and optional ablations)."""

import argparse
from dataclasses import replace

from mediscan import config as C
from mediscan.training.configs import ABLATIONS, PRESETS
from mediscan.training.trainer import train
from mediscan.utils.factflow import FactFlow


def main():
    """Train the requested presets in order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", nargs="+", default=["baseline", "debiased"],
                        choices=[*PRESETS, "ablations"])
    parser.add_argument("--epochs", type=int, default=None,
                        help="override the number of epochs (useful for a quick test)")
    args = parser.parse_args()

    names = []
    for name in args.preset:
        names.extend(ABLATIONS if name == "ablations" else [name])

    flow = FactFlow(C.FACTFLOW_PATH)
    for name in names:
        cfg = PRESETS[name]
        if args.epochs is not None:
            cfg = replace(cfg, epochs=args.epochs)
        train(cfg, flow)


if __name__ == "__main__":
    main()