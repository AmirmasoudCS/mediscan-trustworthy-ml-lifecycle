"""Training configurations (presets) for the baseline, debiased, and ablation models."""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Hyperparameters and mitigation switches for one training run."""

    name: str
    data_version: str = "v1.0"
    epochs: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    weighted_sampling: bool = False
    color_jitter_p: float = 0.0
    group_dro: bool = False
    dro_eta: float = 0.01
    grayscale: bool = False
    select_by: str = "avg"  # validation metric for picking the best epoch: avg | worst_group
    seed: int = 42


PRESETS = {
    # Model A: week-2 style ERM on the original biased data, no mitigation.
    "baseline": TrainConfig(name="baseline"),
    # Model B: unbiased augmentation (v1.2 data) + bias-aware sampling + color jitter
    # + Group DRO, selected by worst-group validation accuracy.
    "debiased": TrainConfig(
        name="debiased", data_version="v1.2", weighted_sampling=True,
        color_jitter_p=0.5, group_dro=True, select_by="worst_group"),
    # Ablations: one mitigation at a time, plus a leave-one-out and a reference.
    "sampling_only": TrainConfig(
        name="sampling_only", data_version="v1.2", weighted_sampling=True,
        select_by="worst_group"),
    "jitter_only": TrainConfig(
        name="jitter_only", color_jitter_p=0.5, select_by="worst_group"),
    "dro_only": TrainConfig(
        name="dro_only", group_dro=True, select_by="worst_group"),
    "debiased_no_dro": TrainConfig(
        name="debiased_no_dro", data_version="v1.2", weighted_sampling=True,
        color_jitter_p=0.5, select_by="worst_group"),
    "grayscale": TrainConfig(
        name="grayscale", grayscale=True, select_by="worst_group"),
}

ABLATIONS = ["sampling_only", "jitter_only", "dro_only", "debiased_no_dro", "grayscale"]


def describe_methods(cfg):
    """List the mitigation methods a configuration uses, grouped by stage."""
    pre = []
    if cfg.data_version in ("v1.1", "v1.2"):
        pre.append("unbiased_augmentation")
    if cfg.weighted_sampling:
        pre.append("bias_aware_sampling")
    if cfg.color_jitter_p > 0:
        pre.append(f"color_jittering(p={cfg.color_jitter_p})")
    if cfg.grayscale:
        pre.append("grayscale_conversion")
    return {"pre_processing": pre, "in_processing": ["group_dro"] if cfg.group_dro else []}