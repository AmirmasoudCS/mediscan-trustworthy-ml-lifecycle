"""Data preparation pipeline: fit on train, apply to every split, log with FactFlow."""

from mediscan import config as C
from mediscan.pipeline.data_dict import describe
from mediscan.pipeline.steps import (
    AuxFeatures,
    BiasAwareWeights,
    GroupAnnotation,
    IntegrityCheck,
    Normalize,
    UnbiasedAugmentation,
)

VERSIONS = ("v1.0", "v1.1", "v1.2")


class DataPreparationPipeline:
    """Ordered list of steps with train-only fitting and optional FactFlow logging."""

    def __init__(self, flow=None):
        self.steps = []
        self.flow = flow

    def add_step(self, step):
        """Append a step and return self for chaining."""
        self.steps.append(step)
        return self

    def fit_transform(self, train, others):
        """Fit every step on train, then apply the fitted steps to the other splits.

        Steps marked train_only (augmentation) are skipped for the other splits so
        that validation and test data stay untouched.

        Args:
            train: Data dict of the training split.
            others: Dict mapping split name to data dict (val, tests).

        Returns:
            Tuple (train, others, log) with transformed data and a list of log entries.
        """
        log = []
        for step in self.steps:
            step.fit(train)
            train = step.transform(train)
            entry = {"step": step.name, "split": "train", **describe(train)}
            log.append(entry)
            if self.flow is not None:
                self.flow.log_fact("data_preparation", "pipeline_step", entry)

        prepared = {}
        for split, data in others.items():
            for step in self.steps:
                if not step.train_only:
                    data = step.transform(data)
            prepared[split] = data
            log.append({"step": "all_steps", "split": split, **describe(data)})
        return train, prepared, log


def build_pipeline(version, flow=None, seed=C.SEED):
    """Build the preparation pipeline for a given dataset version.

    v1.0: integrity check, normalization, group annotation, aux features.
    v1.1: v1.0 plus 10% unbiased augmentation.
    v1.2: v1.1 plus bias-aware sample weights.
    """
    if version not in VERSIONS:
        raise ValueError(f"Unknown version {version}; choose from {VERSIONS}")
    pipe = DataPreparationPipeline(flow)
    pipe.add_step(IntegrityCheck()).add_step(Normalize())
    if version in ("v1.1", "v1.2"):
        pipe.add_step(UnbiasedAugmentation(fraction=0.1, max_rotation=10.0, seed=seed))
    pipe.add_step(GroupAnnotation())
    if version == "v1.2":
        pipe.add_step(BiasAwareWeights())
    pipe.add_step(AuxFeatures())
    return pipe