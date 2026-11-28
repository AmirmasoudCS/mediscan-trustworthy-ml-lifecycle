"""Central configuration: paths, seeds, and dataset constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PREPARED_DIR = DATA_DIR / "prepared"
FIGURES_DIR = ROOT / "reports" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"
DOCS_DIR = ROOT / "docs"
FACTFLOW_PATH = ARTIFACTS_DIR / "factflow.json"

SEED = 42
STREAM_SEED = 100

# Digits 0-4 are "red" (critical), 5-9 are "green" (stable) at full correlation.
RED, GREEN = 0, 1

N_TRAIN, N_VAL = 50_000, 10_000
RHO_TRAIN = 0.99  # color-label correlation of train / val / ID test
TEST_SETS = {"test_id": RHO_TRAIN, "test_ood1": 0.5, "test_ood2": 0.1}

DRIFT_SCHEDULE = [
    (5000, RHO_TRAIN, "month_1"),
    (5000, 0.8, "month_2"),
    (5000, 0.6, "month_3"),
    (5000, 0.4, "month_4"),
    (5000, 0.2, "month_5"),
    (5000, 0.1, "month_6"),
]

for _d in (PROCESSED_DIR, PREPARED_DIR, FIGURES_DIR, ARTIFACTS_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)