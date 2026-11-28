# Model Comparison (Table 1)

Gap = ID accuracy minus OOD accuracy (in percentage points).

| Model | ID acc | OOD-1 acc | OOD-2 acc | Gap ID-OOD1 | Gap ID-OOD2 | Train time (s) |
|---|---|---|---|---|---|---|
| A (Baseline) | 99.5% | 93.9% | 89.2% | 5.6 | 10.3 | 379 |
| B (Debiased) | 99.2% | 99.1% | 98.9% | 0.1 | 0.2 | 428 |

Mean OOD accuracy gain of B over A: **+7.5 points** (target >= 15): **FAIL**

## Post-processing: temperature scaling (ECE, lower is better)

| Model | T | ECE ID raw | ECE ID calibrated | ECE OOD-1 raw | ECE OOD-1 calibrated |
|---|---|---|---|---|---|
| A (Baseline) | 1.31 | 0.002 | 0.002 | 0.026 | 0.013 |
| B (Debiased) | 1.38 | 0.003 | 0.002 | 0.003 | 0.002 |

## All models (ablations)

| Model | ID | OOD-1 | OOD-2 | Mean OOD | Best epoch |
|---|---|---|---|---|---|
| A (Baseline) | 99.5% | 93.9% | 89.2% | 91.5% | 7 |
| B (Debiased) | 99.2% | 99.1% | 98.9% | 99.0% | 9 |
