## Model Validation Decision

**Model:** MediScanCNN-Debiased v1.0
**Validator:** [validator name]
**Date:** 2026-11-28

### Results Summary

| Metric | Threshold | Result | Status |
|--------|-----------|--------|--------|
| ID Accuracy | ≥ 95.0% | 99.2% | PASS |
| OOD-1 Accuracy | ≥ 85.0% | 99.1% | PASS |
| OOD-2 Accuracy | ≥ 70.0% | 98.9% | PASS |
| Fairness Gap | ≤ 5.0% | 0.5% | PASS |
| ECE | ≤ 0.050 | 0.002 | PASS |
| Robustness (Gaussian noise) | ≥ 80.0% | 55.3% | FAIL |
| Faithfulness | ≥ 0.60 | 0.54 | FAIL |

### Decision: CONDITIONALLY APPROVED

### Comments

Key accuracy criteria are met, but these are not: Robustness (Gaussian noise), Faithfulness. Deploy only with drift monitoring in place and a plan to address them.

## Supporting Evidence

### Fairness audit (rho = 0.5 test set)

| Group | Samples | Accuracy |
|---|---|---|
| red / digits 0-4 | 2578 | 99.3% |
| red / digits 5-9 | 2464 | 98.9% |
| green / digits 0-4 | 2561 | 99.3% |
| green / digits 5-9 | 2397 | 98.8% |

### OOD stress test

| rho | Accuracy |
|---|---|
| 0.99 | 99.2% |
| 0.9 | 99.2% |
| 0.7 | 99.1% |
| 0.5 | 99.1% |
| 0.3 | 99.0% |
| 0.1 | 98.9% |

### Gaussian noise sweep (rho = 0.5 set)

| Noise sigma | Accuracy |
|---|---|
| 0.0 | 99.1% |
| 0.1 | 91.4% |
| 0.2 | 55.3% |
| 0.3 | 14.1% |
| 0.5 | 9.7% |

### Additional measurements

- Color-flip consistency (prediction unchanged when red and green are swapped): 99.4%
- ECE before temperature scaling (ID): 0.003
- Temperature used: 1.377
- Accuracy gap ID - OOD-1: 0.1 points

Figures: `reports/figures/val_*.png`
