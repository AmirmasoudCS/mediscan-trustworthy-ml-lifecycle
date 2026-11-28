## Model Validation Decision

**Model:** MediScanCNN-Baseline v1.0
**Validator:** [validator name]
**Date:** 2026-11-28

### Results Summary

| Metric | Threshold | Result | Status |
|--------|-----------|--------|--------|
| ID Accuracy | ≥ 95.0% | 99.5% | PASS |
| OOD-1 Accuracy | ≥ 85.0% | 94.0% | PASS |
| OOD-2 Accuracy | ≥ 70.0% | 89.2% | PASS |
| Fairness Gap | ≤ 5.0% | 12.4% | FAIL |
| ECE | ≤ 0.050 | 0.002 | PASS |
| Robustness (Gaussian noise) | ≥ 80.0% | 57.5% | FAIL |
| Faithfulness | ≥ 0.60 | 0.53 | FAIL |

### Decision: CONDITIONALLY APPROVED

### Comments

Key accuracy criteria are met, but these are not: Fairness Gap, Robustness (Gaussian noise), Faithfulness. Deploy only with drift monitoring in place and a plan to address them.

## Supporting Evidence

### Fairness audit (rho = 0.5 test set)

| Group | Samples | Accuracy |
|---|---|---|
| red / digits 0-4 | 2578 | 99.7% |
| red / digits 5-9 | 2464 | 87.3% |
| green / digits 0-4 | 2561 | 89.6% |
| green / digits 5-9 | 2397 | 99.4% |

### OOD stress test

| rho | Accuracy |
|---|---|
| 0.99 | 99.5% |
| 0.9 | 98.3% |
| 0.7 | 95.9% |
| 0.5 | 94.0% |
| 0.3 | 91.4% |
| 0.1 | 89.2% |

### Gaussian noise sweep (rho = 0.5 set)

| Noise sigma | Accuracy |
|---|---|
| 0.0 | 94.0% |
| 0.1 | 92.0% |
| 0.2 | 57.5% |
| 0.3 | 18.5% |
| 0.5 | 9.7% |

### Additional measurements

- Color-flip consistency (prediction unchanged when red and green are swapped): 88.1%
- ECE before temperature scaling (ID): 0.002
- Temperature used: 1.314
- Accuracy gap ID - OOD-1: 5.5 points

Figures: `reports/figures/val_*.png`
