# Data Versions

| Version | Date | Changes | Train samples | rho (raw) | rho (effective) |
|---|---|---|---|---|---|
| v1.0 | 2026-11-28 | Original Colored MNIST (rho=0.99), integrity-checked and normalized | 50000 | 0.990 | 0.990 |
| v1.1 | 2026-11-28 | v1.0 + 5,000 unbiased recolored/rotated copies of training images (10%) | 55000 | 0.945 | 0.945 |
| v1.2 | 2026-11-28 | v1.1 + bias-aware sample weights (equal weight per color x digit cell) | 55000 | 0.945 | 0.500 |
