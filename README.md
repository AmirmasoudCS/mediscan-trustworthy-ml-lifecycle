# MediScan: Trustworthy ML Across the Full Lifecycle

A hands-on project that follows a machine learning model from problem specification to
deployment monitoring. The scenario: MediScan reads handwritten patient file numbers from
scanned documents, and ink color (red = critical, green = stable) happens to correlate
with the digit group in the training data. A model can then learn the color instead of the
shape and fail in hospitals that use other inks.

The project uses Colored MNIST with a controlled color-digit correlation (rho), and covers
problem specification, data understanding, data preparation with versioning, bias-aware
modeling, independent validation, and drift monitoring with retraining strategies.

## Key findings

- **Bias strength matters.** With rho = 0.9 the baseline CNN was already robust (OOD
  accuracy 98.7% and 97.9%), because color carries only one bit and shape is needed anyway.
  With rho = 0.99 the shortcut becomes harmful (see below).
- **The debiased model removes the shortcut.** Pre-processing, bias-aware sampling and
  Group DRO keep accuracy at about 99% for every rho, while the baseline falls to 89% when
  the correlation reverses.
- **Independent validation is honest about weaknesses.** Both models fail the Gaussian-noise
  robustness test (about 55% at sigma = 0.2), and attribution faithfulness is slightly below
  target. The debiased model is conditionally approved.
- **Monitoring and retraining work as designed.** In a 6-month drift simulation the
  baseline slides to 88.7% and is flagged by the monitor; a retraining after month 3
  restores about 97.7%. The debiased model needs no retraining.

## Results (rho = 0.99 training data)

| Model | ID acc | OOD-1 acc (rho 0.5) | OOD-2 acc (rho 0.1) | Fairness gap | Color-flip consistency |
|---|---|---|---|---|---|
| A: Baseline | 99.5% | 93.9% | 89.2% | 12.4% | 88.1% |
| B: Debiased | 99.2% | 99.1% | 98.9% | 0.5% | 99.4% |

Mean OOD accuracy improves by 7.5 points (91.5% to 99.0%), which is short of the +15
point target in the brief; the mean OOD error drops by about 88%. Full tables:
`docs/results_table1.md`, `docs/validation_debiased.md`, `docs/deployment_table2.md`.

![Model comparison](reports/figures/model_comparison.png)
![Shortcut strength per digit](reports/figures/11_shortcut_strength.png)
![OOD stress test](reports/figures/val_ood_stress.png)
![Deployment simulation](reports/figures/deploy_accuracy.png)

## Project structure

```
src/mediscan/   data, eda, pipeline, models, training, evaluation, validation, monitoring
scripts/        numbered stages 01-07
docs/           problem spec, datasheet, model card, validation forms, tables, strategy
reports/figures/  all generated figures
artifacts/      model weights, FactFlow log, JSON reports
```

## Reproducing the results

```
pip install -r requirements.txt
pip install -e .

python scripts/01_build_datasets.py            # Colored MNIST splits and drift stream
python scripts/02_eda.py                       # 12 EDA figures, bias facts
python scripts/03_prepare_data.py              # data versions v1.0, v1.1, v1.2
python scripts/04_train.py                     # baseline A and debiased B
python scripts/05_evaluate_models.py           # Table 1, temperature scaling
python scripts/06_validate_models.py --validator "NAME"   # independent validation
python scripts/07_deploy_and_monitor.py        # deployment simulation, monitoring
```

Data versions are tracked with DVC (`docs/data_versioning.md`). Optional ablations:
`python scripts/04_train.py --preset ablations`, then rerun stage 05.

## Lifecycle stages and where to find them

| Stage | Output |
|---|---|
| Problem specification | `docs/problem_spec.md` |
| Data understanding | `docs/datasheet.md`, figures `01`-`12` |
| Data preparation | `docs/data_versions.md`, `docs/data_versioning.md` |
| Modeling | `docs/results_table1.md`, `artifacts/model_*.pth`, `docs/model_card.md` |
| Evaluation | `docs/validation_*.md`, `reports/figures/val_*.png` |
| Deployment and monitoring | `docs/deployment_table2.md`, `docs/retraining_strategy.md` |
| Lifecycle log | `artifacts/factflow.json` |

## Limitations

- Synthetic data with one kind of bias; real handwriting and scanners are not covered.
- Test sets and the drift stream reuse the 10k MNIST test images with different colorings.
- Single training seed; no confidence intervals.
- Noise robustness and attribution faithfulness are open issues.