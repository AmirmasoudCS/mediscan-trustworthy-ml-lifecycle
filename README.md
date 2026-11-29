<div align="center">

# MediScan: Trustworthy ML Across the Full Lifecycle

**From problem specification to drift monitoring on a biased Colored MNIST scenario**

</div>

<div align="center"> <img src="reports/figures/banner.png" width="100%" alt="MediScan banner: the same handwritten digits in swapped ink color, with the predictions of the baseline (A) and debiased (B) models"> </div> <div align="center">

MediScan is a fictional startup that reads handwritten patient file numbers from scanned
documents. In its historical data, ink color (red = critical, green = stable) correlates
with the digit group, so a model can learn the color instead of the shape and fail in
hospitals that use other inks. This repository follows one model through the whole ML
lifecycle: problem specification, data understanding, versioned data preparation,
bias-aware modeling, independent validation, and deployment monitoring.

The complete write-up is in **[`docs/project_report.md`](docs/project_report.md)**.

## Key findings

- **Bias strength matters.** With a color-label correlation rho = 0.9 the baseline CNN was
  already robust (98.7% and 97.9% on the OOD sets). At rho = 0.99 the shortcut hurts.
- **Debiasing works.** Pre-processing, bias-aware sampling and Group DRO keep accuracy at
  about 99% on every test set; the baseline drops to 89% when the correlation reverses.
- **Independent validation is honest.** The baseline is rejected for a 12.4% fairness gap,
  and the debiased model is only conditionally approved: both models are brittle under
  Gaussian noise.
- **Monitoring and retraining.** In a 6-month drift simulation the baseline slides to
  88.7% and is flagged by the monitor; one retraining restores about 97.7%.
- **One target is not met:** the debiased model improves mean OOD accuracy by 7.5 points
  (target: 15), although the mean OOD error falls by about 88%.

<div align="center">

<img src="reports/figures/11_shortcut_strength.png" width="90%" alt="Shortcut strength per digit"><br>
<sub><b>Figure 1.</b> P(red | digit) in the training set (rho = 0.99): each digit is tied to
one ink color, which is the shortcut a model can exploit.</sub>

</div>

## Results

<div align="center">

| Model | ID acc | OOD-1 acc (rho 0.5) | OOD-2 acc (rho 0.1) | Fairness gap | Color-flip consistency |
|---|---|---|---|---|---|
| A: Baseline | 99.5% | 93.9% | 89.2% | 12.4% | 88.1% |
| B: Debiased | 99.2% | 99.1% | 98.9% | 0.5% | 99.4% |

<sub><b>Table 1.</b> Test accuracy, fairness gap and color-flip consistency (share of
predictions that stay unchanged when red and green are swapped) at rho = 0.99.</sub>

</div>

<div align="center">

<img src="reports/figures/model_comparison.png" width="90%" alt="Model comparison"><br>
<sub><b>Figure 2.</b> Test accuracy on the in-distribution set and the two OOD sets
(y-axis starts at 80%).</sub>

</div>

<div align="center">

<img src="reports/figures/val_ood_stress.png" width="90%" alt="OOD stress test"><br>
<sub><b>Figure 3.</b> Independent OOD stress test: accuracy as the test-set rho goes from
0.99 to 0.1. The debiased model stays flat; the baseline declines.</sub>

</div>

### Independent validation of the debiased model

<div align="center">

| Metric | Threshold | Result | Status |
|---|---|---|---|
| ID / OOD-1 / OOD-2 accuracy | >= 95% / 85% / 70% | 99.2% / 99.1% / 98.9% | PASS |
| Fairness gap | <= 5% | 0.5% | PASS |
| ECE (calibrated) | <= 0.05 | 0.002 | PASS |
| Robustness (Gaussian noise, sigma 0.2) | >= 80% | 55.3% | FAIL |
| Faithfulness | >= 0.60 | 0.54 | FAIL |

<sub><b>Table 2.</b> Decision: <b>conditionally approved</b>. The baseline model is rejected
because its fairness gap is 12.4%.</sub>

</div>

### Deployment and drift

<div align="center">

<img src="reports/figures/deploy_accuracy.png" width="90%" alt="Deployment simulation"><br>
<sub><b>Figure 4.</b> Six-month deployment simulation for both models under static, periodic
and trigger-based retraining. Dotted vertical lines mark retraining points.</sub>

</div>

<div align="center">

| Model | Policy | Retrainings | Mean accuracy | Last month |
|---|---|---|---|---|
| B (debiased) | static | 0 | 99.0% | 98.9% |
| A (baseline) | static | 0 | 93.7% | 88.7% |
| A (baseline) | trigger-based | 1 | 97.6% | 97.7% |

<sub><b>Table 3.</b> Selected retraining results. The chosen strategy is trigger-based
retraining with a replay buffer, re-validation and rollback.</sub>

</div>

## Lifecycle stages and documents

<div align="center">

| Stage | Script | Output |
|---|---|---|
| Problem specification | | [`docs/problem_spec.md`](docs/problem_spec.md) |
| Data understanding | `02_eda.py` | [`docs/datasheet.md`](docs/datasheet.md), `reports/figures/01`-`12` |
| Data preparation | `03_prepare_data.py` | [`docs/data_versions.md`](docs/data_versions.md), [`docs/data_versioning.md`](docs/data_versioning.md) |
| Modeling | `04_train.py`, `05_evaluate_models.py` | [`docs/results_table1.md`](docs/results_table1.md), [`docs/model_card.md`](docs/model_card.md) |
| Independent evaluation | `06_validate_models.py` | [`docs/validation_baseline.md`](docs/validation_baseline.md), [`docs/validation_debiased.md`](docs/validation_debiased.md) |
| Deployment and monitoring | `07_deploy_and_monitor.py` | [`docs/deployment_table2.md`](docs/deployment_table2.md), [`docs/retraining_strategy.md`](docs/retraining_strategy.md) |
| Lifecycle log | all stages | `artifacts/factflow.json` |

<sub><b>Table 4.</b> Where to find each stage. Stage 01 (<code>01_build_datasets.py</code>) builds the data.</sub>

</div>

## Reproducing the results

```
pip install -r requirements.txt
pip install -e .

python scripts/01_build_datasets.py
python scripts/02_eda.py
python scripts/03_prepare_data.py
python scripts/04_train.py
python scripts/05_evaluate_models.py
python scripts/06_validate_models.py --validator "NAME"
python scripts/07_deploy_and_monitor.py
```

Data versions are tracked with DVC (see [`docs/data_versioning.md`](docs/data_versioning.md)).
Optional ablation models: `python scripts/04_train.py --preset ablations`.

## Project structure

```
📁
├── 📁 artifacts
│   ├── 🧩 calibration.json
│   ├── 🧩 data_versions.json
│   ├── 🧩 factflow.json
│   ├── 📄 model_baseline.pth
│   ├── 🧩 model_comparison.json
│   ├── 📄 model_debiased.pth
│   ├── 🧩 monitoring_report.json
│   ├── 🧩 train_baseline.json
│   ├── 🧩 train_debiased.json
│   └── 🧩 validation_results.json
├── 📁 data
│   ├── 📁 prepared
│   │   ├── 📄 colored_mnist_v1.0.pt
│   │   ├── 📄 colored_mnist_v1.1.pt
│   │   └── 📄 colored_mnist_v1.2.pt
│   ├── 📄 prepared.dvc
│   └── 📄 processed.dvc
├── 📁 docs
│   ├── 📘 data_versioning.md
│   ├── 📘 data_versions.md
│   ├── 📘 datasheet.md
│   ├── 📘 deployment_table2.md
│   ├── 📘 model_card.md
│   ├── 📘 problem_spec.md
│   ├── 📘 project_report.md
│   ├── 📘 rerun_rho0.99.md
│   ├── 📘 results_table1.md
│   ├── 📘 retraining_strategy.md
│   ├── 📘 validation_baseline.md
│   └── 📘 validation_debiased.md
├── 📁 reports
│   └── 📁 figures
│       ├── 🖼️ 01_class_distribution.png
│       ├── 🖼️ 02_color_distribution.png
│       ├── 🖼️ 03_color_shape_matrix.png
│       ├── 🖼️ 04_sample_images.png
│       ├── 🖼️ 05_brightness_distribution.png
│       ├── 🖼️ 06_digit_size_distribution.png
│       ├── 🖼️ 07_aspect_ratio_distribution.png
│       ├── 🖼️ 08_off_diagonal_analysis.png
│       ├── 🖼️ 09_rho_across_sets.png
│       ├── 🖼️ 10_drift_stream.png
│       ├── 🖼️ 11_shortcut_strength.png
│       ├── 🖼️ 12_class_balance_across_splits.png
│       ├── 🖼️ deploy_accuracy.png
│       ├── 🖼️ deploy_label_free_signals.png
│       ├── 🖼️ model_comparison.png
│       ├── 🖼️ prep_augmentation_examples.png
│       ├── 🖼️ prep_rho_by_version.png
│       ├── 🖼️ prep_sample_weights.png
│       ├── 🖼️ training_curves.png
│       ├── 🖼️ val_calibration.png
│       ├── 🖼️ val_noise_sweep.png
│       ├── 🖼️ val_ood_stress.png
│       └── 🖼️ val_saliency.png
├── 📁 scripts
│   ├── 🐍 01_build_datasets.py
│   ├── 🐍 02_eda.py
│   ├── 🐍 03_prepare_data.py
│   ├── 🐍 04_train.py
│   ├── 🐍 05_evaluate_models.py
│   ├── 🐍 06_validate_models.py
│   ├── 🐍 07_deploy_and_monitor.py
│   └── 🐍 reset_prepared.py
├── 📁 src
│   └── 📁 mediscan
│       ├── 📁 data
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 colored_mnist.py
│       │   └── 🐍 io.py
│       ├── 📁 eda
│       │   ├── 🐍 __init__.py
│       │   └── 🐍 plots.py
│       ├── 📁 evaluation
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 metrics.py
│       │   └── 🐍 plots.py
│       ├── 📁 models
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 cnn.py
│       │   └── 🐍 group_dro.py
│       ├── 📁 monitoring
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 monitor.py
│       │   ├── 🐍 plots.py
│       │   ├── 🐍 retraining.py
│       │   └── 🐍 simulator.py
│       ├── 📁 pipeline
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 augmentations.py
│       │   ├── 🐍 data_dict.py
│       │   ├── 🐍 pipeline.py
│       │   ├── 🐍 report.py
│       │   └── 🐍 steps.py
│       ├── 📁 training
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 configs.py
│       │   └── 🐍 trainer.py
│       ├── 📁 utils
│       │   ├── 🐍 __init__.py
│       │   └── 🐍 factflow.py
│       ├── 📁 validation
│       │   ├── 🐍 __init__.py
│       │   ├── 🐍 checks.py
│       │   ├── 🐍 plots.py
│       │   └── 🐍 report.py
│       ├── 🐍 __init__.py
│       └── 🐍 config.py
├── ⚖️ LICENSE
├── ⚙️ pyproject.toml
├── 📘 README.md
└── 📝 requirements.txt
```
> Generated using [Tree Printer](https://github.com/AmirmasoudCS/Tree-Printer.git)

## Limitations

- Synthetic data with a single kind of bias; no real handwriting or scanners.
- The test sets and the drift stream reuse the same 10,000 MNIST test images, recolored.
- One training seed; no confidence intervals; ablations implemented but not run.
- Noise robustness and attribution faithfulness are open issues.