# MediScan: Trustworthy Machine Learning Across the Full Lifecycle

**Project report.** Team: Amirmasoud Mohammadian | Validator: Amirmasoud Mohammadian 

This document describes every stage of the project in detail: problem specification,
data understanding, data preparation, modeling, independent validation, and deployment
monitoring. It is the long version of the repository `README.md`.

## Contents

1. [Introduction](#1-introduction)
2. [Problem specification](#2-problem-specification)
3. [Data understanding](#3-data-understanding)
4. [Data preparation](#4-data-preparation)
5. [Modeling](#5-modeling)
6. [Independent evaluation](#6-independent-evaluation)
7. [Deployment and monitoring](#7-deployment-and-monitoring)
8. [Conclusions](#8-conclusions)
9. [References](#9-references)
10. [Appendix: reproduction, deviations, file map](#10-appendix)

---

## 1. Introduction

### 1.1 Business context

MediScan is a fictional digital-health startup. Its software reads patient file numbers
from scanned, handwritten hospital documents so that records are archived correctly. The
first version of the product used a model trained on historical data in which ink color
correlated with patient type: red ink for critical patients and green ink for stable
ones. The model looked excellent in the lab, but it degraded in new hospitals that use
different inks. The likely reason is *shortcut learning*: the model used the ink color,
which was easy to read, instead of the digit shape.

### 1.2 Project goals

The team plays the role of consultants who must carry the problem through the whole ML
lifecycle (CRISP-DM style): define the problem, understand the data and its biases,
build a professional data preparation pipeline, train a model that is robust to the
color bias, have it evaluated independently, and deploy it with drift monitoring.

### 1.3 How the problem is simulated

The project uses MNIST digits tinted red or green. Digits 0-4 are associated with red and
digits 5-9 with green. A parameter **rho** controls the correlation: with probability rho
a digit receives its associated color, otherwise the opposite one.

<div align="center">

| Dataset | Samples | rho | Use |
|---|---|---|---|
| Train | 50,000 | 0.99 | model training |
| Validation | 10,000 | 0.99 | epoch selection, calibration |
| Test ID | 10,000 | 0.99 | in-distribution evaluation |
| Test OOD-1 | 10,000 | 0.5 | no color-label correlation |
| Test OOD-2 | 10,000 | 0.1 | reversed correlation |
| Deployment stream | 6 x 5,000 | 0.99, 0.8, 0.6, 0.4, 0.2, 0.1 | drift simulation |

<sub><b>Table 1.</b> Datasets and their color-label correlation.</sub>

</div>

### 1.4 A note on the choice of rho

The project brief specifies rho = 0.9. With rho = 0.9 the baseline CNN was already
robust (test accuracy 99.3% ID, 98.7% OOD-1, 97.9% OOD-2). The reason is structural: color
carries a single bit of information (digit group 0-4 versus 5-9), and the model needs
shape anyway to separate the digits inside a group, so color is redundant and a
sufficient number of counter-examples (10% of the data) forces the model to use shape.
The results of that run are kept in the Git tag `results-rho0.9`. To create a setting in
which the shortcut actually hurts, the project was re-run with **rho = 0.99**, which is
the setting reported in the rest of this document.

---

## 2. Problem specification

The full specification is in [`problem_spec.md`](problem_spec.md). Its main points:

- **Problem:** recognize a handwritten digit (0-9) from a 28x28 RGB image, using shape
  rather than ink color, and stay accurate when the color-shape correlation changes
  between hospitals and over time.
- **Stakeholders:** hospitals (correct archiving), patients (a wrong file number can
  delay or misdirect care), the MediScan team, and regulators.
- **Roles:** Problem Owner, Data Engineer, Data Scientist, Model Validator, ML Ops
  Engineer. The Model Validator is not involved in training.
- **Trustworthiness dimensions:** fairness (accuracy must not depend on ink color),
  reliability (robustness to distribution shift and drift), transparency (datasheet,
  model card, FactFlow log).
- **Constraints:** limited compute and time; synthetic data only (no real patient data).
- **Rejection criterion:** the project stops if OOD accuracy falls below 70%.

<div align="center">

| Metric | Target |
|---|---|
| ID accuracy | >= 95% |
| OOD-1 accuracy (rho = 0.5) | >= 85% |
| OOD-2 accuracy (rho = 0.1) | >= 70% |
| OOD-ID accuracy gap | <= 10% |
| Debiased vs baseline OOD improvement | >= 15% |
| Fairness gap between color groups | <= 5% |
| Expected calibration error (ECE) | <= 0.05 |
| Accuracy under Gaussian noise | >= 80% |

<sub><b>Table 2.</b> Success criteria. The inequality signs in the course brief were
garbled by right-to-left rendering; they are interpreted here as "at least" for
accuracies and "at most" for gaps and errors.</sub>

</div>

---

## 3. Data understanding

### 3.1 Datasheet

The dataset is documented in [`datasheet.md`](datasheet.md) following the *Datasheets for
Datasets* template (motivation, composition, collection, pre-processing, uses,
distribution, maintenance). Two points deserve emphasis:

- MNIST has only 60,000 training and 10,000 test images, so the datasets in Table 1 are
  not fully image-disjoint. Train and validation come from the MNIST training split. The
  three test sets and all six stream months are recolored copies of the same 10,000
  MNIST test images, each with its own seed.
- The brief states a total of 80,000 samples, while its own table sums to 90,000 plus the
  30,000-sample stream.

### 3.2 Exploratory analysis

Twelve figures were produced by `scripts/02_eda.py`.

<div align="center">

<img src="../reports/figures/01_class_distribution.png" width="520" alt="Class distribution"><br>
<sub><b>Figure 1.</b> Samples per digit in the training set, with the class mean as a
dashed line. Classes are reasonably balanced (smallest class about 80% of the largest).</sub>

</div>

<div align="center">

<img src="../reports/figures/02_color_distribution.png" width="300" alt="Color distribution"><br>
<sub><b>Figure 2.</b> Number of red and green samples; the two inks are close to balanced.</sub>

</div>

<div align="center">

<img src="../reports/figures/03_color_shape_matrix.png" width="640" alt="Color-shape matrix"><br>
<sub><b>Figure 3.</b> Counts of every (color, digit) combination in the training set. The
two diagonal blocks (red for 0-4, green for 5-9) dominate; the off-diagonal cells hold
about 1% of the data.</sub>

</div>

<div align="center">

<img src="../reports/figures/04_sample_images.png" width="720" alt="Sample images"><br>
<sub><b>Figure 4.</b> One example per color and digit.</sub>

</div>

<div align="center">

<img src="../reports/figures/05_brightness_distribution.png" width="520" alt="Brightness"><br>
<sub><b>Figure 5.</b> Intensity of non-zero pixels on a logarithmic axis; most ink pixels
are saturated, with a long tail of anti-aliased edge pixels.</sub>

</div>

<div align="center">

<img src="../reports/figures/06_digit_size_distribution.png" width="760" alt="Digit size"><br>
<sub><b>Figure 6.</b> Digit size (active pixels) by ink color (left) and by digit (right).
The red group contains the thin digit 1, which moves its size distribution toward
smaller values; size is therefore partly confounded with color through class composition.</sub>

</div>

<div align="center">

<img src="../reports/figures/07_aspect_ratio_distribution.png" width="760" alt="Aspect ratio"><br>
<sub><b>Figure 7.</b> Bounding-box aspect ratio by ink color (left) and by digit (right).</sub>

</div>

<div align="center">

<img src="../reports/figures/08_off_diagonal_analysis.png" width="760" alt="Off-diagonal analysis"><br>
<sub><b>Figure 8.</b> Off-diagonal samples (color does not match the digit group): count
per digit and one labelled example per digit.</sub>

</div>

<div align="center">

<img src="../reports/figures/09_rho_across_sets.png" width="520" alt="Rho across sets"><br>
<sub><b>Figure 9.</b> Measured color-label correlation of each dataset against its target
(black markers).</sub>

</div>

<div align="center">

<img src="../reports/figures/10_drift_stream.png" width="520" alt="Drift stream"><br>
<sub><b>Figure 10.</b> Scheduled and measured rho over the six months of the deployment
stream; the lower region marks a reversed correlation.</sub>

</div>

<div align="center">

<img src="../reports/figures/11_shortcut_strength.png" width="520" alt="Shortcut strength"><br>
<sub><b>Figure 11.</b> P(red | digit) in the training set: every digit is strongly tied
to one color, which is the shortcut the model can exploit.</sub>

</div>

<div align="center">

<img src="../reports/figures/12_class_balance_across_splits.png" width="560" alt="Class balance across splits"><br>
<sub><b>Figure 12.</b> Class proportions in train, validation and ID test sets, to check
that the splits are consistent.</sub>

</div>

### 3.3 Identified biases

<div align="center">

| Bias | Description | Evidence |
|---|---|---|
| Social | Ink color is tied to the digit group (patient type) | rho = 0.99 in training; Figures 3, 9, 11 |
| Demographic | Class imbalance | Smallest class about 80% of the largest; Figure 1 |
| Temporal | The correlation drifts after deployment | rho falls from 0.99 to 0.1 in the stream; Figure 10 |
| Under-specification | Color and shape both predict the label in training, so nothing tells a model which to use | Figures 3, 11 |

<sub><b>Table 3.</b> Biases found during data understanding. Each one is also logged in
<code>artifacts/factflow.json</code>.</sub>

</div>

---

## 4. Data preparation

### 4.1 Pipeline

The preparation pipeline (`src/mediscan/pipeline/`) has six steps. Each step learns its
parameters on the training split only (`fit`) and is then applied to every split
(`transform`). Augmentation is marked *train-only* and is skipped for validation and test
data, so evaluation data stays untouched.

<div align="center">

| # | Step | What it does |
|---|---|---|
| 1 | Integrity check | Validates shapes, label range and finiteness |
| 2 | Normalization | Min-max scaling to [0, 1] with the range fitted on train |
| 3 | Unbiased augmentation (train only) | Adds 5,000 (10%) recolored, rotated (+-10 degrees) copies of training images with random color, so rho is about 0.5 for these samples |
| 4 | Group annotation | Group id = digit x 2 + color (20 groups), plus uniform default weights |
| 5 | Bias-aware weights | Weight = N / (20 x cell size), so each (color, digit) cell has equal total weight and the effective rho becomes about 0.5 |
| 6 | Auxiliary features | Red ink mass, green ink mass, active area (optional features) |

<sub><b>Table 4.</b> Data preparation steps. The train/validation/test split itself is
done in stage 01; stage 03 additionally counts exact image duplicates between train and
validation/test and logs the result.</sub>

</div>

The augmented copies reuse existing training shapes (all 60,000 MNIST training images
are already used), so this is counterfactual color augmentation and not new data.

### 4.2 Versions and DVC

Three versions are built and tracked with DVC (see [`data_versioning.md`](data_versioning.md)
and the generated table in [`data_versions.md`](data_versions.md)):

<div align="center">

| Version | Change |
|---|---|
| v1.0 | Original Colored MNIST (rho = 0.99), integrity-checked and normalized |
| v1.1 | v1.0 plus 5,000 unbiased recolored copies (raw rho of train about 0.95) |
| v1.2 | v1.1 plus bias-aware sample weights (effective rho about 0.5) |

<sub><b>Table 5.</b> Data versions; measured values are in <code>docs/data_versions.md</code>.</sub>

</div>

<div align="center">

<img src="../reports/figures/prep_rho_by_version.png" width="520" alt="Rho by version"><br>
<sub><b>Figure 13.</b> Raw and effective (weighted) rho of the training set per data version.</sub>

</div>

<div align="center">

<img src="../reports/figures/prep_augmentation_examples.png" width="640" alt="Augmentation examples"><br>
<sub><b>Figure 14.</b> Original training images (top) and their unbiased augmented copies (bottom).</sub>

</div>

<div align="center">

<img src="../reports/figures/prep_sample_weights.png" width="640" alt="Sample weights"><br>
<sub><b>Figure 15.</b> Mean sample weight in each (color, digit) cell; the rare off-diagonal
cells receive the largest weights.</sub>

</div>

### 4.3 FactFlow

`artifacts/factflow.json` is an append-only log of lifecycle facts (stage, type, content,
timestamp): detected biases, dataset sizes, leakage check, pipeline steps, versions,
applied mitigations, trained models, validation results and the deployment simulation.

---

## 5. Modeling

### 5.1 Architecture

Both models use the same CNN (`MediScanCNN`): three blocks of convolution (32, 64, 128
channels), batch normalization, ReLU and max pooling, followed by a 256-unit fully
connected layer with dropout 0.5 and a 10-way output layer.

### 5.2 Models

<div align="center">

| | Model A (baseline) | Model B (debiased) |
|---|---|---|
| Data version | v1.0 | v1.2 |
| Pre-processing | none | unbiased augmentation, bias-aware sampling, color jittering (p = 0.5) |
| Training | plain cross-entropy (ERM) | Group DRO over 20 groups (eta = 0.01) |
| Epoch selection (validation) | average accuracy | worst-group accuracy |
| Post-processing | temperature scaling (evaluation only) | temperature scaling |

<sub><b>Table 6.</b> The two models. Common settings: Adam, learning rate 1e-3, weight
decay 1e-4, batch size 128, 10 epochs, seed 42.</sub>

</div>

- **Bias-aware sampling** draws training batches with probability proportional to the
  bias-aware weights, so that rare (color, digit) cells appear often.
- **Color jittering** recolors each training image with probability 0.5 to a random color,
  independent of its label; group ids are recomputed after recoloring.
- **Group DRO** keeps a weight q per group, multiplies it by exp(eta x group loss) after
  each step and trains on the q-weighted sum of group losses, which focuses learning on the
  currently worst groups (Sagawa et al.).
- **Temperature scaling** divides the logits by a temperature T fitted on the validation
  set with group-balancing weights (so the biased majority groups do not dominate). It
  changes confidence but never the predicted class.

### 5.3 Results

<div align="center">

| Model | ID acc | OOD-1 acc | OOD-2 acc | Gap ID-OOD1 | Gap ID-OOD2 | Train time (s, CPU) |
|---|---|---|---|---|---|---|
| A (Baseline) | 99.5% | 93.9% | 89.2% | 5.6 | 10.3 | 379 |
| B (Debiased) | 99.2% | 99.1% | 98.9% | 0.1 | 0.2 | 428 |

<sub><b>Table 7.</b> Model comparison (Table 1 of the brief). Gaps are in percentage points.</sub>

</div>

<div align="center">

<img src="../reports/figures/model_comparison.png" width="560" alt="Model comparison"><br>
<sub><b>Figure 16.</b> Test accuracy of both models on the ID and the two OOD sets (the
y-axis starts at 80%).</sub>

</div>

<div align="center">

<img src="../reports/figures/training_curves.png" width="560" alt="Training curves"><br>
<sub><b>Figure 17.</b> Validation average and worst-group accuracy per epoch.</sub>

</div>

<div align="center">

| Model | T | ECE ID raw | ECE ID calibrated | ECE OOD-1 raw | ECE OOD-1 calibrated |
|---|---|---|---|---|---|
| A (Baseline) | 1.31 | 0.002 | 0.002 | 0.026 | 0.013 |
| B (Debiased) | 1.38 | 0.003 | 0.002 | 0.003 | 0.002 |

<sub><b>Table 8.</b> Effect of the post-processing step on calibration (lower ECE is better).</sub>

</div>

**Findings**

- B keeps about 99% accuracy on all three test sets, while A loses 5.6 points on OOD-1
  and 10.3 points on OOD-2. The OOD-ID gap criterion (at most 10%) is met by B and, for
  OOD-2, narrowly missed by A.
- **The "+15% OOD improvement" criterion is not met.** Mean OOD accuracy rises from 91.5%
  to 99.0%, which is +7.5 points. The target cannot be reached in absolute terms because
  the baseline is already fairly strong. In relative terms the mean OOD error falls from
  8.5% to 1.0%, about 88% fewer errors.
- ID accuracy is essentially unchanged (99.5% versus 99.2%), so debiasing does not cost
  in-distribution performance.
- Temperature scaling improves calibration where it matters, mostly for A on OOD-1.
- With rho = 0.9 (tag `results-rho0.9`) the gains were smaller: A reached 99.3 / 98.7 /
  97.9 and B 99.2 / 99.1 / 99.1 (ID / OOD-1 / OOD-2).
- Ablation presets (sampling only, jitter only, Group DRO only, no-DRO, grayscale) are
  implemented but were not run for the numbers above, so the contribution of each
  individual method is not isolated.

**Caveat on model selection.** At rho = 0.99 each minority (color, digit) cell of the
validation set holds only about 5 samples, so worst-group validation accuracy is very
noisy and the choice of the best epoch for B is partly chance. All epochs of B performed
similarly, so the effect on the results is small.

---

## 6. Independent evaluation

### 6.1 Setup

The Model Validator works only from the saved checkpoints and from datasets that the
validator builds with separate seeds from MNIST test images (rho = 0.99, 0.9, 0.7, 0.5,
0.3, 0.1). The validator is a team member who did not train the models. The decision rule
is:

- **Approved:** all criteria are met.
- **Rejected:** a key criterion fails (ID, OOD-1, OOD-2 accuracy, or the fairness gap).
- **Conditionally approved:** only secondary criteria (ECE, robustness, faithfulness) fail.

### 6.2 Results for model B

<div align="center">

| Metric | Threshold | Result | Status |
|---|---|---|---|
| ID accuracy | >= 95% | 99.2% | PASS |
| OOD-1 accuracy | >= 85% | 99.1% | PASS |
| OOD-2 accuracy | >= 70% | 98.9% | PASS |
| Fairness gap | <= 5% | 0.5% | PASS |
| ECE (after temperature scaling) | <= 0.05 | 0.002 | PASS |
| Robustness (Gaussian noise, sigma 0.2) | >= 80% | 55.3% | FAIL |
| Faithfulness | >= 0.60 | 0.54 | FAIL |

<sub><b>Table 9.</b> Validation of model B. Decision: <b>conditionally approved</b>.</sub>

</div>

<div align="center">

| Group | Samples | Accuracy B | Accuracy A |
|---|---|---|---|
| red / digits 0-4 | 2578 | 99.3% | 99.7% |
| red / digits 5-9 | 2464 | 98.9% | 87.3% |
| green / digits 0-4 | 2561 | 99.3% | 89.6% |
| green / digits 5-9 | 2397 | 98.8% | 99.4% |

<sub><b>Table 10.</b> Fairness audit on the balanced rho = 0.5 set. A fails exactly in the
cells where color and digit group disagree (gap 12.4% versus 0.5% for B).</sub>

</div>

<div align="center">

<img src="../reports/figures/val_ood_stress.png" width="520" alt="OOD stress test"><br>
<sub><b>Figure 18.</b> Accuracy as the test-set rho goes from 0.99 to 0.1. B stays flat;
A declines steadily.</sub>

</div>

<div align="center">

<img src="../reports/figures/val_noise_sweep.png" width="520" alt="Noise sweep"><br>
<sub><b>Figure 19.</b> Accuracy under increasing Gaussian noise (rho = 0.5 set). Both models
collapse beyond sigma = 0.1.</sub>

</div>

<div align="center">

<img src="../reports/figures/val_calibration.png" width="700" alt="Calibration"><br>
<sub><b>Figure 20.</b> Reliability diagrams on the ID test set before and after temperature scaling.</sub>

</div>

<div align="center">

<img src="../reports/figures/val_saliency.png" width="760" alt="Attribution maps"><br>
<sub><b>Figure 21.</b> Gradient x input attribution maps. They highlight the strokes for both
models and cannot show color reliance (the input is zero on the background), so the
color-flip test below is the evidence for bias removal, not these maps.</sub>

</div>

### 6.3 Results for model A and the decision

For model A the validator measured: ID 99.5%, OOD-1 94.0%, OOD-2 89.2%, fairness gap
12.4%, ECE 0.002, robustness 57.5%, faithfulness 0.53. Because the fairness gap is a key
criterion, A is **rejected**; it would pass the accuracy thresholds but it discriminates
by ink color.

**Color-flip consistency** (how often the prediction stays the same when red and green are
swapped) is 99.4% for B and 88.1% for A: one prediction in eight changes for A.

### 6.4 Interpretation of the failed criteria

- **Robustness.** Noise is added to all three image channels. The models never saw a
  non-zero blue channel during training, so part of the collapse is an input-distribution
  artifact of the test. Training with noise augmentation is the natural fix and has not
  been done. It is a real limitation for scanners that add noise.
- **Faithfulness.** The score (average correlation between attribution mass and the logit
  drop when 15% of pixels are removed) depends on the removal fraction, which was chosen
  a priori and not tuned; it is close to the 0.60 threshold for both models.

---

## 7. Deployment and monitoring

### 7.1 Simulation

Both models were run over the six-month stream (rho drifting from 0.99 to 0.1).

<div align="center">

| Month | rho | Accuracy | Alert (brief) | Alert (+relative) | Mean confidence | rho_hat |
|---|---|---|---|---|---|---|
| 1 | 0.99 | 99.1% | OK | OK | 0.994 | 0.99 |
| 2 | 0.8 | 98.9% | OK | OK | 0.994 | 0.79 |
| 3 | 0.6 | 99.0% | OK | OK | 0.994 | 0.59 |
| 4 | 0.4 | 98.9% | OK | OK | 0.993 | 0.40 |
| 5 | 0.2 | 99.0% | OK | OK | 0.993 | 0.21 |
| 6 | 0.1 | 98.9% | OK | OK | 0.993 | 0.11 |

<sub><b>Table 11.</b> Model B on the deployment stream (Table 2 of the brief).</sub>

</div>

<div align="center">

| Month | rho | Accuracy | Alert (brief) | Alert (+relative) | Mean confidence | rho_hat |
|---|---|---|---|---|---|---|
| 1 | 0.99 | 99.5% | OK | OK | 0.996 | 0.99 |
| 2 | 0.8 | 97.0% | OK | OK | 0.984 | 0.82 |
| 3 | 0.6 | 94.6% | OK | WARNING | 0.971 | 0.64 |
| 4 | 0.4 | 92.3% | OK | WARNING | 0.958 | 0.47 |
| 5 | 0.2 | 90.4% | OK | CRITICAL | 0.944 | 0.30 |
| 6 | 0.1 | 88.7% | WARNING | CRITICAL | 0.940 | 0.21 |

<sub><b>Table 12.</b> Model A on the deployment stream.</sub>

</div>

### 7.2 Monitoring design

- **Brief thresholds:** OK at 90% accuracy or above, WARNING between 80% and 90%,
  CRITICAL below 80% (action: stop the service and retrain).
- **Relative rule (added):** a drop of more than 3 / 8 points from the first month after
  (re)deployment also raises WARNING / CRITICAL. A's accuracy never falls below 80%, so the
  absolute rule alone only warns in month 6; the relative rule flags the drift in month 3.
- **Label-free signals:** accuracy needs labels, which arrive late in practice. Mean
  prediction confidence and the estimated correlation rho_hat (the fraction of samples
  whose ink color matches the group of the *predicted* digit) need no labels. For B,
  rho_hat tracks the true rho closely. For A it overestimates it at low rho (0.21 versus
  0.1), because A partly predicts from color; a gap between rho_hat and an independent
  estimate of rho is therefore a hint of shortcut reliance.

<div align="center">

<img src="../reports/figures/deploy_label_free_signals.png" width="700" alt="Label-free signals"><br>
<sub><b>Figure 22.</b> Estimated color-label correlation (left) and mean confidence (right)
over the stream, without using labels.</sub>

</div>

### 7.3 Retraining strategies

Static, periodic (every 3 months) and trigger-based (retrain at the end of any month with
an alert) policies were simulated. Retraining fine-tunes the model for 2 epochs (learning
rate 1e-4) on the labeled data of the month plus 10,000 replay samples of the original
training data. After a retraining, later months are evaluated only on images that were not
used for it.

<div align="center">

| Model | Policy | Retrainings | Mean accuracy | Min accuracy | Last month |
|---|---|---|---|---|---|
| B | static | 0 | 99.0% | 98.9% | 98.9% |
| B | periodic (3 months) | 1 | 99.1% | 98.9% | 99.2% |
| B | trigger-based | 0 | 99.0% | 98.9% | 98.9% |
| A | static | 0 | 93.7% | 88.7% | 88.7% |
| A | periodic (3 months) | 1 | 97.6% | 94.6% | 97.7% |
| A | trigger-based | 1 | 97.6% | 94.6% | 97.7% |

<sub><b>Table 13.</b> Retraining policies. The evaluation set shrinks after a retraining.</sub>

</div>

<div align="center">

<img src="../reports/figures/deploy_accuracy.png" width="820" alt="Deployment accuracy"><br>
<sub><b>Figure 23.</b> Accuracy over six months for each model and policy; dotted vertical
lines mark retraining points. For A the periodic and trigger-based policies both retrain
after month 3, so their curves overlap.</sub>

</div>

**Chosen strategy: trigger-based retraining with guardrails** (details in
[`retraining_strategy.md`](retraining_strategy.md)): monthly audited accuracy checks,
label-free signals between audits, fine-tuning with a replay buffer on alert, mandatory
re-validation before going live, and rollback to the previous model. In this simulation
trigger-based retraining matches periodic retraining for A (the first alert falls in the
same month as the scheduled retraining) and avoids a needless retraining for B.

---

## 8. Conclusions

1. **Bias strength decides whether the shortcut hurts.** At rho = 0.9 the baseline was
   already robust; at rho = 0.99 it lost 10 points on the reversed set.
2. **Debiasing works and costs nothing in-distribution.** Model B keeps about 99% on every
   test set, has a 0.5% fairness gap and 99.4% color-flip consistency. The +15 point target
   is not met in absolute terms (+7.5 points), but the mean OOD error falls by about 88%.
3. **Independent validation found issues that accuracy hid.** Model A passes the accuracy
   thresholds but is rejected for fairness; model B is only conditionally approved because
   both models are brittle under Gaussian noise and the attribution faithfulness is
   slightly below target.
4. **Monitoring catches drift only if it is sensitive enough.** The absolute thresholds
   missed A's drift until month 6; a relative rule and label-free signals fixed that.
5. **Recommendations:** deploy B only with the monitoring and retraining strategy of
   section 7; retrain B with noise augmentation before using it with noisy scanners;
   re-validate after every retraining.

**Limitations and future work:** synthetic data with a single kind of bias; test sets and
the stream share the same 10,000 base images; one training seed and no confidence
intervals; ablations not run; no real handwriting. Next steps are multiple seeds, the
ablation study, noise augmentation, a sweep over rho (0.9, 0.99, 0.999) and evaluation on
real documents.

---

## 9. References

1. LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied
   to document recognition. *Proceedings of the IEEE*.
2. Arjovsky, M., Bottou, L., Gulrajani, I., Lopez-Paz, D. (2019). Invariant Risk
   Minimization. arXiv:1907.02893.
3. Sagawa, S., Koh, P. W., Hashimoto, T., Liang, P. (2020). Distributionally Robust Neural
   Networks for Group Shifts. *ICLR*.
4. Nam, J., Cha, H., Ahn, S., Lee, J., Shin, J. (2020). Learning from Failure: Training
   Debiased Classifier from Biased Classifier. *NeurIPS*.
5. Bahng, H., Chun, S., Yun, S., Choo, J., Oh, S. J. (2020). Learning De-biased
   Representations with Biased Representations. *ICML*.
6. Geirhos, R., et al. (2019). ImageNet-trained CNNs are biased towards texture; increasing
   shape bias improves accuracy and robustness. *ICLR*.
7. Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine
   Intelligence*.
8. Gebru, T., et al. (2021). Datasheets for Datasets. *Communications of the ACM*.
9. Mitchell, M., et al. (2019). Model Cards for Model Reporting. *FAccT*.
10. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural
    Networks. *ICML*.
11. Bhatt, U., Weller, A., Moura, J. M. F. (2020). Evaluating and Aggregating Feature-based
    Model Explanations. *IJCAI*.
12. Chapman, P., et al. (2000). CRISP-DM 1.0: Step-by-step data mining guide.
13. Mucsanyi, B., Kirchhof, M., Nguyen, E., Rubinstein, A., Oh, S. J. (2023). Trustworthy
    Machine Learning (course text R1).
14. Varshney, K. R. (2022). Trustworthy Machine Learning (course text R2).
15. Pruksachatkun, Y., McAteer, M., Majumdar, S. (2023). Practicing Trustworthy Machine
    Learning. O'Reilly (course text R3).

---

## 10. Appendix

### 10.1 Reproduction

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

All random seeds are fixed (training seed 42, separate seeds for the data, the validator's
datasets and the stream), so the stages can be repeated.

### 10.2 Deviations from the brief and choices made

<div align="center">

| Topic | Brief | What was done and why |
|---|---|---|
| rho | 0.9 | 0.99, because at 0.9 the baseline was not biased in practice |
| Data pool | disjoint 30,000-image stream | tests and stream reuse the 10,000 MNIST test images (MNIST is too small) |
| +15% OOD target | required | reported as not met (+7.5 points) with the relative-error view |
| Fairness audit set | not specified | rho = 0.5 set, because rho = 0.99 leaves about 50 samples per minority cell |
| Noise robustness | "Gaussian noise" | sigma = 0.2 on all channels of the rho = 0.5 set |
| Faithfulness | "saliency vs. feature removal" | gradient x input, 15% random pixel removal, 200 images |
| Decision rule | approve / conditional / reject | fairness gap counted as a key criterion |
| Monitoring | absolute thresholds | added a relative-drop rule and label-free signals |
| Deliverable format | Jupyter notebook | modular `.py` stage scripts (chosen by the team) |
| Ablations | not required | implemented, not run |

<sub><b>Table 14.</b> Deviations and design choices.</sub>

</div>

### 10.3 File map

<div align="center">

| Deliverable | Location |
|---|---|
| Problem specification | `docs/problem_spec.md` |
| Datasheet | `docs/datasheet.md` |
| FactFlow log | `artifacts/factflow.json` |
| Data versions | `docs/data_versions.md`, `docs/data_versioning.md` |
| Weights | `artifacts/model_baseline.pth`, `artifacts/model_debiased.pth` |
| Model card | `docs/model_card.md` |
| Table 1 and calibration | `docs/results_table1.md`, `artifacts/model_comparison.json` |
| Validation forms | `docs/validation_baseline.md`, `docs/validation_debiased.md` |
| Monitoring | `docs/deployment_table2.md`, `artifacts/monitoring_report.json` |
| Retraining strategy | `docs/retraining_strategy.md` |

<sub><b>Table 15.</b> Where each deliverable lives.</sub>

</div>