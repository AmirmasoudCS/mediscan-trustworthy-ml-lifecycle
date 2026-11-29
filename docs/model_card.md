# Model Card: MediScanCNN-Debiased

## Model Details

- **Developer:** MediScan ML consulting team
- **Model date:** 2026
- **Version:** 1.0 (`artifacts/model_debiased.pth`)
- **Model type:** CNN (PyTorch), 3 convolutional blocks with batch norm and 2 fully connected layers
- **Training:** 10 epochs, Adam (lr 1e-3, weight decay 1e-4), batch size 128, seed 42; the
  best epoch (9) was chosen by worst-group accuracy on the validation split
- **Bias mitigation:**
  - Pre-processing: unbiased augmentation (5,000 recolored copies), bias-aware
    sampling, color jittering (p = 0.5)
  - In-processing: Group DRO over 20 (digit, ink color) groups
  - Post-processing: temperature scaling (T = 1.377, fitted on group-balanced validation data)

## Intended Use

- **Primary use:** recognizing handwritten digits (patient file numbers) on scanned hospital documents
- **Primary users:** hospitals and the MediScan team
- **Out of scope:** identity verification, military use, unattended use without drift
  monitoring, and any use on real patient data before new validation (the model was
  trained only on synthetic Colored MNIST)

## Factors

- **Groups:** ink color (red, green) crossed with digit group (0-4, 5-9)
- **Instrumentation:** scanner differences are not covered; see the noise caveat below
- **Environment:** lighting and paper differences are not covered

## Metrics

| Metric | Baseline (A) | Debiased (B) | Threshold |
|---|---|---|---|
| ID accuracy (rho = 0.99) | 99.5% | 99.2% | >= 95% |
| OOD-1 accuracy (rho = 0.5) | 93.9% | 99.1% | >= 85% |
| OOD-2 accuracy (rho = 0.1) | 89.2% | 98.9% | >= 70% |
| ECE on ID test, calibrated | 0.002 | 0.002 | <= 0.05 |

Independent validation of B (see `docs/validation_debiased.md`):

| Metric | Result | Threshold | Status |
|---|---|---|---|
| Fairness gap | 0.5% | <= 5% | PASS |
| Robustness (Gaussian noise, sigma = 0.2) | 55.3% | >= 80% | FAIL |
| Faithfulness | 0.54 | >= 0.60 | FAIL |
| Color-flip consistency | 99.4% | (informational) | |

## Evaluation Data

- **ID test:** 10,000 images, rho = 0.99
- **OOD-1 test:** 10,000 images, rho = 0.5; **OOD-2 test:** 10,000 images, rho = 0.1
- The independent validator built its own sets (rho = 0.99, 0.9, 0.7, 0.5, 0.3, 0.1) from
  the MNIST test images with separate seeds. All test sets reuse the same 10,000 base
  images with different colorings, so they are not image-independent of each other.

## Training Data

- Colored MNIST, rho = 0.99, 50,000 training samples plus 5,000 unbiased augmented
  copies (data version v1.2), and 10,000 validation samples
- See `docs/datasheet.md` and `docs/data_versions.md`

## Ethical Considerations

- **Bias:** the color shortcut is reduced with the methods above; the color-flip
  consistency of 99.4% shows predictions rarely depend on ink color.
- **Privacy:** only synthetic data derived from MNIST was used.
- **Fairness:** accuracy differs by at most 0.5% across the four color and digit-group
  cells of the balanced audit set.

## Caveats

- **Noise sensitivity:** accuracy falls from 99.1% to 55.3% at noise sigma = 0.2 and to
  14.1% at sigma = 0.3. The baseline behaves the same way. Noisy scanners are not safe
  without noise augmentation or pre-filtering.
- **Faithfulness** of the attributions (0.54) is below the 0.60 target, so saliency maps
  should not be treated as a reliable explanation.
- **Success criterion not met:** B improves mean OOD accuracy over A by 7.5 points
  (91.5% to 99.0%), below the +15 point target, because the baseline is already fairly
  strong. The mean OOD error drops from 8.5% to 1.0%, about 88% fewer errors.
- **Single seed:** all results come from one training run (seed 42).
- **Decision:** CONDITIONALLY APPROVED by the independent validator, on the conditions
  of drift monitoring (`docs/retraining_strategy.md`) and a plan to address noise
  robustness.