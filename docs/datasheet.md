# Datasheet: Colored MNIST for MediScan

## Motivation
- **Purpose:** automatic recognition of handwritten digits with a controlled
  spurious color correlation, to study shortcut learning and distribution shift.
- **Creators:** the MediScan ML consulting team.
- **Source:** MNIST (LeCun et al., 1998) with synthetic coloring.

## Composition
- **Samples:** 50,000 train + 10,000 validation (from the MNIST train split),
  3 x 10,000 test sets (ID, OOD-1, OOD-2, from the MNIST test split), and a
  30,000-sample deployment stream (6 months x 5,000). The course brief states
  80,000 in total; the listed sets sum to 90,000 plus the stream.
- **Classes:** 10 digits (0-9).
- **Features:** RGB images, 28x28.
- **Color:** red / green. Digits 0-4 are associated with red, 5-9 with green.
  Measured per-set values are in `reports/figures/09_rho_across_sets.png`.

## Collection
- **Source:** MNIST, downloaded through torchvision.
- **Coloring:** synthetic. Each image gets its associated color with probability
  rho, otherwise the opposite color. Every set has its own seed.

| Set | rho |
|-----|-----|
| Train / Val / Test-ID | 0.99 |
| Test OOD-1 | 0.5 |
| Test OOD-2 | 0.1 |
| Stream, months 1-6 | 0.99, 0.8, 0.6, 0.4, 0.2, 0.1 |

## Pre-processing
- Pixel values scaled to [0, 1].
- Split: train/val from the MNIST train split, tests and stream from the MNIST
  test split (see limitation below).

## Known Biases and Limitations
- Social: color correlates with digit group (rho = 0.99 in training).
- Under-specification: color and shape are both predictive in training.
- Temporal: rho drifts in the deployment stream.
- Test sets and stream share the same 10k base images, recolored differently, so
  they are not image-disjoint from each other (only from train/val).

## Uses
- **Intended:** digit recognition research, OOD and bias analysis, trustworthy
  ML education.
- **Not intended:** commercial use without retraining, any real patient setting.

## Distribution
- **License:** follows the terms of the original MNIST data; derived data is for
  internal use.
- **Access:** internal.

## Maintenance
- **Updates:** when new drift scenarios are needed.
- **Owner:** the MediScan team.