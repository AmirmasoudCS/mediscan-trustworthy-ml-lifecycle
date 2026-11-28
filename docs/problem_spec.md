# Problem Specification: MediScan Handwritten Digit Recognition

## 1. Business Context
MediScan is a digital-health startup that automatically reads patient file numbers
from scanned, handwritten hospital documents so that records are archived
correctly. The first product version used a model trained on historical data in
which ink color correlated with patient type (red = critical, green = stable).
The model learned the ink color instead of the digit shape. It looked strong in
the lab, but accuracy collapsed in new hospitals that use different inks.

## 2. Problem Definition
Given a 28x28 RGB image of a single handwritten digit, predict the digit (0-9),
using shape information rather than ink color. The model must stay accurate when
the color-shape correlation changes between hospitals and over time.

This project simulates the scenario with Colored MNIST: digits 0-4 are mostly
red and digits 5-9 mostly green at a controlled correlation rho.

## 3. Success Criteria
| Metric | Target |
|--------|--------|
| ID accuracy (rho = 0.99) | >= 95% |
| OOD-1 accuracy (rho = 0.5) | >= 85% |
| OOD-2 accuracy (rho = 0.1, reversed) | >= 70% |
| OOD-ID accuracy gap | <= 10% |
| Debiased vs. baseline OOD improvement | >= 15% |
| Fairness gap between color groups | <= 5% |
| Expected calibration error (ECE) | <= 0.05 |
| Accuracy under Gaussian noise | >= 80% |

Note: the course brief lists >= 85% as the general OOD target and >= 70% for the
reversed set in the validation table; we apply 85% to OOD-1 and 70% to OOD-2.

## 4. Stakeholders
- **Hospitals:** need correct patient file archiving.
- **Patients:** a wrong file number can delay or misdirect care.
- **MediScan team:** needs a product that generalizes across hospitals.
- **Regulators:** require fair, documented, auditable behavior.

## 5. Roles
- **Problem Owner:** defines the requirements and accepts the result.
- **Data Engineer:** builds the data pipeline and versioning.
- **Data Scientist:** trains the baseline and debiased models.
- **Model Validator:** independently evaluates the model (not involved in training).
- **ML Ops Engineer:** deploys the model and runs drift monitoring.

## 6. Trustworthiness Considerations
- **Fairness:** accuracy must not depend on ink color; measured by the accuracy gap
  across color/digit-group cells.
- **Reliability:** robustness to distribution shift and drift, checked with OOD
  stress tests and a 6-month deployment simulation.
- **Transparency:** Datasheet for the dataset, Model Card for the model, and a
  FactFlow log of key lifecycle events.

## 7. Constraints
- Limited compute (single GPU or Colab-class hardware) and a one-week timeline.
- Synthetic data only; no real patient data, which avoids privacy exposure here.
  A real deployment would need to follow health-data privacy regulations.
- Test and stream images are drawn from the 10k MNIST test pool (MNIST has too
  few images for fully disjoint sets); each set is recolored with its own seed.

## 8. Project Rejection Criteria
The project must be stopped if OOD accuracy falls below 70%, or if the debiased
model does not improve over the baseline in a way we can explain after analysis.