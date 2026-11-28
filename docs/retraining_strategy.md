# Retraining Strategy

## Options considered

| Strategy | Description | Advantage | Limitation |
|----------|-------------|-----------|------------|
| Periodic retraining | Retrain every 3 months | Simple, predictable | Wasted cost when nothing has drifted |
| Trigger-based retraining | Retrain when the monitor raises an alert | Efficient, retrains only when needed | Needs reliable monitoring and fresh labels |
| Online learning | Update the model with every new sample | Fast adaptation | Risk of catastrophic forgetting, hard to validate |
| Ensemble with new models | Add a newly trained model to the existing ones | Stable | More complexity and cost |

## Chosen strategy: trigger-based retraining with guardrails

1. **Monitor** accuracy every month on a labeled audit sample (for example, file
   numbers verified by hospital staff). Thresholds: OK at 90% or above, WARNING between
   80% and 90%, CRITICAL below 80%. A relative rule also raises WARNING / CRITICAL when
   accuracy drops more than 3 / 8 points from the first month after (re)deployment, so
   slow drift is caught before the absolute thresholds are reached.
2. **Between audits**, watch the label-free signals: mean prediction confidence and the
   estimated color-label correlation (rho_hat). A shift in either asks for an earlier
   audit.
3. **On an alert** (WARNING or CRITICAL), fine-tune the deployed model on the most
   recent labeled data mixed with a replay sample of the original training data, to limit
   catastrophic forgetting. On CRITICAL, the service is paused until the retrained model
   is validated.
4. **Before a retrained model goes live**, it must pass the independent validation again
   (accuracy, fairness, calibration, robustness), and the previous model is kept for
   rollback.
5. **Review** the strategy every 6 months even if no alert fired, because drift types
   the monitor does not measure (such as scanner noise, which both current models are
   weak against) would not trigger accuracy alerts until labels arrive.

## Why trigger-based

The simulation (`docs/deployment_table2.md`, `reports/figures/deploy_accuracy.png`)
compares static, periodic and trigger-based policies for both models. In the validation
runs the debiased model's accuracy changed very little across rho values while the
baseline's declined, so periodic retraining would spend effort on a model that does not
need it. Confirm this against the simulation tables: trigger-based retraining spends
effort only in months where the monitor shows a need.

## Limitations of the simulation

- The stream uses synthetic drift of one kind (color-label correlation). Real drift
  (new scanners, handwriting styles) is broader.
- Stream months are drawn from the same 10k MNIST test pool, so images used for a
  retraining are excluded from later evaluation to avoid inflated accuracy.
- Accuracy monitoring needs labels, which arrive with a delay in practice.