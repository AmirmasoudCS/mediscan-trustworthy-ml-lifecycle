# Deployment Simulation (Table 2)

Alert (brief) uses only the absolute thresholds (90% warning, 80% critical). Alert (+relative) also flags a drop of more than 3 / 8 points from the first month. rho_hat is estimated from predictions without labels.

## debiased

| Month | rho | Accuracy | Alert (brief) | Alert (+relative) | Mean confidence | rho_hat |
|---|---|---|---|---|---|---|
| month_1 | 0.99 | 99.1% | OK | OK | 0.994 | 0.99 |
| month_2 | 0.8 | 98.9% | OK | OK | 0.994 | 0.79 |
| month_3 | 0.6 | 99.0% | OK | OK | 0.994 | 0.59 |
| month_4 | 0.4 | 98.9% | OK | OK | 0.993 | 0.40 |
| month_5 | 0.2 | 99.0% | OK | OK | 0.993 | 0.21 |
| month_6 | 0.1 | 98.9% | OK | OK | 0.993 | 0.11 |

| Policy | Retrainings | Mean accuracy | Min accuracy | Last month |
|---|---|---|---|---|
| static | 0 | 99.0% | 98.9% | 98.9% |
| periodic_3m | 1 | 99.1% | 98.9% | 99.2% |
| trigger_based | 0 | 99.0% | 98.9% | 98.9% |

## baseline

| Month | rho | Accuracy | Alert (brief) | Alert (+relative) | Mean confidence | rho_hat |
|---|---|---|---|---|---|---|
| month_1 | 0.99 | 99.5% | OK | OK | 0.996 | 0.99 |
| month_2 | 0.8 | 97.0% | OK | OK | 0.984 | 0.82 |
| month_3 | 0.6 | 94.6% | OK | WARNING | 0.971 | 0.64 |
| month_4 | 0.4 | 92.3% | OK | WARNING | 0.958 | 0.47 |
| month_5 | 0.2 | 90.4% | OK | CRITICAL | 0.944 | 0.30 |
| month_6 | 0.1 | 88.7% | WARNING | CRITICAL | 0.940 | 0.21 |

| Policy | Retrainings | Mean accuracy | Min accuracy | Last month |
|---|---|---|---|---|
| static | 0 | 93.7% | 88.7% | 88.7% |
| periodic_3m | 1 | 97.6% | 94.6% | 97.7% |
| trigger_based | 1 | 97.6% | 94.6% | 97.7% |

After a retraining, later months are evaluated only on images that were not used for it, so the evaluation set is smaller (`n_eval` in the JSON report).
