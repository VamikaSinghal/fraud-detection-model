# Out-of-distribution detection

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Two detectors on the feature matrix of `hist_gradient_boosting`: an Isolation Forest (200 trees) with its cutoff set so that 1.0% of validation traffic is flagged (score >= 0.5274), and a per-feature envelope (training range widened by 5% of its span). A transaction is out-of-distribution if either fires; it is then routed to review regardless of fraud score.

## What gets flagged

| Group | n | Flagged | by forest | by envelope | Mean score | Features most often out of range |
|---|---|---|---|---|---|---|
| test legit | 20,000 | 0.9% | 0.9% | 0.0% | 0.3892 | amountToOrigBalance |
| test fraud | 58 | 32.8% | 32.8% | 0.0% | 0.4977 | - |
| currency_x100 | 20,000 | 87.3% | 87.3% | 16.4% | 0.6482 | oldbalanceOrg, amountToOrigBalance, newbalanceOrig |
| far_future | 20,000 | 1.4% | 1.4% | 0.0% | 0.4114 | amountToOrigBalance |
| payment_to_customer | 20,000 | 1.1% | 1.1% | 0.0% | 0.4092 | amountToOrigBalance |
| corrupted_balances | 20,000 | 4.2% | 2.3% | 2.4% | 0.4013 | errorBalanceOrig, deltaOrig, errorBalanceDest |
| combined_attack | 58 | 27.6% | 27.6% | 0.0% | 0.4811 | - |

Shifts the detector catches (flag rate at least 5x the legitimate baseline, and for an evasion attack above the same frauds' own rate before the attack): currency_x100.
Shifts it mostly misses: far_future, payment_to_customer, corrupted_balances. Those inputs stay inside the training envelope feature-by-feature and form no unusual combination; the detector is a guard against novelty, not against every wrong input.
Attacked frauds (combined_attack) are flagged 27.6% of the time against 32.8% for the same frauds unattacked: the detector flags fraud-like rows, not the evasion, so it is not counted as catching the attack.

## OOD score vs ensemble disagreement as an attack signal

ROC-AUC for separating combined-attack frauds from legitimate test traffic:

- ood score: 0.820
- ensemble std: 0.988

Ensemble disagreement separates the two groups better than the OOD score here. The independent audit found that ensemble disagreement mostly reflects the score and adds little beyond the score itself, so spread is not established as an attack signal (audit AUD-11, on the project's synthetic data). By design the two signals ask different things: the ensemble whether the training data pins down the answer, the detector whether the input is the kind of thing the training data contains at all.

## Reviewing out-of-distribution traffic

| Policy | Review rate | Frauds in review | Auto FN | Auto FP | Auto cost |
|---|---|---|---|---|---|
| no abstention | 0.00% | 0 | 5 | 39 | 89 |
| review if out-of-distribution | 0.88% | 19 | 5 | 37 | 87 |

## How the model does inside and outside the training envelope

| Subset | n | Frauds | Fraud rate | PR-AUC | Recall |
|---|---|---|---|---|---|
| in-distribution | 44,602 | 39 | 0.087% | 0.826 | 0.872 |
| out-of-distribution | 398 | 19 | 4.774% | 0.995 | 1.000 |

Out-of-distribution rows are 55x as likely to be fraud as in-distribution rows: novelty is itself a risk signal, which is one more reason to put a human on it rather than trust either auto-decision.

Figure: `reports/figures/ood.png`.
