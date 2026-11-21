# Segment audit

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

PaySim carries no demographic attributes, so this is an operational audit of who bears the model's errors, not a protected-class fairness audit. Rates are on the test split at the tuned threshold (0.0388). Groups under 200 rows are shown but not used for disparity.

## Disparity summary (worst group's false-positive rate / overall false-positive rate)

| Segment | Worst group | FPR worst | FPR overall | Ratio | Flag (>1.25) |
|---|---|---|---|---|---|
| type | TRANSFER | 0.3074% | 0.0979% | 3.14 | yes |
| amount_band | q5 largest | 0.3800% | 0.0979% | 3.88 | yes |
| origin_balance | low | 0.1526% | 0.0979% | 1.56 | yes |
| destination | customer | 0.1502% | 0.0979% | 1.53 | yes |
| hour_band | afternoon 12-17 | 0.1155% | 0.0979% | 1.18 | no |

4 segment(s) flagged: type, amount_band, origin_balance, destination

## type

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| CASH_OUT | 15,824 | 0.139% | 0.322% | 0.2088% | 18.18% | 0.353 | 0.818 |
| CASH_IN | 9,918 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| PAYMENT | 15,221 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| TRANSFER | 3,614 | 0.996% | 1.162% | 0.3074% | 13.89% | 0.738 | 0.861 |
| DEBIT | 423 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## amount_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| q3 | 8,999 | 0.011% | 0.044% | 0.0333% | 0.00% | 0.250 | 1.000 |
| q1 smallest | 9,000 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| q5 largest | 9,000 | 0.578% | 0.878% | 0.3800% | 13.46% | 0.570 | 0.865 |
| q4 | 9,000 | 0.056% | 0.111% | 0.0778% | 40.00% | 0.300 | 0.600 |
| q2 | 9,001 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## origin_balance

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| low | 15,748 | 0.102% | 0.235% | 0.1526% | 18.75% | 0.351 | 0.812 |
| empty | 13,504 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| high | 15,748 | 0.267% | 0.356% | 0.1273% | 14.29% | 0.643 | 0.857 |

## destination

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| customer | 29,356 | 0.198% | 0.317% | 0.1502% | 15.52% | 0.527 | 0.845 |
| merchant | 15,644 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## hour_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| night 0-5 | 11,132 | 0.108% | 0.207% | 0.1079% | 8.33% | 0.478 | 0.917 |
| afternoon 12-17 | 11,268 | 0.142% | 0.257% | 0.1155% | 0.00% | 0.552 | 1.000 |
| morning 6-11 | 11,343 | 0.150% | 0.194% | 0.0618% | 11.76% | 0.682 | 0.882 |
| evening 18-23 | 11,257 | 0.115% | 0.169% | 0.1067% | 46.15% | 0.368 | 0.538 |

Figure: `reports/figures/fairness.png`.
