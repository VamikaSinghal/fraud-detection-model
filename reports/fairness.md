# Segment audit

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

PaySim carries no demographic attributes, so this is an operational audit of who bears the model's errors, not a protected-class fairness audit. Rates are on the test split at the tuned threshold (0.6053). Groups under 200 rows are shown but not used for disparity.

## Disparity summary (worst group's false-positive rate / overall false-positive rate)

| Segment | Worst group | FPR worst | FPR overall | Ratio | Flag (>1.25) |
|---|---|---|---|---|---|
| type | TRANSFER | 0.3633% | 0.0868% | 4.19 | yes |
| amount_band | q5 largest | 0.3465% | 0.0868% | 3.99 | yes |
| origin_balance | high | 0.1337% | 0.0868% | 1.54 | yes |
| destination | customer | 0.1331% | 0.0868% | 1.53 | yes |
| hour_band | afternoon 12-17 | 0.1248% | 0.0868% | 1.44 | yes |

5 segment(s) flagged: type, amount_band, origin_balance, destination, hour_band

## type

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| CASH_OUT | 15,834 | 0.202% | 0.335% | 0.1645% | 15.62% | 0.509 | 0.844 |
| CASH_IN | 9,918 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| PAYMENT | 15,221 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| TRANSFER | 3,604 | 0.721% | 1.082% | 0.3633% | 0.00% | 0.667 | 1.000 |
| DEBIT | 423 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## amount_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| q3 | 8,999 | 0.000% | 0.067% | 0.0667% | 0.00% | 0.000 | 0.000 |
| q1 smallest | 9,000 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| q5 largest | 9,000 | 0.600% | 0.900% | 0.3465% | 7.41% | 0.617 | 0.926 |
| q4 | 9,000 | 0.044% | 0.056% | 0.0222% | 25.00% | 0.600 | 0.750 |
| q2 | 9,001 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## origin_balance

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| low | 15,748 | 0.095% | 0.191% | 0.1144% | 20.00% | 0.400 | 0.800 |
| empty | 13,504 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| high | 15,748 | 0.273% | 0.394% | 0.1337% | 4.65% | 0.661 | 0.953 |

## destination

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| customer | 29,356 | 0.198% | 0.313% | 0.1331% | 8.62% | 0.576 | 0.914 |
| merchant | 15,644 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## hour_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| evening 18-23 | 11,234 | 0.160% | 0.231% | 0.0802% | 5.56% | 0.654 | 0.944 |
| morning 6-11 | 11,280 | 0.071% | 0.133% | 0.0621% | 0.00% | 0.533 | 1.000 |
| afternoon 12-17 | 11,231 | 0.116% | 0.232% | 0.1248% | 7.69% | 0.462 | 0.923 |
| night 0-5 | 11,255 | 0.169% | 0.222% | 0.0801% | 15.79% | 0.640 | 0.842 |

Figure: `reports/figures/fairness.png`.
