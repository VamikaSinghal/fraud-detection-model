# Segment audit

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

PaySim carries no demographic attributes, so this is an operational audit of who bears the model's errors, not a protected-class fairness audit. Rates are on the test split at the tuned threshold (0.2471). Groups under 200 rows are shown but not used for disparity.

## Disparity summary (worst group's false-positive rate / overall false-positive rate)

| Segment | Worst group | FPR worst | FPR overall | Ratio | Flag (>1.25) |
|---|---|---|---|---|---|
| type | TRANSFER | 0.1118% | 0.0378% | 2.96 | yes |
| amount_band | q5 largest | 0.1341% | 0.0378% | 3.55 | yes |
| origin_balance | low | 0.0636% | 0.0378% | 1.68 | yes |
| destination | customer | 0.0580% | 0.0378% | 1.53 | yes |
| hour_band | afternoon 12-17 | 0.0624% | 0.0378% | 1.65 | yes |

5 segment(s) flagged: type, amount_band, origin_balance, destination, hour_band

## type

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| CASH_OUT | 15,834 | 0.202% | 0.240% | 0.0823% | 21.88% | 0.658 | 0.781 |
| CASH_IN | 9,918 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| PAYMENT | 15,221 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| TRANSFER | 3,604 | 0.721% | 0.749% | 0.1118% | 11.54% | 0.852 | 0.885 |
| DEBIT | 423 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## amount_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| q3 | 8,999 | 0.000% | 0.022% | 0.0222% | 0.00% | 0.000 | 0.000 |
| q1 smallest | 9,000 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| q5 largest | 9,000 | 0.600% | 0.656% | 0.1341% | 12.96% | 0.797 | 0.870 |
| q4 | 9,000 | 0.044% | 0.044% | 0.0333% | 75.00% | 0.250 | 0.250 |
| q2 | 9,001 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## origin_balance

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| low | 15,748 | 0.095% | 0.114% | 0.0636% | 46.67% | 0.444 | 0.533 |
| empty | 13,504 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| high | 15,748 | 0.273% | 0.298% | 0.0446% | 6.98% | 0.851 | 0.930 |

## destination

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| customer | 29,356 | 0.198% | 0.221% | 0.0580% | 17.24% | 0.738 | 0.828 |
| merchant | 15,644 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

## hour_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| evening 18-23 | 11,234 | 0.160% | 0.178% | 0.0446% | 16.67% | 0.750 | 0.833 |
| morning 6-11 | 11,280 | 0.071% | 0.080% | 0.0089% | 0.00% | 0.889 | 1.000 |
| afternoon 12-17 | 11,231 | 0.116% | 0.160% | 0.0624% | 15.38% | 0.611 | 0.846 |
| night 0-5 | 11,255 | 0.169% | 0.160% | 0.0356% | 26.32% | 0.778 | 0.737 |

Figure: `reports/figures/fairness.png`.
