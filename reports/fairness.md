# Segment audit

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

PaySim carries no demographic attributes, so this is an operational audit of who bears the model's errors, not a protected-class fairness audit. Rates are on the test split at the tuned threshold (0.6053). Groups under 200 rows are shown but not used for disparity.

## Disparity summary (worst group's false-positive rate / overall false-positive rate)

| Segment | Worst group | FPR worst | FPR overall | Ratio | Flag (>1.25) |
|---|---|---|---|---|---|
| type | TRANSFER | 0.3633% | 0.0868% | 4.19 | yes |
| amount_band | q5 largest | 0.3504% | 0.0868% | 4.04 | yes |
| origin_balance | high | 0.1342% | 0.0868% | 1.55 | yes |
| destination | customer | 0.1331% | 0.0868% | 1.53 | yes |
| hour_band | afternoon 12-17 | 0.1248% | 0.0868% | 1.44 | yes |

5 segment(s) flagged: type, amount_band, origin_balance, destination, hour_band

## type

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| CASH_OUT | 15,834 | 0.202% | 0.335% | 0.1645% | 15.62% | 0.509 | 0.844 |
| CASH_IN | 9,918 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |
| PAYMENT | 15,221 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |
| TRANSFER | 3,604 | 0.721% | 1.082% | 0.3633% | 0.00% | 0.667 | 1.000 |
| DEBIT | 423 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |

n/a: the group has no fraud (FNR, recall) or no alert (precision) in this split.

## amount_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| q3 | 9,062 | 0.000% | 0.066% | 0.0662% | n/a | 0.000 | n/a |
| q1 smallest | 9,084 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |
| q5 largest | 8,902 | 0.607% | 0.910% | 0.3504% | 7.41% | 0.617 | 0.926 |
| q4 | 9,007 | 0.044% | 0.056% | 0.0222% | 25.00% | 0.600 | 0.750 |
| q2 | 8,945 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |

n/a: the group has no fraud (FNR, recall) or no alert (precision) in this split.

## origin_balance

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| low | 15,808 | 0.095% | 0.190% | 0.1140% | 20.00% | 0.400 | 0.800 |
| empty | 13,504 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |
| high | 15,688 | 0.274% | 0.395% | 0.1342% | 4.65% | 0.661 | 0.953 |

n/a: the group has no fraud (FNR, recall) or no alert (precision) in this split.

## destination

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| customer | 29,356 | 0.198% | 0.313% | 0.1331% | 8.62% | 0.576 | 0.914 |
| merchant | 15,644 | 0.000% | 0.000% | 0.0000% | n/a | n/a | n/a |

n/a: the group has no fraud (FNR, recall) or no alert (precision) in this split.

## hour_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| evening 18-23 | 11,234 | 0.160% | 0.231% | 0.0802% | 5.56% | 0.654 | 0.944 |
| morning 6-11 | 11,280 | 0.071% | 0.133% | 0.0621% | 0.00% | 0.533 | 1.000 |
| afternoon 12-17 | 11,231 | 0.116% | 0.232% | 0.1248% | 7.69% | 0.462 | 0.923 |
| night 0-5 | 11,255 | 0.169% | 0.222% | 0.0801% | 15.79% | 0.640 | 0.842 |

## Calibration parity (is the probability equally honest for every group?)

Expected calibration error and mean predicted vs observed fraud rate per group, on the calibrated probability where a calibrator exists. A group whose risk is overstated gets more false alarms than its error rates alone explain; one whose risk is understated gets missed frauds.

| Segment | Group | n | Mean predicted | Observed | ECE | Verdict |
|---|---|---|---|---|---|---|
| type | CASH_OUT | 15,834 | 0.2090% | 0.2021% | 0.0004 | about right |
| type | CASH_IN | 9,918 | 0.0000% | 0.0000% | 0.0000 | too few frauds |
| type | PAYMENT | 15,221 | 0.0000% | 0.0000% | 0.0000 | too few frauds |
| type | TRANSFER | 3,604 | 0.7320% | 0.7214% | 0.0010 | about right |
| type | DEBIT | 423 | 0.0000% | 0.0000% | 0.0000 | too few frauds |
| amount_band | q3 | 9,062 | 0.0204% | 0.0000% | 0.0002 | too few frauds |
| amount_band | q1 smallest | 9,084 | 0.0000% | 0.0000% | 0.0000 | too few frauds |
| amount_band | q5 largest | 8,902 | 0.6272% | 0.6066% | 0.0008 | about right |
| amount_band | q4 | 9,007 | 0.0196% | 0.0444% | 0.0003 | too few frauds |
| amount_band | q2 | 8,945 | 0.0003% | 0.0000% | 0.0000 | too few frauds |
| origin_balance | low | 15,808 | 0.0910% | 0.0949% | 0.0003 | about right |
| origin_balance | empty | 13,504 | 0.0000% | 0.0000% | 0.0000 | too few frauds |
| origin_balance | high | 15,688 | 0.2875% | 0.2741% | 0.0005 | about right |
| destination | customer | 29,356 | 0.2026% | 0.1976% | 0.0002 | about right |
| destination | merchant | 15,644 | 0.0000% | 0.0000% | 0.0000 | too few frauds |
| hour_band | evening 18-23 | 11,234 | 0.1493% | 0.1602% | 0.0002 | about right |
| hour_band | morning 6-11 | 11,280 | 0.0891% | 0.0709% | 0.0003 | about right |
| hour_band | afternoon 12-17 | 11,231 | 0.1371% | 0.1158% | 0.0003 | about right |
| hour_band | night 0-5 | 11,255 | 0.1534% | 0.1688% | 0.0005 | about right |

Worst-calibrated group: type = TRANSFER (ECE 0.0010). Every group with enough frauds has its mean predicted rate within 1.5x of its observed rate. 9 group(s) have fewer than 5 observed and expected frauds and get no verdict.

Figure: `reports/figures/fairness.png`.
