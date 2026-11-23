# Threshold policy as a fairness lever

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Segment: `type`. Thresholds chosen on validation, scored on test. Disparity is the worst group's false-positive rate over the overall rate (flag line 1.25).

| Policy | Test cost | Precision | Recall | FP | FN | Disparity | Worst group |
|---|---|---|---|---|---|---|---|
| global | 117 | 0.738 | 0.828 | 17 | 10 | 2.96 | TRANSFER |
| capped_fpr | 129 | 0.836 | 0.793 | 9 | 12 | 2.84 | CASH_OUT |
| per_segment_cost | 124 | 0.532 | 0.862 | 44 | 8 | 9.42 | TRANSFER |

Capping each segment's FPR moves disparity from 2.96 to 2.84 and cost from 117 to 129 (recall 0.828 -> 0.793). Whether that trade is worth it is a policy decision, which is why this is a report, not a default.

## Thresholds

| Group | Capped FPR | Per-segment cost |
|---|---|---|
| CASH_IN | 0.2471 | 0.2471 |
| CASH_OUT | 0.7460 | 0.5087 |
| DEBIT | 0.2471 | 0.2471 |
| PAYMENT | 0.2471 | 0.2471 |
| TRANSFER | 0.9989 | 0.0025 |

Global threshold 0.2471 (validation FPR 0.0467%).
