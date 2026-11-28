# Threshold policy as a fairness lever

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Segment: `type`. Thresholds chosen on validation, scored on test. Disparity is the worst group's false-positive rate over the overall rate (flag line 1.25).

| Policy | Test cost | Precision | Recall | FP | FN | Disparity | Worst group |
|---|---|---|---|---|---|---|---|
| global | 89 | 0.576 | 0.914 | 39 | 5 | 4.19 | TRANSFER |
| capped_fpr | 124 | 0.770 | 0.810 | 14 | 11 | 2.84 | CASH_OUT |
| per_segment_cost | 80 | 0.639 | 0.914 | 30 | 5 | 5.44 | TRANSFER |

Capping each segment's FPR moves disparity from 4.19 to 2.84 and cost from 89 to 124 (recall 0.914 -> 0.810). Whether that trade is worth it is a policy decision, which is why this is a report, not a default.

## Thresholds

| Group | Capped FPR | Per-segment cost |
|---|---|---|
| CASH_IN | 0.6053 | 0.6053 |
| CASH_OUT | 0.8887 | 0.7983 |
| DEBIT | 0.6053 | 0.6053 |
| PAYMENT | 0.6053 | 0.6053 |
| TRANSFER | 0.9927 | 0.6053 |

Global threshold 0.6053 (validation FPR 0.0801%).
