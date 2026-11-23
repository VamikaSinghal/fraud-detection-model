# Conformal prediction

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Class-conditional split conformal on the validation split, evaluated on the test split. `coverage` is the share of each class whose true label is inside its prediction set; the guarantee is coverage >= 1 - alpha per class. A set of size two or zero is sent to review.

| alpha | coverage legit | coverage fraud | review % | frauds in review | auto FN | auto FP | auto cost |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.9909 | 1.000 | 97.80% | 3 | 0 | 409 | 409 |
| 0.02 | 0.9909 | 1.000 | 97.80% | 3 | 0 | 409 | 409 |
| 0.05 | 0.9909 | 0.879 | 0.51% | 4 | 3 | 183 | 213 |
| 0.1 | 0.9909 | 0.862 | 0.74% | 5 | 3 | 79 | 109 |
| 0.2 | 0.9909 | 0.810 | 0.90% | 8 | 3 | 13 | 43 |

Chosen alpha for the saved bundle: **0.05** (lowest auto cost within the review budget).

## Versus the isotonic review band

The band from `calibration.py` sends 0.33% of traffic to review at auto cost 70. Conformal sets give a per-class coverage guarantee the band does not; the band is tuned directly on cost. The figure shows which dominates at your review budget.

Figure: `reports/figures/conformal.png`.
