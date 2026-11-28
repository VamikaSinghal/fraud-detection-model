# Conformal prediction

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Class-conditional split conformal on the validation split, evaluated on the test split. `coverage` is the share of each class whose true label is inside its prediction set; the guarantee is coverage >= 1 - alpha per class. A set of size two or zero is sent to review.

| alpha | coverage legit | coverage fraud | review % | frauds in review | auto FN | auto FP | auto cost |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.9898 | 1.000 | 98.85% | 2 | 0 | 460 | 460 |
| 0.02 | 0.9807 | 0.966 | 0.60% | 0 | 2 | 598 | 618 |
| 0.05 | 0.9506 | 0.948 | 4.70% | 1 | 2 | 108 | 128 |
| 0.1 | 0.9010 | 0.897 | 9.84% | 5 | 1 | 26 | 36 |
| 0.2 | 0.8027 | 0.793 | 19.71% | 11 | 1 | 10 | 20 |

Chosen alpha for the saved bundle: **0.02** (lowest auto cost within the review budget).

## Versus the isotonic review band

The band from `calibration.py` sends 0.30% of traffic to review at auto cost 30. Conformal sets give a per-class coverage guarantee the band does not; the band is tuned directly on cost. The figure shows which dominates at your review budget.

Figure: `reports/figures/conformal.png`.
