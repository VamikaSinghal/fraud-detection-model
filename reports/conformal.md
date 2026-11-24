# Conformal prediction

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Class-conditional split conformal on the validation split, evaluated on the test split. `coverage` is the share of each class whose true label is inside its prediction set; the guarantee is coverage >= 1 - alpha per class. A set of size two or zero is sent to review.

| alpha | coverage legit | coverage fraud | review % | frauds in review | auto FN | auto FP | auto cost |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.9944 | 0.966 | 0.77% | 1 | 2 | 252 | 272 |
| 0.02 | 0.9867 | 0.966 | 0.00% | 0 | 2 | 598 | 618 |
| 0.05 | 0.9867 | 0.948 | 1.09% | 1 | 2 | 108 | 128 |
| 0.1 | 0.9867 | 0.897 | 1.28% | 4 | 2 | 27 | 47 |
| 0.2 | 0.9867 | 0.793 | 1.33% | 10 | 2 | 10 | 30 |

Chosen alpha for the saved bundle: **0.02** (lowest auto cost within the review budget).

## Versus the isotonic review band

The band from `calibration.py` sends 0.30% of traffic to review at auto cost 30. Conformal sets give a per-class coverage guarantee the band does not; the band is tuned directly on cost. The figure shows which dominates at your review budget.

Figure: `reports/figures/conformal.png`.
