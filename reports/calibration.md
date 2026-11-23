# Calibration and selective prediction

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Are the scores probabilities?

Test-set calibration before and after isotonic regression fitted on the validation split.

| | Brier score | ECE (15 bins) |
|---|---|---|
| raw score | 0.00048 | 0.0004 |
| calibrated | 0.00037 | 0.0003 |

Cost-derived decision threshold on calibrated probability: **0.0909** (flag when p × 10 > (1 − p) × 1).

## Human-in-the-loop review band

Chosen band: calibrated p in **[0.0227, 0.9)** goes to a reviewer. That is 0.33% of traffic, and it contains 20.0 test frauds the model would otherwise have had to call on its own.

| band lo | band hi | review % | frauds in review | auto FN | auto FP | auto cost | auto precision | auto recall |
|---|---|---|---|---|---|---|---|---|
| 0.0018 | 0.9 | 0.96% | 24.0 | 3.0 | 0.0 | 30 | 1.000 | 0.912 |
| 0.0018 | 0.5 | 0.92% | 11.0 | 3.0 | 4.0 | 34 | 0.917 | 0.936 |
| 0.0018 | 0.7273 | 0.93% | 13.0 | 3.0 | 4.0 | 34 | 0.913 | 0.933 |
| 0.0018 | 0.7 | 0.93% | 13.0 | 3.0 | 4.0 | 34 | 0.913 | 0.933 |
| 0.0018 | 0.3636 | 0.90% | 8.0 | 3.0 | 13.0 | 43 | 0.783 | 0.940 |
| 0.0018 | 0.1818 | 0.89% | 7.0 | 3.0 | 17.0 | 47 | 0.738 | 0.941 |
| 0.0018 | 0.0909 | 0.88% | 7.0 | 3.0 | 18.0 | 48 | 0.727 | 0.941 |
| 0.0227 | 0.9 | 0.33% | 20.0 | 7.0 | 0.0 | 70 | 1.000 | 0.816 |
| 0.0091 | 0.9 | 0.45% | 20.0 | 7.0 | 0.0 | 70 | 1.000 | 0.816 |
| 0.0227 | 0.5 | 0.29% | 7.0 | 7.0 | 4.0 | 74 | 0.917 | 0.863 |

Figures: `reports/figures/reliability.png`, `reports/figures/selective.png`.
