# Calibration and selective prediction

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Are the scores probabilities?

Test-set calibration before and after isotonic regression fitted on the validation split.

| | Brier score | ECE (15 bins) |
|---|---|---|
| raw score | 0.00097 | 0.0019 |
| calibrated | 0.00034 | 0.0002 |

Cost-derived decision threshold on calibrated probability: **0.0909** (flag when p × 10 > (1 − p) × 1).

## Human-in-the-loop review band

Chosen band: calibrated p in **[0.0091, 0.9)** goes to a reviewer. That is 0.30% of traffic, and it contains 29.0 test frauds the model would otherwise have had to call on its own.

| band lo | band hi | review % | frauds in review | auto FN | auto FP | auto cost | auto precision | auto recall |
|---|---|---|---|---|---|---|---|---|
| 0.0018 | 0.9 | 1.40% | 30.0 | 2.0 | 0.0 | 20 | 1.000 | 0.929 |
| 0.0018 | 0.7273 | 1.35% | 13.0 | 2.0 | 2.0 | 22 | 0.956 | 0.956 |
| 0.0018 | 0.5 | 1.34% | 11.0 | 2.0 | 6.0 | 26 | 0.882 | 0.957 |
| 0.0018 | 0.7 | 1.34% | 11.0 | 2.0 | 6.0 | 26 | 0.882 | 0.957 |
| 0.0018 | 0.3636 | 1.33% | 10.0 | 2.0 | 9.0 | 29 | 0.836 | 0.958 |
| 0.0091 | 0.9 | 0.30% | 29.0 | 3.0 | 0.0 | 30 | 1.000 | 0.897 |
| 0.0091 | 0.7273 | 0.26% | 12.0 | 3.0 | 2.0 | 32 | 0.956 | 0.935 |
| 0.0091 | 0.5 | 0.25% | 10.0 | 3.0 | 6.0 | 36 | 0.882 | 0.938 |
| 0.0091 | 0.7 | 0.25% | 10.0 | 3.0 | 6.0 | 36 | 0.882 | 0.938 |
| 0.0091 | 0.3636 | 0.24% | 9.0 | 3.0 | 9.0 | 39 | 0.836 | 0.939 |

Figures: `reports/figures/reliability.png`, `reports/figures/selective.png`.
