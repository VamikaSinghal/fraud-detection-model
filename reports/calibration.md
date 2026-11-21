# Calibration and selective prediction

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Are the scores probabilities?

Test-set calibration before and after isotonic regression fitted on the validation split.

| | Brier score | ECE (15 bins) |
|---|---|---|
| raw score | 0.00065 | 0.0006 |
| calibrated | 0.00050 | 0.0002 |

Cost-derived decision threshold on calibrated probability: **0.0909** (flag when p × 10 > (1 − p) × 1).

## Human-in-the-loop review band

Chosen band: calibrated p in **[0.0909, 0.9)** goes to a reviewer. That is 0.15% of traffic, and it contains 25.0 test frauds the model would otherwise have had to call on its own.

| band lo | band hi | review % | frauds in review | auto FN | auto FP | auto cost | auto precision | auto recall |
|---|---|---|---|---|---|---|---|---|
| 0.0018 | 0.9 | 1.21% | 32.0 | 2.0 | 1.0 | 21 | 0.960 | 0.923 |
| 0.0018 | 0.7273 | 1.17% | 18.0 | 2.0 | 7.0 | 27 | 0.844 | 0.950 |
| 0.0018 | 0.7 | 1.17% | 18.0 | 2.0 | 7.0 | 27 | 0.844 | 0.950 |
| 0.0091 | 0.9 | 0.83% | 31.0 | 3.0 | 1.0 | 31 | 0.960 | 0.889 |
| 0.0018 | 0.5 | 1.16% | 18.0 | 2.0 | 12.0 | 32 | 0.760 | 0.950 |
| 0.0091 | 0.7273 | 0.79% | 17.0 | 3.0 | 7.0 | 37 | 0.844 | 0.927 |
| 0.0091 | 0.7 | 0.79% | 17.0 | 3.0 | 7.0 | 37 | 0.844 | 0.927 |
| 0.0091 | 0.5 | 0.78% | 17.0 | 3.0 | 12.0 | 42 | 0.760 | 0.927 |
| 0.0018 | 0.3636 | 1.11% | 9.0 | 2.0 | 23.0 | 43 | 0.671 | 0.959 |
| 0.0091 | 0.3636 | 0.73% | 8.0 | 3.0 | 23.0 | 53 | 0.671 | 0.940 |

Figures: `reports/figures/reliability.png`, `reports/figures/selective.png`.
