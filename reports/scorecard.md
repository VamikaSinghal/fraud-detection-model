# Trust scorecard

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Every saved model on the held-out test split at its own cost-tuned threshold. `hist_gradient_boosting` is the model selected by validation PR-AUC. Ranks in brackets, 1 = best on that axis.

| Axis | logistic_regression | random_forest | hist_gradient_boosting |
|---|---|---|---|
| PR-AUC | 0.3453 (3) | 0.7451 (2) | 0.8887 (1) |
| recall | 0.4483 (3) | 0.8276 (2) | 0.9138 (1) |
| precision | 0.3023 (3) | 0.6076 (1) | 0.5761 (2) |
| attack recall | 0.3276 (3) | 0.5000 (2) | 0.5517 (1) |
| boundary distance | 0.9999 (1) | 0.1347 (3) | 0.3058 (2) |
| calibration (ECE) | 0.0582 (3) | 0.0063 (2) | 0.0019 (1) |
| privacy (MI AUC) | 0.4822 (1) | 0.7509 (3) | 0.5378 (2) |
| FPR disparity | 4.6051 (2) | 5.0237 (3) | 4.1869 (1) |
| validation cost | 400 (3) | 148 (2) | 66 (1) |

## Who wins what

- `logistic_regression`: boundary distance, privacy (MI AUC)
- `random_forest`: precision
- `hist_gradient_boosting`: PR-AUC, recall, attack recall, calibration (ECE), FPR disparity, validation cost

No model dominates. Mean rank: `hist_gradient_boosting` 1.3, `random_forest` 2.2, `logistic_regression` 2.4.

The selected model `hist_gradient_boosting` is not the best on: precision, boundary distance, privacy (MI AUC). Each of those is a reason the selection rule (validation PR-AUC) should be a starting point rather than the decision, and a reason the release gate checks more than PR-AUC.

Figure: `reports/figures/scorecard.png`.
