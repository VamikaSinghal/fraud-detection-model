# Results

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Test-set metrics at the threshold tuned on validation to minimise `10 * FN + 1 * FP`. Best model by validation PR-AUC: **hist_gradient_boosting**.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.3453 | 0.9897 | 0.3023 | 0.4483 | 0.3611 | 0.997956 | 0.9986 | 26 | 60 | 32 |
| random_forest | 0.7451 | 0.9966 | 0.6076 | 0.8276 | 0.7007 | 0.999089 | 0.542 | 48 | 31 | 10 |
| hist_gradient_boosting | 0.8887 | 0.9846 | 0.5761 | 0.9138 | 0.7067 | 0.999022 | 0.6053 | 53 | 39 | 5 |

Figures: `reports/figures/pr_curve.png`, `roc_curve.png`, `confusion_hist_gradient_boosting.png`, `importance_hist_gradient_boosting.png`.
