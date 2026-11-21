# Results

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Test-set metrics at the threshold tuned on validation to minimise `10 * FN + 1 * FP`. Best model by validation PR-AUC: **hist_gradient_boosting**.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.1098 | 0.9886 | 0.1234 | 0.3276 | 0.1792 | 0.996133 | 0.9981 | 19 | 135 | 39 |
| random_forest | 0.6992 | 0.9982 | 0.5949 | 0.8103 | 0.6861 | 0.999044 | 0.5087 | 47 | 32 | 11 |
| hist_gradient_boosting | 0.8054 | 0.9821 | 0.5269 | 0.8448 | 0.649 | 0.998822 | 0.0388 | 49 | 44 | 9 |

Figures: `reports/figures/pr_curve.png`, `roc_curve.png`, `confusion_hist_gradient_boosting.png`, `importance_hist_gradient_boosting.png`.
