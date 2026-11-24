# Release gate

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Champion `hist_gradient_boosting` (models/best.joblib, threshold 0.6053) vs challenger `hist_gradient_boosting` (models/hardened.joblib, threshold 0.6776) on the held-out test split.

| Check | Champion | Challenger | Rule | Pass |
|---|---|---|---|---|
| feature contract | 28 columns | 28 columns | identical columns | yes |
| test PR-AUC | 0.8887 | 0.8345 | >= champion - 0.005 | NO |
| recall at own threshold | 0.9138 | 0.8621 | >= champion - 0.02 | NO |
| recall under combined attack | 0.5517 | 0.6552 | >= champion - 0.02 | yes |
| calibration error (ECE) | 0.0019 | 0.0023 | <= champion + 0.01 | yes |
| worst FPR disparity | 4.1869 | 5.8795 | <= max(champion, 1.25) | NO |

## Verdict: HOLD

Held because:

- test PR-AUC: 0.8345 vs champion 0.8887 (rule >= champion - 0.005)
- recall at own threshold: 0.8621 vs champion 0.9138 (rule >= champion - 0.02)
- worst FPR disparity: 5.8795 vs champion 4.1869 (rule <= max(champion, 1.25))

Tolerances: pr_auc 0.005, recall 0.02, attack_recall 0.02, ece 0.01. A gate is only as honest as its tolerances; they are listed so that loosening them is a visible act.
