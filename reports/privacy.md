# Membership inference audit

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Loss-threshold attack (Yeom et al. 2018) on balanced samples of training vs test rows. The attacker knows the transaction and its label and guesses 'member' when the model's loss on it is small. ROC-AUC 0.5 means the model gives nothing away; advantage is max(TPR - FPR).

| Model | Attack AUC (all) | AUC (frauds) | AUC (legit) | Advantage (frauds) | Train loss | Test loss |
|---|---|---|---|---|---|---|
| logistic_regression | 0.501 | 0.482 | 0.508 | 0.121 | 0.1249 | 0.1232 |
| random_forest | 0.500 | 0.751 | 0.502 | 0.414 | 0.0081 | 0.0088 |
| hist_gradient_boosting | 0.497 | 0.538 | 0.501 | 0.155 | 0.0037 | 0.0043 |

`random_forest` leaks most: an attacker identifies training frauds with AUC 0.751 (legitimate rows: 0.502). Rare-class rows are the ones a model memorises, and the ones whose owners have the most to lose from being identifiable. `logistic_regression` leaks least.

## Random forest: leaf size as a privacy knob

| min_samples_leaf | Test PR-AUC | Attack AUC (all) | Attack AUC (frauds) | Train loss | Test loss |
|---|---|---|---|---|---|
| 1 | 0.7134 | 0.499 | 0.737 | 0.0086 | 0.0092 |
| 5 | 0.7439 | 0.500 | 0.747 | 0.0080 | 0.0087 |
| 20 | 0.7610 | 0.504 | 0.693 | 0.0102 | 0.0108 |
| 100 | 0.7273 | 0.498 | 0.627 | 0.0210 | 0.0210 |

Going from leaves of 1 to 100 moves the attack AUC on frauds 0.737 -> 0.627 and test PR-AUC 0.7134 -> 0.7273. Larger leaves cost nothing in utility here: leaf size 20 is within 0.005 PR-AUC of the best setting with attack AUC 0.693.

This attack is the weakest standard one (no shadow models), so these numbers are a lower bound on leakage. A model that passes it can still fail a stronger attack; one that fails it should not be exposed to untrusted queries without rate limits and without reconsidering its capacity.

Figure: `reports/figures/privacy.png`.
