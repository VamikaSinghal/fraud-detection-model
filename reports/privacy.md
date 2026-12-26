# Membership inference audit

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Loss-threshold attack (Yeom et al. 2018), training rows against test rows. The attacker knows the transaction and its label and guesses 'member' when the model's loss on it is small. ROC-AUC 0.5 means the model gives nothing away. Intervals are 95% bootstrap intervals over rows for this one trained model (they leave out the variation between training runs). Advantage is max(TPR - FPR) with the threshold picked on the same rows, so it is positive even when nothing leaks: the chance column is the value 95% of label-shuffled runs stay below.

| Model | Attack AUC (all) | AUC (frauds) | 95% interval | Frauds in / out | AUC (legit) | Advantage (frauds) | Chance | Train loss | Test loss |
|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.501 | 0.481 | 0.392 to 0.581 | 273 / 58 | 0.503 | 0.091 | 0.158 | 0.1249 | 0.1232 |
| random_forest | 0.500 | 0.751 | 0.678 to 0.820 | 273 / 58 | 0.500 | 0.397 | 0.169 | 0.0081 | 0.0088 |
| hist_gradient_boosting | 0.497 | 0.548 | 0.459 to 0.644 | 273 / 58 | 0.502 | 0.189 | 0.187 | 0.0037 | 0.0043 |

`random_forest` leaks most: this attack separates its training frauds from unseen frauds with AUC 0.751 (0.678 to 0.820; legitimate rows: 0.500). Rare-class rows are the ones a model memorises, and the ones whose owners have the most to lose from being identifiable.

For `logistic_regression`, `hist_gradient_boosting` the interval includes 0.5: with this many unseen frauds this attack cannot tell a leak from none. That is not evidence of no leak, and it does not rank these models against each other.

## Random forest: leaf size as a privacy knob

The validation columns choose the recommended leaf size: PR-AUC on the validation split, and the attack with validation rows as the non-members (the forest is fitted without them). The test columns are outcomes, reported here and not used to choose.

| min_samples_leaf | Validation PR-AUC | Validation attack AUC (frauds) | Test PR-AUC | Test attack AUC (all) | Test attack AUC (frauds) | Train loss | Test loss |
|---|---|---|---|---|---|---|---|
| 1 | 0.6615 | 0.813 | 0.7134 | 0.499 | 0.747 (0.665 to 0.818) | 0.0086 | 0.0092 |
| 5 | 0.7370 | 0.773 | 0.7439 | 0.500 | 0.748 (0.674 to 0.820) | 0.0080 | 0.0087 |
| 20 | 0.7298 | 0.757 | 0.7610 | 0.504 | 0.707 (0.636 to 0.786) | 0.0102 | 0.0108 |
| 100 | 0.7237 | 0.675 | 0.7273 | 0.498 | 0.633 (0.555 to 0.719) | 0.0210 | 0.0210 |

Going from leaves of 1 to 100 moves the attack AUC against test frauds 0.747 -> 0.633 and test PR-AUC 0.7134 -> 0.7273.

On validation, the largest leaves (leaf size 100, PR-AUC 0.7237) fall more than 0.005 below the best PR-AUC (0.7370): leaf size 5 is the setting with the lowest attack AUC against validation frauds (0.773) among those within 0.005 PR-AUC of the best. Whether larger leaves are worth that gap is a policy question that this sweep alone cannot settle: the validation figures come from one forest on one split and carry no interval (how leaf size moves PR-AUC across data draws is measured in `docs/privacy_deep_audit.md`). The test split played no part in this choice; on it, leaf size 5 scores PR-AUC 0.7439 and attack AUC 0.748 against test frauds.

This attack is the weakest standard one (no shadow models), so these numbers are a lower bound on leakage. A model that passes it can still fail a stronger attack; one that fails it should not be exposed to untrusted queries without rate limits and without reconsidering its capacity. Attacks calibrated per example with shadow models, true-positive rates at low false-positive rates and the spread across data draws and training seeds are in `docs/privacy_deep_audit.md`.

Figure: `reports/figures/privacy.png`.
