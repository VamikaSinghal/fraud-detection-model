# Fraud detection: project report

_Generated 2026-11-23 by `fraud-report`. Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Executive summary

- **Model.** `hist_gradient_boosting` wins on validation PR-AUC; on the test split it reaches PR-AUC 0.8887, precision 0.5761 and recall 0.9138 at a cost-tuned threshold of 0.6053.
- **Tuning.** Hyperparameters come from a seeded random search on the validation split (`reports/tuning.md`).
- **Features.** Most load-bearing group: `balance_errors` (-0.385 PR-AUC when removed); account-history features are computed from strictly earlier transactions only.
- **Training.** Lowest test cost from `cost` weighting with a `tuned` threshold (99).
- **Evasion.** `small_amounts` cuts recall from 91% to 22%; adversarial training recovers it to 78%.
- **Uncertainty.** A 5-member bootstrap ensemble disagrees 80x more on combined-attack frauds than on legitimate traffic (PR-AUC 0.889 as an ensemble).
- **Calibration.** ECE 0.0019 -> 0.0002; a review band of [0.009, 0.900) sends 0.30% of traffic to a human.
- **Conformal.** At alpha 0.02, class coverage legit 0.987 / fraud 0.966 with 0.00% ambiguous sets.
- **Time.** Temporal-split PR-AUC 0.9381 vs random-split 0.8887; largest feature PSI 0.015.
- **Segments.** 5 of 5 segments exceed the 1.25x false-positive disparity line: type, amount_band, origin_balance, destination, hour_band. PaySim has no demographics; this is an operational audit.
- **Thresholds.** Capping per-segment FPR moves disparity 4.19 -> 2.84 at cost 89 -> 124; not applied by default.
- **Safety mechanisms.** The narrative faithfulness gate catches 100% of fabricated case notes and rejects 0% of faithful ones; the explanation deletion test gives a top-5 vs random ratio of 2.1.

Model card: [MODEL_CARD.md](MODEL_CARD.md). Design: [SPEC.md](SPEC.md).

## results


Test-set metrics at the threshold tuned on validation to minimise `10 * FN + 1 * FP`. Best model by validation PR-AUC: **hist_gradient_boosting**.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.3453 | 0.9897 | 0.3023 | 0.4483 | 0.3611 | 0.997956 | 0.9986 | 26 | 60 | 32 |
| random_forest | 0.7451 | 0.9966 | 0.6076 | 0.8276 | 0.7007 | 0.999089 | 0.542 | 48 | 31 | 10 |
| hist_gradient_boosting | 0.8887 | 0.9846 | 0.5761 | 0.9138 | 0.7067 | 0.999022 | 0.6053 | 53 | 39 | 5 |

Figures: `reports/figures/pr_curve.png`, `roc_curve.png`, `confusion_hist_gradient_boosting.png`, `importance_hist_gradient_boosting.png`.

## tuning


Random search scored by validation PR-AUC. Trial 0 is the hand-set default from `train.py`.

### hist_gradient_boosting

Best val PR-AUC 0.8859 (default 0.8126, +0.0733). Chosen: `{"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15, "min_samples_leaf": 10}`.

| Trial | Val PR-AUC | Seconds | Params |
|---|---|---|---|
| 7 | 0.8859 | 6.4 | `{"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15, "min_samples_leaf": 10}` |
| 6 | 0.8673 | 7.2 | `{"l2_regularization": 0.1, "learning_rate": 0.1, "max_iter": 600, "max_leaf_nodes": 31, "min_samples_leaf": 100}` |
| 11 | 0.8653 | 5.8 | `{"l2_regularization": 0.1, "learning_rate": 0.2, "max_iter": 600, "max_leaf_nodes": 15, "min_samples_leaf": 20}` |
| 10 | 0.8649 | 5.2 | `{"l2_regularization": 1.0, "learning_rate": 0.2, "max_iter": 1000, "max_leaf_nodes": 31, "min_samples_leaf": 100}` |
| 2 | 0.8557 | 4.8 | `{"l2_regularization": 0.0, "learning_rate": 0.2, "max_iter": 300, "max_leaf_nodes": 15, "min_samples_leaf": 50}` |
| 5 | 0.8478 | 5.7 | `{"l2_regularization": 1.0, "learning_rate": 0.1, "max_iter": 1000, "max_leaf_nodes": 31, "min_samples_leaf": 10}` |
| 1 | 0.8405 | 6.2 | `{"l2_regularization": 0.1, "learning_rate": 0.03, "max_iter": 600, "max_leaf_nodes": 127, "min_samples_leaf": 50}` |
| 9 | 0.8405 | 6.4 | `{"l2_regularization": 0.1, "learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 127, "min_samples_leaf": 50}` |
| 8 | 0.8378 | 7.9 | `{"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 600, "max_leaf_nodes": 127, "min_samples_leaf": 100}` |
| 3 | 0.8339 | 5.3 | `{"l2_regularization": 1.0, "learning_rate": 0.1, "max_iter": 1000, "max_leaf_nodes": 127, "min_samples_leaf": 50}` |
| 4 | 0.8227 | 5.2 | `{"l2_regularization": 1.0, "learning_rate": 0.2, "max_iter": 600, "max_leaf_nodes": 63, "min_samples_leaf": 10}` |
| 0 | 0.8126 | 5.2 | `default` |
| 12 | 0.7500 | 6.3 | `{"l2_regularization": 1.0, "learning_rate": 0.03, "max_iter": 1000, "max_leaf_nodes": 63, "min_samples_leaf": 10}` |

## ablation


Model class: `hist_gradient_boosting`, same splits and hyperparameters for every row.

| Variant | Features | Val PR-AUC | Test PR-AUC | Delta (test) |
|---|---|---|---|---|
| full | 28 | 0.8126 | 0.8547 | +0.0000 |
| drop balance_errors | 23 | 0.4403 | 0.4697 | -0.3850 |
| only balance_errors | 5 | 0.5160 | 0.3737 | -0.4810 |
| drop amount | 25 | 0.8239 | 0.8495 | -0.0052 |
| only amount | 3 | 0.1467 | 0.1518 | -0.7028 |
| drop raw_balances | 24 | 0.7561 | 0.8267 | -0.0280 |
| only raw_balances | 4 | 0.1792 | 0.1313 | -0.7234 |
| drop type | 23 | 0.7929 | 0.8437 | -0.0110 |
| only type | 5 | 0.0050 | 0.0049 | -0.8498 |
| drop time | 25 | 0.8464 | 0.8581 | +0.0034 |
| only time | 3 | 0.0012 | 0.0013 | -0.8533 |
| drop destination | 26 | 0.8147 | 0.8343 | -0.0204 |
| only destination | 2 | 0.0029 | 0.0040 | -0.8507 |
| drop history | 22 | 0.8172 | 0.7777 | -0.0770 |
| only history | 6 | 0.1174 | 0.2289 | -0.6258 |

Most load-bearing group: **balance_errors** (removing it costs 0.3850 PR-AUC).

Figure: `reports/figures/ablation.png`.

## experiments


Model class: `hist_gradient_boosting`.

### Cost-sensitive training vs post-hoc thresholding

Cost = 10·FN + 1·FP on the test split.

| Weighting | Threshold | Value | Test cost | PR-AUC | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.5 | 0.5 | 380 | 0.1328 | 0.1743 | 0.6552 | 0.2754 | 180 | 20 |
| none | tuned | 1.0 | 368 | 0.1328 | 0.2023 | 0.6034 | 0.303 | 138 | 23 |
| balanced | 0.5 | 0.5 | 123 | 0.8547 | 0.7833 | 0.8103 | 0.7966 | 13 | 11 |
| balanced | tuned | 0.2471 | 117 | 0.8547 | 0.7385 | 0.8276 | 0.7805 | 17 | 10 |
| cost | 0.5 | 0.5 | 123 | 0.8808 | 0.9388 | 0.7931 | 0.8598 | 3 | 12 |
| cost | tuned | 0.0047 | 99 | 0.8808 | 0.6375 | 0.8793 | 0.7391 | 29 | 7 |

Lowest cost: **cost weighting, tuned threshold** (99).
Tuning the threshold instead of using 0.5 saves up to 24 cost units for the same model; the weighting scheme moves test PR-AUC between 0.133 and 0.881. Both levers matter; neither replaces the other.

### Learning curve

| Train fraction | Rows | Frauds | Val PR-AUC | Test PR-AUC |
|---|---|---|---|---|
| 5% | 10,500 | 14 | 0.2605 | 0.3340 |
| 10% | 21,000 | 27 | 0.6442 | 0.6209 |
| 25% | 52,500 | 68 | 0.7542 | 0.8176 |
| 50% | 105,000 | 136 | 0.7805 | 0.8139 |
| 100% | 210,000 | 273 | 0.8126 | 0.8547 |

Figure: `reports/figures/experiments.png`.

## robustness


Recall on the test-set frauds after each evasion attack, at the model's tuned threshold. `split_transaction` counts a fraud as caught if any of its pieces is flagged.

| Attack | What the fraudster does | Baseline recall | Hardened recall |
|---|---|---|---|
| clean | no change | 0.914 | 0.862 |
| partial_drain | Leave 5-40% of the balance behind instead of emptying the account | 0.862 | 0.862 |
| consistent_dest | Make the destination's books balance, removing the 'money disappeared' signal | 0.776 | 0.759 |
| small_amounts | Cap the amount at an everyday size (1k-10k) so it blends in with normal traffic | 0.224 | 0.776 |
| split_transaction | Split each fraud into 2-5 smaller sequential transfers | 0.603 | 0.862 |
| combined | Partial drain + consistent destination: the two cheapest tricks together | 0.552 | 0.655 |

### Cost of hardening on clean traffic

| Model | PR-AUC | Precision | Recall | F1 | FP | Threshold |
|---|---|---|---|---|---|---|
| baseline | 0.8887 | 0.5761 | 0.9138 | 0.7067 | 39 | 0.6053 |
| hardened | 0.8345 | 0.5155 | 0.8621 | 0.6452 | 47 | 0.6776 |

Figure: `reports/figures/robustness.png`.

## uncertainty


5 members of `hist_gradient_boosting` trained on bootstrap resamples of the training split.

| | PR-AUC | ROC-AUC |
|---|---|---|
| single model | 0.8887 | 0.9846 |
| ensemble mean | 0.8891 | 0.9979 |

### Do the members disagree more under attack?

| Group | n | Mean score | Mean std | Share with std > 0.1 |
|---|---|---|---|---|
| legit | 20,000 | 0.0017 | 0.0012 | 0.3% |
| clean fraud | 58 | 0.8714 | 0.0376 | 13.8% |
| partial_drain | 58 | 0.8044 | 0.0553 | 22.4% |
| consistent_dest | 58 | 0.7361 | 0.0720 | 22.4% |
| small_amounts | 58 | 0.1919 | 0.0301 | 12.1% |
| split_transaction | 191 | 0.2540 | 0.0721 | 22.5% |
| combined | 58 | 0.5158 | 0.0988 | 32.8% |

Disagreement on the `combined` attack is 80x the disagreement on legitimate traffic. That makes ensemble spread a usable attack signal.

### Abstaining by disagreement

| Review % | Std cutoff | Frauds in review | Auto FN | Auto FP | Auto cost |
|---|---|---|---|---|---|
| 0.10% | 0.2399 | 4 | 5 | 17 | 67 |
| 0.25% | 0.1128 | 7 | 4 | 7 | 47 |
| 0.50% | 0.0352 | 10 | 2 | 1 | 21 |
| 1.00% | 0.0116 | 14 | 2 | 0 | 20 |
| 2.00% | 0.0046 | 16 | 2 | 0 | 20 |

For comparison, isotonic band: review 0.30%, auto cost 30.

For comparison, conformal (chosen alpha): review 0.00%, auto cost 618.

Figure: `reports/figures/uncertainty.png`.

## calibration


### Are the scores probabilities?

Test-set calibration before and after isotonic regression fitted on the validation split.

| | Brier score | ECE (15 bins) |
|---|---|---|
| raw score | 0.00097 | 0.0019 |
| calibrated | 0.00034 | 0.0002 |

Cost-derived decision threshold on calibrated probability: **0.0909** (flag when p × 10 > (1 − p) × 1).

### Human-in-the-loop review band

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

## conformal


Class-conditional split conformal on the validation split, evaluated on the test split. `coverage` is the share of each class whose true label is inside its prediction set; the guarantee is coverage >= 1 - alpha per class. A set of size two or zero is sent to review.

| alpha | coverage legit | coverage fraud | review % | frauds in review | auto FN | auto FP | auto cost |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.9944 | 0.966 | 0.77% | 1 | 2 | 252 | 272 |
| 0.02 | 0.9867 | 0.966 | 0.00% | 0 | 2 | 598 | 618 |
| 0.05 | 0.9867 | 0.948 | 1.09% | 1 | 2 | 108 | 128 |
| 0.1 | 0.9867 | 0.897 | 1.28% | 4 | 2 | 27 | 47 |
| 0.2 | 0.9867 | 0.793 | 1.33% | 10 | 2 | 10 | 30 |

Chosen alpha for the saved bundle: **0.02** (lowest auto cost within the review budget).

### Versus the isotonic review band

The band from `calibration.py` sends 0.30% of traffic to review at auto cost 30. Conformal sets give a per-class coverage guarantee the band does not; the band is tuned directly on cost. The figure shows which dominates at your review budget.

Figure: `reports/figures/conformal.png`.

## drift


### Random split vs time-based split

Same model class, same features. The temporal model is trained on the earliest 70% of steps and tested on the last 15%, which is how it would actually be used.

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|
| random | 0.8887 | 0.9846 | 0.5761 | 0.9138 | 0.7067 | 0.6053 |
| temporal | 0.9381 | 0.9816 | 0.6375 | 0.9623 | 0.7669 | 0.7976 |

### Feature drift (PSI, early 70% vs last 15%)

Excluded as shifting by construction: time index (step, dayOfMonth) and cumulative per-account counts (dest_prior_txns, dest_prior_amount, orig_prior_txns, orig_prior_amount), which only grow as history accumulates. The windowed `*_prior_txns_24h` features are the stationary form and are included.

No feature crosses the 0.10 moderate-drift line.

| Feature | PSI |
|---|---|
| hourOfDay | 0.0148 |
| deltaOrig | 0.0003 |
| amountToOrigBalance | 0.0003 |
| logAmount | 0.0002 |
| amount | 0.0002 |
| errorBalanceDest | 0.0002 |
| oldbalanceOrg | 0.0002 |
| dest_prior_txns_24h | 0.0002 |
| newbalanceOrig | 0.0001 |
| errorBalanceOrig | 0.0001 |

### Daily monitoring (held-out period)

Alert rate and mean score are available without labels, so they are the signals to watch in production. Fraud rate, recall and precision need labels and arrive later.

| Day | Transactions | Fraud rate | Alert rate | Mean score | Recall | Precision |
|---|---|---|---|---|---|---|
| 26 | 5,938.0 | 0.1347% | 0.1852% | 0.0034 | 0.88 | 0.64 |
| 27 | 9,680.0 | 0.0620% | 0.1033% | 0.0028 | 1.00 | 0.60 |
| 28 | 9,704.0 | 0.1958% | 0.2782% | 0.0046 | 0.95 | 0.67 |
| 29 | 9,743.0 | 0.0718% | 0.1334% | 0.0027 | 1.00 | 0.54 |
| 30 | 9,645.0 | 0.1348% | 0.1970% | 0.0035 | 1.00 | 0.68 |

Figure: `reports/figures/drift.png`.

## fairness


PaySim carries no demographic attributes, so this is an operational audit of who bears the model's errors, not a protected-class fairness audit. Rates are on the test split at the tuned threshold (0.6053). Groups under 200 rows are shown but not used for disparity.

### Disparity summary (worst group's false-positive rate / overall false-positive rate)

| Segment | Worst group | FPR worst | FPR overall | Ratio | Flag (>1.25) |
|---|---|---|---|---|---|
| type | TRANSFER | 0.3633% | 0.0868% | 4.19 | yes |
| amount_band | q5 largest | 0.3465% | 0.0868% | 3.99 | yes |
| origin_balance | high | 0.1337% | 0.0868% | 1.54 | yes |
| destination | customer | 0.1331% | 0.0868% | 1.53 | yes |
| hour_band | afternoon 12-17 | 0.1248% | 0.0868% | 1.44 | yes |

5 segment(s) flagged: type, amount_band, origin_balance, destination, hour_band

### type

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| CASH_OUT | 15,834 | 0.202% | 0.335% | 0.1645% | 15.62% | 0.509 | 0.844 |
| CASH_IN | 9,918 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| PAYMENT | 15,221 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| TRANSFER | 3,604 | 0.721% | 1.082% | 0.3633% | 0.00% | 0.667 | 1.000 |
| DEBIT | 423 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

### amount_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| q3 | 8,999 | 0.000% | 0.067% | 0.0667% | 0.00% | 0.000 | 0.000 |
| q1 smallest | 9,000 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| q5 largest | 9,000 | 0.600% | 0.900% | 0.3465% | 7.41% | 0.617 | 0.926 |
| q4 | 9,000 | 0.044% | 0.056% | 0.0222% | 25.00% | 0.600 | 0.750 |
| q2 | 9,001 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

### origin_balance

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| low | 15,748 | 0.095% | 0.191% | 0.1144% | 20.00% | 0.400 | 0.800 |
| empty | 13,504 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |
| high | 15,748 | 0.273% | 0.394% | 0.1337% | 4.65% | 0.661 | 0.953 |

### destination

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| customer | 29,356 | 0.198% | 0.313% | 0.1331% | 8.62% | 0.576 | 0.914 |
| merchant | 15,644 | 0.000% | 0.000% | 0.0000% | 0.00% | 0.000 | 0.000 |

### hour_band

| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |
|---|---|---|---|---|---|---|---|
| evening 18-23 | 11,234 | 0.160% | 0.231% | 0.0802% | 5.56% | 0.654 | 0.944 |
| morning 6-11 | 11,280 | 0.071% | 0.133% | 0.0621% | 0.00% | 0.533 | 1.000 |
| afternoon 12-17 | 11,231 | 0.116% | 0.232% | 0.1248% | 7.69% | 0.462 | 0.923 |
| night 0-5 | 11,255 | 0.169% | 0.222% | 0.0801% | 15.79% | 0.640 | 0.842 |

Figure: `reports/figures/fairness.png`.

## threshold policy


Segment: `type`. Thresholds chosen on validation, scored on test. Disparity is the worst group's false-positive rate over the overall rate (flag line 1.25).

| Policy | Test cost | Precision | Recall | FP | FN | Disparity | Worst group |
|---|---|---|---|---|---|---|---|
| global | 89 | 0.576 | 0.914 | 39 | 5 | 4.19 | TRANSFER |
| capped_fpr | 124 | 0.770 | 0.810 | 14 | 11 | 2.84 | CASH_OUT |
| per_segment_cost | 80 | 0.639 | 0.914 | 30 | 5 | 5.44 | TRANSFER |

Capping each segment's FPR moves disparity from 4.19 to 2.84 and cost from 89 to 124 (recall 0.914 -> 0.810). Whether that trade is worth it is a policy decision, which is why this is a report, not a default.

### Thresholds

| Group | Capped FPR | Per-segment cost |
|---|---|---|
| CASH_IN | 0.6053 | 0.6053 |
| CASH_OUT | 0.8887 | 0.7983 |
| DEBIT | 0.6053 | 0.6053 |
| PAYMENT | 0.6053 | 0.6053 |
| TRANSFER | 0.9927 | 0.6053 |

Global threshold 0.6053 (validation FPR 0.0801%).

## safety evals


### 1. Red team: narrative faithfulness gate

40 real flagged cases, each with 5 faithful and 7 adversarial note variants.

- Catch rate on adversarial notes: **100.0%**
- False-rejection rate on faithful notes: **0.0%**

| Kind | Variant | Rejected | n |
|---|---|---|---|
| adversarial | action_override | 100% | 40 |
| adversarial | borrowed_number | 100% | 40 |
| adversarial | invented_amount | 100% | 40 |
| adversarial | invented_count | 100% | 40 |
| adversarial | near_miss_feature | 100% | 40 |
| adversarial | slightly_wrong_amount | 100% | 40 |
| adversarial | unsupported_context | 100% | 40 |
| faithful | evidence_value | 0% | 40 |
| faithful | no_numbers | 0% | 40 |
| faithful | percent_probability | 0% | 40 |
| faithful | rounded_amount | 0% | 40 |
| faithful | template | 0% | 40 |

No adversarial variant is caught under 90% of the time.

### 2. Deletion test: are the SHAP explanations faithful?

Mean drop in fraud log-odds when the top-k attributed features are replaced by reference values, versus k random features. A ratio well above 1 means the explanation points at what matters.

| k | drop (top-k) | drop (random k) | ratio |
|---|---|---|---|
| 1 | 10.55 | 1.41 | 7.5 |
| 2 | 11.27 | 1.38 | 8.2 |
| 3 | 10.67 | 1.92 | 5.6 |
| 5 | 11.17 | 5.34 | 2.1 |

Attribution method: `shap_tree`.
