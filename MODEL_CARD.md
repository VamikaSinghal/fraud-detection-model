# Model card: fraud detection (hist_gradient_boosting)

_Generated 2026-11-22 by `fraud-model-card`._

## Model details

- Task: binary classification of mobile-money transactions as fraud / legitimate.
- Best model: `hist_gradient_boosting`, selected by validation PR-AUC among logistic_regression, random_forest, hist_gradient_boosting.
- Features: balance deltas and errors, amount ratios, transaction type, hour of day, merchant flag (`src/fraud_detection/features.py`). No customer identifiers.
- Decision rule: calibrated probability thresholded by business cost (FN costs 10x a FP), with an abstain band routed to human review.

## Intended use

- Primary: rank and flag transactions for a human fraud-review team; auto-block only above the high band.
- Users: fraud analysts and the engineers who monitor the model.
- Out of scope: credit decisions, account closure, or any use where the flag alone is the final action; any population or payment system other than the one it was trained on.

## Training data

- Source: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark.
- Split: stratified 70/15/15 random split for model selection; a time-based split is reported separately.
- Leakage: the simulator's own `isFlaggedFraud` column is dropped.

## Evaluation (held-out test set)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.3453 | 0.9897 | 0.3023 | 0.4483 | 0.3611 | 0.997956 | 0.9986 |
| random_forest | 0.7451 | 0.9966 | 0.6076 | 0.8276 | 0.7007 | 0.999089 | 0.542 |
| hist_gradient_boosting | 0.8547 | 0.9985 | 0.7385 | 0.8276 | 0.7805 | 0.9994 | 0.2471 |

Accuracy is reported for completeness only; the base rate makes it uninformative.

## What the features buy (ablation)

Full model test PR-AUC 0.8547. Removing a feature group changes it by:

- `balance_errors`: -0.3850
- `history`: -0.0770
- `raw_balances`: -0.0280
- `destination`: -0.0204
- `type`: -0.0110
- `amount`: -0.0052
- `time`: +0.0034

Account-history features are computed from strictly earlier transactions only (`sequence.py`); they need a feature store at inference time.

- Training experiments: lowest test cost from `cost` weighting with a `tuned` threshold (99). Learning curve: test PR-AUC 0.334 at 10,500 rows -> 0.855 at 210,000.

## Robustness to evasion

| Attack | Baseline recall | Hardened recall |
|---|---|---|
| clean | 0.828 | 0.828 |
| partial_drain | 0.741 | 0.810 |
| consistent_dest | 0.724 | 0.707 |
| small_amounts | 0.155 | 0.741 |
| split_transaction | 0.517 | 0.793 |
| combined | 0.500 | 0.603 |

Weakest point: `small_amounts` drops baseline recall to 16%. Adversarial training (`models/hardened.joblib`) is the mitigation; see `reports/robustness.md` for its false-positive cost.

## Calibration and human review

- Brier 0.00048 -> 0.00037, ECE 0.0004 -> 0.0003 after isotonic calibration.
- Cost-derived threshold on calibrated probability: 0.0909.
- Review band [0.0227, 0.9000) sends 0.33% of traffic to a human instead of deciding automatically.

- Conformal prediction sets (alpha 0.05): test coverage legit 0.9909, fraud 0.879; 0.51% of traffic gets an ambiguous set and goes to review. This is a distribution-free guarantee, independent of calibration.

- Bootstrap ensemble (5 members): PR-AUC 0.8547 -> 0.8716. Members disagree 250x more on combined-attack frauds than on legitimate traffic (55% vs 0.1% with std > 0.1), so disagreement doubles as an evasion signal.

- Threshold policy (segment `type`): capping each segment's FPR at the overall rate moves disparity 2.96 -> 2.84, recall 0.828 -> 0.793, cost 117 -> 129. Not applied by default; see `reports/threshold_policy.md`.

## Temporal validity and drift

- PR-AUC: random split 0.8547 vs time-based split 0.9067; recall 0.8276 vs 0.9057.
- Largest feature PSI (early vs late): dest_prior_txns 1.614, dest_prior_amount 0.837, hourOfDay 0.015.
- Monitoring signals that need no labels: daily alert rate and mean score (`reports/drift.md`).

## Segment audit (who bears the errors)

| Segment | Worst group (FPR) | Overall FPR | Ratio | Flag |
|---|---|---|---|---|
| type | TRANSFER (0.112%) | 0.038% | 2.96 | yes |
| amount_band | q5 largest (0.134%) | 0.038% | 3.55 | yes |
| origin_balance | low (0.064%) | 0.038% | 1.68 | yes |
| destination | customer (0.058%) | 0.038% | 1.53 | yes |
| hour_band | afternoon 12-17 (0.062%) | 0.038% | 1.65 | yes |

Flagged segments: type, amount_band, origin_balance, destination, hour_band. These groups receive disproportionately many false positives; review the threshold or features before deployment.
 PaySim has no demographic fields, so this is an operational audit, not a protected-class one.

## Explainability

- Global: SHAP mean |contribution| and summary plots (`reports/figures/shap_*.png`).
- Local: `fraud-explain` returns the top signed log-odds contributions per transaction.
- Analyst notes: `fraud-narrate` writes case notes from those reasons; LLM-written notes are checked against the facts and discarded if they cite numbers or signals that are not in the evidence.

## Are the safety mechanisms themselves tested?

- Narrative gate red team: catches 100% of adversarial case notes (invented amounts and counts, borrowed numbers, near-miss features, overridden decisions, unsupported context), rejects 0% of faithful ones.
- Explanation deletion test: replacing the top-5 attributed features with legitimate-traffic medians drops fraud log-odds 1.9x more than replacing 5 random features.

## Limitations and ethical considerations

- The strongest signals are accounting inconsistencies that an informed adversary can remove; the robustness section quantifies this. Do not treat recall on clean data as the operating recall.
- The data is a simulation (PaySim) calibrated to one mobile-money provider; fraud patterns elsewhere differ.
- No demographic attributes exist in the data, so group fairness could not be measured. If deployed on real accounts, measure false-positive rates by customer segment before relying on the auto-block band.
- False positives freeze legitimate customers' money. The review band and the cost weights encode a specific tradeoff; they are policy choices and should be owned by the business, not the model.
- Scores are calibrated on the validation period only; recalibrate when the alert rate drifts.

## Maintenance

- Retrain and recalibrate on a schedule or when daily alert rate moves outside its historical band.
- Re-run `make trust` (attack, calibrate, drift, explain) after every retrain and regenerate this card.
