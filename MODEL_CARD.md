# Model card: fraud detection (hist_gradient_boosting)

_Generated 2026-11-21 by `fraud-model-card`._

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
| logistic_regression | 0.1098 | 0.9886 | 0.1234 | 0.3276 | 0.1792 | 0.996133 | 0.9981 |
| random_forest | 0.6992 | 0.9982 | 0.5949 | 0.8103 | 0.6861 | 0.999044 | 0.5087 |
| hist_gradient_boosting | 0.8054 | 0.9821 | 0.5269 | 0.8448 | 0.649 | 0.998822 | 0.0388 |

Accuracy is reported for completeness only; the base rate makes it uninformative.

## Robustness to evasion

| Attack | Baseline recall | Hardened recall |
|---|---|---|
| clean | 0.845 | 0.948 |
| partial_drain | 0.741 | 0.931 |
| consistent_dest | 0.655 | 0.828 |
| small_amounts | 0.241 | 0.776 |
| split_transaction | 0.500 | 0.862 |
| combined | 0.207 | 0.586 |

Weakest point: `combined` drops baseline recall to 21%. Adversarial training (`models/hardened.joblib`) is the mitigation; see `reports/robustness.md` for its false-positive cost.

## Calibration and human review

- Brier 0.00065 -> 0.00050, ECE 0.0006 -> 0.0002 after isotonic calibration.
- Cost-derived threshold on calibrated probability: 0.0909.
- Review band [0.0909, 0.9000) sends 0.15% of traffic to a human instead of deciding automatically.

- Conformal prediction sets (alpha 0.01): test coverage legit 0.9923, fraud 0.966; 0.38% of traffic gets an ambiguous set and goes to review. This is a distribution-free guarantee, independent of calibration.

## Temporal validity and drift

- PR-AUC: random split 0.8054 vs time-based split 0.8405; recall 0.8448 vs 0.8971.
- Largest feature PSI (early vs late): hourOfDay 0.013, errorBalanceOrig 0.000, deltaDest 0.000.
- Monitoring signals that need no labels: daily alert rate and mean score (`reports/drift.md`).

## Segment audit (who bears the errors)

| Segment | Worst group (FPR) | Overall FPR | Ratio | Flag |
|---|---|---|---|---|
| type | TRANSFER (0.307%) | 0.098% | 3.14 | yes |
| amount_band | q5 largest (0.380%) | 0.098% | 3.88 | yes |
| origin_balance | low (0.153%) | 0.098% | 1.56 | yes |
| destination | customer (0.150%) | 0.098% | 1.53 | yes |
| hour_band | afternoon 12-17 (0.116%) | 0.098% | 1.18 | no |

Flagged segments: type, amount_band, origin_balance, destination. These groups receive disproportionately many false positives; review the threshold or features before deployment.
 PaySim has no demographic fields, so this is an operational audit, not a protected-class one.

## Explainability

- Global: SHAP mean |contribution| and summary plots (`reports/figures/shap_*.png`).
- Local: `fraud-explain` returns the top signed log-odds contributions per transaction.
- Analyst notes: `fraud-narrate` writes case notes from those reasons; LLM-written notes are checked against the facts and discarded if they cite numbers or signals that are not in the evidence.

## Are the safety mechanisms themselves tested?

- Narrative gate red team: catches 100% of adversarial case notes (invented amounts and counts, borrowed numbers, near-miss features, overridden decisions, unsupported context), rejects 0% of faithful ones.
- Explanation deletion test: replacing the top-5 attributed features with legitimate-traffic medians drops fraud log-odds 1.4x more than replacing 5 random features.

## Limitations and ethical considerations

- The strongest signals are accounting inconsistencies that an informed adversary can remove; the robustness section quantifies this. Do not treat recall on clean data as the operating recall.
- The data is a simulation (PaySim) calibrated to one mobile-money provider; fraud patterns elsewhere differ.
- No demographic attributes exist in the data, so group fairness could not be measured. If deployed on real accounts, measure false-positive rates by customer segment before relying on the auto-block band.
- False positives freeze legitimate customers' money. The review band and the cost weights encode a specific tradeoff; they are policy choices and should be owned by the business, not the model.
- Scores are calibrated on the validation period only; recalibrate when the alert rate drifts.

## Maintenance

- Retrain and recalibrate on a schedule or when daily alert rate moves outside its historical band.
- Re-run `make trust` (attack, calibrate, drift, explain) after every retrain and regenerate this card.
