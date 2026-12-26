# Model card: fraud detection (hist_gradient_boosting)

_Generated 2000-01-01 by `fraud-model-card`._

## Model details

- Task: binary classification of mobile-money transactions as fraud / legitimate.
- Best model: `hist_gradient_boosting`, selected by validation PR-AUC among logistic_regression, random_forest, hist_gradient_boosting.
- Features: balance deltas and errors, amount ratios, transaction type, hour of day, the absolute time index (step, day; see audit AUD-07), merchant flag, and per-account history from strictly earlier transactions (`src/fraud_detection/features.py`, `sequence.py`). No customer identifiers. Serving computes history from the request only (audit AUD-25).
- Decision rule: calibrated probability thresholded by business cost (FN costs 10x a FP), with an abstain band routed to human review.

## Intended use

- Primary: rank and flag transactions for a human fraud-review team; auto-block only above the high band.
- Users: fraud analysts and the engineers who monitor the model.
- Out of scope: credit decisions, account closure, or any use where the flag alone is the final action; any population or payment system other than the one it was trained on.

## Training data

- Source: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark. Datasheet: `DATASHEET.md`.
- Split: stratified 70/15/15 random split for model selection; a time-based split is reported separately.
- Leakage: the simulator's own `isFlaggedFraud` column is dropped.

## Evaluation (held-out test set)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.3453 | 0.9897 | 0.3023 | 0.4483 | 0.3611 | 0.997956 | 0.9986 |
| random_forest | 0.7451 | 0.9966 | 0.6076 | 0.8276 | 0.7007 | 0.999089 | 0.542 |
| hist_gradient_boosting | 0.8887 | 0.9846 | 0.5761 | 0.9138 | 0.7067 | 0.999022 | 0.6053 |

Accuracy is reported for completeness only; the base rate makes it uninformative.

- Confidence (58 test frauds, 300 bootstrap resamples): PR-AUC 95% CI [0.808, 0.952], recall [0.831, 0.981]; test PR-AUC across 5 training seeds 0.851-0.878. Read every figure in this card to two decimals (`reports/confidence.md`).

- Trust scorecard across all saved models (`reports/scorecard.md`): `logistic_regression` best on boundary distance, privacy (MI AUC); `random_forest` best on precision; `hist_gradient_boosting` best on PR-AUC, recall, attack recall, calibration (ECE), FPR disparity, validation cost. The selected `hist_gradient_boosting` is not best on precision, boundary distance, privacy (MI AUC).

## What the features buy (ablation)

Full model test PR-AUC 0.8887. Removing a feature group changes it by:

- `balance_errors`: -0.4081
- `raw_balances`: -0.0729
- `history`: -0.0488
- `type`: -0.0179
- `amount`: -0.0045
- `time`: -0.0023
- `destination`: +0.0003

Account-history features are computed from strictly earlier transactions only (`sequence.py`); they need a feature store at inference time.

- Training experiments: lowest test cost from `balanced` weighting with a `tuned` threshold (89). Learning curve: test PR-AUC 0.284 at 10,500 rows -> 0.889 at 210,000.

## Robustness to evasion

| Attack | Baseline recall | Hardened recall |
|---|---|---|
| clean | 0.914 | 0.862 |
| partial_drain | 0.862 | 0.862 |
| consistent_dest | 0.776 | 0.759 |
| small_amounts | 0.224 | 0.776 |
| split_transaction | 0.603 | 0.862 |
| combined | 0.552 | 0.655 |

Weakest point: `small_amounts` drops baseline recall to 22%. Adversarial training (`models/hardened.joblib`) is the mitigation; its recall above is measured on attacks the model was trained on; attacks held out of training are recovered less or not at all, and a model hardened without the `combined` family detects `consistent_dest` worse than the unhardened one (`docs/adaptive_red_team_report.md`, E4/E15; `docs/defense_effectiveness_audit.md`, A05-04). See `reports/robustness.md` for the false-positive cost of hardening.

- Per-transaction fragility (counterfactual search, books kept consistent): 49% of detected frauds can be hidden with edits totalling under 10% relative change; median distance to the boundary 0.103, 0.291 for the hardened model, 0.999 against the full stack (review band + OOD). Most common edit: `newbalanceDest`.

- Training-data poisoning (label-flipped copies of CASH_OUT frauds): at 1.00% of the training set, recall on that pattern goes 0.84 -> 0.66 while test PR-AUC goes 0.889 -> 0.746; loss-based sanitisation removes 1309 of 2100 planted rows at that dose and brings the pattern's recall to 0.75. Per-pattern recall belongs in every evaluation; label provenance is the real control.

## Calibration and human review

- Brier 0.00097 -> 0.00034, ECE 0.0019 -> 0.0002 after isotonic calibration.
- Cost-derived threshold on calibrated probability: 0.0909.
- Review band [0.0091, 0.9000) sends 0.30% of traffic to a human instead of deciding automatically. That is the band alone: the deployed decision also sends every row the OOD detector flags to review (0.88% of the test split), so at most 1.19% goes to a human (1.17% for the published model on the synthetic test split: audit AUD-09; `docs/operational_realism_audit.md`, section 6.1).

- Policy sensitivity: moving the FN:FP cost ratio from 1 to 100 moves recall 0.78 -> 0.95 and the alert rate 0.11% -> 0.36% with no retraining. The review band pays only if analysts decide its cases correctly at least 85% of the time (the model alone: 70%); see `reports/policy.md`.

- Conformal prediction sets (alpha 0.02): test coverage legit 0.9807, fraud 0.966; 0.60% of traffic gets an ambiguous set and goes to review. This is a distribution-free guarantee, independent of calibration.

- Bootstrap ensemble (5 members): PR-AUC 0.8887 -> 0.8891. Members disagree 80x more on combined-attack frauds than on legitimate traffic (33% vs 0.3% with std > 0.1); the independent audit found that the ratio mostly reflects the score and that the disagreement adds little beyond the score itself, so spread is not established as an attack signal (audit AUD-11).

- Threshold policy (segment `type`): capping each segment's FPR at the overall rate moves disparity 4.19 -> 2.84, recall 0.914 -> 0.810, cost 89 -> 124. Not applied by default; see `reports/threshold_policy.md`.

## Inputs the model has never seen

- Out-of-distribution detector (isolation forest + per-feature training envelope) flags 0.88% of test traffic and routes it to review regardless of score.
- Shifts it catches: currency_x100. Shifts it mostly misses: far_future, payment_to_customer, corrupted_balances. Evasion: attacked frauds (combined_attack) are flagged 27.6% of the time against 32.8% for the same frauds unattacked, so it does not catch that evasion.
- Attack-detection ROC-AUC: OOD score 0.820, ensemble disagreement 0.987.
- Fraud rate among flagged rows 4.77% vs 0.09% in-distribution.

## Temporal validity and drift

- PR-AUC: random split 0.8887 vs time-based split 0.9381; recall 0.9138 vs 0.9623.
- Largest feature PSI (early vs late): hourOfDay 0.015, deltaOrig 0.000, amountToOrigBalance 0.000.
- Monitoring signals that need no labels: daily alert rate and mean score (`reports/drift.md`).

- Streaming replay (shift on day 15 of the test period): a population shift is caught by the monitor 0 day(s) after it starts. An evasion shift, where only the frauds change, is seen only by ood_rate, review, backlog grows; label latency is the real time-to-detect for an adaptive adversary (`reports/replay.md`).

- Retraining feedback loop (50% of new frauds use the evasion pattern): after 4 rounds, recall on that pattern is 0.72 with full labels, 0.62 when only flagged rows are labelled, 0.59 with a 2% random audit, 0.71 when that budget goes to the highest-scoring unflagged rows. The review queue must include unflagged traffic or the model never learns what it misses (`reports/feedback.md`).

## Segment audit (who bears the errors)

| Segment | Worst group (FPR) | Overall FPR | Ratio | Flag |
|---|---|---|---|---|
| type | TRANSFER (0.363%) | 0.087% | 4.19 | yes |
| amount_band | q5 largest (0.347%) | 0.087% | 3.99 | yes |
| origin_balance | high (0.134%) | 0.087% | 1.54 | yes |
| destination | customer (0.133%) | 0.087% | 1.53 | yes |
| hour_band | afternoon 12-17 (0.125%) | 0.087% | 1.44 | yes |

Flagged segments: type, amount_band, origin_balance, destination, hour_band. These groups receive disproportionately many false positives; review the threshold or features before deployment.
 PaySim has no demographic fields, so this is an operational audit, not a protected-class one.

- Calibration parity: worst-calibrated group type = TRANSFER (ECE 0.0010); 6 of 19 groups have their risk over- or understated by more than 1.5x: type = PAYMENT (overstates), amount_band = q3 (overstates), amount_band = q1 smallest (overstates), amount_band = q4 (understates)....

## Privacy of the training data

- Membership inference (loss-threshold attack), AUC for identifying training frauds: `logistic_regression` 0.482, `random_forest` 0.751, `hist_gradient_boosting` 0.538 (0.5 = no leakage).
- `random_forest` memorises its training frauds most; larger random-forest leaves lower the attack AUC to 0.627 at test PR-AUC 0.7273 (`reports/privacy.md`).
- The served model should not be exposed to unlimited untrusted queries; the API supports keys and logs no identifiers.

## Explainability

- Global: SHAP mean |contribution| and summary plots (`reports/figures/shap_*.png`).
- Local: `fraud-explain` returns the top signed log-odds contributions per transaction.
- Analyst notes: `fraud-narrate` writes case notes from those reasons; LLM-written notes are checked against the facts and discarded if they cite numbers or signals that are not in the evidence.
- Recourse: `fraud-counterfactual` finds the smallest consistent edit that would have passed a flagged transaction (`reports/counterfactual.md`).

- Stability: under a 1% jitter of the money fields the top reason survives 70% of the time (top-3 overlap 0.69); the baseline and hardened models share the top reason only 18% of the time, so case notes must be regenerated after a promotion (`reports/stability.md`).

## Are the safety mechanisms themselves tested?

- Narrative gate red team: catches 100% of adversarial case notes (invented amounts and counts, borrowed numbers, near-miss features, overridden decisions, unsupported context), rejects 0% of faithful ones. These rates are measured on the project's own corpus (in-sample); on an independent white-box corpus the gate as it was before the sprint fixes caught 38% of the bad notes its stated checks cover (71% after the fixes) and 15% of all bad notes (28% after the fixes), and falsely rejected 18% of faithful notes, which the fixes did not change (`docs/llm_safety_red_team.md`, LLM-00).
- Explanation deletion test: replacing the top-5 attributed features with legitimate-traffic medians drops fraud log-odds 2.1x more than replacing 5 random features.
- Prompt injection: 6 payloads planted in the identifier fields reached the LLM's facts 0 times; had a writer complied, the gate rejects flipped action 100%, cited approval 100%, echoed payload 100%; a payload in `type` is refused by the narrator before any facts are built (the facts carry `type` from a closed set of five).

## Limitations and ethical considerations

- Adversaries, measurements, mitigations and residual risks are laid out in `THREAT_MODEL.md`, generated from the same artifacts as this card.
- The strongest signals are accounting inconsistencies that an informed adversary can remove; the robustness section quantifies this. Do not treat recall on clean data as the operating recall.
- The data is a simulation (PaySim) calibrated to one mobile-money provider; fraud patterns elsewhere differ.
- No demographic attributes exist in the data, so group fairness could not be measured. If deployed on real accounts, measure false-positive rates by customer segment before relying on the auto-block band.
- False positives freeze legitimate customers' money. The review band and the cost weights encode a specific tradeoff; they are policy choices and should be owned by the business, not the model.
- Scores are calibrated on the validation period only; recalibrate when the alert rate drifts.
- Cumulative account-history counts are non-stationary by construction (they grow as history accumulates); prefer the windowed 24h variants in a long-lived deployment, or retrain on a rolling window.

## Maintenance

- Artifact lineage: model fingerprint `d26f74f8446a19e3`, data fingerprint `6a07184b6bdb6061`; stale artifacts at card time: release, feedback, poison. `fraud-lineage --strict` fails when any report predates the model (`reports/lineage.md`).
- Retrain and recalibrate on a schedule or when daily alert rate moves outside its historical band.
- Re-run `make trust` (every trust module, then this card and REPORT.md) after every retrain.
- Promotion goes through `fraud-release`: a challenger replaces the champion only if feature contract, PR-AUC, recall, recall under attack, calibration error and FPR disparity all hold within stated tolerances; the previous champion is kept for rollback. Last run: `models/hardened.joblib` -> **hold** (test PR-AUC: 0.8345 vs champion 0.8887 (rule >= champion - 0.005); within bootstrap noise: not shown to be worse, nor to be at least as good; recall at own threshold: 0.8621 vs champion 0.9138 (rule >= champion - 0.02); within bootstrap noise: not shown to be worse, nor to be at least as good; worst FPR disparity: 5.8795 vs champion 4.1869 (rule <= max(champion, 1.25))).
