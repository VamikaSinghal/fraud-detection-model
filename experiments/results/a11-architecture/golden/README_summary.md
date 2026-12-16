**Model.** `hist_gradient_boosting` wins on validation PR-AUC; on the test split it reaches PR-AUC 0.8887, precision 0.5761 and recall 0.9138 at a cost-tuned threshold of 0.6053.
**Confidence.** With 58 test frauds the PR-AUC 95% interval is [0.81, 0.95] and recall's is [0.83, 0.98]. These intervals are for this model on this split, not a noise band for comparing two models: a difference between two models should be judged by the paired bootstrap of that difference on the same test rows (`confidence.paired_bootstrap`), whose spread depends on the pair (`docs/statistical_reliability_audit.md`, STAT-04).
**Scorecard.** Across 3 models no single one dominates; `hist_gradient_boosting` is best on 6 of 9 axes and loses on precision, boundary distance, privacy (MI AUC).
**Tuning.** Hyperparameters come from a seeded random search on the validation split (`reports/tuning.md`).
**Features.** Most load-bearing group: `balance_errors` (-0.408 PR-AUC when removed); account-history features are computed from strictly earlier transactions only.
**Training.** Lowest test cost from `balanced` weighting with a `tuned` threshold (89).
**Evasion.** `small_amounts` cuts recall from 91% to 22%; adversarial training recovers it to 78% on attacks the model was trained on; attacks held out of training are recovered less or not at all, and holding out the `combined` family makes `consistent_dest` detection worse than no hardening (`docs/adaptive_red_team_report.md`, E4/E15; `docs/defense_effectiveness_audit.md`, A05-04).
**Fragility.** 49% of detected frauds can be hidden with consistent edits under 10% relative change (median distance 0.103 -> 0.291 after hardening).
**Uncertainty.** A 5-member bootstrap ensemble disagrees 80x more on combined-attack frauds than on legitimate traffic (PR-AUC 0.889 as an ensemble).
**Novelty.** The OOD detector flags 0.88% of test traffic for review; it catches currency_x100 and misses far_future, payment_to_customer, corrupted_balances; attacked frauds (combined_attack) are flagged 27.6% of the time against 32.8% for the same frauds unattacked, so it does not catch that evasion.
**Calibration.** ECE 0.0019 -> 0.0002; a review band of [0.009, 0.900) sends 0.30% of traffic to a human.
**Policy.** The review band pays only if analysts beat 85% accuracy on its cases (the model alone: 70%); the FN:FP ratio moves recall and alert rate without retraining (`reports/policy.md`).
**Conformal.** At alpha 0.02, class coverage legit 0.981 / fraud 0.966 with 0.60% ambiguous sets.
**Poisoning.** 1.00% label-flipped CASH_OUT rows take that pattern's recall 0.84 -> 0.66 while PR-AUC moves 0.889 -> 0.746.
**Time to detect.** Population shift: monitor lag 0 days. Evasion shift: only ood_rate, review, backlog grows react.
**Feedback loop.** Recall on the new fraud pattern after 4 retrains: 0.72 with full labels vs 0.62 labelling only what the model flags; a targeted audit of unflagged near-misses gets 0.71.
**Time.** Temporal-split PR-AUC 0.9381 vs random-split 0.8887; largest feature PSI 0.015.
**Segments.** 5 of 5 segments exceed the 1.25x false-positive disparity line: type, amount_band, origin_balance, destination, hour_band. PaySim has no demographics; this is an operational audit.
**Thresholds.** Capping per-segment FPR moves disparity 4.19 -> 2.84 at cost 89 -> 124; not applied by default.
**Privacy.** Membership inference identifies training frauds with AUC 0.751 for `random_forest` (0.5 = none); the served `hist_gradient_boosting` scores 0.538.
**Release gate.** `models/hardened.joblib` vs champion: **hold** (test PR-AUC: 0.8345 vs champion 0.8887; recall at own threshold: 0.8621 vs champion 0.9138; worst FPR disparity: 5.8795 vs champion 4.1869).
**Explanations.** Top reason survives a 1% jitter 70% of the time; baseline and hardened models agree on it 18% of the time.
**Lineage.** Model fingerprint `d26f74f8446a19e3`; stale at report time: release, feedback, poison.
**Safety mechanisms.** The narrative faithfulness gate catches 100% of fabricated case notes and rejects 0% of faithful ones, measured on the project's own corpus (in-sample); on an independent white-box corpus the gate as it was before the sprint fixes caught 38% of the bad notes its stated checks cover (71% after the fixes) and 15% of all bad notes, and falsely rejected 18% of faithful notes, which the fixes did not change (`docs/llm_safety_red_team.md`, LLM-00); the explanation deletion test gives a top-5 vs random ratio of 2.1; 0 of 6 payloads in the identifier fields reach the facts; a payload in `type` is refused by the narrator.