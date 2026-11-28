# Proposed methodology changes

The independent audit fixed only clear bugs that could be corrected without changing how experiments are designed.
Everything here changes methodology, so each item is a proposal with its rationale, the change, how to tell it
worked, and what it could overturn. Items are in the order I would do them. Finding IDs refer to
[`audit_findings.json`](audit_findings.json).

## Phase 1. Measure the system that is actually deployed (days)

**1. Headline metrics for the deployed decision (AUD-09, AUD-26).**
Change `evaluate.py`, the model card and REPORT.md to lead with the three-way decision's confusion by class: blocked,
reviewed and allowed frauds; blocked, reviewed and allowed legitimate rows; total review load. Keep the raw-threshold
metrics as a secondary, clearly labelled model-level table. Choose the review band and the OOD cutoff jointly under
one budget on validation, for example by fixing the OOD share first and choosing the band in the remaining budget.
Done when the README's first number is the auto-block recall and the review load matches the budget.
Overturns: every "recall 0.91" statement; the policy break-even (recompute on the combined rule).

**2. Remove the train/serve skew in account history (AUD-25).**
Option A: an account-history store, an in-process table keyed by account and updated from the request log, that
`/predict` reads before scoring. Option B: retrain without history features and accept the measured loss. Either
way, add an evaluation mode that scores the test split exactly as the API does, one request at a time against the
history available at that moment, and report it next to the batch numbers.
Done when API-path recall equals the reported recall within noise.

**3. Drop the absolute time index from the model (AUD-07).**
Remove `step` and `dayOfMonth` from `features.engineer` outputs used for training (keep `hourOfDay`). The audit
measured no accuracy cost (PR-AUC 0.894 without vs 0.889 with). Remove the xfail marker on
`test_aud07_model_does_not_use_absolute_time`.

**3b. Rebuild monitoring on what the API actually sees (AUD-32).** After item 2, build the monitor reference from
validation rows scored exactly as the API scores them, raise `/monitor`'s minimum window (the reviewer measured 0.5%
false alerts at 1,000 rows against 15.5% at 100), and set the PSI and z thresholds from null windows.

**4. Replace ECE (AUD-10).**
Report Brier score, log loss, and a class-conditional reliability check (mean calibrated probability of frauds, and
of the top-score decile) in `calibration.py`, the scorecard and the release gate. Remove the xfail marker on
`test_aud10_*` by changing the metric the gate uses, not the test.

## Phase 2. Evaluate honestly (one to two weeks)

**5. Splits that match deployment (AUD-08).**
Add two evaluation splits beside the random one: grouped by destination account (no destination in both train and
test) and forward in time (train on the first 70% of steps, test on the last 15%). Report all three in REPORT.md and
in the scorecard. The temporal model already exists in `drift.py`; generalise it.
Could overturn: recall on new mule accounts (0.83 measured on 18 frauds) and anything that relied on history.

**6. Seeds and paired intervals for every comparative study (AUD-14, AUD-16, AUD-17).**
Add a `--seeds` option to feedback, poison, adversarial, experiments, privacy (leaf sweep), counterfactual and
scorecard, varying data generation, split and training seed. Report the mean, a 95% interval, and paired
differences for every "A beats B" statement. Adopt a rule: a difference is claimed only if its paired interval
excludes zero; otherwise the report says "not distinguishable".
Could overturn: the feedback-policy ranking, the tuning gain, the poisoning dose curve, the leaf-size result, the
hardening result and the scorecard's ranks on close axes.

**7. Leave-one-attack-out evaluation and a realistic attacker (AUD-14, AUD-15).**
Harden on four attack families and evaluate on the fifth, rotating. Split attacker capabilities into realistic
(amount, timing, splitting, choice among controlled mule accounts) and unrealistic (destination bookkeeping), and
report fragility and recall under each. Design at least one attack after the defences are frozen.

**8. A fresh, untouched holdout (AUD-20, AUD-23).**
Freeze the code, the hyperparameters, the thresholds and the report text. Then evaluate once on data nobody has
looked at: real PaySim (`make real`, the most valuable single step), or failing that a new synthetic draw with a new
seed and a perturbed generator (different fraud amount distribution, zero-balance frauds allowed). Any conclusion
that does not survive is reported as a synthetic-data artifact.

**8b. A gate split and a deployed-rule gate (AUD-33).** Split off a gate partition, distinct from test, for
champion-challenger decisions; measure the deployed three-way rule there; give every check (including disparity) a
noise estimate.

**8c. Tests that test claims (AUD-39, AUD-40).** Make the workspace per-test (or copy `best.joblib` per test), bind
paths at call time, run the suite in random order in CI, and add one claim-level test per module that kills the
reviewer's mutations: planted effects for poisoning, drift and fairness; Monte-Carlo coverage for conformal and for the
bootstrap; a genuinely worse challenger that the gate must hold; score-matched disagreement for the ensemble.

## Phase 3. Rebuild the claims that failed a control (one to two weeks)

**9. Uncertainty (AUD-11).** Evaluate ensemble disagreement conditional on the score, by stratifying or by testing
whether it adds AUC to a model that already has the score. Keep `evasion_risk` in the API only if it adds information.

**10. Replay (AUD-12).** Run 100 null replays to calibrate each signal's threshold to a stated false-alarm rate, and
apply a multiple-comparison correction across signals. Lengthen the test window (or shorten the label lag) so that
labels can detect a shift, and report detection power over many replays rather than one lag per signal.

**11. Counterfactuals (AUD-13).** Compare the model alone and the full stack against the same target. Use a cost
that does not saturate (currency moved, or a log ratio), and report intervals over row samples.

**12. Stability (AUD-19).** Perturb in ways that preserve the accounting identities (scale related fields together,
or move value between them consistently) for explanation stability, and report sensitivity to accounting noise
separately as a robustness result.

**13. Fairness (AUD-18).** Bootstrap the worst-group disparity including the selection of the worst group, flag only
when the lower bound exceeds 1.25, and compute calibration parity only for groups with enough frauds to estimate a
rate.

**14. The faithfulness gate (AUD-24).** Collect real Claude case notes on held-out flagged transactions, label them
for faithfulness by hand, and report the gate's false-rejection and miss rates on them. Have someone other than the
gate's author write a new adversarial corpus, and freeze the gate before running it.

**15. Privacy (AUD-21).** Report membership-inference intervals, add a stronger attack (shadow models), and describe
the request log as pseudonymous; coarsen amounts and steps if the log leaves the service.

## How to know the plan is done

- The five strict expected-failure tests in `tests/test_audit_regressions.py` (AUD-07, AUD-08, AUD-09, AUD-10,
  AUD-12) have been turned into ordinary passing tests by fixing the underlying issue.
- Every claim in REPORT.md's executive summary has an interval or is labelled descriptive.
- `scripts/audit_reproduce.py` has been re-run and every finding in `audit_findings.json` is marked fixed, or
  accepted with a stated reason.
