# Critical issues

The issues from the independent audit that change what the project can claim. Each links to its entry in
[`audit_findings.json`](audit_findings.json) and its evidence in [`audit_evidence.json`](audit_evidence.json); the
full audit is [`independent_audit.md`](independent_audit.md). Numbers are on the synthetic test split (58 frauds).

## Open: these invalidate published claims today

### AUD-09. The headline recall is not the system's recall (critical)
Precision 0.576 and recall 0.914 are for the raw score against the tuned threshold. The deployed decision is
three-way on the calibrated probability, with out-of-distribution rows forced to review. On the test split it
auto-blocks 12 of 58 frauds (recall 0.21, precision 1.0), sends 43 to review and lets 3 through. Its review load is
1.17% of traffic: 0.30% from the band and 0.88% from the OOD detector, against the 0.5% budget the band was chosen
for (AUD-26). Nothing in REPORT.md, the README or the model card reports the deployed rule.
**What to do:** make the block / review / allow confusion by class the headline, and give the band and the OOD
detector one shared review budget.

### AUD-25. The API cannot reproduce the reported performance (high)
Account-history features are computed over the whole file for training, but from the request alone at serving time,
so every transaction sent to `/predict` looks like it goes to a first-time destination. Scoring the test frauds one
at a time, as the API does, lowers recall from 0.914 to 0.845. 33 of the 58 test frauds have non-zero destination
history that the API never sees.
**What to do:** serve history from a feature store (or an account table kept by the service), or retrain without
history features; until then, state the skew in the model card and the API docs.

### AUD-32. The label-free monitor would alert on every real API window (high)
Because of AUD-25, API traffic has no account history while the monitor's reference does: 1,000 single-row requests
give an "alert" verdict with a PSI of 3.66 on the 24-hour destination count. Clean 100-row windows also warn 78.5% of
the time, and the endpoint accepts windows of 10 rows.
**What to do:** fix AUD-25, rebuild the reference on API-path scores, raise the minimum window, calibrate on null windows.

### AUD-40. A green test suite says little about the scientific claims (high)
Nine of ten mutations that break a module's main claim still pass that module's test (an identity calibrator,
conformal sets that always contain both classes, a gate that never measures the challenger, a bootstrap that does not
resample, and others). Until claim-level tests exist, "all tests pass" is evidence about code, not about results.

### AUD-08. The evaluation split lets the model meet the same mule accounts twice (high)
The split is random by row. 40 of 58 test frauds go to a destination that also received frauds in training. Recall
is 0.95 on those and 0.83 on the 18 that go to an unseen destination; the intervals overlap, but the headline is a
mixture weighted towards the easy case.
**What to do:** report a destination-grouped split and a forward-in-time split next to the random one.

### AUD-11, AUD-12, AUD-13, AUD-19, AUD-24. Five safety headlines fail a control experiment (high)
- **Ensemble disagreement as an evasion detector.** The mean score alone separates attacked frauds from legitimate
  traffic better (AUC 0.994) than the disagreement does (0.990). Among rows matched on score, disagreement's AUC is
  0.25 to 0.76. It is a proxy for an intermediate score.
- **Replay: "evasion detected on day 13".** A replay with no shift at all raises the same three signals on the same
  day 13; it is a false alarm. "Label latency is the real time-to-detect" was never testable: with a 31-day window,
  a shift on day 15 and a 14-day lag, only 2 labelled post-shift days exist, at about 1.9 frauds per day.
- **"Ten times further against the full stack".** The full-stack target, auto-allow below a calibrated 0.0091, is far
  stricter than the model-alone target of a raw score below 0.605. The distance also saturates at about 1.0 when a
  field is zeroed. Against the same target the gap is about 2x, and 96% of frauds can still be edited into an
  automatic allow.
- **Explanation stability.** The 1% jitter breaks the balance identities the model reads: rows with an exact-zero
  origin balance error fall from 48% to 0.9%. "Reasons are as stable as the decision" misreads a fragility result.
- **The faithfulness gate's 100% catch rate and 0% false-rejection rate** are in-sample, measured on a corpus written
  by the gate's author and fixed against. On realistic notes the gate rejected 40 of 40 faithful descriptions of
  account history (the code part is fixed, AUD-05); no real language-model output has been evaluated.

**What to do:** rewrite each claim around its control comparison (section 9 of the audit, action 10).

### AUD-17, AUD-14, AUD-16. Comparative conclusions rest on single runs with 58 frauds (high)
One fraud is 1.7 recall points. The five labelling policies' final recalls have overlapping 95% intervals.
Tuning's test gain has a paired interval of [-0.0003, +0.076]. The poisoning dose curve is non-monotonic, with an
unexplained PR-AUC collapse after sanitisation. Adversarial training's recovery on `small_amounts` falls from 0.78 to
0.43 when that attack is held out of training, so most of it is memorising the attack.
**What to do:** 5 to 10 seeds per study, paired intervals, leave-one-attack-out, and drop claims that do not survive.

### AUD-20, AUD-23, AUD-27. Synthetic data, a reused test split, and a resume line that overstates both (high)
The generator writes the fraud signature directly (frauds never come from zero-balance origins; destinations stay
unchanged in 80% of frauds), and the test split has steered many decisions over the project's history. The README's
resume summary said the system was built "on 6M PaySim transactions"; every artifact comes from 300,000 synthetic
rows. The resume line is corrected in this audit.
**What to do:** freeze the pipeline and run it once on real PaySim as a fresh holdout before stating any result as
a finding about fraud.

## Fixed in this audit

| ID | What was wrong | Effect of the fix |
|---|---|---|
| AUD-04 (critical) | The OOD envelope contained the time index, so traffic after the training window was all flagged: 20% of traffic one week out, 97% one month out | Future-dated traffic is no longer flagged (far_future 100% to 1.4%) |
| AUD-02 (high) | Conformal scores came from a calibrator fitted on the conformal calibration set | Coverage now tracks the nominal level. With valid scores, conformal sets cost far more than the isotonic band (618 vs 30), reversing the report |
| AUD-05 (high) | The gate read digits in feature names and banned history words although the evidence contains history | Faithful history notes pass; invented context is still rejected |
| AUD-01 (high) | The review band was chosen with test labels | Chosen on validation; same band on this data |
| AUD-03 (medium) | Conformal alpha chosen on test; quantile clamped when calibration data is scarce | Alpha chosen on validation; correct quantile |
| AUD-28 (high) | Promotion copied the champion's calibrator, band and conformal quantiles onto a different model | Only the feature-space OOD detector moves; the bundle lists what must be refit |
| AUD-39 (high) | A test reset the shared model bundle, so later tests silently ran at threshold 0.5 | The test restores the models folder; the report test cannot touch the real README |
| AUD-29 (medium) | The policy sweep chose bands with test labels | Chosen on validation; cost with review rises from 150 to 179 at FN:FP 50 |
| AUD-31 (medium) | This audit's own AUD-05 fix let "previously flagged" through when the history feature was zero | History words need a positive history value |
| AUD-30 (low) | The ensemble's abstention curve borrowed the single model's threshold | Uses its own validation-tuned threshold |
| AUD-06 (low) | Non-constant-time API key comparison | `hmac.compare_digest` |
