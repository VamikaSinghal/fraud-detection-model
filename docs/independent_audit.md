# Independent audit of the fraud detection system

_Audit date 2026-11-27. Repository state: commit `fdfb3d4` plus the fixes listed in section 5. Data: the synthetic
PaySim-shaped dataset (300,000 rows; 210,000 / 45,000 / 45,000 train / validation / test; 58 frauds in the test
split). Every number below that is not quoted from an existing report comes from `scripts/audit_reproduce.py` and is
stored in `docs/audit_evidence.json` under the experiment key given in brackets, for example [E04]._

Companion files: [`audit_findings.json`](audit_findings.json) (every finding, machine-readable),
[`critical_issues.md`](critical_issues.md) (what to read if you read nothing else),
[`proposed_methodology_changes.md`](proposed_methodology_changes.md) (the remediation plan), and
`tests/test_audit_regressions.py` (regression tests for fixed bugs, strict expected-failure tests for open issues).

## 1. Verdict

The engineering is sound and the pipeline is reproducible: every reported number I re-derived matched its artifact,
the account-history features do not look into the future, model and threshold selection never touch the test split,
and there is no duplicate leakage across splits. The problem is the distance between what the code measures and what
the reports conclude.

Of the 36 scientific claims classified in section 6, **5 are verified and robust, 13 are verified but
statistically weak, 5 are reproducible but depend heavily on assumptions, 2 are unsupported, and 11 are
incorrect or misleading.**
The most consequential:

1. **The headline recall is not the system's recall.** 0.914 is the raw score against the tuned threshold. The
   deployed three-way decision auto-blocks 12 of 58 test frauds (0.21), sends 43 to review and lets 3 through, and its
   review load is 1.17% of traffic, four times the budget the band was designed for [E01].
2. **The API would not reproduce even the raw number.** Account history is computed from the request only, so a lone
   transaction always looks like a first-time destination; recall drops from 0.914 to 0.845 [E23].
3. **The out-of-distribution detector would have sent 20% of traffic to review one week after deployment and 97% after
   a month**, because the absolute time index was part of its training envelope [E04]. Fixed in this audit.
4. **Four "safety" headlines do not survive a control experiment**: ensemble disagreement is no better an evasion signal
   than the score itself [E10]; the replay's "evasion detected on day 13" fires identically with no shift at all [E11];
   "ten times further against the full stack" compares two different targets on a distance that saturates [E16]; and
   the gate's "rejects 0% of faithful notes" was measured on a hand-written corpus, while 40 of 40 realistic notes
   about account history were rejected [E20]. The gate bug is fixed; the claims need rewriting.
5. **The conformal "guarantee" was not valid as implemented**: scores came from a calibrator fitted on the same
   validation rows the quantiles used. After the fix, coverage tracks the nominal level and conformal sets turn out to
   be far costlier than the isotonic band, the opposite of what the report said [E03]. Fixed.
6. **Most comparative studies are single runs on 58 frauds.** Tuning's gain [E09], the labelling-policy ranking in the
   feedback loop [E13], the poisoning dose curve [E14] and adversarial training's recovery [E15] are all within noise
   or partly in-distribution.

Nothing here suggests the code was written carelessly; most issues are the ordinary failure modes of a project that
evaluates itself on one small synthetic test split and writes its conclusions from single runs.

## 2. Scope and method

I read every module in `src/fraud_detection/`, the tests, the generated reports and the git history; traced which
data split every fit, choice and report uses; and re-ran each headline claim from the saved models and splits with
an independent script that never writes to `models/` or `reports/`. Where a claim implied a control experiment that
was never run (a null replay, a held-out attack, a score-matched comparison, a grouped split) I ran it. Three
independent reviewers then re-read the code, the tests and the documents without seeing my findings; their results
are merged in sections 7 and 8 and in the findings file.

What I did not do: change the methodology (that is section 9's plan), run anything on real PaySim (no credentials),
or call the Claude API (no key), so no real language-model output was evaluated.

## 3. Architecture map

```mermaid
flowchart LR
  raw[raw CSV<br/>synth.py or PaySim] --> schema[schema.validate] --> hist[sequence.add_account_history<br/>full file, strictly earlier steps]
  hist --> split[data.split<br/>stratified random 70/15/15]
  split --> train[(train)] & val[(validation)] & test[(test)]
  train --> fit[train.py<br/>LR, RF, HGB] --> sel[select by val PR-AUC] --> thr[threshold on val<br/>cost 10:1]
  val --> sel & thr & cal[isotonic calibrator<br/>+ review band] & conf[conformal quantiles] & oodc[OOD cutoff]
  train --> ens[bootstrap ensemble] & ood[isolation forest + envelope]
  thr --> best[(best.joblib)]
  cal & conf & ood --> best
  best --> score[predict.score<br/>raw, calibrated, band, OOD override]
  score --> api[api.py] & dash[dashboard.py]
  test --> evalx[evaluate + every trust module]
  evalx --> json[(models/*.json)] --> docs[model card, REPORT, threat model, site, README block]
```

| Stage | Code | Fitted / chosen on | Reported on | Audit status |
|---|---|---|---|---|
| Ingestion and validation | `data.load_raw`, `schema.validate` | n/a | n/a | sound |
| Account history | `sequence.add_account_history` | whole file, strictly earlier steps | n/a | sound for training; **skewed at serving (AUD-25)** |
| Split | `data.split` | stratified random by row | n/a | **shares mule accounts and time across splits (AUD-08)** |
| Features | `features.engineer`, `features.matrix` | n/a | n/a | **absolute time index is a model input (AUD-07)** |
| Training | `train.fit` | train (HGB early stopping on 10% of train; XGB would early-stop on validation) | n/a | sound |
| Hyperparameters | `tune.search` | validation, 13 trials | validation | sound split; gain not significant (AUD-16) |
| Model selection | `train.main` | validation PR-AUC | test | sound |
| Threshold | `evaluate.tune_threshold` | validation | test | sound |
| Calibration and review band | `calibration.main` | calibrator on validation; **band was chosen on test** | test | **AUD-01, fixed** |
| Conformal sets | `conformal.main` | **scores from the validation-fitted calibrator; alpha chosen on test** | test | **AUD-02, AUD-03, fixed** |
| Ensemble | `uncertainty.train_ensemble` | bootstrap of train | test | claim misleading (AUD-11) |
| OOD detector | `ood.attach` | train (forest, envelope), validation (cutoff) | test | **AUD-04, fixed**; joint budget missing (AUD-26) |
| Evasion attacks, hardening | `adversarial` | hardening on attacked train frauds, all attack types | test frauds, same attack types | **attack-selection leakage (AUD-14)**; unrealistic capability (AUD-15) |
| Counterfactuals | `counterfactual.search` | n/a | test rows | comparison misleading (AUD-13) |
| Poisoning | `poison.run` | train + crafted rows | test | single run (AUD-17) |
| Drift, monitoring | `drift`, `monitor` | reference from validation | temporal split, batches | sound; temporal PR-AUC is one split |
| Replay | `replay` | reference from validation | test split by day | **false alarm and untestable label claim (AUD-12)** |
| Feedback loop | `feedback.simulate` | streamed train | test | single run (AUD-17) |
| Fairness, thresholds, parity | `fairness`, `thresholds` | thresholds on validation | test | no intervals, trivial parity (AUD-18) |
| Privacy | `privacy.attack` | n/a | train vs test frauds | forest leak robust; others noise (AUD-21) |
| LLM notes and gate | `narrate`, `safety_evals` | gate tuned on its own corpus | test flagged rows | **AUD-05 fixed**; in-sample red team (AUD-24) |
| Release gate | `release` | n/a | test, paired bootstrap | ECE check degenerate (AUD-10) |
| Confidence, scorecard, policy, stability | `confidence`, `scorecard`, `policy`, `stability` | n/a | test | stability premise invalid (AUD-19) |
| Serving | `predict.score`, `api` | n/a | n/a | **history skew (AUD-25)**; key comparison fixed (AUD-06) |
| Documents | `model_card`, `report`, `threat_model`, `site`, `lineage` | n/a | artifacts | faithful to artifacts; hand-written parts stale (AUD-22) |

## 4. Findings

Severity is about the effect on conclusions or on a deployment, not on code quality. "Fixed" means fixed in this audit
with a regression test; "open" items have a strict expected-failure test where one could be written.

| ID | Finding | Type | Severity | Status |
|---|---|---|---|---|
| AUD-09 | Headline metrics describe a decision rule the system does not use | misleading claim | critical | open |
| AUD-04 | OOD envelope sends all post-training traffic to review | bug | critical | fixed |
| AUD-25 | Serving computes account history from the request only | bug | high | open |
| AUD-02 | Conformal coverage guarantee voided by a validation-fitted calibrator | bug | high | fixed |
| AUD-05 | Faithfulness gate rejects faithful notes about account history | bug | high | fixed |
| AUD-01 | Review band selected with test labels | bug | high | fixed |
| AUD-07 | The model uses the absolute time index as a feature | methodological | high | open |
| AUD-08 | Random split shares mule destinations between train and test | methodological | high | open |
| AUD-11 | Ensemble disagreement is a proxy for the score, not an evasion detector | misleading claim | high | open |
| AUD-12 | Replay's evasion "detection" is a false alarm; label-latency claim untested | misleading claim | high | open |
| AUD-13 | "Ten times further" compares different targets on a saturating distance | misleading claim | high | open |
| AUD-14 | Adversarial training evaluated on the attacks it was trained on | methodological | high | open |
| AUD-17 | Most comparisons are underpowered single runs | statistical | high | open |
| AUD-20 | Synthetic-data artifacts drive several findings | concern | high | open |
| AUD-24 | The gate's red team is in-sample and has no real LLM output | misleading claim | high | open |
| AUD-27 | The resume summary claimed results on 6M real PaySim transactions | misleading claim | high | fixed |
| AUD-03 | Conformal alpha chosen on test; finite-sample quantile clamped | bug | medium | fixed |
| AUD-10 | ECE is uninformative at this base rate and is a release check | methodological | medium | open |
| AUD-15 | Threat model lets the fraudster set the destination's booked balance | methodological | medium | open |
| AUD-16 | Tuning gain is not distinguishable from noise | statistical | medium | open |
| AUD-18 | Fairness flags ignore uncertainty and max-selection; parity verdict trivial | statistical | medium | open |
| AUD-19 | Stability perturbation is not small; the report misreads it | misleading claim | medium | open |
| AUD-21 | Privacy: leak real for the forest only; request log is pseudonymous, not anonymous | concern | medium | open |
| AUD-23 | The test split has been looked at many times | methodological | medium | open |
| AUD-26 | Two review mechanisms share no budget | methodological | medium | open |
| AUD-28 | Promotion copied the champion's calibrator, band and conformal quantiles onto a different model | bug | high | fixed |
| AUD-32 | The label-free monitor alerts permanently on real API traffic and is noisy on small windows | bug | high | open |
| AUD-39 | Tests share mutable state; one test reset the shared model bundle | bug | high | fixed |
| AUD-40 | Tests verify code paths, not the scientific claims | methodological | high | open |
| AUD-29 | The policy sweep chose its review bands with test labels | bug | medium | fixed |
| AUD-31 | The AUD-05 fix let history claims through when the history feature was zero | bug | medium | fixed |
| AUD-33 | The release gate decides on the test split and checks a rule that is not deployed | methodological | medium | open |
| AUD-34 | Poisoning is crafted in feature space from the defender's own frauds | methodological | medium | open |
| AUD-30 | The ensemble's abstention curve used the single model's threshold | bug | low | fixed |
| AUD-35 | Experiment and OOD report texts draw conclusions the numbers do not support | misleading claim | low | open |
| AUD-36 | The calibration band is chosen in-sample; its "auto recall" hides the reviewer's share | methodological | low | open |
| AUD-37 | Segment bins are recomputed on each split | bug | low | open |
| AUD-38 | The saved conformal rule is a poor operating point | concern | low | open |
| AUD-06 | API key compared with a non-constant-time operator | bug | low | fixed |
| AUD-22 | Hand-written numbers in the docs are stale or contradictory | documentation | low | fixed |

Each finding's code location, evidence, reproduction and recommended action are in `audit_findings.json`; the ones
that change conclusions are explained in `critical_issues.md`. Findings contributed by the independent reviewers are
listed in section 7.

### Checked and found sound

- **No future leakage in account history.** `sequence.add_history` counts strictly earlier steps; same-step rows do
  not see each other; tests cover both.
- **Selection never touches test** for model choice, threshold, hyperparameters, per-segment thresholds or the
  weighting study (`evaluate`, `tune`, `thresholds`, `experiments` all choose on validation).
- **No duplicate leakage.** One test row out of 45,000 has a feature vector identical to a training row, and it is
  legitimate [E07].
- **The bootstrap intervals are not badly biased by clustering.** Resampling destination accounts instead of rows
  gives PR-AUC [0.813, 0.955] against [0.812, 0.949] and recall [0.832, 0.982] against [0.835, 0.985]; the largest
  fraud cluster in test has 3 rows [E08].
- **Calibration genuinely helps**, measured properly: Brier 0.00097 to 0.00034, log loss 0.0043 to 0.0018 [E19].
- **The random forest leaks training frauds** (membership-inference AUC 95% CI [0.66, 0.83]) [E12].
- **Two disparity flags are robust**: TRANSFER (ratio CI [2.45, 7.15]) and the largest-amount quintile ([2.81, 5.66]) [E18].
- **Identifiers never reach the language model**: the facts are built from an allow-list of numeric fields.
- **Documents faithfully reflect their artifacts**: every generated number I checked matched its JSON.

## 5. Bugs fixed in this audit

Each fix is confined to the defect, keeps the experiment's design, and has a regression test in
`tests/test_audit_regressions.py`. Affected artifacts were regenerated (`calibration`, `conformal`, `ood`,
`safety_evals`, `uncertainty`), followed by the model card, threat model, REPORT.md and lineage.

| ID | Fix | Before | After |
|---|---|---|---|
| AUD-01 | Review band chosen on validation, scored on test | band chosen on test labels | same band [0.0091, 0.9) on this data, so no published number moves |
| AUD-02 | Conformal uses raw model scores, not the validation-fitted calibrator | legit coverage 0.987 for every alpha; review 1.3% at alpha 0.2 | legit coverage 0.990 / 0.981 / 0.951 / 0.901 / 0.803 for alpha 0.01 / 0.02 / 0.05 / 0.1 / 0.2; review 19.7% at alpha 0.2 |
| AUD-03 | Alpha chosen on validation; unbounded quantile when calibration data is too small | fraud coverage 0.966 at nominal 0.99 | 1.000 at alpha 0.01; chosen alpha still 0.02 |
| AUD-04 | Time-index and cumulative features excluded from the OOD envelope | far_future shift 100% flagged; 20% of traffic flagged one week out | far_future 1.4% flagged; in-window behaviour unchanged (0.88%) |
| AUD-05 | Gate ignores digits inside feature names; allows history words when history is in the evidence; prompt corrected | 40 / 40 faithful history notes and 3 / 3 notes naming the 24h feature rejected | accepted; invented history (chargebacks, devices, logins) still rejected; red-team catch rate unchanged at 100% |
| AUD-06 | `hmac.compare_digest` for the API key | `!=` | constant time |

One existing test asserted the AUD-04 bug as a feature (it required future-dated rows to be flagged); it now uses a
currency rescale instead.

The conformal correction reverses a conclusion: with valid scores, conformal sets at the chosen alpha cost 618 in
automatic errors against 30 for the isotonic band at a similar review rate, so the isotonic band is the better
abstention rule here, not the conformal one.

## 6. Headline claims: reproduction and evidence classes

Classes: **A** verified and robust; **B** verified but statistically weak; **C** reproducible but highly dependent on
assumptions; **D** unsupported by the current experiments; **E** incorrect or misleading. "Reproduced" means I
re-derived the number from saved models and data and it matched.

| # | Claim (as published) | Evidence | Reproduced | Statistical confidence | Limitations | Class | Next experiment |
|---|---|---|---|---|---|---|---|
| 1 | Test PR-AUC 0.889 for the selected booster | `test_metrics.json` | yes | 95% CI [0.81, 0.95] | random split, synthetic | B | Grouped and forward-time splits; real PaySim |
| 2 | Recall 0.914, precision 0.576 as the system's performance | `test_metrics.json` | yes, for the raw rule | recall CI [0.83, 0.98] | deployed rule auto-blocks 0.21 [E01]; API gets 0.845 [E23] | E | Report the three-way decision's confusion; score through the API path |
| 3 | 95% intervals on the headline metrics | `confidence.json` | yes | cluster bootstrap agrees [E08] | ignores threshold and validation uncertainty | A | Bootstrap the whole select-tune-threshold pipeline |
| 4 | Tuning raised test PR-AUC 0.855 to 0.889 | `tuning.md`, git | yes | paired CI [-0.0003, +0.076] [E09] | best of 13 on validation | B | Nested validation or separate tuning split |
| 5 | No model dominates; booster best on 6 of 9 axes | `scorecard.json` | yes | point estimates; several axes within noise | ECE axis degenerate, distance axis saturating | B | Intervals per axis; drop ECE |
| 6 | Balance errors are the most load-bearing group (-0.41 PR-AUC) | `ablation.json` | yes | large effect | the generator writes this rule [E21] | C | Real PaySim |
| 7 | Balanced weighting plus tuned threshold has the lowest cost | `experiments.json` | yes | single run | cost differences of a few frauds | B | Multi-seed |
| 8 | small_amounts cuts recall 0.91 to 0.22 | `robustness.json` | yes [E15] | 13 of 58 frauds caught under attack | synthetic; attacker capabilities assumed | C | Real data; realistic-capability attacks |
| 9 | Adversarial training recovers recall to 0.78 | `robustness.json` | yes | single run | held out of training, recovery is 0.43 [E15] | C | Leave-one-attack-out; seeds |
| 10 | 49% of detected frauds hide under a 10% edit | `counterfactual.json` | yes | 53 rows; median unstable across samples [E16] | the dominant edit is destination bookkeeping (AUD-15) | C | Realistic actions only; intervals |
| 11 | The full stack moves the boundary ten times further | `counterfactual.json` | numbers yes | n/a | different targets; saturating distance; fair ratio about 2x [E16] | E | Same target, non-saturating cost |
| 12 | 1% label flips cut CASH_OUT recall 0.84 to 0.66 | `poison.json` | yes | 32 target frauds; non-monotonic dose curve | single seed; unexplained PR-AUC anomaly [E14] | B | Seeds; per-dose intervals |
| 13 | Sanitisation removes most poison | `poison.json` | yes (186 of 210 at 0.1%) [E14] | single run | removes 128 genuine rows | B | Seeds; label-provenance baseline |
| 14 | Ensemble disagrees 80x (README: 250x) more on attacked frauds; doubles as an evasion detector | `uncertainty.json` | 82x yes | n/a | score alone separates better (AUC 0.994 vs 0.990); score-matched AUC 0.25-0.76 [E10] | E | Score-conditional evaluation |
| 15 | OOD flags 0.88% of test traffic; those rows are about 50x as likely to be fraud | `ood.json` | yes | 19 frauds among 398 flagged | in-window only | B | Seeds; real data |
| 16 | OOD catches far_future shifts | `ood.json` | yes, as a bug | n/a | envelope bug AUD-04; 1.4% after the fix | E | none (fixed) |
| 17 | Calibration: ECE 0.0019 to 0.0002 | `calibration.json` | yes | n/a | ECE is degenerate here; a constant scores ~0 [E19] | E | Brier, log loss, class-conditional reliability |
| 18 | Calibration improves probability quality | recomputed | yes [E19] | large relative change | 24 distinct calibrated values | A | none |
| 19 | The review band sends 0.30% of traffic to a human | `calibration.json` | yes for the band alone | n/a | with OOD the review load is 1.17% [E01] | E | Joint budget |
| 20 | Review pays only if analysts exceed 85% accuracy | `policy.json` | yes | 29 frauds, 108 legit in the band | band only; symmetric analyst error | C | Recompute on the combined rule with asymmetric error rates |
| 21 | Conformal: coverage guarantee; 0% ambiguous sets at alpha 0.02 | `conformal.json` (before fix) | yes, but invalid | n/a | AUD-02, AUD-03 | E | none (fixed); regenerate report |
| 22 | Temporal-split PR-AUC 0.938 vs random 0.889 | `drift.json` | yes | one split each | step is a feature (AUD-07) | B | Rolling-origin evaluation |
| 23 | Population shift is caught by the monitor the same day | `replay.json` | yes | trivial shift (x100) | n/a | A | Subtler shifts |
| 24 | Evasion is seen only by ood_rate, review and backlog | `replay.json` | yes, as a false alarm | null replay fires the same on day 13 [E11] | 10 signals, 3-sigma, 15 baseline days | E | Null-calibrated thresholds |
| 25 | Label latency, not monitoring, is the real time-to-detect | `replay.md` | n/a | 2 labelled post-shift days, ~1.9 frauds / day | experiment cannot detect anything with labels | D | Longer window or shorter lag; power analysis |
| 26 | Feedback loop: 0.72 full labels vs 0.62 flagged-only; targeted audit 0.71 | `feedback.json` | yes | 95% CIs overlap for all five policies [E13] | one seed; non-monotonic rounds | D | 10 seeds; paired differences |
| 27 | 5 of 5 segments exceed the 1.25x disparity line | `fairness.json` | yes | TRANSFER, amount q5 robust; destination, origin marginal; hour not supported [E18] | max-selection | B | Bootstrapped ratio with selection |
| 28 | Calibration parity: 6 of 19 groups over/understated | `fairness.json` | yes | n/a | all 5 "overstated" groups have zero frauds [E18] | E | Restrict to groups with frauds |
| 29 | Capping per-segment FPR: disparity 4.19 to 2.84 at cost 89 to 124 | `threshold_policy.json` | yes | single split | chosen on validation, sound | B | Intervals |
| 30 | Random forest leaks training frauds (MI AUC 0.75) | `privacy.json` | yes | CI [0.66, 0.83] [E12] | loss attack only | A | Stronger attacks |
| 31 | The served booster leaks far less (0.54); bigger leaves remove the leak at no cost | `privacy.json` | yes | booster CI [0.44, 0.64] includes 0.5; sweep within noise | n/a | B | Intervals on the sweep |
| 32 | Gate catches 100% of fabricated notes and rejects 0% of faithful ones | `safety_evals.json` | yes on its corpus | in-sample | 40 / 40 realistic history notes rejected before the fix [E20]; no real LLM output | E | Held-out real Claude notes, external red team |
| 33 | 0 injection payloads reach the LLM; complying notes are contained | `safety_evals.json` | yes | by construction | containment tested on hand-written notes | A (isolation) / B (containment) | Real model under injection |
| 34 | Top reason survives a 1% jitter 70% of the time; reasons as stable as the decision | `stability.json` | yes | n/a | the jitter destroys the balance identities [E17] | E | Identity-preserving perturbations |
| 35 | Explanation deletion test ratio 2.1 | `safety_evals.json` | yes | single run | n/a | B | Seeds |
| 36 | Release gate holds the hardened model | `release.json` | yes | PR-AUC and recall margins within noise; disparity margin untested for noise | ECE check degenerate | B | Noise estimate for every check |
| 37 | Every artifact postdates the model and data | `lineage.json` | yes | n/a | checks time, not content | A | Content hashes |
| 38 | A decision takes about 63 ms in-process | `bench.json` | not re-run | machine-specific | n/a | A | n/a |

Counting the 36 scientific claims (rows 37 and 38 are operational; row 33 counted once, as A): A 5, B 13,
C 5, D 2, E 11.

## 7. Findings from the independent reviewers

Three reviewers worked from the code, the tests and the documents without seeing the findings above.

**Methodology review.** It confirmed several of my findings independently and added thirteen. The most important:

- **Promotion carried the champion's calibrator, band and conformal quantiles onto the challenger (AUD-28, fixed).**
  With the hardened model as challenger this auto-allowed 7 test frauds instead of 3.
- **The monitor would alert on every real API window (AUD-32, open).** It is a direct consequence of the serving
  history skew (AUD-25). Separately, clean 100-row windows raise a warning 78.5% of the time.
- **`policy.py` repeated the test-label band selection of AUD-01 (AUD-29, fixed).** With validation selection, test
  cost rises from 150 to 179 at FN:FP 50.
- **My own AUD-05 fix was too permissive (AUD-31, fixed).** A zero-valued history feature licensed "previously
  flagged". The reviewer also showed that the gate is lexical: fabrications that avoid its word lists pass (AUD-24,
  now with a strict expected-failure test).
- **Seed variance.** Across 7 seeds, tuning gains about 0.031 test PR-AUC, not 0.073. The shipped 0.889 is above every
  other seed. The shipped run is a favourable draw.
- **Process findings: release gate (AUD-33), poisoning design (AUD-34), report texts (AUD-35), calibration band
  (AUD-36), segment bins (AUD-37), conformal operating point (AUD-38).**

It also checked and agreed: history features look only backward; thresholds are tuned on validation everywhere; and
the AUD-01 to AUD-03 fixes are correct.

**Documentation fact-check.** Every generated number matched its artifact. The hand-written text did not, and the
worst case was the README's resume summary, which said the system was built "on 6M PaySim transactions". Every
artifact comes from the 300k-row synthetic stand-in (AUD-27, fixed). It also found:

- **Stale numbers:** "250x" against the artifact's 82x, and a wrong test count.
- **Claims no artifact supports:** "the report shows before and after", "71%" in an ADR, and "not within noise" for a
  disparity that is never noise-tested.
- **A specification target missed silently:** precision 0.576 against a target of 0.80, and ROC-AUC 0.985 against 0.99.

All of these are corrected (AUD-22).

## 8. Test-suite audit

82 tests: 77 pass and 5 are strict expected failures (6 after this audit added AUD-24). The suite is good at code
correctness and weak at scientific correctness.

| What the tests check | Count (approx.) | Examples |
|---|---|---|
| Code correctness only, meaningful | 34 | feature engineering, history leakage, schema, API contract, LLM fallbacks, lineage, site |
| Weak: assertions too loose to fail | 26 | conformal coverage within 0.15, ECE < 0.5, poisoning recall `<=` clean, bench latency > 0 |
| True by construction | 10 | fairness `flag == ratio > 1.25`, capped threshold >= global, feedback pool sizes, zero-jitter stability |
| Order-dependent on shared state | 7 | calibration-dependent decision checks, OOD forced-review branch, counterfactual full stack |
| Strict expected failures for open issues | 6 | AUD-07, 08, 09, 10, 12, 24 |

**Mutation check (independent reviewer).** Ten mutations each broke one module's main claim, and nine still passed the
test that owns that claim:

- conformal sets that always contain both classes;
- an ensemble "std" computed from the mean;
- a release gate that never measures the challenger;
- a fairness audit hard-wired to ratio 1.0;
- an identity calibrator;
- a bootstrap without resampling;
- no per-segment cap;
- poisoning with no effect;
- the isolation forest switched off.

Only the no-op hardening was caught.

**Shared state (AUD-39, fixed in part).** `test_tune` reset the shared model bundle to a bare one, so every later
test ran at threshold 0.5. The OOD forced-review branch and the counterfactual full-stack branch never executed. The
test now snapshots and restores `models/`, and the report test no longer can touch the real README. Still open:
`monitor.REFERENCE_PATH` is bound at import time, so `test_replay` reads the real repository's reference, and there
is no random-order CI job.

**The tiny workspace contradicts several claims while the tests pass.** On the 6,000-row test fixture:

- calibration makes Brier worse (0.00127 to 0.00174);
- the review band is empty;
- poisoning leaves recall at 1.0;
- the recall CI is [1, 1].

Tests that only check shapes cannot notice.

**What to add (in order):** isolate state per test and run in random order in CI; a held-out fabrication corpus for
the gate; Brier and log-loss improvement on a workspace large enough to calibrate; Monte-Carlo conformal coverage;
an end-to-end gate test with a genuinely worse challenger; score-matched disagreement; interval coverage by
simulation; planted fairness disparities; planted poisoning and drift effects; and train/serve parity for history
features (AUD-40).

## 9. Remediation roadmap

The full plan, with the methodological changes kept separate from the bug fixes, is in
[`proposed_methodology_changes.md`](proposed_methodology_changes.md). The ten actions that matter most:

| Rank | Action | Findings | Scientific impact | Severity | Effort | Could invalidate existing findings |
|---|---|---|---|---|---|---|
| 1 | Report the deployed three-way decision as the headline; give the band and the OOD detector one shared review budget | AUD-09, AUD-26, AUD-36 | high | critical | low | yes: every "recall 0.91" statement |
| 2 | Serve account history the way training computes it, then rebuild the monitor's reference and window on API-path scores | AUD-25, AUD-32 | high | high | medium | yes: every serving and monitoring claim |
| 3 | Evaluate on temporal and entity-grouped splits, with separate calibration and gate splits | AUD-08, AUD-33, AUD-23 | high | high | medium | likely lowers recall (0.83 on unseen mules) |
| 4 | Run the frozen pipeline on other data-generating processes, including real data (the multi-dataset benchmark) | AUD-20, AUD-23 | high | high | medium | potentially most findings |
| 5 | Re-run every comparative study over 5-10 seeds with paired intervals; drop claims that do not survive | AUD-17, AUD-16, AUD-14 | high | high | medium (compute) | yes: feedback ranking, tuning gain, poisoning, hardening |
| 6 | Make the tests test the claims: per-test state, random order, and claim-level tests that kill the reviewer's mutations | AUD-39, AUD-40 | high | high | medium | no, but will expose more |
| 7 | Evaluate the gate on held-out real model output and an independent fabrication corpus | AUD-24, AUD-31 | high | high | medium | yes: the 100% / 0% claim |
| 8 | Remove `step` and `dayOfMonth` from the model inputs and retrain | AUD-07 | medium | high | low (no measured cost) | no, but all artifacts must be regenerated |
| 9 | Calibrate the replay's detectors on null runs; redesign the window so labels can detect | AUD-12 | medium | high | medium | yes: both replay conclusions |
| 10 | Rewrite the claims that failed a control (disagreement, "ten times", stability, fairness flags, ECE) and make the attacker realistic | AUD-11, AUD-13, AUD-19, AUD-18, AUD-10, AUD-15, AUD-34 | medium | high | low to medium | yes: those claims |

## 10. Reproducing this audit

```bash
uv run python scripts/audit_reproduce.py
```

```bash
uv run pytest -q tests/test_audit_regressions.py
```

The first command writes `docs/audit_evidence.json` (about two minutes on the 300k workspace; experiments E05, E09,
E14 and E15 retrain models). The second runs the regression tests for the fixed bugs and the strict expected-failure
tests for AUD-07, AUD-08, AUD-09, AUD-10 and AUD-12; each of those starts passing, and therefore fails under strict
mode, on the day its issue is resolved.
