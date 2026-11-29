# Test-suite audit

_Sprint agent a12-testing, 2026-11-28. Audited: every file in `tests/` at the sprint head `969af5f` (26 test files
and `conftest.py`: 313 collected tests, 270 test functions), plus the tests this audit adds in
`tests/test_sprint_testing.py` (25 test functions, 31 collected). Data: synthetic throughout (the session workspace
the suite builds, `tests/conftest.py`: `synth.generate(6000, 0.02, seed=1)`, a random 70/15/15 split with 18 test
frauds; and, for one check, the 300,000-row synthetic PaySim-shaped baseline), with one exception that is labelled
where it appears: finding TST-03 was checked on twelve cells of the committed benchmark for `ulb_creditcard`, which is
real data. Nothing here was run on real PaySim, and no number here is a model benchmark. Every number comes from a
command in a "Reproduce" column or in Appendix B; machine-readable results are in
`experiments/results/a12-testing/`, registry records in `experiments/registry/a12-testing/`. Tables between
`BEGIN`/`END` markers are generated from the result files by `scripts/sprint/a12-testing/build_doc.py`._

_This audit took three sessions; machine restarts cut off the first two. The harness scripts, the new test file and
two partial result files survived them. Every number below comes from a result file produced at `969af5f` (the
source tree is the same at this branch's head: `git diff 969af5f HEAD -- src` is empty). All of them were produced in
the third session except three rows (M14-M16) and the unmutated baseline run of `mutation_before.json`, which the
second session produced at the same commit with the same harness. The first session's results at `9e70ce6` (13
mutants, 22 test files) are kept in `mutation_before_9e70ce6.json` for comparison and are not used below._

## 1. Summary

1. **Half of 24 realistic bugs pass the existing suite.** ⟦P:SUMMARY_MUT⟧
2. **The cost-threshold tuner is wrong on weak models, and a committed result shows it (TST-03, new).**
   `evaluate.tune_threshold` costs every threshold that flags legitimate rows but no fraud as if it flagged nothing.
   Three cells of the committed benchmark (`ulb_creditcard`, real data, common features, temporal split, seeds 0-2)
   are such thresholds: the tuner reported a validation cost of 240 where the true cost was 279, 270 and 296, and on
   test the "cost-optimal" threshold costs 841, 826 and 870 against 750 for flagging nothing (0 of 75 frauds caught,
   76-120 legitimate rows blocked). The 300,000-row baseline is not affected: its three saved thresholds are the
   brute-force optimum. Pinned by a strict expected failure.
3. **The sprint head is red (TST-01, new).** Two strict expected-failure pins in `tests/test_sprint_defenses.py`
   outlived the fix they pin, so `pytest -q` exits 1 with two `XPASS(strict)` failures; a third pin of the same
   issue can never report it fixed. Nobody can meet "commit only when the full suite passes" on this base.
4. **No decision rule depends on the test labels (survived).** With the test labels replaced by a permutation and
   twelve pipeline modules re-run, all 27 components of the five saved bundles and every saved choice (thresholds,
   calibrator, review band, conformal alpha and quantiles, novelty cutoff, tuned parameters, segment thresholds)
   are identical; only test-split measurements change. A new test keeps the three central modules that way.
5. **The suite is hermetic and independent of file order; one pin is not independent of test order.** The suite
   writes nothing into the repository; every file passes alone with the same outcomes; shuffling files and the
   tests inside them changes nothing. Shuffling all tests turns the AUD-09 pin from an expected failure into a skip
   (2 of 2 seeds), and several tests silently skip their main assertion when an earlier test has not prepared the
   shared bundle (section 7).
6. **The replay test cannot tell detection from constant alerting (TST-07).** In the tests' workspace the
   label-free monitor alerts on all 15 days before the replayed shift, so "it alerts on the day the shift starts"
   is true of a monitor that always alerts; ⟦P:SUMMARY_M24⟧ This is AUD-32 (noisy on small windows) seen
   from inside the suite. Which reference file the test reads (AUD-39's open part) makes no difference to it.
7. **Two hypotheses of this audit were refuted.** The data-dependent pins (AUD-08, AUD-09) do not flip on data
   alone: 0 of 6 generator seeds. And the earlier draft's "no artifact shows TST-03" was wrong (item 2).
8. **Runtime.** 94 s of test time in the default order on a shared machine; two benchmark smoke tests take 27% of
   it and ten tests 55%. Markers are proposed in section 8, not added (they need `pyproject.toml`).

What the owner most likely did not know: items 1 (which bugs pass, measured reproducibly), 2, 3 and 6.

## 2. Method

1. **Read every test** and label it with what it verifies (definitions in section 4). The labels live in
   `scripts/sprint/a12-testing/classify.py`, which joins them with what pytest collects and stops if a collected test
   has no label, so the table cannot go stale silently. It also records each test's fixture closure, to count the
   tests that depend on the shared session workspace.
2. **Hand mutation testing.** 24 realistic bugs: the ten the brief lists, plus leakage, data, monitoring, security
   and reproducibility bugs, AUD-40's identity calibrator re-tested, and one (M24) added after the replay experiment
   (section 7) suggested it. Each is an exact text replacement in one source file
   (`scripts/sprint/a12-testing/mutate.py`). For each mutant the harness checks that the replaced text occurs exactly
   once, applies it, runs the tests with a JUnit report and restores the file. A mutant is *killed by* every test
   that went from passed or xfailed (in the unmutated run) to failed or error, so tests that already fail unmutated
   never count as kills; a run that produces no test outcomes is recorded as inconclusive, never as a survivor. The
   mutants were applied in a scratch copy of the worktree, never in the worktree itself, and were never committed.
   All 24 ran against all 26 existing test files at `969af5f` (`mutation_before.json`). The scratch copy is not a
   git checkout, which makes one test fail there unmutated (TST-13); it is excluded from kills like any other test
   that fails unmutated.
3. **New tests** were written against the survivors and against weak spots found while reading. Each mutant was then
   run against the new test (or tests) written for it (`mutate.py --targeted`, `mutation_after.json`), including the
   mutants the existing suite already kills, so that every row of the table says whether the test meant for it works.
4. **Held-out mutants.** A score on mutants the tests were written for is partly by construction. After the new tests
   were written, mutants were drawn by a fixed rule (`random_mutants.py`: every comparison, `+ - *` and small
   integer constant inside the decision-path functions, one whole source line each, sampled with seed 0) and run
   against the full suite including the new tests; each kill is attributed to existing or new tests.
5. **Label invariance.** The tests' workspace was built twice, identically except that the test split's labels were
   permuted in the second, twelve pipeline modules were run in both, and every saved artifact was compared
   (`label_invariance.py`): a model, threshold, calibrator, band, quantile or cutoff that differs is a leak of test
   labels into a decision rule.
6. **Isolation.** The suite was run in the default order (the reference, with a snapshot of every file in the
   repository before and after the run), each file alone in a fresh process, with the files in reverse order, with
   the files and the tests inside each file shuffled, and with every test shuffled (module fixtures rebuilt as
   needed), by a seeded plugin (`shuffle_plugin.py`, `isolation.py`). Outcomes were compared test by test with the
   reference.
7. **Runtime** comes from the JUnit times of the reference run.
8. **Three follow-up experiments**: the threshold tuner on the committed benchmark's weakest cells and on the
   baseline (`threshold_on_weak_model.py`, `threshold_on_baseline.py`), the replay test with two references
   (`replay_reference.py`), and the data-dependent pins on six rebuilt workspaces (`pin_stability.py`).

The machine was shared with other agents (load average 4-14 on 8 cores, two compute slots), so absolute times are
above what an idle machine gives (the brief's baseline suite took 71 s at `4e2fb2f`, with 106 tests); shares of the
total are the more stable figure.

## 3. Findings

Severity is for the test suite and what it lets through, on synthetic data unless stated. "New" means not in
`docs/audit_findings.json`.

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| TST-01 | HIGH | The sprint head fails its own suite: two strict pins outlived their fix, a third can never flip | `pytest -q` at `969af5f`: 2 failed, both `XPASS(strict)` (`tests/test_sprint_defenses.py:250-275`); fixed text still names `combined_attack`, which the third pin forbids | `$PY -m pytest -q tests/test_sprint_defenses.py` | open; new; not my file, fix proposed below |
| TST-02 | HIGH | ⟦P:TST02⟧ | `mutation_before.json`, section 5.1 | Appendix B (`mutate.py`) | open in the existing files; closed by the new tests for these mutants; extends AUD-40 with a reproducible harness |
| TST-03 | MEDIUM | `evaluate.tune_threshold` sets false positives to 0 where precision is 0 (`evaluate.py:37`): thresholds that flag only legitimate rows are costed as flagging nothing, and "flag nothing" is never a candidate | minimal case returns threshold 0.7 at reported cost 1, true cost 4; benchmark `ulb_creditcard` (REAL data) temporal/common, 3 of 3 seeds: reported validation cost 240, true 279 / 270 / 296; test cost 841 / 826 / 870 vs 750 for flagging nothing; all 12 re-run cells reproduce `within.json`; baseline thresholds unaffected (3 of 3 optimal) | `$PY scripts/sprint/a12-testing/threshold_on_weak_model.py`; `threshold_on_baseline.py`; pin `test_tune_threshold_counts_false_positives_where_no_fraud_is_flagged` | open; new; pinned |
| TST-07 | MEDIUM | `test_replay_detects_population_shift` passes for a monitor that always alerts: all 15 pre-shift days alert in the tests' workspace, with the workspace's own reference and with the main checkout's real reference alike | `replay_reference.json`: pre-shift alert days 15 of 15 with both references; ⟦P:TST07_M24⟧ | `$PY scripts/sprint/a12-testing/replay_reference.py`; pins `test_replay_monitor_is_not_already_alerting_before_the_shift`, `test_monitor_reference_follows_the_configured_models_dir` | open; new evidence for AUD-32, AUD-12 and AUD-39's open part; pinned |
| TST-05 | LOW | One pin and several assertions depend on test order: shuffled, the AUD-09 pin skips instead of xfailing; three `test_trust` tests run their main assertion only if an earlier test attached a calibrator | `isolation.json`: `all_1`, `all_2`; `test_audit_regressions.py:171`, `test_trust.py:342`, `:369` | `$PY scripts/sprint/a12-testing/run_all.py isolation` | open; the random-order CI job AUD-39 asked for does not exist |
| TST-14 | LOW | `thresholds.evaluate` raises `AttributeError` when a policy has no false positive on the scored rows (`thresholds.py:71`) | reproduced with every score 0; reached by the suite's own workspace under mutant M14 | pin `test_threshold_policy_report_survives_a_policy_with_no_false_positives` | open; new; pinned |
| TST-12 | LOW | Three leakage regression tests compute their expected value with the function under test (`choose_band`, `selective_table`, `fit_quantiles`), so a bug inside it passes them (M19 survives) | `test_audit_regressions.py:41`, `:209`; M19 in `mutation_before.json` | `mutate.py --only M19` | closed for `choose_band` by `test_chosen_review_band_respects_the_budget` |
| TST-08 | LOW | `test_full_pipeline`'s only quality check (recall > 0.7) is measured on the whole raw file, 70% of which is training data | `tests/test_pipeline.py:19-25` | read the test | open; proposal: score the test split |
| TST-13 | LOW | `test_tracking::test_validate_load_compare` requires the repository to be a git checkout; it fails in an exported copy (a source archive, a Docker build context without `.git`) | `tests/test_tracking.py:73`; failed in the mutation harness's scratch copy, passes in the worktree | copy the tree without `.git`, `pytest tests/test_tracking.py` | open; new; proposal: skip when `git rev-parse` fails |
| TST-11 | LOW | Two benchmark smoke tests take 27% of the suite's time, ten tests 55%; no markers exist | section 8 | `run_all.py gate` | proposal in section 8 |
| TST-06 | NOT AN ISSUE | The suite writes nothing into the repository, and its outcomes do not depend on file order or on running a file alone | `isolation.json`: 0 files changed, created or deleted; 0 differences in 27 per-file runs, the reversed run and the within-file shuffles | `run_all.py gate isolation` | survived |
| TST-10 | NOT AN ISSUE | No saved decision rule depends on the test labels | `label_invariance.json`: 0 of 27 bundle components differ; every differing JSON leaf is a test-split measurement | `$PY scripts/sprint/a12-testing/label_invariance.py` | survived; guarded by a new test for evaluate, calibrate and conformal |
| TST-09 | NOT AN ISSUE | Hypothesis refuted: the AUD-08 and AUD-09 pins do not flip on data alone | `pin_stability.json`: 0 of 6 generator seeds for either pin | `$PY scripts/sprint/a12-testing/pin_stability.py` | refuted |

### TST-01: the sprint head is red, and one pin can never flip

The integration commit `9e70ce6` fixed A05-03b (documents credited the OOD detector with catching `combined_attack`)
in `report.py`, `model_card.py` and `threat_model.py`, but left the three strict expected-failure pins a05 wrote for
it in `tests/test_sprint_defenses.py:250-275`. Two of them now pass, and strict mode turns an unexpected pass into a
failure: the head fails `test_report_summary_does_not_say_ood_catches_combined_attack` and
`test_model_card_does_not_say_ood_catches_combined_attack` with `[XPASS(strict)]`. The third,
`test_threat_model_does_not_say_ood_catches_combined_attack`, still xfails, for a reason that no longer holds: the
fixed text is "catches currency_x100; attacked frauds (combined_attack) are flagged 27.6% of the time against 32.8%
for the same frauds unattacked, so it does not catch that evasion", and the pin asserts that the string
`combined_attack` does not occur at all. That can never be true of the fixed text, so this pin will report the issue
as open forever. Where the same integration fixed three a13 pins (`e058de3`, `eb8430f`), it removed their markers;
here it did not. Consequences: the commit rule every specialist was given ("commit only when the full suite passes")
cannot be met on this base, CI (`uv run pytest -q`) would fail on merge, and any new failure hides among two known
ones. Fix (a05's file, so proposed, not made): drop the two markers, which turns those tests into regression tests,
and assert on the verdict in the third, e.g. `catches = measured.split(";")[1]` then
`assert "combined_attack" not in catches`, and drop its marker. This audit's commits were made with exactly these two
failures and nothing else failing.

### TST-03: `tune_threshold` miscosts thresholds that flag no fraud (new)

`evaluate.tune_threshold` (`evaluate.py:31-41`) rebuilds false positives from the precision-recall curve as
`tp / precision - tp`, and sets them to 0 where precision is 0. Precision is 0 exactly at the thresholds that flag
legitimate rows but no fraud, so those thresholds are costed as if nothing were flagged (`c_fn * n_pos`). When no
threshold beats missing every fraud, the argmin can land on one of them: it returns a threshold that blocks legitimate
traffic and catches nothing, and reports the cost of flagging nothing instead of its own. Minimal case:
`y = [1, 0, 0, 0]`, `p = [0.1, 0.9, 0.8, 0.7]`, equal costs. It returns 0.7 with a reported cost of 1; the true cost at
0.7 is 4 (three false blocks, one miss), the best threshold that flags anything costs 2 (0.9), and flagging nothing
costs 1. A second, related limit: every candidate is an observed score, so "flag nothing" cannot be returned even
when it is cheapest and the costs are counted correctly.

**Where it shows (REAL data).** The committed benchmark has three rows with recall 0 and precision 0 at the
"cost-optimal" threshold: `ulb_creditcard`, common features (one feature, `amount_pct`; test PR-AUC 0.004), temporal
split, seeds 0-2 (`benchmarks/results/benchmark-v1/within.json`). `threshold_on_weak_model.py` re-runs the twelve
`ulb_creditcard` cells exactly as `benchmark.runner` does; all twelve reproduce the stored threshold and test cost.

| Cell (seeds 0 / 1 / 2) | Validation: reported cost | Validation: true cost at the returned threshold | Validation: flag nothing | Test: cost at the returned threshold | Test: flag nothing |
|---|---|---|---|---|---|
| temporal, common (24 validation frauds, 75 test frauds) | 240 / 240 / 240 | **279 / 270 / 296** (0 caught; 39 / 30 / 56 false blocks) | 240 | **841 / 826 / 870** (0 caught; 91 / 76 / 120 false blocks) | 750 |
| random, common (49, 99) | 521 / 515 / 515 | 521 / 515 / 515 (2 caught) | 490 | 998 / 987 / 987 (9 caught) | 990 |
| temporal, native (24, 75) | 82 / 79 / 73 | 82 / 79 / 73 | 240 | 247 / 201 / 237 | 750 |
| random, native (49, 99) | 76 / 76 / 77 | 76 / 76 / 77 | 490 | 300 / 280 / 276 | 990 |

The first row is the bug: the reported cost is not the cost of the returned threshold, and the stored operating
point is worse than flagging nothing on validation and on test, in 3 of 3 seeds. The second row is the related
limit: costs are counted correctly, but flagging nothing (490) beats the returned threshold (515-521) on validation
and cannot be chosen; on test the two are within 8 of each other. The native-feature rows are the control: a model
with a useful threshold is costed exactly. This does not change a benchmark verdict that I can find (claim C5,
"a cost-tuned threshold beats 0.5", is evaluated on native features, and even the miscosted rows beat the 0.5
default's 11,686-12,399), but three stored "cost-optimal" rows are not cost-optimal.

**Reach.** 11 call sites in 10 modules (evaluate, drift, adversarial, uncertainty, poison, experiments, feedback,
thresholds twice, adaptive_attack, benchmark runner) plus three in `scripts/audit_reproduce.py`; a11 recorded that
there is exactly one implementation (ARC-17), so every caller shares it. At the default costs (10:1) the bug needs
a model with no cut-off above precision 1/11, so the main artifacts are not affected: on the 300,000-row baseline's
validation split the three saved thresholds are the brute-force optimum and their costs are exact (66 HGB, 148 RF,
400 LR against 590 for flagging nothing; `threshold_on_baseline.json`). It can bite on weak, attacked or poisoned
models, on segment thresholds (`thresholds.py:50` tunes per segment once a segment has 5 frauds), and at cost ratios
where flagging is rarely worth it; beyond the benchmark cells I did not look for further affected artifacts. The
earlier audit's pipeline table marks the threshold step "sound" (`docs/independent_audit.md:86`); that is about the
split it uses, which is right, and the arithmetic was not checked there. The new brute-force property test is
restricted to inputs where the top score belongs to a fraud (there the function is exact, 60 generated cases); the
bug is pinned by a strict expected failure. Fix (proposal): count both directly, e.g.
`fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)`, `fp = fpr * n_neg`, `tp = tpr * n_pos`; `roc_curve`'s
first threshold is +inf, so "flag nothing" becomes a candidate.

### TST-07: the replay test passes for a monitor that always alerts

`test_replay_detects_population_shift` (`tests/test_trust.py:472`) asserts that the monitor alerts on the day a 100x
rescale starts and on every shifted day. `replay_reference.py` rebuilds the suite's workspace and replays the same
shift: the monitor's verdict is "alert" on all 15 days before the shift as well (about 30 rows a day against PSI
thresholds of 0.10 and 0.25, which a 10-bin histogram of 30 rows exceeds by sampling noise alone; AUD-32 measured the
same effect on 100-row batches). A lag of 0 is therefore not evidence of detection. ⟦P:TST07_BODY⟧

The same script tests AUD-39's open part. `monitor.REFERENCE_PATH` is bound to the repository's `models/` when
`monitor` is imported (`monitor.py:23`), and `replay.main` uses that file if it exists (`replay.py:194`). This
worktree has none, so here the test builds a reference from the workspace's validation split (900 rows, alert rate
2.7%). The main checkout has one, written for the 300,000-row model (45,000 rows, threshold 0.6053, alert rate
0.20%; read-only here, SHA-256 `7f3095b3...`), so the owner's local runs of the same test compare the 6,000-row test
model with the 300,000-row model's reference. Measured: it makes no difference to the test, because the verdicts are
the same with either reference (15 of 15 pre-shift days alert, all shifted days alert, lag 0). The binding is still
wrong and is pinned; but the larger problem is that the test would pass with any reference at all.

### TST-14: `thresholds.evaluate` crashes when a policy has no false positive (new)

`fairness.audit` builds its disparity summary only for segments where the overall false-positive rate is positive
(`fairness.py:76`). With no false positive at all it returns an empty frame with no columns, and
`thresholds.evaluate` then evaluates `summary.segment` (`thresholds.py:71`) and raises `AttributeError`, although its
next two lines already handle a missing segment (`if len(seg) else float("nan")`). The tests' own workspace reaches
this under an unstratified split (mutant M14: `test_threshold_policies_equalise_fpr` failed with this traceback); the
pin reproduces it with every score 0. On the 300,000-row baseline every policy has false positives, so the shipped
report is unaffected. Fix (proposal): `seg = summary[summary.segment == segment] if len(summary) else summary`.

## 4. What the tests verify

| Label | The test checks... |
|---|---|
| code path | that the code runs and returns outputs of the right shape, type, keys or loose range |
| numerical | exact values against a hand computation or an independent reference implementation, or bit-identical reruns |
| scientific claim | a statement the reports make about the model or about the validity of an evaluation, including leakage |
| data assumption | a property of the input data, the generator, the schema, the splits or provenance |
| statistical assumption | coverage, error rates or sampling behaviour against theory or Monte Carlo |
| security | API hardening, auth, input limits, pickle integrity, the LLM gate and prompt isolation |
| integration | that two or more components agree end to end (served rule = evaluated rule, CLI = API, module chains) |

Each test function has one primary label and at most one secondary; the full table (Appendix A, and
`experiments/results/a12-testing/test_classification.csv`) also flags pins (strict expected failures), same-code
oracles, use of the shared workspace and loose bounds. Counts are of test functions (collected cases, which count
each parameter set, in brackets):

<!-- BEGIN:CLASS_TABLE -->
<!-- END:CLASS_TABLE -->

The labels are one reader's judgement; a second reader would move some tests between "code path" and its
neighbours. The shape is robust to that: in the 12 files that existed before the sprint (106 test functions) "code
path" is the largest group (28), and "statistical" (4) and "integration" (8) the smallest; the 14 files the sprint
added (164 functions) are led by security (39), numerical (30) and data (28). 34 of the 270 existing functions are
pins (strict expected failures), none of them parametrised.

What reading every test showed:

- **One shared, mutable workspace.** A single session fixture (`conftest.trained_workspace`) holds the splits and
  models; 89 of the 270 existing test functions depend on it, and five `main()`s write `best.joblib` in it
  (evaluate, train, calibration, conformal, ood; the last three attach a calibrator, conformal quantiles or a
  detector). What a test exercises depends on what ran before it.
- **Assertions that run only in some orders.** `test_ood_detector_flags_shifted_inputs_and_forces_review` checks the
  review override only `if "decision" in out` (`test_trust.py:342`), i.e. only if an earlier test attached a
  calibrator; `test_counterfactual_search_flips_detected_frauds` runs its full-stack branch only
  `if "calibrator" in b` (`:369`); `test_aud09_...` calls `pytest.skip` without a calibrator
  (`test_audit_regressions.py:171`), which turns a strict expected failure into a skip; `test_release_gate...` and
  `test_threat_model...` regenerate their inputs when an earlier test did not (`test_trust.py:423`, `:694`).
- **Same-code oracles.** `test_aud01`, `test_aud03_conformal_alpha_is_chosen_on_validation` and `test_aud29` compute
  the expected band or alpha by calling `choose_band`, `selective_table`, `fit_quantiles` and `evaluate` themselves.
  They catch the provenance bug they were written for (which split chose the rule), not a bug inside those
  functions (M19 survives them).
- **Loose bounds standing in for claims.** Conformal coverage with 4 and 15 points of slack on one split
  (`test_trust.py:196-197`); ECE < 0.5 (`:55`); temporal PR-AUC > 0.3 (`:66`); recall > 0.7 measured on the whole
  raw file, 70% of which is training data (TST-08); stratification within 2 points at a 10% base rate
  (`test_data.py:11`).
- **Tautologies.** `test_counterfactual_search_flips_detected_frauds` asserts that edited fields are in
  `counterfactual.MUTABLE`, the list the search iterates over (`test_trust.py:359`, `:367`);
  `test_replay_detects_population_shift` asserts `not days.loc[~days.shifted, "shifted"].any()` (`:483`), which is
  true by construction.
- **Strong parts, almost all added during the sprint.** `test_sprint_stats.py` checks exactness against scikit-learn
  and brute force, and coverage against theory by Monte Carlo. `test_sprint_redteam.py` re-implements the history
  features (a ledger) and the deployed stack independently, on its own in-memory world, with no shared state.
  `test_sprint_defenses.py` does the decision accounting by hand and requires its stack re-implementation to equal
  `predict.score`. `test_sprint_security.py` uses concrete payloads down to ASGI-level body streaming.
  `test_sprint_methodology.py` checks history causality by deleting the future, bit for bit. These files account for
  the kills below that the pre-sprint files miss.

## 5. Mutation testing

### 5.1 Hand-written mutants against the existing suite

Each row is one bug, applied alone. "Killed by" lists the tests that went from passing (or xfailing) to failing;
the right-hand column is the result of the new test written for that mutant, run alone against it.

<!-- BEGIN:MUT_SCORES -->
<!-- END:MUT_SCORES -->

"Killed by the pre-sprint test files alone" counts the mutants with at least one killer in the 12 files that
existed at `4e2fb2f`, inside the same full-suite run; it is not a run of the old suite on the old code.

<!-- BEGIN:MUT_TABLE -->
<!-- END:MUT_TABLE -->

⟦P:MUT_PROSE⟧

### 5.2 The new tests

All in `tests/test_sprint_testing.py`. Each checks behaviour against an oracle that does not re-run the code under
test: a brute-force reference, a hand computation, exact finite-sample theory, a known-truth simulation, a stub whose
output the test fixes, or an invariance that must hold. Tests that run a module's `main()` do it in private copies of
the session workspace (only what `train` wrote is copied), so they neither read nor change the shared bundle and do
not depend on which tests ran before.

| Test | Oracle | Written against |
|---|---|---|
| `test_decision_rules_do_not_depend_on_test_labels` | invariance: evaluate, calibrate and conformal run twice in private copies, once with the test labels permuted; every saved rule must be identical, and every test metric must differ, so the labels did reach the code | M01, M12; guards AUD-01 and AUD-03 |
| `test_history_matches_a_brute_force_reference` (hypothesis, 60 examples and one fixed) | brute force, one row at a time, integer amounts so equality is exact | M02, M03, M04 |
| `test_history_window_boundary_is_pinned` | hand computation at the 24/25-step boundary | M02 |
| `test_temporal_split_windows_are_disjoint_and_in_time_order` | set algebra on a frame with known quantiles | M16 |
| `test_stratified_split_puts_the_expected_fraud_count_in_each_part` | counts at a realistic base rate (100 frauds in 20,000 rows), five seeds | M14 |
| `test_same_seed_gives_identical_predictions_and_the_seed_matters` | bit equality, and a different seed must differ | M22 |
| `test_seed_variance_study_retrains_with_each_seed` | spy on the seed each retrain receives | M21 |
| `test_predictions_do_not_depend_on_pythonhashseed` | features, scores, rule and decisions from two fresh interpreters (PYTHONHASHSEED 1 and 123) | hash ordering |
| `test_cost_tuned_threshold_is_the_brute_force_optimum` (hypothesis) | brute-force cost minimum, on the inputs where the function is right | M20; found TST-03 |
| `test_balance_error_and_delta_features_by_hand` | hand computation of nine engineered features | M13 |
| `test_psi_by_hand_uses_the_reference_deciles` | hand computation (12.43 on the reference's bins; 3.65 on the new sample's) | M09 |
| `test_monitor_alert_rate_z_uses_the_batch_size` | binomial z by hand (4.0), stub model | M15 |
| `test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved` | known truth: 20,000 reference rows, a 5,000-row batch from the same distribution must be "ok", one with a feature moved by one standard deviation must alert and name it | M24 |
| `test_faithfulness_gate_number_tolerance` (5 cases) | both sides of the 0.1% tolerance | M10 |
| `test_isotonic_calibration_repairs_class_weight_inflation` | known truth: true probabilities, odds inflated 50 times | M23 |
| `test_conformal_coverage_matches_finite_sample_theory` (3 settings) | exact finite-sample coverage, Monte Carlo, two-sided | M07 |
| `test_deployed_decision_is_the_calibrated_three_way_rule` | the documented rule written out row by row; stub model and calibrator | M05, M06 |
| `test_out_of_distribution_rows_are_always_reviewed` | stub novelty scores | M18 |
| `test_chosen_review_band_respects_the_budget` (hypothesis) | budget and minimum cost checked on the table directly, not via `choose_band` | M19 |
| `test_ensemble_abstention_uses_the_ensembles_own_threshold` | spy on the threshold; recomputed from the saved members; single-model threshold set to a sentinel | M08 |
| `test_cli_and_api_give_the_same_decisions` | the two serving paths on one 60-row batch | serving skew |
| four strict expected failures | TST-03, TST-14, TST-07 (two) | pins |

Not written, on purpose: a second pin for the PSI blind spot on binary features (a02 pinned it as DR-08 in
`test_sprint_data_realism.py`), and history tests by deleting the future or reordering rows (a01 added them in
`test_sprint_methodology.py`). M11 (API key) and M17 (account identifier in the case-note facts) got no new test: the
existing security tests kill them directly.

### 5.3 Held-out mechanical mutants

⟦P:RANDOM_PROSE⟧

<!-- BEGIN:RANDOM_TABLE -->
<!-- END:RANDOM_TABLE -->

## 6. Do saved decision rules depend on the test labels?

`label_invariance.py` builds the tests' workspace twice (6,000 synthetic rows, seed 1), the second time with the
test split's labels replaced by a permutation of themselves, runs twelve modules in pipeline order in both (tune,
train, evaluate, calibrate, conformal, ood, attack `--harden`, uncertainty, thresholds, policy, experiments, release)
and compares everything they save.

<!-- BEGIN:LABELS_TABLE -->
<!-- END:LABELS_TABLE -->

Reading the table: no component of any saved bundle changes (models and ensemble members compared by their
validation scores, calibrators on a 2,001-point grid, novelty detectors by their scores, and every scalar rule). In
the JSON artifacts every choice is unchanged: both models' thresholds and validation costs, the tuned parameters,
the review band, the cost threshold, the chosen conformal alpha and quantiles, the novelty cutoff, the policy sweep's
bands and thresholds, all three segment-threshold policies, and the weighting experiment's thresholds. Every leaf
that differs is a measurement on the test split (metrics, costs, coverage, recalls under attack, flag rates of
groups that are defined by the test labels) or a timing (`fit_seconds`). Two things this check does not clear:

- `release.json`: `checks.*.passed` and `reasons.*` differ. The gate's verdict is computed from test-split metrics;
  that is AUD-33 (known, open), seen here from a different angle. The verdict itself was "hold" in both builds.
- The comparison covers what the modules save under `models/`, not their prose reports. a01's finding that
  `experiments.py:93` names the weighting winner by test cost is a statement in `reports/experiments.md`, which this
  check does not read.

Strength: for these twelve modules on this workspace, a convincing negative (a deterministic comparison; one
permutation is enough to expose a dependence unless it is on a statistic the permutation preserves, such as the
number of test frauds). It says nothing about modules not in the list (feedback, poison, drift, privacy, fairness,
stability, counterfactual, confidence, scorecard) or about choices made by a person looking at test results (AUD-23).

## 7. Isolation and order dependence

Runs (`experiments/results/a12-testing/isolation.json`; each compared test by test with the default-order run):

<!-- BEGIN:ISO_TABLE -->
<!-- END:ISO_TABLE -->

⟦P:ISO_PROSE⟧

**Hermeticity.** The default-order run changed, created and deleted no file in the repository tree (a snapshot of
size and modification time of every file before and after, excluding `.git`, bytecode and tool caches and this
audit's own result directories). The one thing the suite writes into the checkout is hypothesis's example database
(`.hypothesis/`, git-ignored). The harness disables pytest's cache plugin, so `.pytest_cache` was not exercised.

## 8. Runtime and proposed markers

<!-- BEGIN:RUNTIME -->
<!-- END:RUNTIME -->

In the fully shuffled runs the module-scoped benchmark smoke fixture is rebuilt each time pytest returns to that
file, which is why they take about half as long again as the default order.

Proposed markers (a proposal: registering markers needs `pyproject.toml`, which this sprint may not edit, and an
unregistered marker only warns, so none is used here):

- `slow`: over about 3 s on an idle machine: the benchmark smoke module, the `test_trust` tests that run a whole
  module (`uncertainty`, `feedback`, `poison`, `ablation`, `experiments`, `adversarial --harden`, `confidence`,
  `tune`), `test_sprint_defenses::test_harden_subset...`, and the subprocess tests.
- `subprocess`: tests that start a fresh interpreter (the two import checks, the fingerprint test, the hash-seed
  test); they also depend on PYTHONPATH and the venv.
- `workspace`: tests whose fixture closure includes `trained_workspace`; they share mutable state, and they are the
  ones a random-order job should exercise.
- `pin`: the strict expected failures, so CI can list open issues separately from regressions.

Register them in `[tool.pytest.ini_options] markers = [...]` with `--strict-markers`, so a typo fails instead of
silently selecting nothing. A `-m "not slow"` lane would then run the rest quickly, with the full suite as the gate.

Separately, `n_jobs=-1` (permutation importance in `evaluate.main`, the isolation forest, the random forest) makes
every suite run start one joblib worker per core (8 here); on a shared machine joblib's documented
`LOKY_MAX_CPU_COUNT` should cap them without a code change (not tried here).

## 9. Experiments and their uncertainty

| # | Experiment | Data | Result | Strength |
|---|---|---|---|---|
⟦P:EXPERIMENTS⟧

## 10. Claims invalidated or weakened

⟦P:INVALIDATED⟧

## 11. Claims that survived

Each holds on the code at the head, on synthetic data, under the checks named:

⟦P:SURVIVED⟧

## 12. Open uncertainties

⟦P:UNCERTAIN⟧

## 13. Recommended next steps

⟦P:NEXT⟧

## Appendix A: every test, classified

Generated by `scripts/sprint/a12-testing/classify.py` (labels by hand, joined with what pytest collects).

<!-- BEGIN:APPENDIX -->
<!-- END:APPENDIX -->

## Appendix B: reproduce

```bash
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
H=scripts/sprint/a12-testing; R=$PWD/experiments/results/a12-testing
$PY $H/run_all.py gate         # classification + the full suite in default order (with the repository snapshot)
$PY $H/run_all.py isolation    # every file alone, reversed, shuffled within files, fully shuffled (seeds 1 and 2)
$PY $H/run_all.py extras       # tuner on weak cells and on the baseline, label invariance, replay reference, pins
$PY -m pytest -q tests/test_sprint_testing.py     # the new tests (4 strict expected failures)

# mutation runs change source files: run them in a scratch copy, never in the worktree (bash, not zsh: $T must split)
rsync -a --exclude .git --exclude __pycache__ ./ /tmp/mut/ && cd /tmp/mut && C=<commit of the worktree>
T=$(ls tests/test_*.py | grep -v test_sprint_testing)
$PY $H/mutate.py --commit $C --tests $T --out $R/mutation_before.json     # 24 mutants vs the 26 existing files
$PY $H/mutate.py --commit $C --targeted --out $R/mutation_after.json      # each mutant vs its new test
$PY $H/mutate.py --commit $C --random 8 --seed 0 --out $R/mutation_random.json  # held-out mechanical mutants
cd - && $PY $H/build_doc.py    # the generated tables in this document (--check: exit 1 if they are stale)
$PY $H/record_results.py       # registry records
```
