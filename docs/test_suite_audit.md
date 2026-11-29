# Test-suite audit

_Sprint agent a12-testing, 2026-11-28. Audited: every file in `tests/` at the sprint head `969af5f` (26 test files
and `conftest.py`, ⟦N_COLLECTED⟧ collected tests), plus the tests this audit adds in `tests/test_sprint_testing.py`
(23 test functions, 29 collected). All data are synthetic: the session workspace the suite builds
(`tests/conftest.py`: `synth.generate(6000, 0.02, seed=1)`, a random 70/15/15 split with 18 test frauds) and, for one
check, the saved thresholds of the 300,000-row synthetic PaySim-shaped baseline. Nothing here was run on real PaySim,
and no number here is a model benchmark. Every number comes from a command in a "Reproduce" column or in Appendix B;
machine-readable results are in `experiments/results/a12-testing/` and the registry records in
`experiments/registry/a12-testing/`._

_This audit was done twice. A first pass (at `9e70ce6`: 22 test files, 249 tests) was cut off by a machine restart.
Its harness scripts, its draft and one result file (13 hand mutants against the full suite) survived; its new test
file and every other result file did not, because they lived in a scratch directory. The test file was rewritten and
every other experiment was run at `969af5f`; section 2 says which numbers come from which commit._

## 1. Summary

⟦SUMMARY⟧

## 2. Method

1. **Read every test** and label it with what it verifies (definitions in section 4). The labels live in
   `scripts/sprint/a12-testing/classify.py`, which joins them with what pytest collects and stops if a collected test
   has no label, so the table cannot go stale silently. It also records each test's fixture closure, to count the
   tests that depend on the shared session workspace.
2. **Hand mutation testing.** 23 realistic bugs: the ten the brief lists, plus leakage, data, monitoring, security and
   reproducibility bugs, and AUD-40's identity calibrator re-tested. Each is an exact text replacement in one source
   file (`scripts/sprint/a12-testing/mutate.py`). For each mutant the harness checks that the replaced text occurs
   exactly once, applies it, runs the tests with a JUnit report and restores the file. A mutant is *killed by* every
   test that went from passed or xfailed (in the unmutated run) to failed or error, so tests that already fail
   unmutated never count as kills. The mutants are applied in a scratch copy of the worktree, never in the worktree
   itself, and were never committed.
   - **M14-M23** ran against all 26 existing test files at `969af5f` (`mutation_before.json`).
   - **M01-M13** ran against the 22 test files of `9e70ce6` in the first pass (`mutation_before_9e70ce6.json`). They
     were not run against the whole suite again. Instead, at `969af5f`, each mutant killed at `9e70ce6` was run
     against the tests that killed it there, and each earlier survivor against the five test files added or changed
     since (`mutation_confirm.json`): that confirms every earlier kill and gives the new files their chance at the
     earlier survivors. What it cannot show is a test in one of the 21 unchanged files that kills at `969af5f` but
     did not at `9e70ce6`; the source files the 13 mutants touch did not change in between except `sequence.py`
     (M02-M04) and `narrate.py` (M10), and all four of those were already killed.
3. **New tests** were written against the survivors and against weak spots found while reading. Each mutant was then
   run against the new test (or tests) written for it (`mutate.py --targeted`, `mutation_after.json`), including the
   mutants the existing suite already kills, so that every row of the table says whether the test meant for it works.
4. **Held-out mutants.** A score on mutants the tests were written for is partly by construction. After the new tests
   were committed, mutants were drawn by a fixed rule (`random_mutants.py`: every comparison, `+ - *` and small
   integer constant inside the decision-path functions, one whole source line each, sampled with seed 0) and run
   against the full suite including the new tests; each kill is attributed to existing or new tests.
5. **Label invariance.** The tests' workspace was built twice, identically except that the test split's labels were
   permuted in the second, twelve pipeline modules were run in both, and every saved artifact was compared
   (`label_invariance.py`): a model, threshold, calibrator, band, quantile or cutoff that differs is a leak of test
   labels into a decision rule.
6. **Isolation.** The suite was run in the default order (the reference, with a snapshot of every file in the
   repository before and after the run), each file alone in a fresh process, and with the files and the tests inside
   each file shuffled by a seeded plugin (`shuffle_plugin.py`, `isolation.py`). Outcomes were compared test by test
   with the reference. A full shuffle of all tests (module fixtures rebuilt between tests) was not run: it rebuilds
   the benchmark smoke fixture many times, and the machine had no room for it.
7. **Runtime** comes from the JUnit times of the reference run.

The machine was shared with about twenty agents (load average 10-20 on 8 cores, four compute slots, minutes of
queueing per process), so absolute times are several times what an idle machine gives (the brief's baseline suite
took 71 s at `4e2fb2f`, with 106 tests); shares of the total are the more stable figure.

## 3. Findings

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
⟦FINDINGS⟧

### TST-01: the sprint head is red, and one pin can never flip

The integration commit `9e70ce6` fixed A05-03b (documents credited the OOD detector with catching `combined_attack`)
in `report.py`, `model_card.py` and `threat_model.py`, but left the three strict expected-failure pins a05 wrote for
it in `tests/test_sprint_defenses.py:250-275`. Two of them now pass, and strict mode turns an unexpected pass into a
failure: the head fails `test_report_summary_does_not_say_ood_catches_combined_attack` and
`test_model_card_does_not_say_ood_catches_combined_attack` with `[XPASS(strict)]`. The third,
`test_threat_model_does_not_say_ood_catches_combined_attack`, still xfails, for a reason that no longer holds: the
fixed text names `combined_attack` in order to say that the detector does not catch it, and the pin asserts that the
string does not occur at all. That can never be true of the fixed text, so this pin will report the issue as open
forever. Where the same integration fixed three a13 pins (`e058de3`, `eb8430f`), it removed their markers; here it
did not. Consequences: the commit rule every specialist was given ("commit only when the full suite passes") cannot
be met on this base, CI (`uv run pytest -q`) would fail on merge, and any new failure hides among two known ones.
Fix (a05's file, so proposed, not made): drop the two markers, which turns those tests into regression tests, and
assert on the verdict in the third, e.g. `catches = next(s for s in measured.split(";") if
s.strip().startswith("catches"))` then `assert "combined_attack" not in catches`, and drop its marker. This audit's
commits were made with exactly these two failures and nothing else failing.

### TST-03: `tune_threshold` miscosts thresholds that flag no fraud (new)

`evaluate.tune_threshold` (`evaluate.py:31-41`) rebuilds false positives from the precision-recall curve as
`tp / precision - tp`, and sets them to 0 where precision is 0. Precision is 0 exactly at the thresholds that flag
legitimate rows but no fraud, so those thresholds are costed as if nothing were flagged (`c_fn * n_pos`). When no
threshold beats missing every fraud, the argmin can land on one of them: it returns a threshold that blocks legitimate
traffic and catches nothing, and reports the cost of flagging nothing instead of its own. Minimal case:
`y = [1, 0, 0, 0]`, `p = [0.1, 0.9, 0.8, 0.7]`, equal costs. It returns 0.7 with a reported cost of 1; the true cost at
0.7 is 4 (three false blocks, one miss), the best threshold that flags anything costs 2 (0.9), and flagging nothing
costs 1. The earlier audit's table calls this function "sound" (`docs/independent_audit.md:86`).

Reach: 11 call sites in 10 modules (evaluate, drift, adversarial, uncertainty, poison, experiments, feedback,
thresholds twice, adaptive_attack, benchmark runner) plus `scripts/audit_reproduce.py`. At the default costs (10:1)
the bug needs a model with no cut-off above precision 1/11, so the main artifacts are not affected: on the baseline's
validation split the tuned costs are 66 (HGB), 148 (RF) and 400 (LR) (`models/thresholds.json`), all found at
thresholds that catch frauds. It can bite on weak, attacked or poisoned models, on segment thresholds
(`thresholds.py` tunes per segment once a segment has 5 frauds), and at cost ratios where flagging is rarely worth it;
I did not find an artifact where it does. The new brute-force property test is restricted to inputs where the top
score belongs to a fraud (there the function is exact, 60 generated cases); the bug is pinned by a strict expected
failure. Fix (proposal): count both directly, e.g. `fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)`,
`fp = fpr * n_neg`, `tp = tpr * n_pos`; `roc_curve`'s first threshold is +inf, so "flag nothing" becomes a candidate.

### TST-14: `thresholds.evaluate` crashes when a policy has no false positive (new)

`fairness.audit` builds its disparity summary only for segments where the overall false-positive rate is positive
(`fairness.py:76`). With no false positive at all it returns an empty frame with no columns, and
`thresholds.evaluate` then evaluates `summary.segment` (`thresholds.py:71`) and raises `AttributeError`, although its
next two lines already handle a missing segment (`if len(seg) else float("nan")`). The tests' own workspace reaches
this under an unstratified split (mutant M14: `test_threshold_policies_equalise_fpr` failed with this traceback, in
both passes); the pin reproduces it with every score 0. On the 300,000-row baseline every policy has false
positives, so the shipped report is unaffected. Fix (proposal): `seg = summary[summary.segment == segment] if
len(summary) else summary`.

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
oracles, use of the shared workspace, assertions that only run in some test orders, and loose bounds. Counts are of
test functions (collected cases, which count each parameter set, in brackets):

⟦CLASS_TABLE⟧

What reading every test showed:

- **One shared, mutable workspace.** A single session fixture (`conftest.trained_workspace`) holds the splits and
  models; ⟦N_WS⟧ test functions depend on it, and five `main()`s write `best.joblib` in it (evaluate, train,
  calibration, conformal, ood; the last three attach a calibrator, conformal quantiles or a detector). What a test
  exercises depends on what ran before it.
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
  (`test_trust.py:196-197`); ECE < 0.5; temporal PR-AUC > 0.3; recall > 0.7 measured on the whole raw file, 70% of
  which is training data (TST-08); stratification within 2 points at a 10% base rate.
- **Tautologies.** `test_counterfactual_search_flips_detected_frauds` asserts that edited fields are in
  `counterfactual.MUTABLE`, the list the search iterates over; `test_replay_detects_population_shift` asserts
  `not days.loc[~days.shifted, "shifted"].any()`, which is true by construction.
- **Strong parts, almost all added during the sprint.** `test_sprint_stats.py` checks exactness against scikit-learn
  and brute force, and coverage against theory by Monte Carlo. `test_sprint_redteam.py` re-implements the history
  features (a ledger) and the deployed stack independently, on its own in-memory world, with no shared state.
  `test_sprint_defenses.py` does the decision accounting by hand and requires its stack re-implementation to equal
  `predict.score`. `test_sprint_security.py` uses concrete payloads down to ASGI-level body streaming.
  `test_sprint_methodology.py` checks history causality by deleting the future, bit for bit. These files account for
  most of the kills below that the pre-sprint files miss.

## 5. Mutation testing

### 5.1 Hand-written mutants against the existing suite

Each row is one bug, applied alone. "Killed by" lists the tests that went from passing (or xfailing) to failing;
the right-hand column is the result of the new test written for that mutant, run alone against it.

⟦MUT_SCORES⟧

⟦MUT_TABLE⟧

A kill is *direct* when the failing test checks the contract of the code the mutant changed, and *incidental* when
it failed only because a number on the tiny workspace moved past a loose bound.
⟦INCIDENTAL⟧
Incidental kills are real, but they are luck: they depend on the 6,000-row workspace and would not survive a
different seed or a slightly smaller bug.

Why the survivors survived:

⟦WHY⟧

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
| `test_faithfulness_gate_number_tolerance` (5 cases) | both sides of the 0.1% tolerance | M10 |
| `test_isotonic_calibration_repairs_class_weight_inflation` | known truth: true probabilities, odds inflated 50 times | M23 |
| `test_conformal_coverage_matches_finite_sample_theory` (3 settings) | exact finite-sample coverage, Monte Carlo, two-sided | M07 |
| `test_deployed_decision_is_the_calibrated_three_way_rule` | the documented rule written out row by row; stub model and calibrator | M05, M06 |
| `test_out_of_distribution_rows_are_always_reviewed` | stub novelty scores | M18 |
| `test_chosen_review_band_respects_the_budget` (hypothesis) | budget and minimum cost checked on the table directly, not via `choose_band` | M19 |
| `test_ensemble_abstention_uses_the_ensembles_own_threshold` | spy on the threshold; recomputed from the saved members; single-model threshold set to a sentinel | M08 |
| `test_cli_and_api_give_the_same_decisions` | the two serving paths on one 60-row batch | serving skew |
| three strict expected failures | TST-03, TST-14, AUD-39's open part | pins |

Not written, on purpose: a second pin for the PSI blind spot on binary features (a02 pinned it as DR-08 in
`test_sprint_data_realism.py`), and history tests by deleting the future or reordering rows (a01 added them in
`test_sprint_methodology.py`). M11 (API key) and M17 (account identifier in the case-note facts) got no new test: the
existing security tests kill them directly.

### 5.3 Held-out mechanical mutants

⟦RANDOM⟧

## 6. Do saved decision rules depend on the test labels?

⟦LABELS⟧

## 7. Isolation and order dependence

Runs (`experiments/results/a12-testing/isolation.json`; each compared test by test with the default-order run):

⟦ISO_TABLE⟧

⟦ISO_TEXT⟧

**Hermeticity.** ⟦HERMETIC⟧

**TST-07: one test reads real artifacts when they exist (AUD-39's open part, new evidence).** `monitor.REFERENCE_PATH`
is bound to the repository's `models/` when `monitor` is imported (`monitor.py:23`), and `replay.main` uses that file
if it exists (`replay.py:194`). This worktree has none, so here `test_replay_detects_population_shift` builds a
reference from the workspace's validation split. The main checkout has one (written by `make monitor` for the
300,000-row model: 45,000 validation rows, threshold 0.6053), so the owner's local runs of the same test compare the
6,000-row test model with the 300,000-row model's reference. ⟦REPLAY⟧ The test still passes either way, because it
only checks the shifted days and the lag; its other assertion (`not days.loc[~days.shifted, "shifted"].any()`) is
true by construction. Pinned by a strict expected failure in the new file.

## 8. Runtime and proposed markers

⟦RUNTIME⟧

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
⟦EXPERIMENTS⟧

## 10. Claims invalidated or weakened

⟦INVALIDATED⟧

## 11. Claims that survived

Each holds on the code at the head, on synthetic data, under the new tests:

⟦SURVIVED⟧

## 12. Open uncertainties

⟦UNCERTAIN⟧

## 13. Recommended next steps

⟦NEXT⟧

## Appendix A: every test, classified

Generated by `scripts/sprint/a12-testing/classify.py` (labels by hand, joined with what pytest collects).

⟦APPENDIX⟧

## Appendix B: reproduce

```bash
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
H=scripts/sprint/a12-testing; R=$PWD/experiments/results/a12-testing
$PY $H/run_all.py gate         # classification + the full suite in default order (with the repository snapshot)
$PY $H/run_all.py isolation    # every file alone, shuffled within files (add `all` in isolation.py for a full shuffle)
$PY $H/run_all.py extras       # label invariance, replay reference, pin stability
$PY -m pytest -q tests/test_sprint_testing.py     # the new tests (3 strict expected failures)

# mutation runs change source files: run them in a scratch copy, never in the worktree
rsync -a --exclude .git --exclude __pycache__ ./ /tmp/mut/ && cd /tmp/mut && C=<commit of the worktree>
$PY $H/mutate.py --commit $C --tests $(ls tests/test_*.py | grep -v test_sprint_testing) --out $R/mutation_before.json
$PY $H/mutate.py --commit $C --targeted --out $R/mutation_after.json            # each mutant vs its new test
$PY $H/mutate.py --commit $C --random 8 --seed 0 --out $R/mutation_random.json  # held-out mechanical mutants
$PY $H/mutate.py --commit $C --confirm-from $R/mutation_before_9e70ce6.json --only M01 ... M13 \
    --tests <the five files added or changed since 9e70ce6> --out $R/mutation_confirm.json
cd - && $PY $H/tables.py       # the tables in this document
$PY $H/record_results.py       # registry records
```
