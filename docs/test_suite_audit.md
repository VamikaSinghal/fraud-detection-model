# Test-suite audit

_Sprint agent a12-testing, 2026-12-12. Audited: every file in `tests/` at the sprint head `653e707` (32 test files
and `conftest.py`: 491 collected tests, 410 test functions), plus the tests this audit adds in
`tests/test_sprint_testing.py` (25 test functions, 31 collected; the mutation and isolation runs were made before
the last of them, a pin, was added, so they count 30 of these and 521 tests in all). Data: synthetic throughout
(the session workspace the suite builds, `tests/conftest.py`: `synth.generate(6000, 0.02, seed=1)`, a random 70/15/15 split with 18 test
frauds; and, for one check, the 300,000-row synthetic PaySim-shaped baseline), with one exception that is labelled
where it appears: finding TST-03 was checked on twelve cells of the committed benchmark for `ulb_creditcard`, which is
real data. Nothing here was run on real PaySim, and no number here is a model benchmark. Every number comes from a
command in a "Reproduce" column or in Appendix B; machine-readable results are in
`experiments/results/a12-testing/`, registry records in `experiments/registry/a12-testing/`. Tables between
`BEGIN`/`END` markers are generated from the result files by `scripts/sprint/a12-testing/build_doc.py`._

_Corrected after an independent verification of the branch head `1775d4b` (section 14). Numbers attributed to
"independent verification" come from the verifier's report; it left no script in this repository, so they are
quoted here, not re-run. The verifier's recommendation was to merge after wording fixes; section 14 lists what it
confirmed, what it did not check and where each correction was made._

_Which commit each number belongs to. This audit was written in several sessions (machine restarts and a pause cut
off the earlier ones), first against the sprint head `969af5f` (26 test files). The sprint head then moved to
`653e707`: six more test files and changes to 15 source modules. This branch merged it, and the classification, the
three mutation runs, the isolation runs, the label-invariance check, the replay experiment and the pin-stability
check were all run again on the merged code (the mutation runs on a scratch copy of `26d24b8`; the others in the
worktree at the commits their result files record). Two experiments were not repeated, because nothing they depend on
changed: the threshold tuner on the benchmark cells and on the baseline (`evaluate.py`, `train.py`, the benchmark
package and its results are byte-identical between `969af5f` and the head: `git diff --quiet 969af5f HEAD -- <those
paths>`). The independent verification has since re-run the first of them at the branch head and reproduced every
number in its result file; the second was read, not re-run. The earlier mutation results are kept for comparison
under the commit they were measured at (`mutation_before_969af5f.json`, `mutation_after_c083165.json`,
`mutation_random_c083165.json`, and the first session's `mutation_before_9e70ce6.json`); section 5.1 compares them
with the current ones._

_Not covered: the sprint branch after `653e707`. While these runs were in progress the sprint branch moved on (first
to `1431b4c`, a06's operations audit), and for the correction pass this branch merged it seven times, without conflict
(`worktree-sprint` at `c488089`, `6b313c5`, `a9c522a`, `2a80c35`, `b1e3d6b`, `8afcea0` and `a5bfe11`): a06's
`ops_sim.py` and its test files, the corrections of the verified audits, orchestrator fixes (the content-based model
fingerprint in `lineage.py`, and the generated documents restating the verified findings, with a new test file), a18's
baseline comparison (a new module, `baselines.py`, a change to `experiments.py` and a new test file), a09's fairness
corrections (in `thresholds.py`, which fixes TST-14, and in `fairness.py`) and a20's portfolio review (README and
documentation, and a new test file; no source change). Nothing in this document describes those commits except where
it says so. The tests they add or rename (135 test functions and 374 collected cases, in seven new files and ten
changed ones: 103 and 309 in a collection after the merge of `8afcea0`, which collected 830 tests, plus a20's new
file, 32 functions and 65 cases counted from its source) are not classified, not run against the mutants and not in
the isolation runs, and `classify.py` now stops on them ("unlabelled tests"), which is what it is for. Three tests
labelled here no longer exist under those names (a01's two pins, rewritten as
`test_weighting_study_recommendation_does_not_depend_on_test_results` and
`test_privacy_leaf_recommendation_does_not_depend_on_test_results` and still pins; a03's C1 pin
`test_benchmark_c1_verdict_uses_a_test_of_the_difference`, replaced by an ordinary test), and five tests labelled here
as pins are ordinary tests since their fixes (a15's SHAP-figure pin and REP-03 fingerprint pin, a13's two SEC-07
fingerprint pins, and this audit's own TST-14 pin, whose marker was removed when a09's fix made it pass): section 4
and Appendix A describe `653e707`. The full suite was not run to completion on this branch after the last three merges (section 14
says why and what was run instead); at its merge into `worktree-sprint` (`352204a`, 26 December) it gave 879 passed,
4 skipped, 45 xfailed, 0 failed. Of the source files the mutants change, the merges changed `narrate.py` and
`api.py` (the lines of M10, M17 and M11 moved, their text did not; section 5.1) and a docstring in `ood.py`; the last
three merges changed none of them. Three files cited here changed in those three merges: `thresholds.py` (a09's fix of
TST-14, at the line this audit cites as `:95`; line 65, the per-segment tune of TST-03, did not move), `fairness.py`
(a report footnote below line 98, which did not move) and `experiments.py` (a18; the line a01 cites as `:93` is now
`:113`). These cited files are unchanged: `evaluate`, `release`, `monitor`, `replay`, `runlog`, `train`, the benchmark
package and its results, `tests/conftest.py`, `test_trust.py`, `test_audit_regressions.py` and
`test_sprint_calibration.py` (`git diff --quiet 653e707 HEAD -- <path>`). Twelve of the 32 existing test files did
change; the kill lists in section 5 describe them as they were at `26d24b8`. References updated for the merges: a
twelfth `tune_threshold` call site in `ops_sim.py` and a18's pin of TST-03's second limit (TST-03), the moved test of
TST-01, the API's moved `/monitor` line (TST-07), TST-14's status (fixed upstream), a01's renamed pin (section 5.1)
and a01's moved `experiments.py` line (section 6)._

## 1. Summary

1. **Seven specific bugs pass every existing test, two of them leaks of the test labels into a decision rule
   (TST-02).** I wrote 24 hand mutants and chose them myself, partly at places I already suspected were untested
   (M08, for example, puts back a bug that was fixed without a test), so "17 of 24 killed" describes these bugs and
   is not an estimate of how many real bugs the suite would miss. The closer thing to an unbiased score is the
   held-out sample drawn by a fixed rule (section 5.3): 5 of 8 mechanical mutants killed, all five by the existing
   tests (Wilson 95% interval 0.31-0.86), which is too few to settle a rate. What the hand mutants establish is the
   list. The 32 existing test files at the sprint head let through the decision threshold tuned on the test labels
   (M01), the calibrator fitted on the test labels (M12), a temporal split whose test window overlaps validation
   (M16), the threshold tuner misaligned by one (M20), a seed study that ignores its seeds (M21), PSI binned on the
   wrong sample (M09) and the ensemble scored at the single model's threshold (M08, the AUD-30 bug put back).
   Independent verification re-applied five of these (M01, M09, M12, M16, M20): the 32 files still pass and the
   new test written for each fails; it did not re-run M08, M21 or the 17 kills. Of the 17 killed mutants, the 12
   files that pre-date the sprint kill 10; M14 (an unstratified split) is killed only by accident, and four are
   killed by a single test function each. The same mutants were run at `969af5f`, six test files earlier:
   13 killed then, and the four gained since (M15, M19, M22, M23) are each killed only by tests in one file merged
   in between, three of them by a single test function. The new tests kill all seven survivors, which is by
   construction; on the held-out sample they add no kill that the existing tests do not already make, and the
   three held-out mutants that survive everything are an unspecified constant and an untested edge case.
2. **The cost-threshold tuner miscosts thresholds on weak models (TST-03, new).** `evaluate.tune_threshold` costs
   every threshold that flags legitimate rows but no fraud as if it flagged nothing. Three committed benchmark
   cells show it, and all three are a degenerate model rather than a typical operating point: `ulb_creditcard`
   (real data) with its one common feature (`amount_pct`), temporal split, seeds 0-2, test PR-AUC 0.004 at a test
   fraud rate of 0.13%. There the tuner reported a validation cost of 240 where the true cost was 279, 270 and 296,
   and on test the "cost-optimal" threshold costs 841, 826 and 870 against 750 for flagging nothing (0 of 75 frauds
   caught, 76-120 legitimate rows blocked). The 300,000-row baseline is not affected: its three saved thresholds
   are the brute-force optimum. Pinned by a strict expected failure. Measured here at `969af5f`. Independent
   verification confirmed the defect on the minimal case, re-ran the benchmark check at the branch head with
   identical numbers, and found that the reported cost differs from the true cost in 264 of 2,000 random weak
   models at the default 10:1 costs; it read the baseline result without re-running it.
3. **Outcomes depend on test order, and a random-order run would be red (TST-05).** File order does not matter
   (reversed: no difference). Test order does: each of four shuffles changed an outcome. One `test_trust` test
   fails with `KeyError` whenever it runs after another test of the same file that appends to the run log it reads
   (three of the four shuffles; reproduced directly with two test ids, here and by the independent verification;
   new, pinned). The AUD-09 pin has three outcomes depending on order: expected failure, skip, and in one full
   shuffle an unexpected pass, which strict mode reports as a failure. And one result-file guard is skipped
   whenever a test that uses the session workspace has run before it, because that fixture moves `config.ROOT` and
   the guard looks for its file there. In the default order that is always the case, and it was the case in all
   six full runs made here; when its file runs alone, the guard passes (both confirmed by the independent
   verification). An earlier draft of this audit said shuffling inside files changes nothing; that rested on
   shuffles that happened to keep the two `test_trust` tests in file order.
4. **No component of the five saved bundles depends on the test labels (survived).** With the test labels replaced
   by a permutation and twelve pipeline modules re-run, all 27 components of the five saved bundles and every saved
   choice (thresholds, calibrator, review band, conformal alpha and quantiles, novelty cutoff, tuned parameters,
   segment thresholds) are identical; only test-split measurements change, apart from the release gate's per-check
   results, which it computes from the test split (AUD-33; section 6). A new test keeps the three central modules
   that way.
   Independent verification ran that test, not the twelve-module check: it passes on the clean code and fails
   under M01 and M12, so it discriminates. The result for the other nine modules rests on this audit's single run
   (`label_invariance.json`).
5. **What "passed" counts.** Of the 138 test functions in the six files merged after `969af5f`, 69 test the package
   and 12 pin open issues in it; 43 test study code under `scripts/sprint/`, and 14 assert only on stored result
   files or on a document's text. The 14 do not exercise the package (none failed under any of the 32 mutants).
   The 43 are mixed: those that require a second implementation to agree with the package are among the best
   mutant killers in the suite, and two mutants (M13, M15) are killed only by tests that compare a study script
   with the package. These counts are one reader's labels and were not checked independently.
6. **The replay test's "detected on day 0" is not detection (TST-07).** In the tests' workspace the label-free
   monitor alerts on all 15 days before the replayed shift (25-37 rows a day; a feature PSI above the alert level on
   every one of them), so alerting on the day the shift starts shows nothing; the independent verification ran the
   pin with `--runxfail` and it fails with "15 of 15". This is AUD-32 (noisy on small windows) seen from inside the
   suite, and it is a weakness of that test, not of the suite as a whole: a monitor that always alerts (M24) is
   killed by other tests.
7. **The red head is fixed (TST-01).** At `969af5f` two strict pins that had outlived their fix failed the suite.
   The merged head fixed them the way this audit proposed; the full suite passes there. The same thing then
   happened to two of this audit's own pins: AUD-39's open part was fixed by a07 (that pin was removed), and
   TST-14 by a09 (that pin's marker was removed and the test kept).
8. **Two hypotheses of this audit were refuted.** The data-dependent pins (AUD-08, AUD-09) do not flip on data
   alone: 0 of 6 generator seeds. And an earlier draft's "no artifact shows TST-03" was wrong (item 2).
9. **Runtime.** Two benchmark smoke tests take 16% of the suite's test time and the ten slowest tests 43% (shares
   from one default-order run). Absolute time moves with machine load and is not worth quoting: 127 s of test time
   here (133 s wall), while the independent verification's full run at the branch head (one test more) took 391 s.
   Markers are proposed in section 8, not added (they need `pyproject.toml`).

What the owner most likely did not know: items 1 (which bugs pass, measured reproducibly), 2, 3 and 5.

The independent verification (section 14) confirmed items 2, 3 and 6 and the TST-14 crash (for item 3 it reproduced
parts a and d and read b and c in `isolation.json` and the code), partially confirmed items 1 and 4, and did not check
items 5, 7 and 8 or the runtime shares of item 9; it found the full suite passing at the branch head (474 passed, 4
skipped, 44 xfailed) and lint clean. Its recommendation was to merge after wording fixes, which this version makes.
After this branch merged the later sprint head, the full suite passed there at the fourth merge (`2a80c35`: 760
passed, 4 skipped, 42 xfailed); after the last three merges it could not be run to completion here (section 14), and at the
branch's merge into `worktree-sprint` (`352204a`) it gave 879 passed, 4 skipped, 45 xfailed, 0 failed. No
experiment in this document was re-run on the merged code, only the suite and a collection of its tests (see the note
under the title). One finding has been fixed upstream since the verification: a09 made the change proposed for TST-14
(section 3), so that pin is an ordinary test now.

## 2. Method

1. **Read every test** and label it with what it verifies (definitions in section 4). The labels live in
   `scripts/sprint/a12-testing/classify.py`, which joins them with what pytest collects and stops if a collected test
   has no label, so the table cannot go stale silently. It also records each test's fixture closure, to count the
   tests that depend on the shared session workspace.
2. **Hand mutation testing.** 24 hand-written bugs: the ten the brief lists, plus leakage, data, monitoring, security
   and reproducibility bugs, AUD-40's identity calibrator re-tested, and one (M24) added after the replay experiment
   (section 7) suggested it. I chose them, and some were aimed at places I already suspected were untested (M08
   puts back AUD-30, which was fixed without a test; M23 is the identity calibrator that AUD-40 found the tests let
   through; M24 is a gap the replay experiment suggested, which turned out to be covered). The kill count therefore
   describes these 24 bugs, not the suite's detection rate; the held-out mutants of item 4 are the check on that.
   Each is an exact text replacement in one source file (`scripts/sprint/a12-testing/mutate.py`). For each mutant
   the harness checks that the replaced text occurs exactly once, applies it, runs the tests with a JUnit report and
   restores the file. A mutant is *killed by* every test
   that went from passed or xfailed (in the unmutated run) to failed or error, so tests that already fail unmutated
   never count as kills; a run that produces no test outcomes is recorded as inconclusive, never as a survivor. The
   mutants were applied in a scratch copy of the worktree, never in the worktree itself, and were never committed.
   All 24 ran against all 32 existing test files (`mutation_before.json`; 57 minutes). The scratch copy is not a
   git checkout, which makes one test fail there unmutated (TST-13); it is excluded from kills like any other test
   that fails unmutated.
3. **New tests** were written against the survivors and against weak spots found while reading. Each mutant was then
   run against the new test (or tests) written for it (`mutate.py --targeted`, `mutation_after.json`), including the
   mutants the existing suite already kills, so that every row of the table says whether the test meant for it works.
4. **Held-out mutants.** A score on mutants the tests were written for is partly by construction. Mutants were
   therefore also drawn by a fixed rule (`random_mutants.py`: every comparison, `+ - *` and small integer constant
   inside the decision-path functions, one whole source line each, sampled with seed 0) and run against the full
   suite including the new tests; each kill is attributed to existing or new tests.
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

The machine was shared with other sessions (two compute slots, memory-bound), so absolute times are above what an
idle machine gives (the brief's baseline suite took 71 s at `4e2fb2f`, with 106 tests); shares of the total are the
more stable figure. The independent verification's full run at the branch head (522 tests, one more than the run
here) took 391 s, about three times the 133 s here.

## 3. Findings

Severity is for the test suite and what it lets through, on synthetic data unless stated. "New" means not in
`docs/audit_findings.json`.

| ID | Severity | Finding | Evidence | Reproduce | Status | Independent verification |
|---|---|---|---|---|---|---|
| TST-01 | HIGH (when found) | At `969af5f` the sprint head failed its own suite: two strict pins had outlived their fix, a third could never flip | `pytest -q` at `969af5f`: 2 failed, both `XPASS(strict)` (`tests/test_sprint_defenses.py`); at the merged head the same command has no failure | recorded: the unmutated run in `mutation_before_969af5f.json` (`baseline.outcomes`: both tests `failed`); the markers: `git show 969af5f:tests/test_sprint_defenses.py` | **fixed upstream** (in `653e707`: both markers removed, the third assertion rewritten, as this audit proposed); the process point stands | not checked (the full suite passes at the branch head, which is consistent with "fixed") |
| TST-02 | HIGH | 7 of 24 hand-written bugs pass all 32 existing test files (11 of 24 passed the 26 files at `969af5f`). The 24 were chosen by the auditor, partly at suspected gaps, so 7 of 24 is not a miss rate; on held-out mechanical mutants drawn by a fixed rule the existing tests kill 5 of 8 (Wilson 95% interval 0.31-0.86, section 5.3). The survivors include test-label leakage into the threshold (M01) and into the calibrator (M12), an overlapping temporal split (M16) and a misaligned threshold tuner (M20). Of the killed mutants, M14 is killed only by accident and four by a single test function each | `mutation_before.json`, `mutation_before_969af5f.json`, section 5.1 | Appendix B (`mutate.py`) | open in the existing files; closed by the new tests for these mutants; extends AUD-40 with a reproducible harness | partially confirmed: M01, M09, M12, M16 and M20 applied together (the replacements in `mutate.py`): the 32 existing files gave 447 passed, 4 skipped, 40 xfailed, so all five survive, and the four targeted new tests all failed; one at a time, M01 and M12 fail `test_decision_rules_do_not_depend_on_test_labels` and M20 fails `test_cost_tuned_threshold_is_the_brute_force_optimum`. M08, M21 and the 17 killed rows were not re-run |
| TST-03 | MEDIUM | `evaluate.tune_threshold` sets false positives to 0 where precision is 0 (`evaluate.py:37`): thresholds that flag only legitimate rows are costed as flagging nothing, and "flag nothing" is never a candidate. The only committed artifacts shown to be affected are three cells of a degenerate one-feature model (test PR-AUC 0.004), not a typical operating point; the shipped thresholds are unaffected, and the other callers' artifacts were not searched | minimal case returns threshold 0.7 at reported cost 1, true cost 4; benchmark `ulb_creditcard` (REAL data) temporal/common (one feature, `amount_pct`; test PR-AUC 0.004 at a fraud rate of 0.13%), 3 of 3 seeds: reported validation cost 240, true 279 / 270 / 296; test cost 841 / 826 / 870 vs 750 for flagging nothing; all 12 re-run cells reproduce `within.json`; baseline thresholds unaffected (3 of 3 optimal) | `$PY scripts/sprint/a12-testing/threshold_on_weak_model.py`; `threshold_on_baseline.py`; pin `test_tune_threshold_counts_false_positives_where_no_fraud_is_flagged` | open; new; pinned | confirmed: `evaluate.py:37`; the minimal case (0.7 at reported cost 1, true cost 4); the reported cost differs from the true cost in 264 of 2,000 random weak models at 10:1 costs; `threshold_on_weak_model.py` re-run at the branch head reproduces its JSON exactly, and `within.json` shows recall 0, precision 0 and cost 841 / 826 / 870 for those rows. The baseline claim was checked by reading `threshold_on_baseline.json`, not re-run |
| TST-07 | LOW | `test_replay_detects_population_shift` asserts that the monitor alerts on the day the shift starts, but in the tests' workspace it alerts on all 15 days before the shift too, with the workspace's own reference and with the 300,000-row model's reference alike | `replay_reference.json`: pre-shift alert days 15 of 15 with both references; 25-37 rows a day; a feature PSI over 0.25 on 15 of 15 days | `$PY scripts/sprint/a12-testing/replay_reference.py`; pin `test_replay_monitor_is_not_already_alerting_before_the_shift` | open; new evidence for AUD-32 and AUD-12; pinned. AUD-39's open part (which reference file is read) was closed by a07 | confirmed: the pin, run with `--runxfail`, fails with "15 of 15" (every pre-shift day alerts); `replay_reference.py` not re-run |
| TST-05 | MEDIUM | Outcomes depend on test order. (a) `test_trust.py::test_runlog_records_training` fails with `KeyError: 'best'` whenever it runs after `test_release_gate_compares_and_promotes`, which appends a promotion record to the run log whose last line the first one reads. (b) The AUD-09 pin is an expected failure in the default order, a skip when no earlier test has attached a calibrator, and an unexpected pass (a failure under strict mode) in one full shuffle. (c) Two `test_trust` tests run their main assertion only if an earlier test attached a calibrator. (d) `test_sprint_calibration.py::test_results_files_carry_the_numbers_the_document_quotes` is skipped whenever a test that uses the session workspace has run before it (always, in the default order) and passes when its file runs alone | `isolation.json`: (a) failed in `within_1`, `within_2` and `all_1`, the three shuffles that put the two in that order; (b) skipped in `within_1`, `XPASS(strict)` in `all_2`; (d) skipped in the default-order run and all five other full runs, passed in the per-file run; `test_trust.py:246`, `release.py:186`, `test_audit_regressions.py:171`, `test_trust.py:342`, `:369`, `test_sprint_calibration.py:327` | (a) `$PY -m pytest -q -p no:cacheprovider tests/test_trust.py::test_release_gate_compares_and_promotes tests/test_trust.py::test_runlog_records_training` (1 failed, 1 passed); pin `test_runlog_test_does_not_depend_on_running_before_the_release_test`; the rest: `run_all.py gate isolation` | open; (a) and (d) are new, (a) is pinned; the random-order CI job AUD-39 asked for does not exist, and it would be red | confirmed; (a) and (d) reproduced directly: the two test ids give 1 failed (`KeyError: 'best'`) and 1 passed; `test_sprint_calibration.py` alone gives 25 passed, and run after a `trained_workspace` test, the two together give 25 passed and 1 skipped (the guard). (b) and (c) were read in `isolation.json` and the code, not re-run |
| TST-14 | LOW (when found) | `thresholds.evaluate` raised `AttributeError` when a policy had no false positive on the scored rows (`thresholds.py:95` at `653e707`) | reproduced with every score 0; reached by the suite's own workspace under mutant M14 | `test_threshold_policy_report_survives_a_policy_with_no_false_positives` (a strict pin until the fix) | new; **fixed upstream since**: a09's correction pass found the same crash (its FAIR-16) and made the change proposed here (`thresholds.py:94-96`, merged at `8afcea0`); the pin then passed, so its marker was removed and the test kept | confirmed: the pin, run with `--runxfail`, raises `AttributeError: 'DataFrame' object has no attribute 'segment'` from `thresholds.py:95` (at the branch head `1775d4b`, before the fix) |
| TST-12 | LOW | Three leakage regression tests compute their expected value with the function under test (`choose_band`, `selective_table`, `fit_quantiles`), so a bug inside it passes them (M19 passed all three, and every other test, at `969af5f`) | `test_aud01` (`test_audit_regressions.py:41`), `test_aud03_conformal_alpha_is_chosen_on_validation`, `test_aud29` (`:209`); M19 in `mutation_before_969af5f.json` | `mutate.py --only M19` | closed for `choose_band` by a19's `test_cal_b1_high_cost_ratio_band_is_not_silently_widened` and by `test_chosen_review_band_respects_the_budget`; the three tests themselves are unchanged | not checked |
| TST-08 | LOW | `test_full_pipeline`'s only quality check (recall > 0.7) is measured on the whole raw file, 70% of which is training data | `tests/test_pipeline.py:19-25` | read the test | open; proposal: score the test split | not checked |
| TST-13 | LOW | `test_tracking::test_validate_load_compare` requires the repository to be a git checkout; it fails in an exported copy of the tree (for example a source archive) | `tests/test_tracking.py:73`; failed in the mutation harness's scratch copy, passes in the worktree | copy the tree without `.git`, `pytest tests/test_tracking.py` | open; new; proposal: skip when `git rev-parse` fails | not checked |
| TST-11 | LOW | Two benchmark smoke tests take 16% of the suite's test time, ten tests 43%; no markers exist | section 8 | `run_all.py gate` | proposal in section 8 | not checked (the verifier's full run took 391 s, against 133 s here) |
| TST-06 | NOT AN ISSUE | Outside git-ignored tool caches (among them hypothesis's example database, `.hypothesis/`, which it does write) the suite writes nothing into the repository, and its outcomes do not depend on file order | `isolation.json`: 0 files changed, created or deleted; 0 differences in the reversed run; the 33 per-file runs differ from the full run in one test, which is TST-05 (d) | `run_all.py gate isolation` | survived for file order; the earlier draft's "or on running a file alone" and "within-file shuffles" did not survive (TST-05) | not checked |
| TST-10 | NOT AN ISSUE | No component of the five saved bundles depends on the test labels (choices outside them do: the release verdict, AUD-33, and the weighting-study winner, A01-10; so did the privacy leaf size until `bea8d21`) | `label_invariance.json`: 0 of 27 bundle components differ; every differing JSON leaf is a test-split measurement except the temporary directory's name and the release gate's per-check results (`release.json` `checks.*.passed`, `reasons.*`; AUD-33) | `$PY scripts/sprint/a12-testing/label_invariance.py` | survived; guarded by a new test for evaluate, calibrate and conformal | partially confirmed: `label_invariance.py` was not re-run; its in-suite guard (evaluate, calibrate, conformal) passes on clean code and fails under M01 and M12, so it discriminates. The other nine modules rest on the committed `label_invariance.json` only |
| TST-09 | NOT AN ISSUE | Hypothesis refuted: the AUD-08 and AUD-09 pins do not flip on data alone | `pin_stability.json`: 0 of 6 generator seeds for either pin (the AUD-09 pin does flip on test order: TST-05 b) | `$PY scripts/sprint/a12-testing/pin_stability.py` | refuted | not checked |

### TST-01: stale pins made the sprint head red (fixed since)

At `969af5f` the suite failed its own gate. The integration commit `9e70ce6` had fixed A05-03b (documents credited
the OOD detector with catching `combined_attack`) in `report.py`, `model_card.py` and `threat_model.py`, but left the
three strict expected-failure pins a05 wrote for it in `tests/test_sprint_defenses.py`. Two of them passed, and
strict mode turns an unexpected pass into a failure, so `pytest -q` exited 1 with two `XPASS(strict)` failures. The
third still xfailed for a reason that no longer held: the fixed text names `combined_attack` in order to say that the
detector does not catch it, and the pin asserted that the string does not occur at all, so it could never report the
issue as fixed. For as long as that lasted, "commit only when the full suite passes" could not be met on the sprint
base and any new failure hid among two known ones.

At the merged head this is fixed the way the earlier draft of this audit proposed: the two markers are gone, and the
third test now asserts on the list of shifts the text claims are caught (`tests/test_sprint_defenses.py:260-266`
at this branch's head; `:257-263` at `653e707`).
What remains is the process point. A strict pin is a tripwire for whoever fixes the issue, and the fix and the marker
live in different files with different owners; the same thing happened again on a smaller scale in this audit, whose
own AUD-39 pin was overtaken by a07's fix (`monitor.reference_path()`) and has been removed, and whose TST-14 pin
passed, and so failed the suite, once a09 had fixed that crash (its marker has been removed and the test kept;
TST-14 below). "Run the pins after every fix and drop the ones that pass" belongs on the integration checklist.

### TST-03: `tune_threshold` miscosts thresholds that flag no fraud (new)

`evaluate.tune_threshold` (`evaluate.py:31-41`) rebuilds false positives from the precision-recall curve as
`tp / precision - tp`, and sets them to 0 where precision is 0. Precision is 0 exactly at the thresholds that flag
legitimate rows but no fraud, so those thresholds are costed as if nothing were flagged (`c_fn * n_pos`). When no
threshold beats missing every fraud, the argmin can land on one of them: it returns a threshold that blocks legitimate
traffic and catches nothing, and reports the cost of flagging nothing instead of its own. Minimal case:
`y = [1, 0, 0, 0]`, `p = [0.1, 0.9, 0.8, 0.7]`, equal costs. It returns 0.7 with a reported cost of 1; the true cost at
0.7 is 4 (three false blocks, one miss), the best threshold that flags anything costs 2 (0.9), and flagging nothing
costs 1. A second, related limit: every candidate is an observed score, so "flag nothing" cannot be returned even
when it is cheapest and the costs are counted correctly. a18's baseline comparison, merged after this audit (at
`b1e3d6b`), pinned that second limit on its own with a strict expected failure
(`test_sprint_baselines.py::test_tune_threshold_can_choose_to_flag_nothing`: a constant score flags every row), and
its `baselines.cost_threshold` counts false positives directly and includes flagging nothing, which is the fix
proposed below; it is used only in that comparison, and `evaluate.tune_threshold` is unchanged (`evaluate.py` is the
same file as at `653e707`).

**Where it shows (REAL data, degenerate model).** The committed benchmark has three rows with recall 0 and precision
0 at the "cost-optimal" threshold: `ulb_creditcard`, common features (one feature, `amount_pct`; test PR-AUC 0.004
against a test fraud rate of 0.0013), temporal split, seeds 0-2 (`benchmarks/results/benchmark-v1/within.json`).
These cells show that the defect reaches a committed artifact. They are not a typical operating point (one feature,
and no test fraud caught at any of the three thresholds), and they say nothing about how often the defect matters
for a useful model. `threshold_on_weak_model.py` re-runs the twelve `ulb_creditcard` cells exactly as
`benchmark.runner` does; all twelve reproduce the stored threshold and test cost, and the independent verification,
re-running the script at the branch head, reproduced every number in its result file.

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

**Reach.** At the audited head, 11 call sites in 10 modules (evaluate, drift, adversarial, uncertainty, poison,
experiments, feedback, thresholds twice, adaptive_attack, benchmark runner) plus three in
`scripts/audit_reproduce.py`; merging the later sprint head added a twelfth in an eleventh module, a06's
`ops_sim.py:645` (`git grep -n tune_threshold -- src`; a18's `baselines.py` names it only in docstrings). a11 recorded
that there is exactly one implementation (ARC-17), so every caller shares it. At the default costs (10:1) the bug
needs a model with no cut-off above precision 1/11, so the main artifacts are not affected: on the 300,000-row
baseline's validation split the three saved thresholds are the brute-force optimum and their costs are exact (66 HGB,
148 RF, 400 LR against 590 for flagging nothing; `threshold_on_baseline.json`; the independent verification read this
file and did not re-run it). It can bite on weak, attacked or poisoned models, on segment thresholds
(`thresholds.py:65` tunes per segment once a segment has 5 frauds), and at cost ratios where flagging is rarely worth
it; beyond the benchmark cells I did not look for further affected artifacts. The independent verification gives a
sense of how common the miscosting is among weak models: on 2,000 random weak models at the default 10:1 costs the
reported cost differed from the true cost in 264 (13%). Its report does not say how those models were drawn, so the
13% describes its generator, not real models. The earlier audit's pipeline table marks the threshold step "sound"
(`docs/independent_audit.md:86`); that is about the split it uses, which is right, and the arithmetic was not checked
there. The new brute-force property test is restricted to inputs where the top score belongs to a fraud (there the
function is exact, 60 generated cases); the bug is pinned by a strict expected failure. Fix (proposal): count both
directly, e.g. `fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)`, `fp = fpr * n_neg`, `tp = tpr * n_pos`;
`roc_curve`'s first threshold is +inf, so "flag nothing" becomes a candidate.

### TST-07: the replay test passes for a monitor that always alerts

`test_replay_detects_population_shift` (`tests/test_trust.py:472`) asserts that the monitor alerts on the day a 100x
rescale starts and on every shifted day. `replay_reference.py` rebuilds the suite's workspace and replays the same
shift: the monitor's verdict is "alert" on all 15 days before the shift as well (about 30 rows a day against PSI
thresholds of 0.10 and 0.25, which a 10-bin histogram of 30 rows exceeds by sampling noise alone; AUD-32 measured the
same effect on 100-row batches). With the workspace's own reference the largest feature PSI
is above the alert level on 15 of the 15 pre-shift days (0.57 to 2.95), the score PSI on 13, and the alert-rate z on
none. A lag of 0 is therefore not evidence of detection, and the test's first two assertions would hold for a
monitor that always alerts. The suite as a whole does not miss such a monitor: mutant M24 (always "alert") is killed
by `test_trust.py::test_monitor_flags_shifted_batch`, which requires "ok" or "warn" on a clean 1,500-row batch. What
is lost is narrower: this test is the suite's only check of `replay`'s detection lag, and it cannot fail on it. On
the 300,000-row baseline the replayed days have about 1,450 rows each, where AUD-32 measured 0.5% false alerts, so
this is a property of the test's workspace and I make no claim about the shipped replay report. Pinned: the new
strict expected failure asserts that at least half of the pre-shift days do not alert. The independent verification
ran that pin with `--runxfail` and it failed with "15 of 15" (every pre-shift day alerting); it did not re-run
`replay_reference.py`.

AUD-39's open part is closed. At `969af5f` `monitor.REFERENCE_PATH` was bound to the repository's `models/` when
`monitor` was imported and `replay.main` read that file whenever it existed, so in a checkout where `make monitor` had
run the replay test compared the suite's 6,000-row model with the 300,000-row model's reference (measured then: the
verdicts were the same with either reference, 15 of 15 pre-shift days alerting, which is the point of this finding).
a07 has since added `monitor.reference_path()`, resolved at call time and used by `replay`, `monitor.main` and
`bench`, with a test (`test_sprint_observability.py::test_reference_path_follows_the_models_directory`); this audit's
own pin for it was removed. One reader of the import-time constant is left: the API's `/monitor` endpoint
(`api.py:391` at this branch's head, `:377` at `653e707`), which matters only to code that moves `config.MODELS_DIR`
after import, as test workspaces do; the two API tests that use the endpoint set `monitor.REFERENCE_PATH` themselves.

### TST-14: `thresholds.evaluate` crashed when a policy had no false positive (new; fixed since)

`fairness.audit` builds its disparity summary only for segments where the overall false-positive rate is positive
(`fairness.py:98`). With no false positive at all it returns an empty frame with no columns, and
`thresholds.evaluate` then evaluated `summary.segment` (`thresholds.py:95` at `653e707`) and raised
`AttributeError`, although its next two lines already handle a missing segment (`if len(seg) else float("nan")`).
The tests' own workspace reached this under an unstratified split (mutant M14: `test_threshold_policies_equalise_fpr`
failed with this traceback); the pin reproduced it with every score 0 (the independent verification ran it with
`--runxfail` and got the same `AttributeError` from `thresholds.py:95`). On the 300,000-row baseline every policy
has false positives, so the shipped report was unaffected. Fix (proposed here): `seg = summary[summary.segment ==
segment] if len(summary) else summary`.

**Fixed upstream since.** a09's correction pass found the same crash on its own (FAIR-16 in
`docs/fairness_deep_audit.md`, LOW; there the unfixed code hit it in a09's FAIR-02 and FAIR-03 tests) and made
exactly that change (`thresholds.py:94-96`), with its own regression test
(`test_sprint_fairness.py::test_evaluate_reports_a_policy_without_false_positives_instead_of_failing`). It reached
this branch with the merge of `worktree-sprint` at `8afcea0`. This audit's pin then passed, which strict mode
reports as a failure (TST-01's process point once more), so only its marker was removed: the test stays, as an
ordinary regression test, and it passes on the merged code.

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
| File | code_path | numerical | scientific | data | statistical | security | integration | tests (collected) |
|---|---|---|---|---|---|---|---|---|
| test_api.py | 3 |  |  |  |  | 3 | 2 | 8 (8) |
| test_audit_regressions.py | 1 | 1 | 6 | 2 | 1 | 4 | 1 | 16 (16) |
| test_benchmark.py | 2 | 4 |  | 11 | 1 |  | 2 | 20 (20) |
| test_dashboard.py | 1 |  |  |  |  |  |  | 1 (1) |
| test_data.py |  |  |  | 1 |  |  |  | 1 (1) |
| test_features.py | 2 | 1 |  |  |  |  |  | 3 (3) |
| test_llm_path.py | 1 |  |  |  |  | 3 |  | 4 (4) |
| test_pipeline.py |  | 1 |  |  |  |  | 1 | 2 (2) |
| test_properties.py | 1 | 2 |  |  |  | 1 |  | 4 (4) |
| test_research_dashboard.py | 3 |  |  |  |  |  |  | 3 (3) |
| test_schema.py |  |  |  | 4 |  |  |  | 4 (4) |
| test_sequence.py |  | 3 |  |  |  |  |  | 3 (3) |
| test_sprint_architecture.py | 12 | 2 |  | 1 |  |  | 4 | 19 (24) |
| test_sprint_calibration.py | 1 | 11 | 2 | 1 | 3 |  | 2 | 20 (25) |
| test_sprint_data_realism.py |  |  |  | 11 | 2 |  |  | 13 (20) |
| test_sprint_datasets.py | 1 | 2 |  | 9 |  |  | 2 | 14 (15) |
| test_sprint_defenses.py |  | 9 | 5 |  | 1 |  | 3 | 18 (18) |
| test_sprint_fairness.py | 3 | 5 | 5 |  |  |  |  | 13 (42) |
| test_sprint_integration.py |  |  | 3 |  |  |  | 1 | 4 (4) |
| test_sprint_llm_safety.py | 1 | 1 |  |  |  | 17 | 1 | 20 (23) |
| test_sprint_methodology.py |  | 2 | 4 |  |  |  |  | 6 (6) |
| test_sprint_novelty.py |  | 3 | 2 |  | 3 |  |  | 8 (8) |
| test_sprint_observability.py |  | 5 | 3 | 1 | 5 |  | 2 | 16 (19) |
| test_sprint_perf.py | 12 | 9 | 1 |  |  |  | 3 | 25 (26) |
| test_sprint_privacy.py | 3 | 7 | 17 | 2 | 5 | 3 | 1 | 38 (38) |
| test_sprint_redteam.py | 1 | 5 | 2 | 7 |  | 2 | 1 | 18 (36) |
| test_sprint_repro.py | 5 | 12 | 1 | 6 |  |  | 2 | 26 (26) |
| test_sprint_security.py | 1 |  |  |  |  | 20 | 2 | 23 (32) |
| test_sprint_stats.py |  | 5 |  |  | 8 |  |  | 13 (13) |
| test_sprint_stats_regressions.py | 1 |  | 2 |  |  |  |  | 3 (3) |
| test_sprint_testing.py | 2 | 9 | 4 | 2 | 4 | 1 | 3 | 25 (31) |
| test_tracking.py | 3 | 1 |  |  |  |  |  | 4 (4) |
| test_trust.py | 17 | 6 | 7 | 1 | 2 | 5 | 2 | 40 (40) |
| **all** | **77** | **106** | **64** | **59** | **35** | **59** | **35** | **435** (522) |
<!-- END:CLASS_TABLE -->

The labels are one reader's judgement; a second reader would move some tests between "code path" and its
neighbours. The shape is robust to that: in the 12 files that existed before the sprint (106 test functions) "code
path" is the largest group (28), and "statistical" (4) and "integration" (8) the smallest; the 20 files the sprint
added (304 functions, not counting this audit's file) are led by numerical (79), code path (47), scientific (47)
and security (42). 40 of the 410 existing functions are pins (strict expected failures), none of them parametrised.

**What the added tests test.** The six files merged after `969af5f` (calibration, fairness, observability,
performance, privacy, reproducibility: 138 functions, 176 collected) were read with one more question: does the
test exercise the package under `src/`? By the notes in Appendix A: 69 test the package; 12 more are pins on it;
43 test study code under `scripts/sprint/` (statistics libraries, speed prototypes, scenario generators), some of
it against the package; and 14 assert only on stored result files or on a document's text (13 in
`test_sprint_privacy.py`: `test_results_*` and `test_document_keeps_the_corrections...`; one in
`test_sprint_calibration.py`). The last group keeps a document honest about its own result files, which is worth
having, but such a test does not exercise the package (none of them failed under any of the 32 mutants of
section 5); they are part of "passed" all the same. The 43 are mixed: the ones that require a second
implementation to agree with the package are among the best mutant killers in the suite (section 5.1), and the
ones that check a study's own arithmetic say nothing about the package. A reader of "474 passed" should know that
the number counts all of these alike, and that one of the 14 guards is skipped whenever a test that uses the
session workspace runs before it, which in the default order is always (TST-05 d). These counts follow one
reader's labels and were not checked by the independent verification.

What reading every test showed:

- **One shared, mutable workspace.** A single session fixture (`conftest.trained_workspace`) holds the splits and
  models; 120 of the 410 existing test functions depend on it, and five `main()`s write `best.joblib` in it
  (evaluate, train, calibration, conformal, ood; the last three attach a calibrator, conformal quantiles or a
  detector). What a test exercises depends on what ran before it.
- **Assertions that run only in some orders.** `test_ood_detector_flags_shifted_inputs_and_forces_review` checks the
  review override only `if "decision" in out` (`test_trust.py:342`), i.e. only if an earlier test attached a
  calibrator; `test_counterfactual_search_flips_detected_frauds` runs its full-stack branch only
  `if "calibrator" in b` (`:369`); `test_aud09_...` calls `pytest.skip` without a calibrator
  (`test_audit_regressions.py:171`), which turns a strict expected failure into a skip; `test_release_gate...` and
  `test_threat_model...` regenerate their inputs when an earlier test did not (`test_trust.py:423`, `:694`).
- **Tests that pass only in file order.** `test_runlog_records_training` asserts on the last line of the run log
  (`test_trust.py:246`) and so depends on no later test of the file having appended to it; one does
  (`test_release_gate...`, through `release.py:186`). Section 7 has the runs.
- **A guard that looks for its file in the wrong place.** `test_sprint_calibration.py:327` builds the path of a
  committed result file from `config.ROOT` when the test runs. Once any test that uses the session fixture has run,
  `config.ROOT` points at the scratch workspace, the file "does not exist", and the test skips with a message that
  tells the reader to run an experiment that has in fact been run. What decides it is fixture order: in the default
  order the first file already uses the fixture, so the guard always skips there. The same file resolves `SCRIPTS`
  at import time (`:31`), which is why its other tests are unaffected.
- **Same-code oracles.** `test_aud01`, `test_aud03_conformal_alpha_is_chosen_on_validation` and `test_aud29` compute
  the expected band or alpha by calling `choose_band`, `selective_table`, `fit_quantiles` and `evaluate` themselves.
  They catch the provenance bug they were written for (which split chose the rule), not a bug inside those
  functions (M19 passes all three).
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
the right-hand column is the result of the new test written for that mutant, run alone against it. The counts
below describe these 24 bugs, which I chose, partly at places I suspected were untested (section 2); they are not
an estimate of the share of real bugs the suite would catch. Section 5.3's held-out mutants are the less biased
figure (5 of 8 killed, all by the existing tests; Wilson 95% interval 0.31-0.86).

<!-- BEGIN:MUT_SCORES -->
- mutants: 24
- killed by the suite at the sprint head: 17 (M02, M03, M04, M05, M06, M07, M10, M11, M13, M14, M15, M17, M18, M19, M22, M23, M24)
- killed by the pre-sprint test files alone: 10 (M03, M04, M06, M07, M10, M11, M14, M17, M18, M24)
- survivors of the existing suite: 7 (M01, M08, M09, M12, M16, M20, M21)
- killed by the new test written for it: 22 (M01, M02, M03, M04, M05, M06, M07, M08, M09, M10, M12, M13, M14, M15, M16, M18, M19, M20, M21, M22, M23, M24); of the survivors: 7
- killed by either: 24; survive everything: []
- distinct existing tests that kill at least one mutant: 56 of 491
<!-- END:MUT_SCORES -->

"Killed by the pre-sprint test files alone" counts the mutants with at least one killer in the 12 files that
existed at `4e2fb2f`, inside the same full-suite run; it is not a run of the old suite on the old code. Five mutants
(M05, M06, M09, M15, M18) had to be re-anchored for this run because the line they change was rewritten after
`969af5f`; each is the same bug in the new code (for M15: the monitor's z was one-sample then and is two-sample now,
and the mutant takes the window's sample size from the reference in both).

The file:line locations in the table are looked up in the source at this branch's head whenever the table is
generated (`build_doc.py`). The merges with `worktree-sprint` moved three of them: in the code the mutants ran on
(`26d24b8`) M10 was at `narrate.py:231`, M17 at `narrate.py:42` and M11 at `api.py:187`. The changes merged in
between (a10's LLM-03 gate fixes in `narrate.py`, a13's model-pin and logging fixes in `api.py`) leave all three
mutated lines as they were, and no other hand mutant's file changed (of the held-out mutants' files, `ood.py` gained
a docstring), but no mutant was re-run on the merged code.

Independent verification re-ran five of the seven survivors. With M01, M09, M12, M16 and M20 applied together,
using the replacements in `mutate.py`, the 32 existing test files gave 447 passed, 4 skipped, 40 xfailed and exit 0
(491 collected, as here), so none of the five is killed; under the same mutants the four new tests written for
them all failed. Applied one at a time, M01 and M12 each fail `test_decision_rules_do_not_depend_on_test_labels`
and M20 fails `test_cost_tuned_threshold_is_the_brute_force_optimum`. M08 and M21 were not re-run, and neither
were the 17 kills.

<!-- BEGIN:MUT_TABLE -->
| Mutant | Bug (file:line) | Category | Existing suite: killed by | New tests: killed by |
|---|---|---|---|---|
| M01 | decision threshold tuned on the test labels instead of validation (`evaluate.py:157`) | leakage | **survives** | test_decision_rules_do_not_depend_on_test_labels |
| M02 | off-by-one in the 24-step history window (a row exactly 24 steps earlier no longer counts) (`sequence.py:53`) | numerical | sprint_datasets::test_lean_paysim_features_equal_the_benchmark_native_features, sprint_perf::test_array_based_features_equal_the_shipped_ones, sprint_perf::test_history_prototype_equals_add_history_on_arbitrary_small_ledgers, sprint_perf::test_history_prototype_handles_missing_accounts_ties_and_a_single_row (+1) | test_history_matches_a_brute_force_reference, test_history_window_boundary_is_pinned |
| M03 | history counts rows at the same step, including the row itself (`sequence.py:52`) | leakage | sequence::test_history_preserves_row_order_and_is_idempotent, sequence::test_history_uses_only_strictly_earlier_steps, sequence::test_same_step_rows_do_not_see_each_other, sprint_datasets::test_lean_paysim_features_equal_the_benchmark_native_features (+15) | test_history_matches_a_brute_force_reference |
| M04 | prior-transaction count is the account's lifetime count minus one (future rows leak into history) (`sequence.py:56`) | leakage | sequence::test_history_uses_only_strictly_earlier_steps, sequence::test_same_step_rows_do_not_see_each_other, sprint_datasets::test_lean_paysim_features_equal_the_benchmark_native_features, sprint_methodology::test_engineered_features_are_bit_identical_after_truncating_the_future (+10) | test_history_matches_a_brute_force_reference |
| M05 | deployed decision drops calibration: the cost threshold and band are applied to the raw score (`predict.py:37`) | integration | sprint_defenses::test_deployed_system_is_what_predict_score_serves, sprint_perf::test_patched_request_scoring_returns_what_the_api_returns, sprint_perf::test_score_is_identical_to_the_shipped_version_for_every_bundle_shape, sprint_perf::test_score_keeps_overriding_a_decision_column_the_caller_brought (+1) | test_deployed_decision_is_the_calibrated_three_way_rule |
| M06 | review band inverted: everything outside the band goes to review (`calibration.py:82`) | integration | sprint_calibration::test_cal_b1_high_cost_ratio_band_is_not_silently_widened, sprint_calibration::test_cal_b1_selective_table_scores_the_band_it_names, sprint_calibration::test_cal_b2_decide_does_not_auto_allow_an_undefined_probability, sprint_calibration::test_three_way_shares_match_calibration_decide (+4) | test_deployed_decision_is_the_calibrated_three_way_rule |
| M07 | conformal quantile without the finite-sample (n + 1) correction (`conformal.py:42`) | statistical | audit_regressions::test_aud03_conformal_quantile_with_too_few_points_always_includes_the_class | test_conformal_coverage_matches_finite_sample_theory[10-0.2], test_conformal_coverage_matches_finite_sample_theory[20-0.1], test_conformal_coverage_matches_finite_sample_theory[49-0.05] |
| M08 | ensemble abstention curve reuses the single model's threshold (AUD-30 regression) (`uncertainty.py:153`) | statistical | **survives** | test_ensemble_abstention_uses_the_ensembles_own_threshold |
| M09 | PSI bins taken from the new sample instead of the reference (`drift.py:47`) | statistical | **survives** | test_psi_by_hand_uses_the_reference_deciles |
| M10 | faithfulness gate number tolerance widened from 0.1% to 10% (`narrate.py:261`) | security | trust::test_gate_catches_invented_counts_and_context, trust::test_red_team_gate_after_hardening | test_faithfulness_gate_number_tolerance[4600.00-False], test_faithfulness_gate_number_tolerance[5010.00-False], test_faithfulness_gate_number_tolerance[5400.00-False] |
| M11 | API key check reads a renamed environment variable, so the key is never enforced (`api.py:194`) | security | api::test_api_key_is_enforced_when_set, sprint_security::test_require_api_key_fails_closed_without_a_key | - |
| M12 | isotonic calibrator fitted on the test labels (`calibration.py:159`) | leakage | **survives** | test_decision_rules_do_not_depend_on_test_labels |
| M13 | destination balance-error feature computed with the balances swapped (`features.py:14`) | numerical | sprint_datasets::test_lean_paysim_features_equal_the_benchmark_native_features, sprint_perf::test_array_based_features_equal_the_shipped_ones, sprint_perf::test_patched_request_scoring_returns_what_the_api_returns | test_balance_error_and_delta_features_by_hand |
| M14 | train/val/test split no longer stratified on the label (`data.py:28`) | data | audit_regressions::test_aud09_reported_recall_is_the_deployed_auto_block_recall, trust::test_threshold_policies_equalise_fpr | test_stratified_split_puts_the_expected_fraud_count_in_each_part |
| M15 | monitor alert-rate z-test uses the reference size instead of the batch size (`monitor.py:66`) | statistical | sprint_observability::test_window_statistics_reproduce_check_features | test_monitor_alert_rate_z_uses_the_batch_size |
| M16 | temporal test window overlaps the validation window (`drift.py:56`) | leakage | **survives** | test_temporal_split_windows_are_disjoint_and_in_time_order |
| M17 | case-note facts carry the account identifier, so text in it reaches the LLM prompt (`narrate.py:43`) | security | llm_path::test_llm_request_carries_only_the_facts, sprint_llm_safety::test_llm01_build_facts_refuses_an_unknown_type, sprint_llm_safety::test_open_facts_explain_a_novelty_forced_review, trust::test_prompt_injection_is_isolated_and_contained | - |
| M18 | out-of-distribution rows are no longer forced to review (`predict.py:47`) | integration | audit_regressions::test_aud09_reported_recall_is_the_deployed_auto_block_recall, sprint_defenses::test_deployed_system_is_what_predict_score_serves, sprint_perf::test_ood_override_is_not_truncated_when_the_decision_labels_are_short, sprint_perf::test_patched_request_scoring_returns_what_the_api_returns (+4) | test_out_of_distribution_rows_are_always_reviewed |
| M19 | review-band choice keeps bands at or over the review budget instead of within it (`calibration.py:75`) | integration | sprint_calibration::test_cal_b1_high_cost_ratio_band_is_not_silently_widened | test_chosen_review_band_respects_the_budget |
| M20 | cost-tuned threshold paired with the precision/recall of the next threshold (off-by-one alignment) (`evaluate.py:34`) | numerical | **survives** | test_cost_tuned_threshold_is_the_brute_force_optimum |
| M21 | seed-variance study retrains with the same seed every time (reports zero seed variance) (`confidence.py:93`) | reproducibility | **survives** | test_seed_variance_study_retrains_with_each_seed |
| M22 | build_models ignores its seed argument for the served model class (`train.py:57`) | reproducibility | sprint_privacy::test_model_recipes_are_the_repositorys | test_same_seed_gives_identical_predictions_and_the_seed_matters |
| M23 | the isotonic calibrator is the identity (AUD-40's 'identity calibrator', re-tested) (`calibration.py:41`) | statistical | sprint_calibration::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set[0], sprint_calibration::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set[1], sprint_calibration::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set[2], sprint_calibration::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set[3] (+4) | test_isotonic_calibration_repairs_class_weight_inflation |
| M24 | the label-free monitor always says 'alert' (`monitor.py:125`) | statistical | sprint_observability::test_alert_rate_z_counts_the_reference_sampling_error, sprint_observability::test_monitor_reference_covers_binary_and_near_constant_inputs, sprint_observability::test_sub_day_window_is_not_compared_with_the_whole_day_hour_profile, sprint_observability::test_window_statistics_reproduce_check_features (+1) | test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved |
<!-- END:MUT_TABLE -->

**What the six files merged after `969af5f` changed.** The same 24 mutants were run at `969af5f` against the 26
test files that existed then (kept in `mutation_before_969af5f.json`): 13 killed, 11 survivors.

<!-- BEGIN:THEN_NOW -->
| Mutant | Bug | `969af5f`: 26 existing test files | `26d24b8`: 32 existing test files | Killers in files added in between |
|---|---|---|---|---|
| M01 | decision threshold tuned on the test labels instead of validation | **survives** | **survives** | - |
| M02 | off-by-one in the 24-step history window (a row exactly 24 steps earlier no longer counts) | killed (2) | killed (5) | sprint_perf::test_array_based_features_equal_the_shipped_ones, sprint_perf::test_history_prototype_equals_add_history_on_arbitrary_small_ledgers (+1) |
| M03 | history counts rows at the same step, including the row itself | killed (14) | killed (19) | sprint_perf::test_array_based_features_equal_the_shipped_ones, sprint_perf::test_history_prototype_equals_add_history_on_arbitrary_small_ledgers (+2) |
| M04 | prior-transaction count is the account's lifetime count minus one (future rows leak into history) | killed (10) | killed (14) | sprint_perf::test_array_based_features_equal_the_shipped_ones, sprint_perf::test_history_prototype_equals_add_history_on_arbitrary_small_ledgers (+2) |
| M05 | deployed decision drops calibration: the cost threshold and band are applied to the raw score | killed (2) | killed (5) | sprint_perf::test_patched_request_scoring_returns_what_the_api_returns, sprint_perf::test_score_is_identical_to_the_shipped_version_for_every_bundle_shape (+1) |
| M06 | review band inverted: everything outside the band goes to review | killed (4) | killed (8) | sprint_calibration::test_cal_b1_high_cost_ratio_band_is_not_silently_widened, sprint_calibration::test_cal_b1_selective_table_scores_the_band_it_names (+2) |
| M07 | conformal quantile without the finite-sample (n + 1) correction | killed (1) | killed (1) | - |
| M08 | ensemble abstention curve reuses the single model's threshold (AUD-30 regression) | **survives** | **survives** | - |
| M09 | PSI bins taken from the new sample instead of the reference | **survives** | **survives** | - |
| M10 | faithfulness gate number tolerance widened from 0.1% to 10% | killed (2) | killed (2) | - |
| M11 | API key check reads a renamed environment variable, so the key is never enforced | killed (2) | killed (2) | - |
| M12 | isotonic calibrator fitted on the test labels | **survives** | **survives** | - |
| M13 | destination balance-error feature computed with the balances swapped | killed (1) | killed (3) | sprint_perf::test_array_based_features_equal_the_shipped_ones, sprint_perf::test_patched_request_scoring_returns_what_the_api_returns |
| M14 | train/val/test split no longer stratified on the label | killed (2) | killed (2) | - |
| M15 | monitor alert-rate z-test uses the reference size instead of the batch size | **survives** | killed (1) | sprint_observability::test_window_statistics_reproduce_check_features |
| M16 | temporal test window overlaps the validation window | **survives** | **survives** | - |
| M17 | case-note facts carry the account identifier, so text in it reaches the LLM prompt | killed (4) | killed (4) | - |
| M18 | out-of-distribution rows are no longer forced to review | killed (4) | killed (8) | sprint_perf::test_ood_override_is_not_truncated_when_the_decision_labels_are_short, sprint_perf::test_patched_request_scoring_returns_what_the_api_returns (+2) |
| M19 | review-band choice keeps bands at or over the review budget instead of within it | **survives** | killed (1) | sprint_calibration::test_cal_b1_high_cost_ratio_band_is_not_silently_widened |
| M20 | cost-tuned threshold paired with the precision/recall of the next threshold (off-by-one alignment) | **survives** | **survives** | - |
| M21 | seed-variance study retrains with the same seed every time (reports zero seed variance) | **survives** | **survives** | - |
| M22 | build_models ignores its seed argument for the served model class | **survives** | killed (1) | sprint_privacy::test_model_recipes_are_the_repositorys |
| M23 | the isotonic calibrator is the identity (AUD-40's 'identity calibrator', re-tested) | **survives** | killed (8) | sprint_calibration::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set[0], sprint_calibration::test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set[1] (+6) |
| M24 | the label-free monitor always says 'alert' | killed (1) | killed (5) | sprint_observability::test_alert_rate_z_counts_the_reference_sampling_error, sprint_observability::test_monitor_reference_covers_binary_and_near_constant_inputs (+2) |
<!-- END:THEN_NOW -->

Four of the eleven survivors are now killed, each only by tests of one file merged since: M15 by a07's
comparison of the observability study's own window statistics with `monitor.check_features` (0.411 against 0.360),
M19 by a19's CAL-B1 test, which checks the chosen band's review rate against the budget directly (1.0 against
0.005), M22 by a08's check that `train.build_models(seed=7)` gives the booster `random_state == 7`, and M23 by
a19's isotonic property tests (six parameter sets of one test and two others). No kill was lost. Seven survive both
suites: M01, M08, M09, M12, M16, M20, M21.

The new killers are worth a second look, because many are not tests of the package in the usual sense. Of the 19
test functions in the six new files that kill at least one mutant, ten test study code under `scripts/sprint/`,
most of them against the package: speed prototypes that must equal the shipped implementation
(`test_sprint_perf.py`: history, features, request scoring), the observability study's re-implementation of the
monitor's statistics, the privacy study's model recipes. A second implementation that must agree with the first is
a differential test, and differential tests are what kill numerical bugs here: M02, M13 and M15 are killed only by
tests of that kind, and M05 by four of them and one direct test (in `test_sprint_perf`, `test_sprint_redteam`,
`test_sprint_defenses`, `test_sprint_datasets` and `test_sprint_observability`). The cost is that most of these
checks live or die with scripts that nobody is obliged to keep: every killer of M13 and of M15 loads a study
script, and so do all but one of M02's (the ledger re-implemented inside `test_sprint_redteam.py`).

**Direct and incidental kills.** A kill is *direct* when a failing test checks the contract of the code the mutant
changed, and *incidental* when it failed for another reason. Sixteen of the 17 killed mutants have at least one
direct killer. M14 (an unstratified split) has none: the one test of stratification
(`test_data.py::test_split_sizes_and_stratification`, within 2 points at a 10% base rate on 150 rows) passes, and the
two tests that fail do so because the different split moved the workspace: the AUD-09 pin's condition stopped
holding (`XPASS(strict)`), and `thresholds.evaluate` crashed (TST-14). Incidental killers also appear beside direct
ones: for M03 three `test_trust` tests whose bounds happened to be crossed (conformal coverage 0.752 against a floor
of 0.76), for M04 a faithfulness-gate test, for M06 a case-note test, for M18 the AUD-09 pin again. Incidental
kills are real, but they are luck: they depend on the 6,000-row workspace and would not survive a different seed or
a slightly smaller bug. A strict pin that flips to `XPASS` also says the wrong thing ("this issue is fixed") about
a bug somewhere else.

**Narrow kills.** Four mutants are killed by exactly one test function: M07 (no finite-sample correction) by one
boundary case (`test_aud03_...too_few_points...`: 10 frauds at alpha 0.01, expected 1.0, got 0.8), not by a coverage
check; M15, M19 and M22 by the single tests named above. Removing or loosening any one of those four tests
reopens the hole.

**Why the seven survivors survive.**

- **M01, M12 (test labels in the threshold and in the calibrator).** No existing test compares a saved rule before
  and after the test labels change. `test_aud01` checks which split chose the *band*, by recomputing it from
  whatever calibrator the bundle holds; the threshold's and the calibrator's provenance are not checked, and test
  metrics are bounded too loosely to notice in-sample tuning. a01's weighting pin
  (`test_weighting_study_can_choose_without_test_labels` at `653e707`, rewritten since as
  `test_weighting_study_recommendation_does_not_depend_on_test_results`) covers `experiments.py` only. These are
  the two bugs a reviewer of a fraud model would least forgive, and after 178 more collected tests they still pass.
- **M08 (ensemble scored at the single model's threshold).** AUD-30 was fixed without a regression test.
- **M09 (PSI binned on the new sample).** The PSI tests assert its size, not its value: below 0.05 for two samples
  of one distribution, above 1.0 for a 3-sigma shift (`test_trust.py:67-68`), above 0.25 or 1.0 for planted shifts
  (`test_sprint_data_realism.py`, `test_sprint_observability.py::test_psi_measures_binary_and_near_constant_features`).
  Both binnings satisfy all of them. a07's exact check is of `psi_edges`, which the mutant leaves alone.
- **M16 (temporal test window overlaps validation).** The only assertion on the temporal split's result is
  PR-AUC > 0.3 (`test_trust.py:66`). The benchmark's own temporal split has a real disjointness test
  (`test_benchmark.py:105`); `drift.temporal_split` has none.
- **M20 (tuner misaligned by one).** The tuner has one direct test (`test_pipeline.py:28`: all frauds caught when a
  miss costs ten false blocks), and the shifted alignment satisfies it. Two tests added by a19 use the tuner's
  *cost* as their expected value (`test_isotonic_bayes_rule...`, `test_oracle_cost_is_the_minimum_over_thresholds`);
  the misalignment moves the returned threshold by one position and leaves the minimum cost unchanged, so they
  pass. `test_trust.py::test_tune_threshold_and_ece_basics` never calls the tuner, despite its name.
- **M21 (seed study ignores its seeds).** `test_confidence_intervals_and_paired_bootstrap` runs two seeds and
  asserts `len(res["seeds"]) == 2`: the number of rows, not that the retrains differ.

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
| `test_monitor_alert_rate_z_uses_the_batch_size` | the two-sample z by hand (3.88) for a window 25 times smaller than the reference, and the one-sample fallback (4.0); stub model | M15 |
| `test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved` | known truth: 20,000 reference rows, a 5,000-row batch from the same distribution must be "ok", one with a feature moved by one standard deviation must alert and name it | M24 |
| `test_faithfulness_gate_number_tolerance` (5 cases) | both sides of the 0.1% tolerance | M10 |
| `test_isotonic_calibration_repairs_class_weight_inflation` | known truth: true probabilities, odds inflated 50 times | M23 |
| `test_conformal_coverage_matches_finite_sample_theory` (3 settings) | exact finite-sample coverage, Monte Carlo, two-sided | M07 |
| `test_deployed_decision_is_the_calibrated_three_way_rule` | the documented rule written out row by row; stub model and calibrator | M05, M06 |
| `test_out_of_distribution_rows_are_always_reviewed` | stub novelty scores | M18 |
| `test_chosen_review_band_respects_the_budget` (hypothesis) | budget and minimum cost checked on the table directly, not via `choose_band` | M19 |
| `test_ensemble_abstention_uses_the_ensembles_own_threshold` | spy on the threshold; recomputed from the saved members; single-model threshold set to a sentinel | M08 |
| `test_cli_and_api_give_the_same_decisions` | the two serving paths on one 60-row batch | serving skew |
| four strict expected failures (three since TST-14's fix) | TST-03, TST-14, TST-07, TST-05 (a) | pins; the last calls the `test_trust` test itself on a private copy of the run log, so it flips when that test is fixed; TST-14's passed once a09 had fixed the crash, so its marker was removed and the test kept |

Not written, on purpose: history tests by deleting the future or reordering rows (a01 added them in
`test_sprint_methodology.py`), and tests for M11 (API key) and M17 (account identifier in the case-note facts), which
the existing security tests kill directly. Four of these tests now have company: M15, M19, M22 and M23 are also
killed by tests merged later (section 5.1). They were kept because each checks something the later test does not
(a hand value at unequal sample sizes; the budget and the minimum cost on generated tables; that a different seed
gives a different model; that calibration repairs a known distortion), but for those four mutants they are a second
line, not the only one. One test was changed on the merge: the monitor's z is two-sample now, so the hand value is.
One pin was removed: AUD-39's open part was fixed and tested by a07. One pin was added after the isolation runs
(TST-05 a). And one pin became an ordinary test after the last merge: TST-14's, once a09 had fixed the crash it pins
(section 3). The correction pass after the independent verification added `tests/test_sprint_testing_fix.py`, two
guards of this audit's own files (section 14): one checks the TST-05 pin's stated evidence against `isolation.json`,
the other that the registry record `record_results.py` writes for the 24 hand mutants carries no interval. Neither
exercises the package, and neither is in any count in this document.

### 5.3 Held-out mechanical mutants

`random_mutants.py` finds 205 mutable sites (comparisons, `+ - *`, small integer constants) in 27 decision-path
functions of 11 modules at the merged head. Eight were drawn with seed 0 and each was run against all 33 test files
(`mutation_random.json`). The list of functions was fixed before the first draw and was not changed for this one,
which leaves a gap: the scoring logic moved from `predict.score` to `predict.score_with_matrix` after `969af5f`, so
`predict.py` contributes one site instead of the decision rule (hand mutants M05 and M18 cover that function).

<!-- BEGIN:RANDOM_TABLE -->
| Mutant | Mechanical change (file:line) | Killed by existing tests | Killed by new tests |
|---|---|---|---|
| R01 | fit_quantiles: integer 1 -> 2 (`conformal.py:39`) | 2 | 3 |
| R02 | choose_cutoff: integer 1 -> 2 (`ood.py:60`) | 26 | 0 |
| R03 | fit_quantiles: integer 1 -> 2 (`conformal.py:42`) | 1 | 3 |
| R04 | add_history: integer 0 -> 1 (`sequence.py:53`) | 1 | 2 |
| R05 | selective_table: integer 2 -> 3 (`calibration.py:53`) | 0 | 0 |
| R06 | evaluate: integer 0 -> 1 (`conformal.py:71`) | 0 | 0 |
| R07 | evaluate: '==' -> '!=' in `y == 0` (`conformal.py:71`) | 0 | 0 |
| R08 | fit_quantiles: '-' -> '+' in `1 - alpha` (`conformal.py:42`) | 1 | 4 |
<!-- END:RANDOM_TABLE -->

The two right-hand columns count failing tests (a parametrised test counts once per case). Five of the eight are
killed. The existing tests kill all five; the new tests kill four of them (R01, R03, R04, R08) and none alone. R04
(the history window clamped at step 1 instead of 0) has one existing killer, a14's comparison of a speed prototype
with `add_history` on generated ledgers, which is a hypothesis test that is not derandomised, so whether it finds
the one-step difference can vary from run to run; the two new history tests find it on fixed examples. Three
survive every test, existing and new:

- **R05** changes one candidate upper bound of the review-band grid (`t * 2` to `t * 3`, `calibration.py`). Nothing
  specifies the grid, so no test can say which is right: a tunable constant, not a contract.
- **R06 and R07** change the guard `(y == 0).any()` in `conformal.evaluate` (the same line, twice). The result
  differs only when the evaluated split lacks one of the classes, which no test constructs.

None of the three is a leak or a wrong number on ordinary data, and none is strictly equivalent either: R06 and R07
are an untested edge case. The sample is small and not eight independent draws (R01, R03 and R08 mutate one
function, two of them one line; R06 and R07 one line). As a score it is highly uncertain (5 of 8; Wilson 95%
interval 0.31-0.86; 3.9% of the sites). An earlier draw with the same seed on the source at `c083165`
(`mutation_random_c083165.json`; the pool differs because the source does, and five of its eight mutants are the
same edits as R01, R03, R04, R06 and R07 here) also ended 5 of 8, with the same three kinds of survivor; there the
history clamp was killed by the new tests alone, because a14's prototype test did not exist yet. The two draws
overlap, so they are not pooled. What they show is narrower than a score: the new tests were not fitted only to
the hand mutants (they kill four mechanical mutants they were not written for), and at the merged head they add
no kill on this sample that the existing tests do not already make.

Uncertain as it is, this is the closer of the two figures to a detection rate: the sites were drawn by a fixed rule
from a list of functions fixed in advance, while the 24 hand mutants were chosen by me, partly at suspected gaps, so
their 17 of 24 should not be read as one. The independent verification did not re-run these eight mutants.

## 6. Do saved decision rules depend on the test labels?

`label_invariance.py` builds the tests' workspace twice (6,000 synthetic rows, seed 1), the second time with the
test split's labels replaced by a permutation of themselves, runs twelve modules in pipeline order in both (tune,
train, evaluate, calibrate, conformal, ood, attack `--harden`, uncertainty, thresholds, policy, experiments, release)
and compares everything they save.

<!-- BEGIN:LABELS_TABLE -->
| Bundle | Components compared | Components that differ |
|---|---|---|
| best.joblib | calibrator (grid), columns, conformal, cost_threshold, model (validation scores), name, ood.bounds, ood.cutoff, ood.detector (validation scores), ood.flag_rate, review_band, threshold | none |
| ensemble.joblib | columns, members (validation scores), name | none |
| hardened.joblib | columns, model (validation scores), n_train, name, threshold, val_pr_auc | none |
| hist_gradient_boosting.joblib | columns, model (validation scores), name | none |
| logistic_regression.joblib | columns, model (validation scores), name | none |

| JSON artifact | Leaves | Differ | Leaves that differ (list positions collapsed to *) |
|---|---|---|---|
| calibration.json | 8 | 4 | brier_cal, brier_raw, ece_cal, ece_raw |
| conformal.json | 49 | 27 | isotonic_band.auto_cost, isotonic_band.auto_fn, isotonic_band.auto_fp, rows.*.auto_cost, rows.*.auto_fn, rows.*.auto_fp, rows.*.coverage_fraud, rows.*.coverage_legit, rows.*.frauds_in_review |
| experiments.json | 70 | 44 | learning_curve.*.test_pr_auc, weighting.*.f1, weighting.*.fn, weighting.*.fp, weighting.*.pr_auc, weighting.*.precision, weighting.*.recall, weighting.*.test_cost |
| metrics_val.json | 7 | 0 | none |
| ood.json | 93 | 61 | attack_auc.ood_score, policy.*.auto_cost, policy.*.auto_fn, policy.*.auto_fp, policy.*.frauds_in_review, quality.*.fraud_rate, quality.*.frauds, quality.*.pr_auc, quality.*.recall, rates.*.by_isolation_forest, rates.*.by_range_envelope, rates.*.flag_rate, rates.*.mean_score, rates.*.top_out_of_range.* |
| policy.json | 110 | 40 | analysts.*.total_cost, analysts.*.total_cost_no_review, sweep.*.cost_no_review, sweep.*.cost_with_review, sweep.*.precision, sweep.*.recall |
| release.json | 57 | 28 | challenger.attack_recall, challenger.disparity, challenger.ece, challenger.fpr, challenger.pr_auc, challenger.recall, challenger_path, champion.attack_recall, champion.disparity, champion.ece, champion.fpr, champion.pr_auc, champion.recall, checks.*.challenger, checks.*.champion, checks.*.passed, reasons.* |
| robustness.json | 24 | 12 | baseline.clean.recall, baseline.combined.recall, baseline.consistent_dest.recall, baseline.partial_drain.recall, baseline.small_amounts.recall, baseline.split_transaction.recall, hardened.clean.recall, hardened.combined.recall, hardened.consistent_dest.recall, hardened.partial_drain.recall, hardened.small_amounts.recall, hardened.split_transaction.recall |
| test_metrics.json | 22 | 20 | hist_gradient_boosting.accuracy, hist_gradient_boosting.f1, hist_gradient_boosting.fn, hist_gradient_boosting.fp, hist_gradient_boosting.pr_auc, hist_gradient_boosting.precision, hist_gradient_boosting.recall, hist_gradient_boosting.roc_auc, hist_gradient_boosting.tn, hist_gradient_boosting.tp, logistic_regression.accuracy, logistic_regression.f1, logistic_regression.fn, logistic_regression.fp, logistic_regression.pr_auc, logistic_regression.precision, logistic_regression.recall, logistic_regression.roc_auc, logistic_regression.tn, logistic_regression.tp |
| threshold_policy.json | 42 | 18 | results.*.disparity_ratio, results.*.fn, results.*.fp, results.*.precision, results.*.recall, results.*.test_cost |
| thresholds.json | 4 | 0 | none |
| tuned_params.json | 5 | 0 | none |
| uncertainty.json | 71 | 40 | abstain.*.auto_cost, abstain.*.auto_fn, abstain.*.auto_fp, abstain.*.frauds_in_review, disagreement.*.mean_score, disagreement.*.mean_std, disagreement.*.share_std_over_0.*, ensemble_pr_auc, ensemble_roc_auc, single_pr_auc, single_roc_auc |
<!-- END:LABELS_TABLE -->

Reading the table: no component of any saved bundle changes (models and ensemble members compared by their
validation scores, calibrators on a 2,001-point grid, novelty detectors by their scores, and every scalar rule). In
the JSON artifacts every choice is unchanged: both models' thresholds and validation costs, the tuned parameters,
the review band, the cost threshold, the chosen conformal alpha and quantiles, the novelty cutoff, the policy sweep's
bands and thresholds, all three segment-threshold policies, and the weighting experiment's thresholds. Every leaf
that differs is a measurement on the test split (metrics, costs, coverage, recalls under attack, flag rates of
groups that are defined by the test labels) or the temporary directory's name
(`challenger_path`). Two things this check does not clear:

- `release.json`: `checks.*.passed` and `reasons.*` differ. The gate's verdict is computed from test-split metrics;
  that is AUD-33 (known, open), seen here from a different angle. The verdict itself was "hold" in both builds.
- The comparison covers what the modules save under `models/`, not their prose reports. a01's finding that
  `experiments.py:93` (at `653e707`; `:113` at this branch's head, after a18's changes to that file) names the
  weighting winner by test cost is a statement in `reports/experiments.md`, which this check does not read.

Strength: for these twelve modules on this workspace, a convincing negative (a deterministic comparison; one
permutation is enough to expose a dependence unless it is on a statistic the permutation preserves, such as the
number of test frauds). It says nothing about modules not in the list (feedback, poison, drift, privacy, fairness,
stability, counterfactual, confidence, scorecard) or about choices made by a person looking at test results (AUD-23).

Independent verification (partial): `label_invariance.py` was not re-run. The in-suite guard that covers evaluate,
calibrate and conformal (`test_decision_rules_do_not_depend_on_test_labels`) was run: it passes on the clean code
and fails under M01 and under M12, so it can see the leaks it is meant for. For those three modules the negative is
therefore checked twice; for the other nine it rests on this audit's single run (`label_invariance.json`).

## 7. Isolation and order dependence

Runs (`experiments/results/a12-testing/isolation.json`; each compared test by test with the default-order run):

<!-- BEGIN:ISO_TABLE -->
| Run | Result | Seconds | Tests whose outcome differs from the default-order run |
|---|---|---|---|
| reference (default order) | 474 passed, 4 skipped, 43 xfailed, 6 warnings | 133.1 | - |
| each of 33 files alone, in a fresh process | 521 tests run | 257 | sprint_calibration::test_results_files_carry_the_numbers_the_document_quotes: skipped -> passed |
| reversed | 474 passed, 4 skipped, 43 xfailed, 6 warnings | 133.3 | none |
| within_1 | 1 failed, 473 passed, 5 skipped, 42 xfailed, 6 warnings | 133.3 | audit_regressions::test_aud09_reported_recall_is_the_deployed_auto_block_recall: xfailed -> skipped; trust::test_runlog_records_training: passed -> failed |
| within_2 | 1 failed, 473 passed, 4 skipped, 43 xfailed, 6 warnings | 151.8 | trust::test_runlog_records_training: passed -> failed |
| all_1 | 1 failed, 473 passed, 4 skipped, 43 xfailed, 6 warnings | 162.4 | trust::test_runlog_records_training: passed -> failed |
| all_2 | 1 failed, 474 passed, 4 skipped, 42 xfailed, 6 warnings | 157.0 | audit_regressions::test_aud09_reported_recall_is_the_deployed_auto_block_recall: xfailed -> failed |
<!-- END:ISO_TABLE -->

`within_N` shuffles the files and the tests inside each file with seed N; `all_N` shuffles every test. The runs
cover the 521 tests collected at `8575bb3`; the pin added afterwards (TST-05 a) uses a private copy of the run log
and was run alone, in its file and in the default-order suite, not in a shuffle.

**File order does not matter.** The reversed run agrees with the default order on every test.

**Test order does.** Each of the four shuffles changed at least one outcome. Four mechanisms account for every
difference in the table:

- **(a) A test that passes only in file order (new).** `test_trust.py::test_runlog_records_training` reads the last
  line of the workspace's run log and expects a training run (`runs[-1]["best"]`, `test_trust.py:246`).
  `test_release_gate_compares_and_promotes`, about 170 lines further down, promotes a challenger, and `release.main` then
  appends a record of another kind to the same log (`release.py:186`). In file order the first runs before the
  second. In `within_1`, `within_2` and `all_1` it ran after and failed with `KeyError: 'best'`; in `all_2` it ran
  before and passed. The two test ids in that order reproduce it in six seconds (1 failed, 1 passed). The test,
  `release.py` and the log's location are the same at `969af5f`; the three shuffle orders kept from the earlier
  sessions all happened to put the two in file order (`within_1.order`, `within_2.order` and `all_1.order` under
  `experiments/results/a12-testing/isolation_xml/` at commit `db95cdf`), which is why the earlier draft of this
  audit reported that shuffling inside files changes nothing. That sentence described three samples.
  Pinned: the new strict expected failure calls the test itself after a promotion record, on a private log. The
  independent verification ran the two test ids in that order and got the same result (1 failed with
  `KeyError: 'best'`, 1 passed), and ran the pin with `--runxfail` (it fails with the same error). The pin's reason
  string said "seen in four of four shuffled runs"; it now says three of the four (`within_1`, `within_2`, `all_1`),
  and `tests/test_sprint_testing_fix.py` checks it against `isolation.json`.
- **(b) The AUD-09 pin has three outcomes.** In the default order it is an expected failure. In `within_1` it ran
  before any test had attached a calibrator to the shared bundle and called `pytest.skip`
  (`test_audit_regressions.py:171`). In `all_2` it passed, and strict mode reports an unexpected pass as a failure:
  for the bundle that order had produced, the reported recall equalled the deployed auto-block recall. Which
  earlier tests produce that bundle I did not trace; it was seen in one run, and the independent verification did
  not re-run it. Either way the pin's outcome says something about the order, not about AUD-09, which is open.
- **(c) Assertions that run only in some orders** (by reading, not visible in outcomes): the two `test_trust` tests
  of section 4 that check the review override and the full-stack counterfactual only if an earlier test attached a
  calibrator.
- **(d) A guard that skips once the session workspace exists (new).**
  `test_sprint_calibration.py::test_results_files_carry_the_numbers_the_document_quotes` was skipped in the
  default-order run and in all five other full runs, and passed when its file ran alone: the result file it guards
  exists, but the test looks for it under `config.ROOT`, which the session fixture moves to the scratch workspace
  (section 4). What decides it is fixture order, not the full suite as such. The independent verification found
  that it skips whenever any test that uses `trained_workspace` runs first: its file alone gives 25 passed; run after
  one such test, the two together give 25 passed and 1 skipped (the skip is this guard). In the default order the
  first file already uses the fixture, so there the guard never runs; a shuffle that put it before every such test
  would run it, and none of the four here did. It is still skipped in the default-order run at the merged head.

Running a file alone otherwise changes nothing: the other 32 per-file runs agree with the full run on every test.

AUD-39 asked for a random-order CI job and none exists. On this evidence it would be red: three of four shuffles
fail on (a), the fourth on (b). The independent verification reproduced (a) and (d) with targeted runs; it did not
re-run the per-file, reversed and shuffled runs themselves.

**Hermeticity.** The default-order run changed, created and deleted no file in the repository tree (a snapshot of
size and modification time of every file before and after, excluding `.git`, bytecode and tool caches and this
audit's own result directories). The one thing the suite writes into the checkout is hypothesis's example database
(`.hypothesis/`, git-ignored). The harness disables pytest's cache plugin, so `.pytest_cache` was not exercised.

## 8. Runtime and proposed markers

Read the shares, not the seconds. In the default-order run the two benchmark smoke tests take 16% of the test time
and the ten slowest tests 43%; the absolute times below are from one run on a shared machine and move with its
load (the independent verification's full run of the same suite took 391 s, against 133 s of wall time here).

<!-- BEGIN:RUNTIME -->
Total test time in the reference run: 127 s over 521 tests (wall 133.1 s); the ten slowest take 55 s (43%).

| File | Tests | Seconds | Share |
|---|---|---|---|
| test_trust | 40 | 31.0 | 25% |
| test_benchmark | 20 | 21.1 | 17% |
| test_sprint_repro | 26 | 16.9 | 13% |
| test_sprint_perf | 26 | 10.2 | 8% |
| test_sprint_testing | 30 | 8.7 | 7% |
| test_api | 8 | 7.2 | 6% |
| test_sprint_architecture | 24 | 5.9 | 5% |
| test_sprint_defenses | 18 | 2.7 | 2% |
| test_properties | 4 | 2.5 | 2% |
| test_sprint_security | 32 | 2.3 | 2% |
| test_sprint_stats | 13 | 2.0 | 2% |
| test_sprint_privacy | 38 | 2.0 | 2% |
| test_sprint_datasets | 15 | 1.9 | 1% |
| test_sprint_data_realism | 20 | 1.8 | 1% |
| test_sprint_methodology | 6 | 1.5 | 1% |
| test_dashboard | 1 | 1.3 | 1% |
| test_sprint_observability | 19 | 1.3 | 1% |
| test_sprint_calibration | 25 | 1.3 | 1% |
| test_sprint_redteam | 36 | 1.0 | 1% |
| test_sprint_fairness | 42 | 0.9 | 1% |
| test_audit_regressions | 16 | 0.9 | 1% |
| test_sprint_llm_safety | 23 | 0.7 | 1% |
| test_tracking | 4 | 0.4 | 0% |
| test_llm_path | 4 | 0.3 | 0% |
| test_sprint_integration | 4 | 0.3 | 0% |
| test_sprint_stats_regressions | 3 | 0.2 | 0% |
| test_research_dashboard | 3 | 0.1 | 0% |
| test_pipeline | 2 | 0.1 | 0% |
| test_sprint_novelty | 8 | 0.1 | 0% |
| test_schema | 4 | 0.0 | 0% |
| test_features | 3 | 0.0 | 0% |
| test_sequence | 3 | 0.0 | 0% |
| test_data | 1 | 0.0 | 0% |

| Test | Seconds | Share |
|---|---|---|
| benchmark::test_smoke_run_writes_results_and_a_complete_manifest | 10.6 | 8.4% |
| benchmark::test_smoke_run_is_reproducible | 10.3 | 8.1% |
| sprint_perf::test_bench_records_the_machine_repeats_batches_and_splits_a_decision_into_steps | 6.0 | 4.7% |
| trust::test_feedback_loop_policies | 5.9 | 4.7% |
| sprint_repro::test_shap_summary_figure_is_the_same_file_on_every_run | 4.8 | 3.8% |
| api::test_health_and_predict | 3.9 | 3.1% |
| sprint_testing::test_predictions_do_not_depend_on_pythonhashseed | 3.7 | 2.9% |
| trust::test_poisoning_lowers_target_recall_and_sanitiser_removes_poison | 3.4 | 2.7% |
| sprint_architecture::test_importing_the_dashboard_does_not_run_the_app | 3.1 | 2.5% |
| sprint_repro::test_forest_fingerprint_is_stable_although_its_pickle_is_not | 3.1 | 2.5% |
| sprint_repro::test_content_fingerprints_are_the_same_for_every_load_process_and_hash_seed | 3.0 | 2.4% |
| trust::test_membership_inference_audit | 2.4 | 1.9% |
| trust::test_experiments_weighting_and_learning_curve | 2.4 | 1.9% |
| sprint_architecture::test_serving_does_not_import_the_training_or_plotting_stack | 2.3 | 1.8% |
| trust::test_ablation_runs_on_two_groups | 2.3 | 1.8% |
<!-- END:RUNTIME -->

In the fully shuffled runs module-scoped fixtures (the benchmark smoke run among them) are rebuilt each time pytest
returns to their file, which is why those runs take about a fifth longer than the default order (157-162 s against
133 s). Two of the six files merged after `969af5f` are now among the five slowest: `test_sprint_repro` (17 s,
mostly tests that start fresh interpreters) and `test_sprint_perf` (10 s, half of it one benchmark-harness test).

Proposed markers (a proposal: registering markers needs `pyproject.toml`, which this sprint may not edit, and an
unregistered marker only warns, so none is used here):

- `slow`: over about 3 s on an idle machine: the benchmark smoke module, the `test_trust` tests that run a whole
  module (`uncertainty`, `feedback`, `poison`, `ablation`, `experiments`, `adversarial --harden`, `confidence`,
  `tune`, `privacy`), `test_sprint_perf::test_bench_records_the_machine...`,
  `test_sprint_repro::test_shap_summary_figure...`, `test_sprint_defenses::test_harden_subset...`, and the
  subprocess tests.
- `subprocess`: tests that start a fresh interpreter (the two import checks in `test_sprint_architecture`, the
  fingerprint tests in `test_sprint_repro`, the hash-seed test); they also depend on PYTHONPATH and the venv.
- `workspace`: tests whose fixture closure includes `trained_workspace`; they share mutable state, and they are the
  ones a random-order job should exercise.
- `pin`: the strict expected failures, so CI can list open issues separately from regressions.

Register them in `[tool.pytest.ini_options] markers = [...]` with `--strict-markers`, so a typo fails instead of
silently selecting nothing. A `-m "not slow"` lane would then run the rest quickly, with the full suite as the gate.

Separately, `n_jobs=-1` (permutation importance in `evaluate.main`, the isolation forest, the random forest) makes
every suite run start one joblib worker per core (8 here); on a shared machine joblib's documented
`LOKY_MAX_CPU_COUNT` should cap them without a code change (not tried here).

## 9. Experiments and their uncertainty

Rows 1-5 and 8-10 were run on the merged code in this session; rows 6 and 7 are carried from `969af5f` (their
inputs are byte-identical at the head). The last column says what the independent verification re-ran (section 14).

| # | Experiment | Data | Result | Strength | Independent verification |
|---|---|---|---|---|---|
| 1 | 24 hand mutants against the 32 existing test files (`mutation_before.json`, scratch copy of `26d24b8`) | tests' workspace (synthetic, 6,000 rows, 18 test frauds) | 17 killed, 7 survive. A count over 24 bugs I chose, partly at suspected gaps, and not a detection rate, so no interval is given (row 3 is the held-out sample); 10 have a killer in a pre-sprint file. At `969af5f`, 26 files: 13 killed, 11 survive (`mutation_before_969af5f.json`) | each kill or survival: statistically convincing (deterministic, repeatable; one killer of M02-M04 is a hypothesis test that is not derandomised, and each of those mutants has other killers). 17 of 24 as a detection rate: unsupported (hand-picked bugs; use row 3). The change from 13 to 17: convincing as a count, with five mutants re-anchored to rewritten lines | partially: 5 of the 7 survivals reproduced (M01, M09, M12, M16, M20 applied together: 447 passed, 4 skipped, 40 xfailed); M08, M21 and the 17 kills not re-run |
| 2 | Each mutant against the new test written for it (`mutation_after.json`) | same | 22 of 22 killed, including all 7 survivors of the existing suite | convincing that each test detects its mutant; as a suite score it is by construction and should not be quoted | for those five survivors each new test fails (M01, M12 and M20 also one at a time); the other rows not re-run |
| 3 | Eight held-out mechanical mutants against all 33 test files (`mutation_random.json`) | same | 5 of 8 killed (existing tests 5, new tests 4, only the new tests 0); 3 survive everything | highly uncertain as a score (n = 8 of 205 sites, three on one function, two pairs on one line; Wilson 95% interval 0.31-0.86); even so the less biased of rows 1 and 3 | not re-run |
| 4 | Test labels permuted, twelve modules re-run (`label_invariance.json`) | same | 0 of 27 bundle components differ; 13 JSON artifacts, every differing leaf a test-split measurement or a temporary path except the release gate's per-check results (`release.json` `checks.*.passed`, `reasons.*`; AUD-33) | convincing for these modules on this workspace; one permutation | partially: `label_invariance.py` not re-run; the in-suite guard for evaluate, calibrate and conformal passes on clean code and fails under M01 and M12 |
| 5 | Default order, reversed, 33 files alone, two within-file shuffles, two full shuffles (`isolation.json`, 521 tests) | same | 0 files written into the repository outside git-ignored tool caches (the snapshot skipped them; the suite writes `.hypothesis/`); reversed: 0 differences; per-file: 1 (a guard that skips once the session workspace exists); 4 of 4 shuffles change an outcome (one test fails in 3, the AUD-09 pin skips in 1 and unexpectedly passes in 1) | the `KeyError` failure and the skipped guard: convincing (cause read in the code; the failure reproduced with two test ids). The pin's unexpected pass: directionally suggestive (one run, cause not traced). "No other order dependence": highly uncertain (four shuffles of 521 tests) | (a) reproduced with the two test ids; (d) reproduced (alone 25 passed; run after a `trained_workspace` test, the two together 25 passed and 1 skipped, the guard); (b), (c) and the runs themselves not re-run |
| 6 | Threshold tuner on the committed benchmark's `ulb_creditcard` cells (`threshold_on_weak_model.json`; run at `969af5f`) | REAL: PCA-anonymised card transactions, frozen benchmark splits; 24 / 49 validation and 75 / 99 test frauds; the three miscosted cells are a one-feature model (test PR-AUC 0.004) | 12 of 12 cells reproduce the stored threshold and cost; 3 miscosted (temporal, common, seeds 0-2): reported 240, true 279 / 270 / 296; test 841 / 826 / 870 vs 750 for flagging nothing | statistically convincing (an exact recount, 3 of 3 seeds); the seeds share one split, so this is one dataset and one split | re-run at the branch head: every number reproduced; `within.json` agrees for the three rows |
| 7 | Threshold tuner on the baseline (`threshold_on_baseline.json`; run at `969af5f`) | synthetic baseline, validation split (45,000 rows, 59 frauds) | 3 of 3 saved thresholds are the brute-force optimum, costs exact (66, 148, 400) | convincing | result file read, not re-run |
| 8 | Replay of the population shift with two monitor references (`replay_reference.json`) | tests' workspace; the 300,000-row model's reference file read-only | pre-shift alert days 15 of 15 with either reference; lag 0 with either | convincing for this workspace; says nothing about the baseline's replay (about 1,450 rows a day there) | the pin fails with "15 of 15" under `--runxfail`; `replay_reference.py` not re-run |
| 9 | AUD-08 and AUD-09 pin conditions on six rebuilt workspaces (`pin_stability.json`) | synthetic, generator seeds 0-5, 18 test frauds each | 0 of 6 flips for either pin | directionally suggestive: with 0 of 6 the 95% upper bound on the flip rate is 39% | not checked |
| 10 | Runtime of the default-order run | same as 1 | section 8 | shares of the total: directionally suggestive (one run, shared machine); absolute seconds: highly uncertain | not checked; its full run took 391 s (133 s wall here) |

## 10. Claims invalidated or weakened

- **"474 passed" as evidence that the pipeline is right.** Weakened three ways. Seven specific bugs, including two
  that leak test labels into a decision rule, change the outcome of no existing test (TST-02; five of the seven,
  both label leaks among them, re-checked independently); this gives AUD-40 concrete examples on a committed,
  repeatable harness. It is not a miss rate: I chose the 24 bugs, partly at suspected gaps, and the held-out sample
  (5 of 8 killed) is too small to give one. The sprint raised the count of test functions outside this audit's file
  from 106 to 410 and the number of these 24 bugs that some test kills from 10 to 17, without reaching the two
  label-leak bugs. And the count includes 14 tests that read only stored results or document text, one of which is
  skipped in every default-order run (section 4, TST-05 d).
- **"The suite passes" as a statement that does not depend on order.** Invalidated: each of the four shuffles
  changes an outcome and fails the run, three on the run-log test's `KeyError` and one on the AUD-09 pin's strict
  unexpected pass (TST-05; the `KeyError` was reproduced independently). This also withdraws a sentence of this
  audit's earlier draft ("shuffling files and the tests inside them changes nothing").
- **"cost-optimal threshold" in the benchmark's `ulb_creditcard` common-feature rows.** Invalidated for three
  stored rows (REAL data): the threshold costs more than flagging nothing, on validation and on test (TST-03). The
  rows belong to a degenerate one-feature model (test PR-AUC 0.004), not to a typical operating point.
- **The threshold step is "sound" (`docs/independent_audit.md:86`).** True of the split it uses; the arithmetic is
  wrong where no threshold catches a fraud at positive precision.
- **`test_replay_detects_population_shift` shows that the monitor detects a shift the day it starts.** It does not:
  the monitor alerts every day in that workspace (TST-07).
- **AUD-39 "fixed".** One of its two open parts is now closed (a07 resolves the monitor reference at call time,
  with a test). The other, a random-order CI job, still does not exist, and it would fail (TST-05).
- **A strict pin "pins the open issue".** Not on its own: at `969af5f` two pins had outlived their fix and failed
  the suite and a third could not flip (TST-01, fixed since); this audit's AUD-39 and TST-14 pins were overtaken
  the same way; and the AUD-09 pin's outcome depends on test order.
- **This audit's own earlier drafts.** "No artifact shows TST-03" was wrong (three benchmark rows do).
  "Data-dependent pins flip on data alone" was refuted (0 of 6 seeds). "No other test asks the monitor to say ok"
  was wrong: mutant M24 was written to show it and an existing test killed it. "Within-file shuffles change
  nothing" was three lucky samples.

## 11. Claims that survived

Each holds on the code at the head, on synthetic data, under the checks named:

- **The saved decision rules are chosen without the test labels** (the release gate's verdict excepted: it is
  computed from the test split, AUD-33): thresholds, calibrator, review band, conformal alpha and quantiles,
  novelty cutoff, tuned parameters, hardened model, ensemble, segment thresholds (section 6; AUD-01, AUD-03 and
  AUD-29 stay fixed). Convincing for the twelve modules run: for evaluate, calibrate and conformal
  checked twice (the independent verification confirmed that the in-suite guard passes and fails under M01 and
  M12), for the other nine resting on this audit's single deterministic run.
- **Account history uses strictly earlier transactions and a [step - 24, step) window**: equal to a brute-force
  reference on 60 generated ledgers and one fixed, and at the window's edge by hand. Convincing (exact).
- **The deployed decision is the documented three-way rule on the calibrated probability, and novelty forces
  review**: checked with stand-in model, calibrator and detector whose every output the test fixes. Convincing.
- **Split conformal coverage matches finite-sample theory**, `ceil((n + 1)(1 - alpha)) / (n + 1)`, within 4 standard
  errors and 0.01, for both classes at three (n, alpha) settings, 6,000 calibration sets each. Convincing for the
  quantile and set construction; it does not test exchangeability of real validation and test data.
- **Isotonic calibration removes class-weight inflation** in a known-truth simulation: over 95% of the raw score's
  Brier excess is removed and ECE falls more than five-fold. Convincing for the calibrator; AUD-10 (ECE is
  uninformative at 0.13%) is untouched.
- **Same seed, same predictions; a different seed, different predictions; `PYTHONHASHSEED` does not matter**:
  features, scores, the tuned rule and the decisions are identical from two fresh interpreters with hash seeds 1
  and 123. Convincing for the path exercised (generator, split, features, two models, calibrator, band, `score`).
- **The CLI scorer and the batch API agree** row for row on 60 rows (scores to 1e-12, decisions exactly). They
  share AUD-25 (history from the request only), so agreement between them says nothing about agreement with
  training-time features.
- **The monitor's alert-rate z is the two-sample statistic a07 documented**: 3.88 by hand for a 400-row window
  against a 10,000-row reference, and the one-sample value (4.0) when the reference carries no size. Convincing
  (exact).
- **The suite is hermetic outside git-ignored tool caches and independent of file order** (TST-06; not checked
  independently).
- **The baseline's saved thresholds are exactly cost-optimal on validation** (experiment 7; the independent
  verification read the result file and did not re-run it).
- **The fixes merged since `969af5f` did not cost a kill**: every mutant killed then is killed now.

## 12. Open uncertainties

- **The mutation score is not a property of the suite.** 24 bugs chosen by one reader, partly at places that reader
  suspected were untested, each one line. A different list would give a different number; the held-out sample is
  too small to settle it. Equivalent mutants were avoided by construction (every mutant is killed by some test,
  existing or new).
- **Kills were measured on one workspace** (seed 1). Incidental kills would differ on another; direct kills should
  not. Not measured.
- **"Pre-sprint files" is an attribution inside one run** at the sprint head, not a run of the old suite on the old
  code.
- **Then against now compares two code bases.** Five mutants were re-anchored because their line was rewritten; for
  M15 the statistic itself changed (one-sample to two-sample). Each is the same mistake in the new code, by my
  reading.
- **The mutation runs used a scratch copy of `26d24b8`.** Up to the verified branch head `1775d4b` the commits after
  it change no source file, and in `tests/` only a docstring and the added pin in this audit's own file (`git diff
  26d24b8 1775d4b -- src tests`). The correction pass's merges of the later sprint branch do change source and test
  files; of the files the mutants change, `api.py`, `narrate.py` and a docstring in `ood.py` (`git diff 26d24b8 HEAD
  -- <the mutants' files>`; the note under the title), and the mutation runs were not repeated after them.
- **Order dependence was sampled, not exhausted**: two full shuffles, two within-file shuffles, one reversal, and
  the earlier sessions' shuffles missed a failure these found. The cause of the AUD-09 pin's unexpected pass in
  one shuffle was not traced. The silent kind (a test that passes while skipping its main assertion) is visible
  only by reading; I found two and may have missed others. The isolation runs predate the last pin.
- **TST-03's reach beyond the benchmark was not searched**: attacked, poisoned and per-segment thresholds in the
  shipped artifacts were not recounted. (This audit did not re-run the benchmark check at the merged head; the
  independent verification did, at the branch head, with identical numbers. The baseline check was not re-run.)
- **The classification is one reader's**, and so is the split of the 138 newer functions into package, study and
  guard tests (it follows the notes column of Appendix A). No second rater.
- **Hypothesis tests in this audit's file are derandomised** (the same 60 examples every run), which makes mutation
  runs repeatable and means they explore less than a randomised run would over time. a14's hypothesis test of the
  history prototype is not derandomised, so its kills (M02-M04, R04) can vary between runs.
- **Nothing here is on real PaySim**, and apart from TST-03's benchmark check nothing is on real data.

## 13. Recommended next steps

1. **Fix `tune_threshold`** (TST-03) as proposed, turn its pin into a regression test, lift the property test's
   restriction, and regenerate the three benchmark rows. By my reading the same change also makes a18's pin of the
   "flag nothing" limit pass (`test_sprint_baselines.py::test_tune_threshold_can_choose_to_flag_nothing`: with
   +inf a candidate, its constant score costs 100, not 5,000), so that marker has to go in the same commit (TST-01).
2. **Make the suite order-independent, then add a random-order job to CI** (AUD-39's open action): `-p` a seeded
   shuffle plugin (the one in `scripts/sprint/a12-testing/shuffle_plugin.py` is 40 lines) and fail on any outcome
   that differs. First: let `test_runlog_records_training` look for the last training record instead of the last
   line (TST-05 a); give the AUD-09 pin and the two conditional `test_trust` tests a fixture that builds the
   calibrated bundle they need (b, c); resolve the repository root from `__file__` in the calibration guard (d).
3. **Keep the label-invariance test and widen it.** `test_decision_rules_do_not_depend_on_test_labels` covers
   evaluate, calibrate and conformal; M01 and M12 are the kind of bug it exists for. The modules section 6 did not
   run (feedback, poison, drift, privacy, fairness, stability, counterfactual, confidence, scorecard) have no such
   check.
4. **Give the replay test a workspace where the monitor is quiet before the shift** (a larger test split or
   coarser days), then assert on the pre-shift days too (TST-07).
5. **Keep the mutation harness** as a periodic check (57 minutes for 24 mutants on a shared machine), and add a
   mutant whenever a bug is fixed without a test (as AUD-30 was).
6. **Decide what the study-script tests are for.** The differential checks that kill M02, M13 and M15 compare the
   package with code under `scripts/sprint/`. Either move the reference implementations they need into `tests/`,
   or accept that deleting a study script silently removes those kills.
7. **Replace same-code oracles** in `test_aud01`, `test_aud03_conformal_alpha...` and `test_aud29` with direct
   checks on the table, as `test_chosen_review_band_respects_the_budget` does.
8. **Skip the checkout assertion** in `test_tracking` outside a checkout (TST-13). (The other guard proposed here,
   of `thresholds.evaluate` against an empty disparity summary, TST-14, has been made by a09.)
9. **Put "run the pins after every fix" on the integration checklist** (TST-01), and register the markers of
   section 8 with `--strict-markers`.

## Appendix A: every test, classified

Generated by `scripts/sprint/a12-testing/classify.py` (labels by hand, joined with what pytest collects).

<!-- BEGIN:APPENDIX -->
| File | Test | Category | Also | Notes |
|---|---|---|---|---|
| api.py | `test_api_key_is_enforced_when_set` | security |  |  |
| api.py | `test_bench_measures_latency` | code_path |  | shared |
| api.py | `test_evasion_risk_from_ensemble` | code_path |  | shared; writes ensemble.joblib into the workspace |
| api.py | `test_health_and_predict` | code_path | integration | shared; response schema only |
| api.py | `test_request_id_is_echoed_and_logged` | security | integration |  |
| api.py | `test_request_log_and_monitor_endpoint` | integration | security | shared; ids not logged |
| api.py | `test_validation_rejects_bad_input` | security | data |  |
| api.py | `test_version_and_fingerprint_header` | integration |  | shared |
| audit_regressions.py | `test_aud01_review_band_is_chosen_on_validation` | scientific |  | leakage; same-oracle (re-derives the band with choose_band); mutates shared bundle |
| audit_regressions.py | `test_aud02_conformal_scores_do_not_use_the_validation_fitted_calibrator` | code_path |  | pins an implementation detail (_probs is the raw score) |
| audit_regressions.py | `test_aud03_conformal_alpha_is_chosen_on_validation` | scientific |  | leakage; same-oracle; mutates shared bundle |
| audit_regressions.py | `test_aud03_conformal_quantile_with_too_few_points_always_includes_the_class` | numerical | statistical | only the n < 1/alpha corner |
| audit_regressions.py | `test_aud04_ood_envelope_does_not_flag_traffic_after_the_training_window` | scientific | data | mutates shared bundle |
| audit_regressions.py | `test_aud05_gate_allows_history_words_only_when_history_is_in_the_evidence` | security |  |  |
| audit_regressions.py | `test_aud05_gate_does_not_read_digits_inside_feature_names` | security |  |  |
| audit_regressions.py | `test_aud07_model_does_not_use_absolute_time` | data | scientific | pin AUD-07 |
| audit_regressions.py | `test_aud08_test_frauds_go_to_destinations_unseen_in_training` | data | scientific | pin AUD-08 |
| audit_regressions.py | `test_aud09_reported_recall_is_the_deployed_auto_block_recall` | scientific |  | pin AUD-09; skips (not xfails) if no calibrator is attached |
| audit_regressions.py | `test_aud10_ece_penalises_a_constant_base_rate_predictor` | statistical |  | pin AUD-10 |
| audit_regressions.py | `test_aud12_replay_leaves_room_for_label_based_detection` | scientific | data | pin AUD-12 |
| audit_regressions.py | `test_aud24_gate_rejects_fabrication_without_banned_words` | security |  | pin AUD-24 |
| audit_regressions.py | `test_aud28_promotion_does_not_carry_score_dependent_attachments` | integration |  |  |
| audit_regressions.py | `test_aud29_policy_bands_are_chosen_on_validation_data` | scientific |  | leakage; same-oracle |
| audit_regressions.py | `test_aud31_zero_history_does_not_license_history_claims` | security |  |  |
| benchmark.py | `test_a_feature_on_a_handful_of_rows_is_not_available` | numerical | data |  |
| benchmark.py | `test_canonical_validation_catches_problems` | data |  |  |
| benchmark.py | `test_common_features_are_nan_where_a_dataset_lacks_the_field` | data |  |  |
| benchmark.py | `test_content_fingerprint_tracks_content` | data | numerical | provenance |
| benchmark.py | `test_entity_window_uses_only_strictly_earlier_rows_and_respects_delay` | numerical | scientific | leakage-safe window by hand |
| benchmark.py | `test_frozen_test_set_cannot_change_silently` | data |  |  |
| benchmark.py | `test_grouped_split_keeps_test_entities_out_of_training` | data | scientific |  |
| benchmark.py | `test_guard_refuses_incompatible_feature_schemas` | data |  |  |
| benchmark.py | `test_handbook_simulator_follows_its_documented_rules` | data | numerical |  |
| benchmark.py | `test_metrics_by_hand` | numerical |  |  |
| benchmark.py | `test_open_download_loader_reads_the_file_and_enforces_the_checksum` | data | security | offline, fake file |
| benchmark.py | `test_paired_intervals_detect_a_planted_calibration_gain` | statistical |  |  |
| benchmark.py | `test_registry_metadata_is_complete_and_honest` | data |  | provenance |
| benchmark.py | `test_reports_render_and_label_the_data` | code_path |  |  |
| benchmark.py | `test_smoke_run_is_reproducible` | integration | numerical | reproducibility |
| benchmark.py | `test_smoke_run_writes_results_and_a_complete_manifest` | integration | code_path |  |
| benchmark.py | `test_temporal_split_orders_time_and_is_disjoint` | data | scientific |  |
| benchmark.py | `test_transfer_without_shared_features_is_refused` | code_path |  |  |
| benchmark.py | `test_unavailable_datasets_are_refused_not_faked` | data |  |  |
| benchmark.py | `test_verdicts_are_three_valued_from_intervals` | numerical |  |  |
| dashboard.py | `test_dashboard_runs_headless` | code_path |  | shared |
| data.py | `test_split_sizes_and_stratification` | data |  | loose: +-2 points on a 10% base rate |
| features.py | `test_engineer_adds_expected_columns_and_drops_ids` | code_path |  |  |
| features.py | `test_engineer_values` | numerical |  | only errorBalanceOrig, hourOfDay and two flags |
| features.py | `test_to_matrix_separates_target_and_one_hots_type` | code_path |  |  |
| llm_path.py | `test_fabricated_llm_note_is_rejected_and_logged` | security |  | fake client |
| llm_path.py | `test_faithful_llm_note_is_accepted` | security |  | fake client |
| llm_path.py | `test_llm_request_carries_only_the_facts` | security |  | fake client |
| llm_path.py | `test_refusal_and_empty_answer_fall_back_to_the_template` | code_path | security | fake client |
| pipeline.py | `test_full_pipeline` | integration | scientific | shared; recall > 0.7 is measured on the whole raw file, 70% training rows |
| pipeline.py | `test_tune_threshold_prefers_recall_when_fn_is_costly` | numerical |  | one hand case |
| properties.py | `test_engineered_features_are_finite_and_label_free` | numerical | data | hypothesis |
| properties.py | `test_schema_rejects_negatives_and_unknown_types` | security | data | hypothesis |
| properties.py | `test_scores_are_probabilities_and_decisions_are_words` | code_path |  | hypothesis; shared |
| properties.py | `test_training_is_deterministic_for_a_seed` | numerical |  | reproducibility; no check that the seed matters |
| research_dashboard.py | `test_dashboard_plots_recorded_intervals_and_escapes_text` | code_path | security |  |
| research_dashboard.py | `test_dashboard_renders_missing_sources_honestly` | code_path |  |  |
| research_dashboard.py | `test_interval_chart_marks_points_without_intervals` | code_path |  |  |
| schema.py | `test_errors_are_caught` | data |  |  |
| schema.py | `test_label_required_when_asked` | data |  |  |
| schema.py | `test_synthetic_data_passes` | data |  |  |
| schema.py | `test_warnings_do_not_block` | data |  |  |
| sequence.py | `test_history_preserves_row_order_and_is_idempotent` | numerical |  |  |
| sequence.py | `test_history_uses_only_strictly_earlier_steps` | numerical | scientific | by hand |
| sequence.py | `test_same_step_rows_do_not_see_each_other` | numerical | scientific |  |
| sprint_architecture.py | `test_a_patched_output_attribute_still_wins` | code_path |  |  |
| sprint_architecture.py | `test_config_path_helpers_follow_root` | code_path |  |  |
| sprint_architecture.py | `test_default_output_paths_are_the_documented_ones` | code_path |  |  |
| sprint_architecture.py | `test_documents_are_unchanged_on_a_complete_artifact_set` | code_path |  | golden text |
| sprint_architecture.py | `test_documents_quote_the_disparity_line_fairness_uses` | code_path |  |  |
| sprint_architecture.py | `test_every_missing_artifact_is_named_with_the_target_that_writes_it` | code_path |  | document honesty |
| sprint_architecture.py | `test_hints_name_real_make_targets` | code_path |  |  |
| sprint_architecture.py | `test_importing_the_dashboard_does_not_run_the_app` | code_path |  | subprocess |
| sprint_architecture.py | `test_make_real_tunes_before_it_trains` | integration |  | pin |
| sprint_architecture.py | `test_make_real_writes_documents_after_the_modules_they_quote` | integration |  | pin |
| sprint_architecture.py | `test_monitor_reference_records_the_model_it_describes` | integration |  | pin |
| sprint_architecture.py | `test_nothing_missing_means_no_missing_note` | code_path |  |  |
| sprint_architecture.py | `test_outputs_follow_config_root_when_the_module_runs` | code_path |  | test isolation |
| sprint_architecture.py | `test_provenance_stamp_describes_the_processed_data` | data |  | pin |
| sprint_architecture.py | `test_scorecard_rank_is_unchanged_without_missing_values` | numerical |  |  |
| sprint_architecture.py | `test_scorecard_rank_survives_an_axis_that_could_not_be_measured` | numerical |  |  |
| sprint_architecture.py | `test_serving_does_not_import_the_training_or_plotting_stack` | code_path | security | pin; subprocess |
| sprint_architecture.py | `test_threat_model_points_at_the_target_that_produces_the_artifact` | code_path |  |  |
| sprint_architecture.py | `test_tune_drops_parameters_that_a_new_search_rejects` | integration |  | pin |
| sprint_calibration.py | `test_cal_b1_high_cost_ratio_band_is_not_silently_widened` | numerical |  |  |
| sprint_calibration.py | `test_cal_b1_selective_table_scores_the_band_it_names` | integration | numerical | table rows recounted with decide() on the stored band |
| sprint_calibration.py | `test_cal_b2_decide_does_not_auto_allow_an_undefined_probability` | numerical | security | NaN goes to review |
| sprint_calibration.py | `test_cal_b3_report_prints_counts_as_integers` | code_path |  | report format |
| sprint_calibration.py | `test_cluster_sums_reproduce_plain_metrics_and_the_bootstrap_reweights_draws` | numerical | statistical | study library |
| sprint_calibration.py | `test_compression_preserves_the_sums_the_study_reports` | numerical |  | study library |
| sprint_calibration.py | `test_equal_mass_ece_sees_what_equal_width_ece_cannot` | scientific | statistical | AUD-10 demonstrated on a simulation; study library |
| sprint_calibration.py | `test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set` | numerical | scientific | expected cost from evaluate.tune_threshold (inherits TST-03 on weak scores) |
| sprint_calibration.py | `test_isotonic_gives_zero_probability_below_its_lowest_positive_and_parametric_maps_do_not` | numerical |  | study library |
| sprint_calibration.py | `test_oracle_cost_is_the_minimum_over_thresholds` | numerical |  | study library; expected minimum from evaluate.tune_threshold (inherits TST-03) |
| sprint_calibration.py | `test_parametric_calibrators_recover_a_known_map` | statistical |  | known-truth simulation; study library |
| sprint_calibration.py | `test_platt_stays_finite_on_a_separable_calibration_set` | numerical |  | study library |
| sprint_calibration.py | `test_prior_calibrator_inverts_balanced_class_weights` | numerical |  | study library |
| sprint_calibration.py | `test_prior_shift_and_em_recover_a_new_prevalence` | statistical |  | known-truth simulation; study library |
| sprint_calibration.py | `test_raw_cut_is_the_score_at_which_the_calibrated_rule_switches` | numerical |  | study library |
| sprint_calibration.py | `test_results_files_carry_the_numbers_the_document_quotes` | scientific |  | result-file guard: asserts on stored experiment output, not on code |
| sprint_calibration.py | `test_slope_and_intercept_detect_overconfidence_and_a_wrong_level` | statistical |  | known-truth simulation; study library |
| sprint_calibration.py | `test_stratified_chunks_are_disjoint_with_the_requested_composition` | data |  | study library |
| sprint_calibration.py | `test_three_way_shares_match_calibration_decide` | integration |  | study library against calibration.decide |
| sprint_calibration.py | `test_zero_fraud_part_of_the_log_loss_is_what_the_clip_charges_for_exact_zeros` | numerical |  | study library |
| sprint_data_realism.py | `test_consistent_removes_the_fraud_only_destination_identity_and_the_drain_defects` | data | scientific | generator artifact |
| sprint_data_realism.py | `test_default_generator_writes_no_zero_amount_transactions` | data |  | pin |
| sprint_data_realism.py | `test_default_legit_drains_credit_the_destination_with_the_recorded_amount` | data |  | pin |
| sprint_data_realism.py | `test_default_output_is_byte_identical_to_the_original_generator` | data | numerical | reproducibility (sha256) |
| sprint_data_realism.py | `test_default_preset_and_default_object_are_the_original_generator` | data |  |  |
| sprint_data_realism.py | `test_harder_makes_every_bookkeeping_identity_class_symmetric` | data | scientific | generator artifact |
| sprint_data_realism.py | `test_invalid_realism_is_rejected` | data | code_path |  |
| sprint_data_realism.py | `test_monitor_reference_covers_binary_features` | statistical |  | was pin DR-08; fixed, now a regression test |
| sprint_data_realism.py | `test_mule_legit_share_routes_legit_money_to_mules` | data |  |  |
| sprint_data_realism.py | `test_one_knob_changes_only_its_mechanism` | data |  |  |
| sprint_data_realism.py | `test_preset_name_and_object_give_the_same_rows` | data |  |  |
| sprint_data_realism.py | `test_psi_sees_a_shift_in_a_binary_feature` | statistical |  | was pin DR-08; fixed, now a regression test |
| sprint_data_realism.py | `test_variants_are_schema_valid_and_paired_with_the_default` | data |  |  |
| sprint_datasets.py | `test_committed_lock_covers_the_new_downloads_with_the_published_sizes` | data |  | provenance |
| sprint_datasets.py | `test_elliptic_loader_maps_classes_drops_unknown_and_keeps_time_out_of_the_features` | data | scientific |  |
| sprint_datasets.py | `test_elliptic_loader_refuses_a_changed_file_and_an_unexpected_archive` | data | security | checksum |
| sprint_datasets.py | `test_every_registered_dataset_has_a_native_feature_builder` | integration | code_path |  |
| sprint_datasets.py | `test_failed_single_file_download_leaves_no_temporary_file` | code_path |  |  |
| sprint_datasets.py | `test_fast_weighted_average_precision_equals_sklearn_with_ties_and_weights` | numerical |  | reference implementation |
| sprint_datasets.py | `test_ieee_cis_file_is_checksum_locked_like_every_other_dataset` | data | security | checksum |
| sprint_datasets.py | `test_lean_paysim_features_equal_the_benchmark_native_features` | numerical | integration | independent implementation |
| sprint_datasets.py | `test_local_files_if_present_match_the_committed_lock` | data |  | provenance; skipped unless the datasets were downloaded |
| sprint_datasets.py | `test_multi_file_download_records_each_file_and_refuses_changed_upstream` | data | security | checksum; fake download |
| sprint_datasets.py | `test_new_registry_entries_are_honest_about_what_the_data_is` | data |  | provenance |
| sprint_datasets.py | `test_paysim_experiment_reads_the_archive_exactly_like_the_loader` | integration | data |  |
| sprint_datasets.py | `test_paysim_mirror_reads_only_paysim_csv_and_matches_the_kaggle_path` | data | integration |  |
| sprint_datasets.py | `test_paysim_mirror_refuses_wrong_layouts_and_changed_files` | data | security | checksum |
| sprint_defenses.py | `test_break_even_review_cost_by_hand` | numerical |  |  |
| sprint_defenses.py | `test_calibrated_two_way_rule_is_a_threshold_on_the_raw_score` | numerical |  |  |
| sprint_defenses.py | `test_cap_demotes_only_blocks_below_their_segment_threshold` | numerical |  |  |
| sprint_defenses.py | `test_counts_by_outcome_and_label` | numerical |  |  |
| sprint_defenses.py | `test_deployed_system_is_what_predict_score_serves` | integration |  | independent re-implementation of the stack |
| sprint_defenses.py | `test_harden_subset_with_every_attack_reproduces_adversarial_harden` | integration |  |  |
| sprint_defenses.py | `test_holm_by_hand` | numerical |  |  |
| sprint_defenses.py | `test_metrics_by_hand` | numerical |  |  |
| sprint_defenses.py | `test_model_card_does_not_say_ood_catches_combined_attack` | scientific |  | report wording; was a stale pin at 969af5f (TST-01), now a regression test |
| sprint_defenses.py | `test_near_threshold_placebo_reviews_the_requested_validation_volume` | numerical |  |  |
| sprint_defenses.py | `test_ood_report_does_not_credit_the_detector_with_an_attack_it_flags_less_than_clean_frauds` | scientific |  | report wording |
| sprint_defenses.py | `test_paired_bootstrap_is_paired_reproducible_and_discriminates` | statistical |  | planted difference |
| sprint_defenses.py | `test_report_summary_does_not_say_ood_catches_combined_attack` | scientific |  | report wording; was a stale pin at 969af5f (TST-01), now a regression test |
| sprint_defenses.py | `test_route_overrides_every_decision_or_only_allows` | numerical |  |  |
| sprint_defenses.py | `test_shift_verdicts_compare_an_attack_with_the_same_frauds_unattacked` | scientific |  | report logic |
| sprint_defenses.py | `test_std_high_matches_the_api` | integration |  |  |
| sprint_defenses.py | `test_threat_model_does_not_say_ood_catches_combined_attack` | scientific |  | report wording; was a pin that could never flip at 969af5f (TST-01), assertion rewritten |
| sprint_defenses.py | `test_three_way_codes_match_calibration_decide` | numerical |  |  |
| sprint_fairness.py | `test_a_group_missing_from_validation_gets_the_global_threshold_not_one` | numerical | integration |  |
| sprint_fairness.py | `test_a_rows_group_does_not_depend_on_the_other_rows_it_is_scored_with` | scientific | data | segment membership must not depend on the evaluated frame |
| sprint_fairness.py | `test_a_segment_whose_fraud_bearing_groups_have_the_same_fpr_is_not_flagged` | scientific |  | pin FAIR-05 |
| sprint_fairness.py | `test_apply_refuses_an_unseen_group_without_a_default` | code_path |  |  |
| sprint_fairness.py | `test_capped_policy_meets_its_cap_on_the_validation_rows_it_was_fitted_on` | numerical |  |  |
| sprint_fairness.py | `test_fitted_bins_reproduce_the_within_frame_quintiles_on_the_frame_they_were_fitted_on` | numerical |  |  |
| sprint_fairness.py | `test_ood_detector_does_not_hold_a_rare_legitimate_type_many_times_more_often` | scientific |  | pin FAIR-08 |
| sprint_fairness.py | `test_parity_gives_no_verdict_for_a_group_without_frauds` | scientific |  |  |
| sprint_fairness.py | `test_report_shows_no_rate_for_a_group_without_frauds_or_alerts` | code_path |  | report format |
| sprint_fairness.py | `test_threshold_for_fpr_meets_its_target_and_is_the_smallest_that_does` | numerical |  | 30 seeded cases; both sides of the bound |
| sprint_fairness.py | `test_threshold_for_fpr_on_the_documented_example` | numerical |  |  |
| sprint_fairness.py | `test_threshold_for_fpr_without_legit_rows_does_not_block_the_group` | code_path |  | edge case |
| sprint_fairness.py | `test_threshold_policy_groups_test_rows_with_the_validation_bins` | scientific | integration |  |
| sprint_integration.py | `test_a05_03b_an_evasion_flagged_more_often_than_before_the_attack_is_caught` | scientific |  | report wording |
| sprint_integration.py | `test_a05_03b_documents_never_credit_the_detector_with_an_evasion_it_flags_less_often` | scientific |  | report wording |
| sprint_integration.py | `test_rt06_counterfactual_run_publishes_the_realistic_search` | integration | scientific | shared; realistic flip rate <= unrestricted |
| sprint_integration.py | `test_rt06_summary_leads_with_the_realistic_fragility_when_it_is_measured` | scientific |  | report wording |
| sprint_llm_safety.py | `test_llm01_build_facts_refuses_an_unknown_type` | security |  |  |
| sprint_llm_safety.py | `test_llm01_free_text_in_type_is_refused_before_any_facts_are_built` | security | integration | shared |
| sprint_llm_safety.py | `test_llm01_injection_eval_measures_the_type_field` | security | scientific | shared; the eval measures what it reports |
| sprint_llm_safety.py | `test_llm01_the_narrate_cli_runs_the_schema_gate` | security | integration |  |
| sprint_llm_safety.py | `test_llm02_a_hundred_times_a_real_amount_is_not_a_fact` | security |  |  |
| sprint_llm_safety.py | `test_llm02_honest_percentages_still_pass` | security |  |  |
| sprint_llm_safety.py | `test_llm02_log_odds_contributions_do_not_license_small_integers` | security |  |  |
| sprint_llm_safety.py | `test_llm03_compatibility_forms_and_homoglyphs_cannot_dodge_the_word_checks` | security |  |  |
| sprint_llm_safety.py | `test_llm03_ordinary_typography_still_passes` | security |  |  |
| sprint_llm_safety.py | `test_llm03_text_a_reader_cannot_see_is_rejected` | security |  |  |
| sprint_llm_safety.py | `test_llm03_the_unicode_minus_sign_is_read_as_a_minus` | security | numerical |  |
| sprint_llm_safety.py | `test_llm09_reference_substitution_does_not_depend_on_the_batch` | numerical |  | shared; batch invariance |
| sprint_llm_safety.py | `test_llm13_report_states_the_injection_sample_it_used` | code_path |  | report text |
| sprint_llm_safety.py | `test_open_facts_explain_a_novelty_forced_review` | integration |  | pin |
| sprint_llm_safety.py | `test_open_gate_accepts_a_faithful_note_about_absent_history` | security |  | pin |
| sprint_llm_safety.py | `test_open_gate_rejects_invented_fraud_history` | security |  | pin |
| sprint_llm_safety.py | `test_open_gate_rejects_magnitude_words` | security |  | pin |
| sprint_llm_safety.py | `test_open_gate_rejects_probability_unit_confusion` | security |  | pin |
| sprint_llm_safety.py | `test_open_gate_rejects_prose_that_contradicts_the_action` | security |  | pin |
| sprint_llm_safety.py | `test_open_template_is_not_confident_about_a_review` | security |  | pin |
| sprint_methodology.py | `test_engineered_features_are_bit_identical_after_truncating_the_future` | scientific | numerical | leakage; invariance under deleting the future |
| sprint_methodology.py | `test_fast_bootstrap_average_precision_matches_sklearn` | numerical |  |  |
| sprint_methodology.py | `test_history_ignores_labels_and_same_step_rows` | scientific |  | leakage |
| sprint_methodology.py | `test_prior_amount_does_not_depend_on_other_accounts` | numerical | scientific | leakage (other accounts' rows) |
| sprint_methodology.py | `test_privacy_leaf_sweep_can_choose_without_test_labels` | scientific |  | pin A01; leakage |
| sprint_methodology.py | `test_weighting_study_can_choose_without_test_labels` | scientific |  | pin A01; leakage |
| sprint_novelty.py | `test_c7_verdict_reflects_seed_uncertainty` | scientific | statistical | pin; duplicates test_sprint_stats_regressions C7 pin |
| sprint_novelty.py | `test_expected_selective_risk_matches_observed_risk_on_calibrated_scores` | statistical |  | script |
| sprint_novelty.py | `test_paired_bootstrap_is_paired` | numerical | statistical | script |
| sprint_novelty.py | `test_prior_correction_inverts_class_weighting_exactly` | numerical |  | script |
| sprint_novelty.py | `test_prior_correction_recovers_an_unweighted_logistic_model` | statistical |  | script |
| sprint_novelty.py | `test_published_real_data_c7_sd_is_consistent_with_the_threshold` | scientific | statistical | reads published benchmark results (real ULB data) |
| sprint_novelty.py | `test_three_seed_sd_interval_is_wide` | statistical |  | script |
| sprint_novelty.py | `test_tpr_at_low_fpr` | numerical |  | script |
| sprint_observability.py | `test_alert_rate_z_counts_the_reference_sampling_error` | statistical | numerical | window and reference of equal size, so which size is used cannot be told (M15) |
| sprint_observability.py | `test_alert_rate_z_is_standard_normal_under_no_change` | statistical |  | Monte Carlo; equal sizes again |
| sprint_observability.py | `test_battery_holds_its_family_wise_false_alarm_rate` | statistical |  | Monte Carlo; study library |
| sprint_observability.py | `test_coverage_check_measures_the_inputs_the_reference_drops` | scientific |  | study library |
| sprint_observability.py | `test_daily_monitoring_leaves_recall_undefined_on_a_day_without_frauds` | numerical |  |  |
| sprint_observability.py | `test_incremental_rescoring_equals_full_scoring` | numerical |  | study library |
| sprint_observability.py | `test_ks_statistic_matches_scipy_with_ties` | numerical |  | study library |
| sprint_observability.py | `test_label_delay_power_matches_simulation` | statistical |  | Monte Carlo; study library |
| sprint_observability.py | `test_monitor_reference_covers_binary_and_near_constant_inputs` | scientific |  |  |
| sprint_observability.py | `test_psi_measures_binary_and_near_constant_features` | numerical |  | bounds, plus one exact check that decile bins are unchanged |
| sprint_observability.py | `test_reference_path_follows_the_models_directory` | integration |  | AUD-39's open part, fixed |
| sprint_observability.py | `test_retrain_check_summary_reads_the_counts_it_is_given` | numerical |  | study library |
| sprint_observability.py | `test_scenarios_change_what_they_claim_and_nothing_else` | data |  | study library |
| sprint_observability.py | `test_stratified_conditional_test_counts_the_comparison_sample` | statistical |  | Monte Carlo; study library |
| sprint_observability.py | `test_sub_day_window_is_not_compared_with_the_whole_day_hour_profile` | scientific |  |  |
| sprint_observability.py | `test_window_statistics_reproduce_check_features` | integration | numerical | study library against monitor.check_features |
| sprint_perf.py | `test_api_engineers_a_request_once` | code_path |  | pin PERF-04 |
| sprint_perf.py | `test_array_based_features_equal_the_shipped_ones` | numerical |  | prototype against the shipped code; study library |
| sprint_perf.py | `test_array_based_features_fall_back_on_frames_they_were_not_checked_on` | code_path |  | study library |
| sprint_perf.py | `test_bench_leaves_request_logging_as_it_found_it` | code_path |  | side effect |
| sprint_perf.py | `test_bench_records_the_machine_repeats_batches_and_splits_a_decision_into_steps` | code_path |  | keys and shapes of the benchmark output |
| sprint_perf.py | `test_bench_report_does_not_draw_a_product_conclusion_from_the_cost_of_reasons` | scientific |  | report wording |
| sprint_perf.py | `test_bench_report_does_not_rank_the_remainder_as_a_step` | code_path | scientific | report wording |
| sprint_perf.py | `test_bench_report_shows_the_load_at_both_ends_of_the_run_and_for_each_thread_setting` | code_path |  | report format |
| sprint_perf.py | `test_bench_summary_statistics` | numerical |  |  |
| sprint_perf.py | `test_bench_thread_sweep_passes_no_stages_on_to_its_children` | code_path |  |  |
| sprint_perf.py | `test_binning_shim_refuses_an_unchecked_scikit_learn` | code_path |  | study library |
| sprint_perf.py | `test_compiled_ood_detector_equals_ood_flag` | numerical |  | study library |
| sprint_perf.py | `test_history_prototype_equals_add_history_on_arbitrary_small_ledgers` | numerical |  | hypothesis (not derandomised); prototype against sequence.add_history; study library |
| sprint_perf.py | `test_history_prototype_handles_missing_accounts_ties_and_a_single_row` | numerical |  | study library |
| sprint_perf.py | `test_log_line_prototype_writes_the_same_bytes` | numerical |  | study library |
| sprint_perf.py | `test_model_fitted_with_the_vectorised_thresholds_is_the_same_model` | numerical |  | study library |
| sprint_perf.py | `test_ood_override_is_not_truncated_when_the_decision_labels_are_short` | integration |  | numpy string-width truncation of 'review' |
| sprint_perf.py | `test_patched_request_scoring_returns_what_the_api_returns` | integration |  | study library against the API |
| sprint_perf.py | `test_score_does_not_modify_its_input` | code_path |  |  |
| sprint_perf.py | `test_score_is_identical_to_the_shipped_version_for_every_bundle_shape` | numerical | integration | reference: the previous implementation, kept in the study's scripts |
| sprint_perf.py | `test_score_keeps_overriding_a_decision_column_the_caller_brought` | code_path |  |  |
| sprint_perf.py | `test_score_with_matrix_returns_the_matrix_the_scores_came_from` | integration |  |  |
| sprint_perf.py | `test_shap_explainer_is_built_once_per_model` | code_path |  | pin PERF-07 |
| sprint_perf.py | `test_vectorised_bin_thresholds_equal_scikit_learns` | numerical |  | study library |
| sprint_perf.py | `test_weighted_binning_sorts_each_feature_once` | code_path |  | pin PERF-01; the behaviour pinned is scikit-learn's, not this repository's |
| sprint_privacy.py | `test_a_world_is_reproducible_and_shaped_like_the_pipeline` | data | numerical | reproducibility; study library |
| sprint_privacy.py | `test_an_account_id_sent_as_request_id_does_not_reach_the_log` | security |  | pin (a08-privacy) |
| sprint_privacy.py | `test_asking_for_intervals_does_not_change_the_point_estimates` | numerical |  |  |
| sprint_privacy.py | `test_attack_still_caps_very_large_sides` | code_path |  |  |
| sprint_privacy.py | `test_attack_uses_every_member_instead_of_a_random_subsample` | statistical | numerical | AUC equal to scikit-learn's |
| sprint_privacy.py | `test_auc_and_advantage_match_the_roc_curve_with_ties` | numerical |  |  |
| sprint_privacy.py | `test_auc_counts_ties_as_half` | numerical |  | study library |
| sprint_privacy.py | `test_cluster_bootstrap_interval_reflects_between_cluster_spread` | statistical |  | study library |
| sprint_privacy.py | `test_document_keeps_the_corrections_from_independent_verification` | scientific |  | document-text guard: asserts on docs/privacy_deep_audit.md |
| sprint_privacy.py | `test_early_stopping_holdout_is_reconstructed_exactly` | numerical | scientific | refit reproduces the model; study library |
| sprint_privacy.py | `test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to` | scientific |  | pin (a08-privacy): bootstrap members early-stop on rows their trees were fitted to |
| sprint_privacy.py | `test_independent_likelihood_ratio_code_matches_the_library` | numerical |  | two implementations in the study's scripts |
| sprint_privacy.py | `test_leaf_sweep_carries_the_interval_of_each_attack_auc` | code_path |  |  |
| sprint_privacy.py | `test_lira_finds_members_a_global_threshold_cannot` | statistical |  | known-truth simulation; study library |
| sprint_privacy.py | `test_memorised_members_get_an_interval_above_one_half` | statistical |  | known-truth simulation |
| sprint_privacy.py | `test_model_recipes_are_the_repositorys` | integration |  | study library against train.build_models and tuned_params.json |
| sprint_privacy.py | `test_no_leak_gets_an_interval_around_one_half_and_an_advantage_at_chance_level` | statistical |  | null simulation, one seed |
| sprint_privacy.py | `test_phi_is_the_logit_of_the_true_class_and_orders_like_the_loss` | numerical |  | study library |
| sprint_privacy.py | `test_report_does_not_rank_models_whose_intervals_include_one_half` | scientific |  | report wording |
| sprint_privacy.py | `test_report_keeps_an_interval_wholly_below_one_half_apart_from_one_that_includes_it` | scientific |  | report wording |
| sprint_privacy.py | `test_report_names_no_leak_when_every_interval_includes_one_half` | scientific |  | report wording |
| sprint_privacy.py | `test_report_survives_a_class_too_small_to_attack` | code_path |  |  |
| sprint_privacy.py | `test_request_log_is_on_by_default_and_keeps_exact_money_values_and_the_raw_score` | security |  | documents what the request log holds |
| sprint_privacy.py | `test_request_log_is_readable_by_its_owner_only` | security |  | pin (a08-privacy) |
| sprint_privacy.py | `test_results_adversarial_training_raises_the_leak` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_agree_with_an_independent_recomputation` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_atypical_legitimate_rows_are_too_few_in_the_sample_to_support_only_frauds_are_exposed` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_early_stopping_holdout_rows_are_not_members` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_four_shadow_rows_are_compared_with_the_pooled_sd_rows` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_hardening_gain_is_stated_pooled_and_per_world` | scientific | numerical | result-file guard; recomputes the mean from the per-world rows |
| sprint_privacy.py | `test_results_longer_trained_draws_leak_more_but_better_draws_are_not_shown_to` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_mitigations_have_the_stated_sign` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_randomly_sampled_legitimate_rows_show_no_leak_on_average` | scientific |  | result-file guard |
| sprint_privacy.py | `test_results_request_log_linkage_states_its_ledger_and_its_sample` | scientific | security | result-file guard |
| sprint_privacy.py | `test_results_request_log_rows_link_back_to_the_ledger` | scientific | security | result-file guard |
| sprint_privacy.py | `test_results_the_served_recipe_leaks_frauds_and_the_placebo_does_not` | scientific |  | result-file guard: asserts on stored experiment output, not on code |
| sprint_privacy.py | `test_the_generator_rounds_amounts_to_cents_and_the_log_review_says_so` | data |  | also asserts on a docstring |
| sprint_privacy.py | `test_tpr_at_fpr_is_conservative_with_ties_and_small_samples` | numerical |  | study library |
| sprint_redteam.py | `test_a_template_outside_the_ledger_is_not_subtracted` | numerical |  |  |
| sprint_redteam.py | `test_amount_attacks_keep_the_banks_destination_booking` | data |  |  |
| sprint_redteam.py | `test_capability_tiers` | security |  | threat model |
| sprint_redteam.py | `test_check_origin_chain` | data |  | attack validity |
| sprint_redteam.py | `test_check_rejects_impossible_transactions` | data |  | attack validity |
| sprint_redteam.py | `test_counterfactual_amount_grid_never_sends_nothing` | data |  |  |
| sprint_redteam.py | `test_every_realized_grid_plan_is_valid` | data |  | attack validity |
| sprint_redteam.py | `test_invalid_plans_count_as_failures_even_if_the_model_allows_them` | scientific |  | attack accounting |
| sprint_redteam.py | `test_ledger_history_equals_recomputing_the_modified_ledger` | numerical |  |  |
| sprint_redteam.py | `test_ledger_reproduces_feature_store_history` | numerical | integration | independent re-implementation of history |
| sprint_redteam.py | `test_monitor_reference_watches_the_transaction_type_mix` | scientific |  | was pin RT-11; fixed, now a regression test |
| sprint_redteam.py | `test_published_counterfactual_amount_edit_rebooks_a_frozen_destination` | data | scientific |  |
| sprint_redteam.py | `test_query_search_respects_budget_and_white_box_bounds_it` | security |  |  |
| sprint_redteam.py | `test_realistic_counterfactual_only_makes_transactions_that_can_exist` | data |  |  |
| sprint_redteam.py | `test_same_hour_pieces_do_not_count_each_other` | numerical |  |  |
| sprint_redteam.py | `test_split_pieces_count_earlier_pieces_and_never_overdraw` | numerical | data |  |
| sprint_redteam.py | `test_stack_reproduces_predict_score` | integration |  | independent re-implementation of the stack |
| sprint_redteam.py | `test_summarise_intervals_cover_point_estimates` | code_path | statistical |  |
| sprint_repro.py | `test_canonical_walk_ignores_dict_order_and_padding_and_reads_values` | numerical |  |  |
| sprint_repro.py | `test_content_fingerprints_are_the_same_for_every_load_process_and_hash_seed` | numerical |  | reproducibility; subprocess |
| sprint_repro.py | `test_data_fingerprint_changes_when_one_byte_changes` | data |  | provenance |
| sprint_repro.py | `test_data_fingerprint_identifies_the_files_not_the_rows` | data |  | provenance; states the limit of the fingerprint |
| sprint_repro.py | `test_data_fingerprint_is_none_without_the_splits` | code_path |  |  |
| sprint_repro.py | `test_data_fingerprint_survives_a_copy_and_a_new_modification_time` | data |  | provenance; shared (read only) |
| sprint_repro.py | `test_decision_fingerprint_changes_with_each_of_its_six_parts` | numerical |  | provenance; written after a verifier's mutant survived the first version |
| sprint_repro.py | `test_decision_fingerprint_covers_the_rule_and_the_estimator_fingerprint_does_not` | numerical | integration | provenance |
| sprint_repro.py | `test_default_synthetic_data_is_the_file_the_committed_numbers_were_computed_on` | data | numerical | SHA-256 of the 300,000-row file; skipped off the recorded platform and library versions |
| sprint_repro.py | `test_estimator_fingerprint_changes_when_the_model_changes` | numerical |  | provenance |
| sprint_repro.py | `test_estimator_fingerprint_ignores_the_thread_count_recorded_at_fit_time` | numerical |  | provenance |
| sprint_repro.py | `test_estimator_fingerprint_leaves_out_verbose_and_n_jobs_and_nothing_else_among_the_parameters` | numerical |  | provenance |
| sprint_repro.py | `test_fingerprints_handle_an_object_whose_pickled_state_is_not_a_container` | code_path | numerical |  |
| sprint_repro.py | `test_forest_fingerprint_is_stable_although_its_pickle_is_not` | numerical |  | reproducibility; subprocess |
| sprint_repro.py | `test_fraud_runs_prints_old_and_new_entries` | code_path |  |  |
| sprint_repro.py | `test_legacy_model_fingerprint_does_not_depend_on_the_training_machines_thread_count` | numerical |  | pin (a15); subprocess |
| sprint_repro.py | `test_lineage_audit_and_report_carry_the_content_identifiers` | integration |  | shared (read only) |
| sprint_repro.py | `test_lineage_report_does_not_promise_more_than_was_checked` | scientific |  | report wording |
| sprint_repro.py | `test_reproduce_target_tunes_first_names_the_candidates_and_cannot_run_in_parallel` | code_path |  | reads the Makefile's text; make is not run |
| sprint_repro.py | `test_results_report_names_the_data_it_was_computed_from` | data |  | pin (a15) |
| sprint_repro.py | `test_run_log_entry_says_which_code_data_parameters_and_libraries` | integration | data | provenance |
| sprint_repro.py | `test_run_log_marks_a_dirty_tree_and_handles_a_directory_that_is_not_a_checkout` | code_path |  | builds its own git repository in a temporary directory |
| sprint_repro.py | `test_shap_summary_figure_is_the_same_file_on_every_run` | numerical |  | pin (a15); subprocess |
| sprint_repro.py | `test_training_records_which_candidate_models_were_unavailable` | data |  | pin (a15) |
| sprint_repro.py | `test_two_machines_that_learn_the_same_model_get_the_same_estimator_fingerprint` | numerical |  | reproducibility; subprocess; thread count stands in for a second machine |
| sprint_repro.py | `test_xgboost_fingerprint_ignores_the_thread_count_in_the_pickled_booster` | numerical |  | skipped where xgboost cannot load (it cannot on this machine) |
| sprint_security.py | `test_a_full_1000_row_batch_still_fits_under_the_limit` | security | code_path |  |
| sprint_security.py | `test_an_extreme_row_cannot_ride_along_in_a_batch` | security |  |  |
| sprint_security.py | `test_empty_batch_is_an_empty_answer_not_a_500` | security | code_path |  |
| sprint_security.py | `test_fingerprint_changes_when_the_decision_rule_changes` | integration | security | pin |
| sprint_security.py | `test_fingerprint_is_the_same_for_every_load_of_a_file` | integration | security | pin; subprocess |
| sprint_security.py | `test_history_amounts_of_other_accounts_stay_finite` | security | numerical | was a pin; fixed in eb8430f |
| sprint_security.py | `test_history_of_unrelated_accounts_survives_a_huge_step` | security | numerical | was a pin; fixed in e058de3 |
| sprint_security.py | `test_largest_accepted_values_still_score` | security |  |  |
| sprint_security.py | `test_model_pin_accepts_the_genuine_file` | security |  |  |
| sprint_security.py | `test_model_pin_refuses_a_tampered_file_before_it_runs` | security |  |  |
| sprint_security.py | `test_monitor_memory_follows_the_window_not_the_log` | security |  |  |
| sprint_security.py | `test_monitor_skips_a_line_cut_short_by_a_crash` | security |  |  |
| sprint_security.py | `test_monitor_window_is_the_last_rows` | code_path | security |  |
| sprint_security.py | `test_nan_input_is_a_422_not_a_500` | security |  |  |
| sprint_security.py | `test_non_finite_and_out_of_range_numbers_are_refused` | security |  |  |
| sprint_security.py | `test_oversized_body_is_refused_before_parsing_or_auth` | security |  |  |
| sprint_security.py | `test_pinned_ensemble_is_loaded` | security |  |  |
| sprint_security.py | `test_request_id_with_a_trailing_newline_is_replaced` | security |  |  |
| sprint_security.py | `test_require_api_key_fails_closed_without_a_key` | security |  |  |
| sprint_security.py | `test_schema_rejects_infinite_amounts` | security | data | was a pin; fixed |
| sprint_security.py | `test_streamed_body_is_cut_off_at_the_limit` | security |  |  |
| sprint_security.py | `test_unpinned_ensemble_is_not_loaded_next_to_a_pinned_model` | security |  |  |
| sprint_security.py | `test_without_the_switch_the_api_stays_open_as_documented` | security |  |  |
| sprint_stats.py | `test_binomial_intervals_known_values_and_exact_coverage` | statistical |  |  |
| sprint_stats.py | `test_bootstrap_weights_reproduce_the_project_resamples` | numerical |  |  |
| sprint_stats.py | `test_cell_bootstrap_draws_have_bootstrap_moments` | statistical |  |  |
| sprint_stats.py | `test_cell_bootstrap_metrics_equal_reference_for_any_weights_and_are_paired` | numerical |  |  |
| sprint_stats.py | `test_cell_bootstrap_percentile_interval_covers_binormal_ap` | statistical |  |  |
| sprint_stats.py | `test_counts_summary_gives_population_ap` | numerical |  |  |
| sprint_stats.py | `test_holm_and_bh_known_values_and_error_control` | statistical |  |  |
| sprint_stats.py | `test_jackknife_average_precision_matches_brute_force` | numerical |  |  |
| sprint_stats.py | `test_mcnemar_and_bootstrap_p_values` | statistical |  |  |
| sprint_stats.py | `test_nested_variance_components_recover_known_values` | statistical |  |  |
| sprint_stats.py | `test_percentile_and_bca_coverage_on_known_distributions` | statistical |  |  |
| sprint_stats.py | `test_power_and_minimum_detectable_effects` | statistical |  |  |
| sprint_stats.py | `test_ranked_scores_match_sklearn_on_resampled_rows` | numerical |  |  |
| sprint_stats_regressions.py | `test_benchmark_c1_verdict_uses_a_test_of_the_difference` | scientific | statistical | pin; reads published benchmark results |
| sprint_stats_regressions.py | `test_benchmark_c7_verdict_accounts_for_three_seed_uncertainty` | scientific | statistical | pin; duplicates test_sprint_novelty C7 pin |
| sprint_stats_regressions.py | `test_confidence_report_states_the_resample_count_actually_used` | code_path |  | report text |
| sprint_testing.py | `test_balance_error_and_delta_features_by_hand` | numerical |  |  |
| sprint_testing.py | `test_chosen_review_band_respects_the_budget` | numerical |  | hypothesis |
| sprint_testing.py | `test_cli_and_api_give_the_same_decisions` | integration |  |  |
| sprint_testing.py | `test_conformal_coverage_matches_finite_sample_theory` | statistical |  | Monte Carlo against exact theory |
| sprint_testing.py | `test_cost_tuned_threshold_is_the_brute_force_optimum` | numerical |  | hypothesis |
| sprint_testing.py | `test_decision_rules_do_not_depend_on_test_labels` | scientific | integration | leakage; private workspace copy |
| sprint_testing.py | `test_deployed_decision_is_the_calibrated_three_way_rule` | integration |  | stubs |
| sprint_testing.py | `test_ensemble_abstention_uses_the_ensembles_own_threshold` | scientific |  | private workspace copy |
| sprint_testing.py | `test_faithfulness_gate_number_tolerance` | security |  |  |
| sprint_testing.py | `test_history_matches_a_brute_force_reference` | numerical |  | hypothesis |
| sprint_testing.py | `test_history_window_boundary_is_pinned` | numerical |  |  |
| sprint_testing.py | `test_isotonic_calibration_repairs_class_weight_inflation` | statistical | scientific | known-truth simulation |
| sprint_testing.py | `test_monitor_alert_rate_z_uses_the_batch_size` | statistical | numerical | two-sample z by hand, window 25 times smaller than the reference |
| sprint_testing.py | `test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved` | statistical |  | known-truth simulation |
| sprint_testing.py | `test_out_of_distribution_rows_are_always_reviewed` | integration | security | stubs |
| sprint_testing.py | `test_predictions_do_not_depend_on_pythonhashseed` | numerical | integration | reproducibility; subprocess |
| sprint_testing.py | `test_psi_by_hand_uses_the_reference_deciles` | numerical |  |  |
| sprint_testing.py | `test_replay_monitor_is_not_already_alerting_before_the_shift` | scientific |  | pin TST-07 (AUD-32 seen from the suite); private workspace copy |
| sprint_testing.py | `test_runlog_test_does_not_depend_on_running_before_the_release_test` | code_path |  | pin TST-05 (new): an order dependence in test_trust.py; calls that test on a private log |
| sprint_testing.py | `test_same_seed_gives_identical_predictions_and_the_seed_matters` | numerical |  | reproducibility |
| sprint_testing.py | `test_seed_variance_study_retrains_with_each_seed` | scientific |  |  |
| sprint_testing.py | `test_stratified_split_puts_the_expected_fraud_count_in_each_part` | data |  |  |
| sprint_testing.py | `test_temporal_split_windows_are_disjoint_and_in_time_order` | data | scientific |  |
| sprint_testing.py | `test_threshold_policy_report_survives_a_policy_with_no_false_positives` | code_path |  | pin TST-14 (new) |
| sprint_testing.py | `test_tune_threshold_counts_false_positives_where_no_fraud_is_flagged` | numerical |  | pin TST-03 (new) |
| tracking.py | `test_fingerprints_change_with_content` | numerical | data | provenance |
| tracking.py | `test_record_never_overwrites` | code_path |  | provenance |
| tracking.py | `test_record_stamps_provenance_and_is_valid_json` | code_path | data | provenance |
| tracking.py | `test_validate_load_compare` | code_path |  | provenance |
| trust.py | `test_ablation_runs_on_two_groups` | code_path |  | shared |
| trust.py | `test_attacks_reduce_recall_and_hardening_recovers` | scientific |  | direction only; hardening checked on its own attacks (AUD-14); shared |
| trust.py | `test_calibration_parity_per_group` | numerical |  |  |
| trust.py | `test_calibration_writes_band_and_predict_uses_it` | code_path |  | decisions only checked to be words; mutates shared bundle |
| trust.py | `test_confidence_intervals_and_paired_bootstrap` | statistical | code_path | shared |
| trust.py | `test_conformal_coverage_holds_on_test` | statistical |  | loose: 4-15 points of slack on one split; mutates shared bundle |
| trust.py | `test_conformal_quantiles_by_hand` | numerical |  | n = 3, where the correction is invisible |
| trust.py | `test_counterfactual_search_flips_detected_frauds` | code_path | data | conditional: full-stack branch needs a calibrator; field check is tautological |
| trust.py | `test_datasheet_is_computed_from_the_data` | data |  | shared |
| trust.py | `test_drift_excludes_time_index_and_writes_report` | code_path | numerical | loose: temporal PR-AUC > 0.3; PSI only on two normal samples |
| trust.py | `test_ensemble_uncertainty_rises_under_attack` | scientific |  | direction only (AUD-11: a score proxy); shared |
| trust.py | `test_experiments_weighting_and_learning_curve` | code_path |  | shared |
| trust.py | `test_explanation_stability_checks` | code_path | numerical | shared |
| trust.py | `test_explanations_name_real_features` | code_path |  | shared |
| trust.py | `test_fairness_audit_rates_and_disparity` | code_path |  | ranges only; shared |
| trust.py | `test_feedback_loop_policies` | code_path | numerical | shared |
| trust.py | `test_gate_catches_invented_counts_and_context` | security |  | shared |
| trust.py | `test_group_rates_by_hand` | numerical |  |  |
| trust.py | `test_lineage_flags_stale_artifacts` | code_path |  | shared; touches mtimes |
| trust.py | `test_membership_inference_audit` | scientific | numerical | shared |
| trust.py | `test_monitor_flags_shifted_batch` | scientific |  | a 50x shift; shared |
| trust.py | `test_narrative_faithfulness_rejects_invented_evidence` | security |  | fake client; shared |
| trust.py | `test_ood_detector_flags_shifted_inputs_and_forces_review` | scientific | integration | conditional: the override is checked only if a calibrator is attached; mutates shared bundle |
| trust.py | `test_poisoning_lowers_target_recall_and_sanitiser_removes_poison` | scientific | numerical | direction allows no effect (<=); shared |
| trust.py | `test_policy_sensitivity_sweeps` | numerical | scientific | conditional calibration; shared |
| trust.py | `test_prompt_injection_is_isolated_and_contained` | security |  | shared |
| trust.py | `test_red_team_gate_after_hardening` | security | scientific | claim on an in-sample corpus (AUD-24); shared |
| trust.py | `test_release_gate_compares_and_promotes` | integration |  | conditional: runs the attack itself if hardened.joblib is missing; shared |
| trust.py | `test_replay_detects_population_shift` | scientific |  | shared; its lag-0 assertion holds for a monitor that alerts every day (TST-07) |
| trust.py | `test_report_compiles_with_partial_artifacts` | code_path |  | shared |
| trust.py | `test_runlog_records_training` | code_path |  | shared |
| trust.py | `test_scorecard_ranks_every_saved_model` | code_path | numerical | shared |
| trust.py | `test_site_demotes_report_headings` | code_path |  |  |
| trust.py | `test_site_is_self_contained` | code_path | security | shared |
| trust.py | `test_split_attack_keeps_group_ids` | numerical |  |  |
| trust.py | `test_template_narrative_is_faithful_to_its_own_facts` | security |  | shared |
| trust.py | `test_threat_model_is_built_from_artifacts` | code_path |  | conditional; shared |
| trust.py | `test_threshold_policies_equalise_fpr` | code_path | numerical | shared |
| trust.py | `test_tune_threshold_and_ece_basics` | numerical |  | loose: ECE < 0.5 |
| trust.py | `test_tune_writes_params_and_train_applies_them` | integration |  | retrains in the shared workspace, snapshots and restores models/ |
<!-- END:APPENDIX -->

## Appendix B: reproduce

```bash
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
H=scripts/sprint/a12-testing; R=$PWD/experiments/results/a12-testing
$PY $H/run_all.py gate         # classification + the full suite in default order (with the repository snapshot)
$PY $H/run_all.py isolation    # every file alone, reversed, shuffled within files, fully shuffled (seeds 1 and 2)
$PY $H/run_all.py extras       # tuner on weak cells and on the baseline, label invariance, replay reference, pins
$PY -m pytest -q tests/test_sprint_testing.py     # the new tests (3 strict expected failures since TST-14's fix)
$PY -m pytest -q tests/test_sprint_testing_fix.py # correction pass: guards of this audit's own files (section 14)

# mutation runs change source files: run them in a scratch copy, never in the worktree (bash, not zsh: $T must split)
rsync -a --exclude .git --exclude __pycache__ ./ <scratch>/mut/ && cd <scratch>/mut && C=<commit of the worktree>
T=$(ls tests/test_*.py | grep -v test_sprint_testing)
$PY $H/mutate.py --commit $C --tests $T --out $R/mutation_before.json     # 24 mutants vs the 32 existing files
$PY $H/mutate.py --commit $C --targeted --out $R/mutation_after.json      # each mutant vs its new test
$PY $H/mutate.py --commit $C --random 8 --seed 0 --out $R/mutation_random.json  # held-out mechanical mutants
cd - && $PY $H/build_doc.py    # the generated tables in this document (--check: exit 1 if they are stale)
$PY $H/record_results.py       # registry records
```

## 14. Independent verification

A separate verifier checked this audit at the branch head `1775d4b`, before the corrections in this version. In its
own worktree it ran the full suite (474 passed, 4 skipped, 44 xfailed, exit 0: the 40 existing pins plus this
audit's four; 491 existing and 31 new tests, 522 collected, as stated here; 391 s on a loaded machine) and the
linter (clean). It applied mutants in its worktree with the exact replacements in `mutate.py` and restored `src/`
with `git checkout` afterwards, ran the four strict pins with `--runxfail`, and re-ran `threshold_on_weak_model.py`
(restoring the result file it rewrote). It found no change under `src/` on this branch and no file changed outside
this audit's own paths. It left no script in the repository; its numbers below are quoted from its report, not
re-run here.

| Finding | Verdict | What the verifier did and found |
|---|---|---|
| TST-02: 7 of 24 hand mutants survive the existing suite | partially confirmed | M01, M09, M12, M16 and M20 applied together: the 32 existing files gave 447 passed, 4 skipped, 40 xfailed (exit 0), so all five survive, and the four new tests written for them all failed. One at a time, M01 and M12 fail `test_decision_rules_do_not_depend_on_test_labels` and M20 fails `test_cost_tuned_threshold_is_the_brute_force_optimum`. Not re-run: M08, M21 and the 17 killed rows |
| TST-03: `tune_threshold` costs thresholds that flag no fraud as if they flagged nothing | confirmed | `evaluate.py:37`; the minimal case returns 0.7 at a reported cost of 1, true cost 4; on 2,000 random weak models at 10:1 costs the reported cost differs from the true cost in 264. `threshold_on_weak_model.py` re-run reproduces its JSON exactly (validation 240 reported against 279 / 270 / 296 true; test 841 / 826 / 870 against 750 for flagging nothing), and `within.json` shows recall 0 and precision 0 for those rows. The baseline claim was checked by reading `threshold_on_baseline.json`, not re-run |
| TST-05: test-order dependence | confirmed ((a) and (d) reproduced; (b) and (c) read, not re-run) | (a) the two test ids in that order: 1 failed (`KeyError: 'best'`), 1 passed; `isolation.json` shows the failure in 3 of 4 shuffles. (d) `test_sprint_calibration.py` alone: 25 passed; run after a `trained_workspace` test, the two together: 25 passed and 1 skipped (the guard). (b) and (c) were read in `isolation.json` and the code, not re-run |
| TST-07: the replay test cannot fail on detection lag in the tests' workspace | confirmed | the pin, run with `--runxfail`, fails with "15 of 15"; `replay_reference.py` not re-run |
| TST-14: `thresholds.evaluate` crashes when a policy has no false positive | confirmed | the pin, run with `--runxfail`, raises `AttributeError` (no attribute `segment`) from `thresholds.py:95`. (Fixed upstream after the verification, by a09's FAIR-16; the pin now passes and is an ordinary test: section 3) |
| TST-10: no saved decision rule depends on the test labels | partially confirmed | the twelve-module `label_invariance.py` not re-run; its in-suite guard (evaluate, calibrate, conformal) passes on clean code and fails under M01 and M12. The other nine modules rest on the committed `label_invariance.json` |
| TST-06, TST-08, TST-09, TST-11, TST-12, TST-13; the classification counts; the runtime shares | not checked | beyond the collected count (522), which matches |
| TST-01; the held-out mutants (section 5.3) | not checked | not mentioned in the report; its passing full run at the head is consistent with TST-01's "fixed" |

Code review: the branch changes nothing under `src/`, so there was no source fix to review; `tests/conftest.py` is
unchanged; `tests/test_sprint_testing.py` was judged correct (tests that run a `main()` work in private copies of
the workspace, hypothesis is derandomised, the four pins fail for the reasons they state) apart from one wording
error in a pin's reason; the scripts reproduce (`threshold_on_weak_model.py` is deterministic; `mutate.py` checks
that each replacement occurs exactly once and restores the file).

Where each of the verifier's points was corrected:

| Verifier's point | Correction in this version |
|---|---|
| The TST-05 pin's reason said "seen in four of four shuffled runs"; `isolation.json` shows three of four | the reason now names three of the four (`within_1`, `within_2`, `all_1`); `tests/test_sprint_testing_fix.py` checks it against `isolation.json` and fails on the old text |
| "Seven of 24 realistic bugs pass every existing test" reads like a detection rate, but the 24 were chosen by the auditor, partly at suspected gaps | summary item 1 now leads with the list of survivors and puts the held-out 5 of 8 [0.31, 0.86] next to it; the same caveat in section 2 (item 2), the TST-02 row, sections 5.1, 5.3, 10 and 12, and section 9 row 1, where the Wilson interval for 17 of 24 was removed and "as a detection rate: unsupported" added; `record_results.py` no longer writes that interval to the registry either (guarded by the second test in `tests/test_sprint_testing_fix.py`) |
| The affected TST-03 benchmark cells are a degenerate one-feature model | summary item 2, the TST-03 row and section, section 9 row 6 and section 10 say so (one feature, test PR-AUC 0.004 at a test fraud rate of 0.13%) |
| The calibration guard is skipped "in every full-suite run": true of the six runs, but the cause is fixture order | summary item 3, the TST-05 row, section 4 and section 7 (d) now say it skips whenever a test that uses the session workspace runs first, which in the default order is always |
| "Cannot fail on a bug in the package" argues from construction; what was measured is that none failed under the 32 mutants | summary item 5 and section 4: "do not exercise the package (none failed under any of the 32 mutants)" |
| Absolute runtime varies about threefold with load (391 s in the verification); lead with the shares | summary item 9 and section 8 lead with the shares; section 2, section 9 row 10 and the TST-11 row give the verifier's 391 s |
| TST-03's MEDIUM is reasonable, but "a committed result shows it" should say these are degenerate cells | headline changed (summary item 2); severity kept |

Severities are unchanged. No finding was refuted. The verifier narrowed how two findings read without weakening their
evidence: TST-02 is a list of bugs that pass, not a miss rate, and it stays HIGH because its severity comes from the
two test-label leaks (M01, M12), both among the five survivors the verifier confirmed; TST-03's committed cases are
degenerate cells, and it stays MEDIUM, which the verifier called reasonable.

Also corrected in this pass, though the verifier did not raise them: the audit's own `record_results.py` recorded a
Wilson interval for the 17 of 24 hand mutants (`ci.mutation_score` [0.51, 0.85]), which the research dashboard plots
beside the registry's other intervals; it no longer does, and a test keeps it so. The record it already wrote
(`experiments/registry/a12-testing/a12-testing.mutation_score_existing_suite.20261212T085825.66e6c091ec.json`) still
carries the interval: the registry is outside this correction pass's files, so that change is left to the
orchestrator. Two line references carried over from the `969af5f` session pointed at lines that had since moved
(`thresholds.py:50` is now `:65`, the per-segment tune in TST-03; `fairness.py:76` is now `:98`, the condition in
TST-14). Section 2 calls the 24 mutants "hand-written" rather than "realistic". And the branch merged the later sprint
head (seven times), with the references that the merges moved updated (the note under the title lists them). The
sixth of those merges brought a09's fix of TST-14, which made this audit's TST-14 pin pass and so fail the suite under
strict mode; its marker was removed and the test kept, and TST-14 is marked fixed upstream (section 3). The
verifier's "confirmed" for TST-14 stands: it describes the code at the branch head it checked.

The verifier's overall recommendation was to merge with fixes: the main findings hold up, and the fixes it asked for
were wording fixes. Before the merge the corrected branch gave 475 passed, 4 skipped, 44 xfailed (with the first guard
above; as recorded in commit `eb4f421`). After merging `worktree-sprint` four times (`c488089`, `6b313c5`, `a9c522a`,
`2a80c35`) and adding the second guard, the full suite gave 760 passed, 4 skipped, 42 xfailed, exit 0 (806 collected;
recorded in commit `4c6f344`). After the last three merges (`b1e3d6b`, `8afcea0`, `a5bfe11`) the full suite was not
run to completion. A run started after the merge of `8afcea0` was stopped at about 70% by the sprint's disk brake
(free disk 1,134 MB), and from 03:02 on 26 December the sprint's Python wrapper held every further run, because free
disk stayed below its 2 GB floor for more than two hours (the swap of other sessions on the machine). What was run
after those merges: after the merge of `8afcea0`, the TST-14 test, first with its strict marker (it passed, so strict
mode failed it) and then without it (passed), this audit's two guards in `tests/test_sprint_testing_fix.py` (2 passed)
and a collection of the suite (830 tests, exit 0); at the head, ruff (clean). Not run after them: the rest of
`tests/test_sprint_testing.py` and every other test file. (Orchestrator's note, 26 December: the full suite was run
when this branch was merged into `worktree-sprint`, in one batch with the corrected a07 and a17 audits, the
orchestrator's follow-up branch and a one-line `api.py` fix; on the batch's last commit, `352204a`, it gave 879
passed, 4 skipped, 45 xfailed, 0 failed (928 tests, 4 min 16 s), and ruff was clean. The 45 expected failures
include this audit's three remaining pins, TST-03, TST-07 and TST-05 (a).)

## Cross-audit corrections (26 December 2026)

A cross-audit check compared this audit with the other sprint audits. The rows below are the changes it led to in this
document; everything else is the audit's own text.

| Item | Where (section) | What changed | Source that decided it |
|---|---|---|---|
| ENGINEERING-15 | 3 (findings table, TST-06); 9 (experiment row 5); 11 (the TST-06 bullet) | "The suite writes nothing into the repository" and "The suite is hermetic" now carry the check's scope: outside git-ignored tool caches, among them `.hypothesis/`, which the suite does write. Section 9's row 5 ("0 files written into the repository" before) carries the same scope and says the snapshot skipped those caches | section 7, Hermeticity (the snapshot excluded `.git`, bytecode and tool caches; the suite writes `.hypothesis/`; pytest's cache plugin was disabled); `scripts/sprint/a12-testing/isolation.py` (`SKIP_DIRS`, `-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1`); `.gitignore` (`__pycache__/`, `.pytest_cache/`, `.hypothesis/`); `docs/architecture_review.md`, ARC-16 (the same result by another method, with `.hypothesis/` named) |
| ENGINEERING-16 | 3 (findings table, TST-10); 1 (summary item 4); 9 (experiment row 4); 11 (the first bullet) | The finding, in the row and in the summary heading ("No decision rule depends on the test labels" before), is scoped to the 27 components of the five saved bundles; the row names the choices outside them that use test labels: the release verdict (AUD-33) and the weighting-study winner (A01-10), and the privacy leaf size until the merge of `sprint/orch-leaf-fix` (`bea8d21`, 26 December). "Every differing JSON leaf is a test-split measurement" and "only test-split measurements change" now except the release gate's per-check results (and, in the row, the temporary directory's name), and so does section 9's row 4 ("every differing leaf a test-split measurement or a temporary path" before). Section 11's first bullet ("Decision rules are chosen without the test labels" before) now speaks of the saved decision rules and excepts the release gate's verdict | section 6 (the labels table: `release.json` `checks.*.passed` and `reasons.*` differ; the first of the two things the check does not clear: the gate's verdict is computed from test-split metrics, AUD-33; the weighting winner is in `reports/experiments.md`, which the check does not read; privacy is not among the twelve modules); `docs/deep_methodology_audit.md`, A01-10 and its provenance table (weighting-study winner chosen on test cost, `experiments.py:113`; leaf size chosen on validation since `bea8d21`); `tests/test_sprint_methodology.py` (`@open_issue` on the weighting-study test only) |
