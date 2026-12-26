# Baseline comparison (sprint A18): does the complexity add value over simple models?

_Branch `sprint/a18-baselines-r4`, 2026-12-15 (cells computed 2026-11-28, recomputed after merging `worktree-sprint`;
all twelve reproduce the first run to 2.2e-16, `experiments/results/a18-baselines/rerun_check.json`); corrected on
`sprint/a18-baselines-fix`, 2026-12-25, after an independent verification (section 10: the numbers reproduce, several
statements were stronger than the evidence and have been restated, and one code change was narrowed). **Every number
here is from SYNTHETIC PaySim-shaped data** (`fraud_detection.synth`): the shipped file (300,000 rows, 390 frauds) and
three fresh draws from the same generator (seeds 2001-2003, 300,000 rows and 390 frauds each). None of it is real
PaySim. The generator writes the PaySim folklore red flags into its frauds (`synth.py:150-170`: 70% of frauds drain
the origin, the rest send 50-95% of it; 80% leave the destination's balance unchanged; 70% go to a pool of 60 mule
accounts), so hand-written rules are unusually strong here; read every "a rule gets close" statement as a statement
about this generator. Code: `src/fraud_detection/baselines.py`, `scripts/sprint/a18-baselines/`; results:
`experiments/results/a18-baselines/` (`cells/*.json` per cell, `summary.json`, `scorecard_sensitivity.json`,
`rules_addendum.json`, `tables.md` with every table behind this document); registry:
`experiments/registry/a18-baselines/`._

## 1. Summary

The question was whether the shipped system's complexity (a tuned HistGradientBoosting on the engineered features,
account history included; "the HGB" below) buys anything over simple models. I trained 26 registered baselines on 12
cells (4 datasets x 3 split designs: the project's random split, train-early/test-late, and a split in which every
destination account lives in one split only), chose every operating point on validation, scored each test split once
and compared every model with the HGB on the same resampled test rows. 676 test frauds in total, 40-75 per cell.

1. **Against the folklore rules the HGB wins by a statistically convincing margin; against the best simple model, a
   13-flag scorecard, it is cheaper at the deployed operating point (the validation cost threshold, a plain two-way
   decision; not the three-way deployed decision, section 4.2) in 10 of 12 cells, but that margin is not established
   over the four datasets.** Over 12 cells the HGB's test PR-AUC is 0.907 against 0.392 for the best 2-3
   rule heuristic (`heuristic_3rule`, which at its operating point is exactly the data-realism audit's hand rule H1)
   and its cost at the validation threshold (`10*FN + FP` per ~45,000 test rows) is 75 against 158: -82 [-101, -65],
   every cell, every interval. A points scorecard (a logistic regression on 13 hand-written 0/1 red flags: no
   continuous input, no history, no tuning, fitted in 0.4 s) costs 102 on average against the HGB's 75: HGB minus
   scorecard -27 [-40, -13] pooled, the HGB cheaper in 10 of 12 cells, but [-58, +4] over the four datasets. The
   dataset-level interval reaches zero because of the shipped file (dataset 42), whose three designs average 0. There
   the two cannot be told apart: per-cell paired intervals, scorecard minus HGB, -8 [-53, +31] on the project's own
   split (81 vs 89, p = 0.76), +10 [-1, +21] on the temporal split and -2 [-36, +31] on the grouped one. That is an
   absence of evidence, not parity: the shipped file is one draw from the same generator as the three fresh draws, and
   on those the HGB is cheaper by 36 [21, 52] (9 of 9 cells; over the three datasets [15, 57]). At a 1%
   false-positive budget the scorecard catches as many frauds as the HGB on every dataset (0.983 vs 0.985, +0.002
   [-0.008, 0.012]), at about half the HGB's realised false-positive rate. What the complexity buys everywhere is
   ranking at the top of the queue: precision of the first 25 alerts 0.98 against 0.71, PR-AUC +0.24 [0.21, 0.27] in
   every cell. PR-AUC, the metric `train.py:157` selects by, overstates how much the complexity changes the decision
   (A18-01). Post hoc, against the strongest published hand rules: at H1's alert budget the HGB catches 633 of 676
   frauds against H1's 546 with almost the same number of test alerts (1,133 vs 1,138; 103 vs 16 discordant,
   p = 1e-16, 12 of 12 cells), so the data-realism audit's "the booster cannot be told apart from the bookkeeping
   rules" (DR-02, 58 frauds) was a sample-size effect, as its verifier found on fresh data. At the much smaller alert
   budget of the zero-false-positive identity R_dest (~33 alerts per test split, matched on validation) the identity
   caught 391 of 676 test frauds with 391 test alerts and the HGB 360 with 374 (p = 0.03). That is weak evidence for
   "the identity is at least as good at that budget": the HGB raised 17 fewer test alerts, the pooled test counts
   some frauds twice across designs, and the identity was found on the shipped file (fresh draws only, where it is
   out of sample: 275 vs 257, p = 0.15) (A18-12).
2. **Tuning (AUD-16): real in PR-AUC, not shown in cost, and raising the early-stopping patience alone buys as
   much.** Tuned minus default: PR-AUC +0.028 [0.016, 0.041] (11 of 12 cells; dataset-level [0.014, 0.042]); cost
   -11 [-21, -0.5] pooled but [-24, +2] over datasets (Holm p = 0.15). Raising only the default's early-stopping
   patience from 50 to 200 gains +0.029 [0.020, 0.038] on its own, as much as the whole published gain; with patience
   200 in both, the tuned parameters add +0.015 [0.007, 0.024], about half of it. The two effects overlap rather than
   add up, so they do not split the published gain into a patience part and a search part. The tuned configuration
   with patience 200 has the highest mean PR-AUC in the registry (0.924; cost 69), but its lead over the shipped
   configuration is not shown over datasets (PR-AUC +0.016 [0.009, 0.025] pooled, [-0.005, 0.038] over datasets;
   cost -6 [-13, +0.2] pooled, [-25, +12] over datasets, cheaper in 7 of 12 cells), and XGBoost has the lower mean
   cost (66 vs 69) (A18-03; refines AUD-16, A01-05 and A01-15).
3. **History features matter; absolute time does not.** Without the six account-history counts and `destIsNew`
   the HGB loses 0.063 [0.047, 0.081] PR-AUC and costs 23 [12, 34] more, in all 12 cells and on every design,
   including the destination-grouped split where no test destination was seen in training (0.040 [0.018, 0.064]).
   Dropping `step` and `dayOfMonth` changes nothing measurable (+0.006 [-0.001, 0.012]; cost +3 [-5, +10]) (A18-04,
   A18-05). Without the balance-error features PR-AUC falls by 0.367 [0.333, 0.404] (per cell 0.23-0.54; the README's
   0.408 is the shipped split's).
4. **The `small_amounts` evasion result does not depend on the model family; it depends on which signal the
   decision reads.** Every learned model loses most of its recall: HGB 0.93 -> 0.27, XGBoost 0.94 -> 0.33, random
   forest 0.85 -> 0.18, the 13-flag scorecard 0.91 -> 0.24, the log-scaled logistic regression 0.64 -> 0.20 (676
   attacked frauds pooled over 12 cells; relative losses 44-91% across ten learned models). The one-line rule
   "TRANSFER/CASH_OUT and the destination's balance did not move" loses nothing (0.67 -> 0.67; 325 frauds only it
   catches against 54 only the HGB catches), but it costs seven times as much on clean data; the zero-false-positive
   identity R_dest (post hoc) also keeps all of its 0.58. Under `consistent_dest` the order reverses: every rule that
   reads the destination's books falls to 0 while the other learned models keep 0.46-0.83 (0.26-0.56 under
   `combined`; extra trees aside).
   So "rules are more robust" and "models are more robust" are both true, each under one threat model (A18-09;
   extends DR-05 from the booster to every family).
5. **Model family: the shipped family is not clearly the best available one.** XGBoost early-stopped on 10% of its
   own training rows (not on validation, as `train.py:88` would) is cheaper than the HGB in 10 of 12 cells: -9 [-17,
   -1] pooled (Holm p = 0.026) but [-24, +6] over datasets, and fits in 5 s against 18 s. Directionally suggestive
   only. Random forest (-0.14 PR-AUC, +61 cost), extra trees, logistic regressions and depth-limited trees are
   convincingly worse; class-weighted depth-3 and depth-6 trees and extra trees barely learn at all (PR-AUC 0.03,
   0.20, 0.19) (A18-06).
6. **The shipped model reproduces exactly**, and the project's own model selection is sound among the models it
   trains here: the registry's `hgb_tuned` retrained from the processed files gives test PR-AUC 0.8887, threshold
   0.6053, recall 0.914, 161 iterations and `small_amounts` recall 0.224 (`models/test_metrics.json`,
   `models/robustness.json`); among logistic regression, random forest and the HGB, validation PR-AUC and validation
   cost both pick the HGB in 12 of 12 cells, and it is also the cheapest of the three on test in all 12. With
   XGBoost loadable, `fraud-train` would ship XGBoost instead (A18-07, confirms REP-01), on a validation lead (0.910
   vs 0.886) that did not carry over to test (0.884 vs 0.889, cost 93 vs 89). On one split with 58 test frauds both
   gaps are within noise, so XGBoost is not shown to be the worse model to ship, and validation cost picks it too
   (56 vs 66).
7. **One bug fixed in `experiments.py`** (A18-08): the weighting study could not reweight a scikit-learn Pipeline,
   so `train.py`'s logistic regression was reported as "none" while keeping balanced weights, and its "cost" row
   crashed. Fixed, with three regression tests that fail on the unfixed module. The fix also makes the weighting
   study refuse a model whose fitted step has no `class_weight` (XGBoost, GaussianNB) instead of reporting mislabeled
   rows, so `fraud-experiments` now exits 1 with a `ValueError` for such a model. For train.py's XGBoost, the A18-07
   scenario, it already exited 1 before the fix, inside XGBoost's early stopping (REP-01;
   `experiments_xgb_check.json`). The first version of the fix made the learning curve refuse such a model too; after
   the independent verification the error is confined to the weighting study, with a fourth regression test
   (section 4.9). One latent issue outside my files is pinned as a strict expected failure (A18-10:
   `evaluate.tune_threshold` cannot choose to flag nothing).
8. **Post hoc: the scorecard owes part of its strength to the generator** (A18-13). Its `half_or_more` flag cuts at
   exactly the generator's lower bound for partial drains (`synth.py:152`); cut at 0.25, 0.75 or 0.9 instead, or
   dropped, the scorecard costs 38-51 units more than the HGB instead of 27, and the HGB's lead then holds at the
   dataset level. Adding the data-realism audit's two identity flags instead closes most of the gap (cost +12 [0, 23],
   PR-AUC -0.056 instead of -0.24).

Strength: finding 1 against the folklore rules and H1, the PR-AUC side of finding 2, and findings 3 and 4 are
statistically convincing on this generator. The scorecard's cost gap is statistically convincing on the fresh draws,
directionally suggestive over all four datasets, and not measurable on the shipped file alone (all three per-cell
intervals include zero: a non-result there, not parity). The XGBoost result, the cost side of tuning and the rest of
the post hoc material are directionally suggestive; R_dest's edge at its tiny alert budget is weaker still (test
alert counts not matched). Nothing here is about real fraud. An independent verification reproduced the main numbers;
section 10 lists what it confirmed, what it qualified and what this version changed as a result.

## 2. Method

**Data and designs (12 cells).** Four datasets x three split designs. Dataset 42 is the shipped file read from
`data/processed/*.parquet` (history already computed by `data.main` on the whole file); datasets 2001-2003 are fresh
draws, `synth.generate(300_000, 0.0013, seed)`, processed the same way (`isFlaggedFraud` dropped, account history on
the whole time-ordered file before splitting; `scripts/sprint/a18-baselines/common.py`). Designs: **random**, the
project's stratified 70/15/15 (`data.split`; seed 42 on the shipped file, so this cell is the project's own split);
**temporal**, steps <= q70 / <= q85 / later (`drift.temporal_split`; train steps 1-521, test 633-743);
**grouped**, every destination account in exactly one split, 70/15/15 of destinations (A01's `grouped_split`, seed 0
on the shipped file; 0% of test destinations appear in training, against 48% under the random split). Test sets hold
40-75 frauds (`tables.md`, "Cells").

**Models (26).** `fraud_detection.baselines.REGISTRY`, fixed before any cell was computed, with one exception: the
two unweighted depth-limited trees were added after the first, partial pass over the first cell showed the
class-weighted trees failing (PR-AUC 0.03-0.04); everything was then rerun from scratch. Model seed: 42 on the shipped
file (the registry's `hgb_tuned` then reproduces `models/best.joblib` exactly), the data seed otherwise.

| Family | Registry names | What it is |
|---|---|---|
| trivial | `majority`, `random` | constant 0; uniform random |
| single rules | `rule_drain`, `rule_origin_error`, `rule_dest_unchanged`, `rule_e21` | TRANSFER/CASH_OUT with amount == oldbalanceOrg; errorBalanceOrig != 0; TRANSFER/CASH_OUT with the destination balance unchanged; the earlier audit's two-line rule (`scripts/audit_reproduce.py` E21) |
| 2-3 rule heuristics | `heuristic_2rule`, `heuristic_3rule` | TRANSFER/CASH_OUT gate, then the count of {drained, destination unchanged} or {>= half the balance, destination unchanged, origin's books balance}: 3 or 4 score levels, threshold on validation (always the top level for the 3-rule) |
| cost-aware rule | `cost_rule` | the conjunction of <= 3 of 12 red flags with the lowest `10*FN + FP` on the training rows (298 candidates and "flag nothing"); it chose `TRANSFER/CASH_OUT & >= half the balance & destination unchanged` in every cell |
| scorecard | `rule_scorecard` | logistic regression (balanced, C=1) on the 13 0/1 red flags of `baselines.PREDICATES`: no continuous feature, no history, no tuning. Two of the flags, `origin_error` and `origin_consistent`, are exact complements (`baselines.py:82-83`), redundant given the intercept; L2 regularisation keeps the fit well defined (noted by the independent verification) |
| linear | `logreg_project`, `logreg_log` | `train.py`'s model (standardised raw features, C=0.5, balanced); signed log1p of money and counts, standardised, C=1, balanced |
| trees | `tree_depth{3,6}_{balanced,unweighted}` | depth-limited decision trees, >= 20 rows per leaf |
| ensembles | `random_forest`, `extra_trees` | `train.py`'s forest (150 trees, depth 14, leaf 5, balanced_subsample); extra trees with the same settings |
| boosting | `hgb_default`, `hgb_tuned`, `xgboost` | `train.py`'s HistGradientBoosting without / with `models/tuned_params.json` (**`hgb_tuned` is the shipped configuration and the reference**); `train.py`'s XGBoost settings early-stopped on 10% of the training rows |
| ablations | `hgb_tuned_no_history`, `hgb_tuned_no_balance_errors`, `hgb_tuned_no_abs_time` | the shipped configuration without the six `*_prior_*` counts and `destIsNew`; without errorBalanceOrig/Dest, deltaOrig/Dest, origEmptiedOut; without step and dayOfMonth |
| controls | `hgb_default_patience200`, `hgb_tuned_patience200` | early-stopping patience 200 instead of 50 (A01-15) |

**Operating points, chosen on validation only.** Cost point: the threshold minimising `10*FN + FP` on validation
(`baselines.cost_threshold`; the same rule as `evaluate.tune_threshold`, which it matches exactly on continuous scores
(tested), except that flagging nothing is also a candidate, so a useless score is not forced to flag every row).
FPR points: the lowest threshold whose validation false-positive rate is <= 0.1% and <= 1% (`baselines.fpr_threshold`,
tie-aware: a rule whose tie block overshoots flags nothing rather than exceeding the target; a coarse score can
therefore realise a lower FPR than the target, e.g. the scorecard 0.55% at the 1% point against the HGB's 1.03%). The
test split is scored once per model; reported: PR-AUC (average precision), cost and recall at the cost point, recall
at each FPR point and the FPR it realises on test, and the expected precision of the first k alerts of the test
ranking (ties broken at random).

**Uncertainty.** Within a cell, a paired row bootstrap of the test split (1,000 resamples, one weight vector per
resample applied to every model) of each model's difference from `hgb_tuned`; thresholds stay at their validation
values, so this covers test-row noise only. Across cells: (i) **pooled bootstrap**, the mean over cells of their
paired draws (covers test-row noise in each cell; over all twelve it treats cells as independent, which they are not
quite: the three designs of a dataset share its rows and its model seed); (ii) a **t-interval over the four
datasets** (each dataset's three designs averaged first; covers data, split, training run and threshold; 3 degrees
of freedom, so wide). Quoted as "pooled [a, b]" and "over datasets [c, d]". The mission's questions were written down
as comparison families before pooling (`summarise.py: FAMILIES`), with Holm adjustment within each family (with 1,000
draws the smallest attainable p is 0.002, so adjusted values of 0.006-0.012 are floors). Strength labels:
statistically convincing (pooled and dataset-level intervals exclude zero, Holm p < 0.05); directionally suggestive
(pooled interval excludes zero or consistent sign, dataset-level interval includes zero); highly uncertain;
unsupported. The STATUS warning applies: row-bootstrap intervals omit training-seed variance, which is large here
(A01-15, STAT-03); the dataset-level interval is the one that includes it.

**Evasion.** The five attacks of `adversarial.py` (ledger-consistent since the red-team merge) are applied once per
cell to the test frauds, in the order and with the random stream of `adversarial.recall_under_attack` (seed 42 on the
shipped file, which reproduces `models/robustness.json`; the data seed otherwise), and every model flags at its own
validation cost threshold (`baselines.attacked_frames`, `baselines.caught`; equality with `recall_under_attack` is
tested). Frauds are pooled over cells (676) and models compared on the same attacked frauds with an exact McNemar
test. Pooling over designs counts some fraud rows twice (a fraud can sit in the test split of two designs of one
dataset, attacked with a different random draw each time), so the McNemar p-values are somewhat optimistic; every
evasion conclusion below rests on differences far larger than that.

**Post hoc additions (labelled as such wherever they appear).** After the twelve cells had been computed and seen:
(a) `scorecard_sensitivity.py` refits the scorecard with other constants and with the data-realism audit's identity
flags; (b) `rules_addendum.py` scores the data-realism audit's zero-false-positive identity R_dest (DR-01) and hand
rule H1 (DR-02), plus a 2-rule count of the two, against the HGB on every cell, with an alert-matched comparison and
the attacks. Both reuse each cell's stored HGB scores and validation thresholds and the same bootstrap rows (checked
in the scripts). The identities were found by an audit that looked at the whole shipped file; on the fresh draws
2001-2003 they are out-of-sample rules.

**XGBoost.** `import xgboost` fails in the shared virtualenv: the wheel needs `libomp.dylib`, which the machine does
not have (`XGBoostError: ... Library not loaded: @rpath/libomp.dylib`), so `train.HAS_XGB` is False and the project has
never trained it. `run_cell.py` re-executes its own interpreter with `DYLD_FALLBACK_LIBRARY_PATH` pointing at the
copy of libomp that scikit-learn bundles (`sklearn/.dylibs/`); nothing is installed or changed, and the variable has
to be set by the interpreter itself because the sprint wrapper runs through `/bin/bash` and `nice`, which strip
`DYLD_*` (REP-01 used the same stand-in). It is early-stopped on a stratified 10% of the training rows, not on the
validation split as `train.py:88` would (A01-12).

**Compute.** One cell per process, sequentially, through the sprint wrapper (2-7 minutes per cell on the shared
machine). Commands are in section 9.

## 3. Findings

| ID | Severity | Finding | Evidence (12 cells, synthetic) | Reproduction | Status |
|---|---|---|---|---|---|
| A18-01 | LOW (was MEDIUM; downgraded after the independent verification) | At the deployed operating point (the validation cost threshold, a plain two-way decision; not the three-way deployed decision, section 4.2) the HGB is cheaper than a 13-flag points scorecard (no continuous inputs, no history, no tuning) in 10 of 12 cells, but the margin is not established over the four datasets: on the shipped file the two cannot be told apart (a non-result, not parity), on the three fresh draws the HGB is cheaper by about a third; at a 1% FPR budget the two have equal recall everywhere. PR-AUC overstates what the complexity buys for the decision | all 12 cells: cost 75 vs 102, HGB - scorecard -27 [-40, -13] pooled, [-58, +4] over datasets, HGB cheaper in 10/12; fresh draws -36 [-52, -21] (9/9 cells, over datasets [-57, -15]); shipped file, per-cell paired intervals as scorecard - HGB: -8 [-53, +31] on the project's random split (81 vs 89, p = 0.76), +10 [-1, +21] temporal, -2 [-36, +31] grouped; recall at 1% FPR 0.985 vs 0.983 (+0.002 [-0.008, 0.012]); PR-AUC +0.24 [0.21, 0.27] in 12/12; precision of the first 25 alerts 0.98 vs 0.71; higher PR-AUC came with higher test cost in 62 of 431 model pairs (14%) | `summarise.py`, `scorecard_sensitivity.py`, `tables.py` | open; new; partially confirmed (numbers reproduce; shipped-file framing corrected) |
| A18-02 | NOT AN ISSUE | The HGB beats every folklore rule heuristic and the cost-aware rule search | vs `heuristic_3rule`: PR-AUC +0.515 [0.484, 0.544], cost -82 [-101, -65] (over datasets [-99, -66]), recall at cost +0.125 [0.095, 0.156]; vs `cost_rule` cost -117; vs `heuristic_2rule` cost -188; 12/12 cells each | `summarise.py` | claim survives; confirmed |
| A18-03 | MEDIUM | Tuning gain is real in PR-AUC but not shown in cost; raising the early-stopping patience alone gains as much as the search | tuned - default PR-AUC +0.028 [0.016, 0.041] (over datasets [0.014, 0.042]); cost -11 [-21, -0.5], over datasets [-24, +2], Holm 0.15; patience 200 alone +0.029 [0.020, 0.038] (the whole published gain); tuning on top of patience 200 +0.015 [0.007, 0.024]; the two effects overlap, so the gain does not split into parts | `summarise.py` (family "tuning") | open; refines AUD-16, A01-05, A01-15; confirmed ("half of it is patience" withdrawn as a loose decomposition) |
| A18-04 | NOT AN ISSUE | Account-history features add value on every design | PR-AUC +0.063 [0.047, 0.081] (over datasets [0.035, 0.092]); cost -23 [-34, -12] (over datasets [-34, -12]); 12/12 cells; grouped design +0.040 [0.018, 0.064] | `summarise.py` (family "features") | claim survives (README's -0.049 is one split); confirmed |
| A18-05 | LOW | Absolute time (`step`, `dayOfMonth`) adds nothing measurable, and does not hurt on the temporal split, where test steps lie beyond every training step | PR-AUC +0.006 [-0.001, 0.012]; cost +3 [-5, +10]; recall at 1% FPR identical in 12/12 cells; temporal design PR-AUC +0.015 [0.000, 0.030] (over datasets [-0.006, 0.035]) | `summarise.py` | confirms AUD-07 (E05) on 12 cells; not checked by the verifier |
| A18-06 | LOW | XGBoost early-stopped on its own training rows is cheaper than the shipped HGB in 10 of 12 cells | HGB - XGBoost cost +9 [1, 17] pooled, Holm 0.026, over datasets [-6, +24]; PR-AUC -0.008 [-0.021, 0.004]; fit 5 s vs 18 s | `summarise.py` (family "families") | open; new; directionally suggestive; confirmed |
| A18-07 | LOW | With xgboost loadable, `fraud-train` ships xgboost on a validation lead that does not carry over to test. That early stopping on the validation split inflates the lead (A01-12) is plausible, not measured, and shipping xgboost is not shown to be harmful | val PR-AUC 0.9100 vs 0.8859; test 0.8842 vs 0.8887, cost 93 vs 89 (one split, 58 test frauds: within noise); validation cost also picks xgboost (56 vs 66); A18-06 suggests an honestly early-stopped XGBoost is if anything cheaper | `xgboost_selection.py` | confirms REP-01 / A01-12; confirmed (byte-identical rerun; mechanism wording narrowed) |
| A18-08 | LOW | `experiments.py` could not reweight a Pipeline: "none" kept balanced weights, "cost" crashed, a model without `class_weight` was mislabeled | three regression tests fail on the unfixed module (section 4.9). A model without `class_weight` now stops the weighting study with a `ValueError`, so `fraud-experiments` exits 1 for it (for train.py's XGBoost it already did, in early stopping); the learning curve keeps such a model's own weighting (narrowed after the verification; a fourth test fails on the first version of the fix) | `pytest tests/test_sprint_baselines.py`; `experiments_xgb_check.py` | **fixed**; confirmed |
| A18-09 | MEDIUM | `small_amounts` evasion holds for every learned family; what decides robustness is whether the decision reads the destination's books, and the ranking reverses under `consistent_dest` | small_amounts: HGB 0.93 -> 0.27, XGB 0.94 -> 0.33, RF 0.85 -> 0.18, scorecard 0.91 -> 0.24, LR 0.64 -> 0.20; destination rule 0.67 -> 0.67 (325 vs 54 discordant); consistent_dest: every destination rule 0, HGB 0.83 | `summarise.py` (evasion) | open; extends DR-05; confirmed |
| A18-10 | LOW | `evaluate.tune_threshold` never considers flagging nothing, so a constant or useless score flags every row | cost 5,000 instead of 100 on a constant score; no shipped model affected | strict xfail `test_tune_threshold_can_choose_to_flag_nothing` | open (`evaluate.py` not owned); confirmed |
| A18-11 | NOT AN ISSUE | No split-design effect on the HGB across four datasets | temporal - random PR-AUC +0.023 [-0.052, 0.098], grouped - random +0.026 [-0.024, 0.077] | `summarise.py` (design effects) | confirms A01-03, A01-09; not checked by the verifier |
| A18-12 | LOW (post hoc) | Against the strongest published hand rules: the HGB clearly beats H1 at H1's alert budget, so DR-02's "cannot be told apart" was a sample-size effect; at the tiny alert budget of the zero-false-positive identity R_dest the identity caught more frauds than the HGB, on weak evidence | H1 (= `heuristic_3rule`'s top level): 546 vs 633 of 676 frauds with 1,138 vs 1,133 test alerts (16 vs 103, p = 1e-16; fresh draws 10 vs 75, p = 2e-13; 12/12 cells); R_dest: 391 vs 360 with 391 vs 374 test alerts (budgets matched on validation, not on test; 111 vs 80, p = 0.03, pooled over designs that share frauds; fresh draws 275 vs 257, p = 0.15; rule better in 8/12 cells) | `rules_addendum.py` | confirms the verifier's correction of DR-02; R_dest part new, weak; partially confirmed (H1 part convincing, R_dest part weak) |
| A18-13 | LOW (post hoc) | The scorecard owes part of its strength to a constant that matches the generator and all of it to the destination-ledger flags; with the two identity flags added it comes within 12 cost units of the HGB | `half_or_more` cut moved from 0.5 to 0.25 / 0.75 / 0.9: scorecard - HGB cost +42 / +38 / +51 instead of +27; flag removed +50; destination flags removed +407; plus the identity flags +12 [0, 23], PR-AUC -0.056 [-0.075, -0.037] | `scorecard_sensitivity.py` | new; confirmed |

The last word of each status is the independent verification's verdict on the finding (section 10): confirmed,
partially confirmed, or not checked. None was refuted.

## 4. Results

### 4.1 Reproduction and the cells

The registry's `hgb_tuned` on the shipped random split reproduces the shipped model bit for bit in what is published:
test PR-AUC 0.8887, threshold 0.6053, precision 0.576, recall 0.914 (53 of 58), 161 boosting iterations, and
`small_amounts` recall 0.224 (13 of 58) as in `models/robustness.json` (`summary.json`, "reproduction"). Cells: 12;
test sets 40-75 frauds (676 in all) among 42,600-45,000 rows; training sets 263-285 frauds. Every cell was computed
twice (before and after a machine restart, and the last four again after merging `worktree-sprint`); the two runs
agree to 2.2e-16 in every number (`rerun_check.json`).

Means over the 12 cells (min-max over cells for PR-AUC; full table per design in `tables.md`):

| Model | Test PR-AUC | Cost @ val threshold | Recall @ cost | Recall @ FPR 0.1% | Recall @ FPR 1% |
|---|---|---|---|---|---|
| majority (flag nothing) | 0.001 | 563 | 0 | 0 | 0 |
| rule_dest_unchanged | 0.080 | 536 | 0.672 | 0 | 0.735 |
| heuristic_2rule | 0.338 | 264 | 0.579 | 0.579 | 0.579 |
| heuristic_3rule | 0.392 | 158 | 0.808 | 0.456 | 0.808 |
| cost_rule | 0.284 | 192 | 0.808 | 0 | 0.808 |
| rule_scorecard | 0.661 (0.556-0.789) | 102 | 0.906 | 0.903 | 0.983 |
| logreg_project | 0.341 | 371 | 0.460 | 0.429 | 0.762 |
| logreg_log | 0.484 | 324 | 0.636 | 0.471 | 0.909 |
| tree_depth6_unweighted | 0.542 | 246 | 0.643 | 0.619 | 0.731 |
| random_forest | 0.762 (0.629-0.872) | 137 | 0.854 | 0.841 | 0.943 |
| extra_trees | 0.187 | 464 | 0.332 | 0.250 | 0.667 |
| hgb_default | 0.879 (0.817-0.942) | 86 | 0.910 | 0.919 | 0.965 |
| **hgb_tuned (shipped)** | **0.907 (0.848-0.939)** | **75** | **0.933** | **0.946** | **0.985** |
| xgboost | 0.915 (0.878-0.962) | 66 | 0.944 | 0.947 | 0.981 |
| hgb_default_patience200 | 0.908 | 78 | 0.902 | 0.931 | 0.972 |
| hgb_tuned_patience200 | 0.924 (0.877-0.968) | 69 | 0.919 | 0.949 | 0.985 |
| hgb_tuned_no_history | 0.844 | 98 | 0.904 | 0.916 | 0.975 |
| hgb_tuned_no_balance_errors | 0.537 | 280 | 0.637 | 0.590 | 0.867 |
| hgb_tuned_no_abs_time | 0.902 | 73 | 0.931 | 0.947 | 0.985 |

Cost is `10*FN + FP` on one test split (~45,000 rows, ~56 frauds); flagging nothing costs 563. `rule_drain`,
`rule_origin_error`, `rule_e21`, `random` and the class-weighted depth-3 tree flag nothing at their cost point (on
validation every threshold that flags something costs more than flagging nothing). `rule_origin_error` as folklore
states it (`errorBalanceOrig != 0`) sits at the base rate (PR-AUC 0.001) because in this generator the fraud rows'
origin books always balance (`synth.py:153`; on the shipped random split the scorecard gives the flag a weight of
-11.4, `scorecard_sensitivity.json`, which is not separately interpretable because its exact complement
`origin_consistent`, weight -3.7, is also among the flags).

### 4.2 Does the HGB beat simple rules? (A18-01, A18-02)

Paired differences, HGB minus baseline, all 12 cells (cost: negative = the HGB is cheaper):

| Baseline | PR-AUC | Cost | Recall @ cost | Recall @ FPR 0.1% | Recall @ FPR 1% |
|---|---|---|---|---|---|
| heuristic_2rule | +0.567 [0.532, 0.601] | -188 [-215, -161] | +0.354 [0.312, 0.396] | +0.367 [0.327, 0.407] | +0.406 [0.368, 0.446] |
| heuristic_3rule | +0.515 [0.484, 0.544] | -82 [-101, -65]; over datasets [-99, -66] | +0.125 [0.095, 0.156] | +0.490 [0.466, 0.516] | +0.177 [0.148, 0.208] |
| cost_rule | +0.622 [0.598, 0.648] | -117 [-136, -99] | +0.125 [0.095, 0.156] | +0.946 [0.929, 0.963] | +0.177 [0.148, 0.208] |
| rule_scorecard | +0.242 [0.210, 0.274]; over datasets [0.204, 0.290] | -27 [-40, -13]; over datasets [-58, +4] | +0.027 [0.003, 0.049]; over datasets [-0.021, 0.075] | +0.043 [0.023, 0.065]; over datasets [-0.018, 0.103] | +0.002 [-0.008, 0.012] |

Pooled bootstrap intervals unless marked; Holm-adjusted p < 0.01 for every heuristic comparison in every metric
except the scorecard's recall at cost (p = 0.028) and recall at 1% FPR (p = 0.68); sign: the HGB is better in 12 of
12 cells for every heuristic and metric, and against the scorecard 12/12 in PR-AUC, 10/12 in cost, 6/4/2
(better/worse/tied) in recall at cost.

**The folklore heuristics lose clearly** (statistically convincing; A18-02). The best of them, the 3-rule count, is
always used at its top level (all three flags), i.e. it is the cost-aware search's own rule plus "the origin's books
balance": both catch the frauds that leave the destination unchanged (80% of them, `synth.py:155-156`) and no
others, at about twice the HGB's cost. Single folklore rules are close to useless at the cost point: three of them,
including the earlier audit's two-line E21 rule, flag nothing, and `rule_dest_unchanged` saves 27 of 563 cost
units.

**The scorecard is the honest simple baseline; the HGB's lead over it is largest in ranking, smaller at the
deployed operating point and absent at a generous alert budget** (A18-01). Three readings of the same comparison:

- *Ranking (PR-AUC, top of the queue)*: the HGB is far ahead in every cell. Expected precision of a k-alert queue
  (test split, ties broken at random, mean over 12 cells): first 10 alerts 0.99 vs 0.79, first 25 0.98 vs 0.71,
  first 50 0.88 vs 0.66, first 100 0.53 vs 0.51, first 200 0.275 vs 0.274. By 200 alerts, more than three times the
  ~56 frauds of a test split, the two queues hold the same number of frauds.
- *A generous alert budget (1% FPR)*: no difference (0.985 vs 0.983, +0.002 [-0.008, 0.012], 7 of 12 cells tied),
  and the scorecard realises only 0.55% test FPR at that point against the HGB's 1.03%.
- *The deployed objective (cost at the validation threshold, 10:1; the plain two-way decision, not the three-way
  rule of calibration, review band and OOD override that the README and `docs/defense_effectiveness_audit.md` call
  the deployed decision)*: the HGB is cheaper on average by 27 per test split (75 vs 102) and in 10 of 12 cells;
  pooled interval [-40, -13] (Holm p < 0.01), but over the four datasets [-58, +4], and the per-cell interval
  excludes zero in only 4 of 12 cells. The dataset-level interval reaches zero
  because of the shipped file: averaged over each dataset's three designs, HGB minus scorecard is -28, -35 and -45
  on the fresh draws 2001-2003 and 0 on the shipped file (the per-cell values in `summary.json`; the independent
  verification found the same). On the three fresh draws the HGB is cheaper in 9 of 9 cells, by 36 [21, 52]
  pooled and [15, 57] over the three datasets (`scorecard_sensitivity.json`, "fresh_draws_only"; statistically
  convincing). On the shipped file the per-cell paired intervals, scorecard minus HGB, are -8 [-53, +31] on the
  random split (81 vs 89, p = 0.76; the cell every published number comes from), +10 [-1, +21] on the temporal
  split (59 vs 49, p = 0.10) and -2 [-36, +31] on the grouped split (78 vs 80, p = 0.94). The shipped file therefore
  cannot tell the two apart; that is an absence of evidence, not a sign that the scorecard is as good, and the
  shipped file is one draw from the same generator as the three fresh draws on which the HGB is clearly cheaper. Per
  design over all four datasets: random -25 [-48, -3], temporal -44 [-71, -21], grouped -10 [-30, +10]. The
  scorecard's PR-AUC on the shipped split (0.635) is not unusual (range 0.556-0.789).

At other cost ratios (thresholds re-chosen on validation for each, 500 paired draws per cell, pooled; `summary.json`
"cost_ratio_sensitivity") the scorecard's excess is +20 [15, 24] at 2:1, +22 [14, 29] at 5:1, +27 [16, 39] at 10:1,
+30 [10, 52] at 25:1, +11 [-39, 56] at 50:1 and +48 [-36, 125] at 100:1: when a missed fraud costs 50-100 false
alarms, the two cannot be told apart. The random forest's excess over the HGB grows with the ratio (+23 at 2:1, +375
at 100:1).

The general point: PR-AUC is what `train.py:157` selects on and what every README number leads with, but over 431
(cell, model pair) combinations of nine main models the model with the higher test PR-AUC also had the higher test
cost in 62 (14%). Strength: the PR-AUC and ranking gap is statistically convincing. The cost gap is statistically
convincing on the fresh draws, directionally suggestive over all four datasets (pooled interval below zero,
dataset-level interval up to +4), and not measurable on the shipped file alone, where all three per-cell intervals
include zero. How much the HGB saves over the scorecard at the deployed point varies between draws, and four datasets
are too few to pin it down.

### 4.2b POST HOC: the strongest published hand rules (A18-12)

Added after the cells were seen, so that "does the HGB beat a 2-3 rule heuristic?" is also asked of the strongest
rules already published for this generator: the data-realism audit's zero-false-positive identity R_dest (DR-01: a
funded destination whose balance did not move) and its hand rule H1 (DR-02: TRANSFER/CASH_OUT, at least half of a
funded balance, exact origin debit, destination unchanged), plus `heuristic_identity`, a TRANSFER/CASH_OUT-gated count
of the two (three score levels). `rules_addendum.py` scores them on every cell against the stored HGB scores with
the same bootstrap rows as the cells (checked) and the same attacked frauds.

| Rule - HGB (12 cells) | PR-AUC | Cost | Recall @ cost | Recall @ FPR 0.1% |
|---|---|---|---|---|
| R_dest (`rule_dest_identity`) | -0.331 [-0.368, -0.295] | +163 [136, 189] | -0.357 [-0.395, -0.320] | -0.370 [-0.410, -0.333] |
| H1 (`rule_h1`) | -0.519 [-0.549, -0.488] | +82 [65, 101] | -0.125 [-0.156, -0.095] | -0.490 [-0.516, -0.466] |
| `heuristic_identity` | -0.220 [-0.251, -0.189] | +82 [65, 101] | -0.125 [-0.156, -0.095] | -0.240 [-0.275, -0.203] |

Holm p (three post hoc rules, per metric) <= 0.006 everywhere; every cell has the same sign; the dataset-level
intervals exclude zero too (`tables.md`).

- **H1 is the registered `heuristic_3rule`.** At its operating point the 3-rule count always uses its top level,
  which is H1's conjunction (the two have identical cost and recall in every cell); the registered study had already
  asked its question of the strongest published hand rule, not of a straw man. H1 catches the 80% of frauds that
  leave the destination unchanged and no others (on this generator every fraud's origin books balance and every
  fraud sends at least half the balance).
- **At H1's own alert budget the HGB is clearly better** (alert-matched: the HGB's threshold set on validation to
  raise as many validation alerts as H1, about 90 per split): it catches 633 of 676 test frauds against H1's 546 with
  1,133 against 1,138 test alerts; 103 frauds only the HGB catches against 16 only H1 catches (exact McNemar p = 1e-16;
  HGB ahead in 12 of 12 cells; fresh draws alone 459 vs 394, 75 vs 10, p = 2e-13). On the shipped split alone this is
  DR-02's 53 vs 47 (8 vs 2, p = 0.11), which the data-realism audit read as "cannot be told apart"; with twelve
  times the frauds the difference is unmistakable, as the data-realism audit's own verifier already found on 1,170
  fresh frauds (recall 0.930 vs 0.794). The test alert counts are well matched (1,133 vs 1,138). Statistically
  convincing (this document's independent verification agrees).
- **At R_dest's tiny alert budget the identity caught more frauds than the HGB, on weak evidence.** R_dest raises
  about 33 alerts per test split (0.07% of traffic), all of them frauds. At the matched validation alert count the
  HGB catches 360 frauds with 374 test alerts against R_dest's 391 with 391 (111 vs 80 discordant, p = 0.03; rule
  ahead in 8 of 12 cells; fresh draws, where R_dest is an out-of-sample rule, 275 vs 257 with 275 vs 271 alerts,
  79 vs 61, p = 0.15, ahead in 6 of 9). Three things weaken this (independent verification): the budgets are
  matched on validation, not on test, and the HGB raised 17 fewer test alerts; the pooled McNemar test counts a fraud
  twice when it sits in the test split of two designs of one dataset; and the identity was found by looking at the
  shipped file, so only the fresh draws are out of sample, and there the difference is not significant. Directionally
  suggestive at most: at the very top of the queue a zero-false-positive identity does about as well as the booster,
  whose first 25 alerts are 98% frauds (section 4.2), not 100%. (The match is on validation counts, so the rule's
  test alert count adapts to how many identity frauds the test split holds and the HGB's does not.)
- **Neither identity rule is a substitute at the deployed operating point**: R_dest alone costs 163 more than the HGB
  (it misses the 42% of frauds without the identity), and at the cost point the 2-rule identity count reduces to H1
  (+82). Its ranking is better than the scorecard's (PR-AUC 0.687 vs 0.661 on average) but its cost is not.
- **Under attack** (676 frauds pooled, each rule at its validation cost threshold): R_dest keeps its 0.58 under
  `partial_drain`, `small_amounts` and `split_transaction` (HGB 0.88, 0.27, 0.74) and falls to 0 under
  `consistent_dest` and `combined`; `heuristic_identity` keeps 0.66 under `small_amounts` (HGB 0.27, p = 3e-57) and
  0.77 under `split_transaction` (HGB 0.74, p = 0.24).

### 4.3 Does tuning matter? (AUD-16; A18-03)

All 12 cells, pooled [over datasets]:

| Comparison | PR-AUC | Cost | Recall @ FPR 0.1% | Cells a better / b better (PR-AUC) |
|---|---|---|---|---|
| hgb_tuned - hgb_default (the published tuning gain) | +0.028 [0.016, 0.041] [0.014, 0.042] | -11 [-21, -0.5] [-24, +2] | +0.027 [0.011, 0.044] | 11 / 1 |
| hgb_default_patience200 - hgb_default (patience only) | +0.029 [0.020, 0.038] [0.024, 0.035] | -8 [-17, +2] | +0.012 [-0.003, 0.026] | 11 / 1 |
| hgb_tuned_patience200 - hgb_default_patience200 (tuning at patience 200) | +0.015 [0.007, 0.024] [0.007, 0.023] | -10 [-19, -0.2] [-19, +0.5] | +0.019 [0.005, 0.033] | 11 / 1 |
| hgb_tuned_patience200 - hgb_tuned (patience on top of tuning) | +0.016 [0.009, 0.025] [-0.005, 0.038] | -6 [-13, +0.2] | +0.003 [-0.005, 0.011] | 10 / 2 |

Holm-adjusted p (tuning family, per metric): PR-AUC 0.008 for all four; cost 0.15 for all four.

- **Does tuning matter?** For ranking, yes: +0.028 PR-AUC with both intervals above zero, close to the
  orchestrator's +0.033 [0.025, 0.041] (twenty seeds, shipped split) and above A01-05's corrected fresh-data
  +0.010-0.014 (statistically convincing). For the cost at the validation threshold (the plain two-way decision) it
  is not shown: -11 cost units per test split with a dataset-level interval that includes zero (directionally
  suggestive). AUD-16's "not distinguishable from noise" is wrong for PR-AUC and right for cost.
- **Raising the patience alone buys as much as the search.** The default stops after 66-85 iterations with patience
  50 and the tuned model after 116-289; raising the default's patience to 200 (216-235 iterations) buys as much
  PR-AUC as the random search (+0.029 vs +0.028). The patience control suggests that much of what the search's
  parameters (learning rate 0.05, 15 leaves) buy is longer training under the same noisy stopping rule (A01-15: the
  stopping split holds ~27 frauds). With patience 200 in both, the tuned parameters still add +0.015
  (statistically convincing), about half the published gain. The two effects overlap rather than add: each alone
  gains about +0.028-0.029, and together they gain +0.045 over the default (means in section 4.1), less than the sum.
  So the published gain does not split into a patience part and a search part; the first version of this document
  called half of it early stopping, which was a loose decomposition (independent verification).
- **The patience-200 configuration ranks best on average, but its lead over the shipped one is not shown.**
  `hgb_tuned_patience200` has the highest mean PR-AUC (0.924) and the second-lowest mean cost (69, after XGBoost's
  66); its PR-AUC lead over the shipped model is convincing pooled but not over datasets ([-0.005, 0.038]), and its
  cost lead is not shown (-6 [-13, +0.2] pooled, [-25, +12] over datasets, cheaper in 7 of 12 cells; `summary.json`,
  family "tuning").

### 4.4 Model families (A18-06)

HGB minus each family, all 12 cells, pooled [over datasets]:

| Model | PR-AUC | Cost | Recall @ FPR 0.1% | Fit seconds (mean) |
|---|---|---|---|---|
| xgboost | -0.008 [-0.021, 0.004] [-0.026, 0.009] | +9 [1, 17] [-6, +24] | 0.000 [-0.010, 0.010] | 4.9 (HGB 17.6) |
| random_forest | +0.143 [0.119, 0.166] [0.069, 0.220] | -61 [-76, -48] [-98, -25] | +0.105 [0.081, 0.130] | 12 |
| logreg_log | +0.420 [0.387, 0.458] | -249 [-272, -225] | +0.475 | 2.4 |
| logreg_project | +0.560 [0.524, 0.597] | -296 [-326, -267] | +0.518 | 1.7 |
| tree_depth6_unweighted | +0.364 [0.330, 0.397] | -170 [-194, -147] | +0.327 | 1.9 |
| extra_trees | +0.712 [0.683, 0.739] | -388 [-421, -355] | +0.697 | 4.7 |

- **XGBoost** with `train.py`'s settings but early-stopped on 10% of its training rows is cheaper than the shipped
  HGB in 10 of 12 cells (by 2-35 cost units; per-cell interval excludes zero in 3) and dearer in 2 (d42_random +4,
  d2001_grouped +27). Pooled the HGB costs +9 [1, 17] more (Holm p = 0.026); over datasets [-6, +24]. Per design:
  random +13 [1, 26], temporal +13 [2, 25], grouped 0 [-16, +16]. Directionally suggestive that XGBoost is the
  better choice on this generator; PR-AUC and recall at FPR points are indistinguishable. Validation PR-AUC would
  pick XGBoost over the HGB in 9 of 12 cells (`summary.json` "selection"). The advantage is confined to the deployed
  10:1 ratio and below: XGBoost minus HGB cost is -2 [-5, +1] at 2:1, -9 [-18, -1] at 10:1, 0 [-13, +14] at 25:1 and
  +59 [-3, +123] at 100:1 (`summary.json` "cost_ratio_sensitivity").
- **Everything else is convincingly worse.** The random forest trails by 0.14 PR-AUC and 61 cost units in every
  cell. Linear models on these features are weak (the log-scaled one is better than `train.py`'s raw-scaled one by
  0.14 PR-AUC). Extra trees with the forest's settings collapse (PR-AUC 0.19): a plausible reason, not tested, is that
  random split points almost never isolate the exact-equality identities (a balance that did not move, books that
  balance to the cent) that carry this generator's signal. Class-weighted depth-limited trees learn nothing useful
  (depth 3: PR-AUC 0.03; depth 6: 0.20), unweighted ones somewhat (0.19, 0.54).
- **The project's own selection is sound among what it trains.** Among `train.py`'s three models here (logistic
  regression, random forest, HGB), validation PR-AUC and validation cost both choose the HGB in 12 of 12 cells and it
  is also the cheapest of the three on test in all 12. With XGBoost added, each criterion picks it in 9 of 12 cells.
  Across all 26 baselines they agree in 9 of 12 cells and never pick the shipped configuration: validation PR-AUC
  picks XGBoost 5 times, a patience-200 HGB 6 times and the HGB without absolute time once; validation cost picks
  the scorecard once. The cost-picked model's test cost minus the PR-AUC-picked one's: -2 [-7, +3] per cell.

### 4.5 Feature groups (A18-04, A18-05)

The shipped configuration with one group removed, all 12 cells (HGB minus ablation; positive PR-AUC = the group
helps):

| Removed | PR-AUC, pooled [over datasets] | Cost, pooled [over datasets] | Cells (PR-AUC better with the group) | PR-AUC by design: random / temporal / grouped (pooled) |
|---|---|---|---|---|
| history (6 `*_prior_*` counts, `destIsNew`) | +0.063 [0.047, 0.081] [0.035, 0.092] | -23 [-34, -12] [-34, -12] | 12 of 12 (per-cell interval excludes zero in 11) | +0.062 [0.038, 0.088] / +0.086 [0.052, 0.123] / +0.040 [0.018, 0.064] |
| balance errors (errorBalanceOrig/Dest, deltaOrig/Dest, origEmptiedOut) | +0.367 [0.333, 0.404] [0.258, 0.483] | -205 [-229, -182] [-272, -138] | 12 of 12 | +0.355 / +0.341 / +0.406 |
| absolute time (step, dayOfMonth) | +0.006 [-0.001, 0.012] [-0.002, 0.013] | +3 [-5, +10] [-10, +15] | 9 of 12 (none excludes zero) | +0.001 [-0.006, 0.009] / +0.015 [0.000, 0.030] / +0.001 [-0.006, 0.011] |

- **History features matter** (statistically convincing; A18-04). They help in all three designs: random +0.062
  [0.038, 0.088], temporal +0.086 [0.052, 0.123], grouped +0.040 [0.018, 0.064]. The grouped result matters most:
  there no test destination ever appears in training, so the gain cannot be memorised mule identities from the
  training split; it is what a destination's (or origin's) earlier activity says about the current transfer, which a
  feature store would know at decision time (the counts use strictly earlier steps only, A01-07, A01-14). The
  published single-split ablation (`models/ablation.json`, "drop history" -0.049) is in the same range.
- **Absolute time adds nothing measurable** (A18-05): removing it changes PR-AUC by +0.006 [-0.001, 0.012] and cost
  by +3 [-5, +10], and leaves recall at 1% FPR identical in every cell. On the temporal design, where every test step
  (633-743) lies beyond every training step (1-521), it does not hurt either: with it PR-AUC is higher by 0.015
  [0.000, 0.030] (4 of 4 datasets; over datasets [-0.006, 0.035]; cost +2 [-12, +15]), a small ranking help that is
  highly uncertain. This confirms AUD-07's E05 on 12 cells: dropping the features costs nothing measurable (and
  removes a latent train/serve skew).
- **Balance-error features** carry most of the signal (-0.367, per cell 0.23-0.54). The README's "-0.408" is the
  shipped split's value and sits inside that range; the methodology audit's A01-01 caveat (much of the signal comes
  from the destination's booked balance, not available at authorisation time) applies to every model here, rules
  included.

### 4.6 Split designs (A18-11)

Temporal and grouped cells minus the random cell of the same dataset (test sets differ, so paired by dataset only;
t-interval over 4 datasets): the HGB's PR-AUC +0.023 [-0.052, 0.098] (temporal) and +0.026 [-0.024, 0.077] (grouped);
cost per test fraud -0.25 [-1.31, 0.81] and -0.09 [-0.53, 0.34]. No model in the design table shows a split-design
effect in cost; one PR-AUC interval excludes zero (the scorecard on the temporal design, -0.063 [-0.116, -0.010]) among
56 intervals, fewer than the ~3 that chance alone would give. On this generator neither the destination overlap of
the random split nor the interleaving of time inflates the HGB's numbers, confirming A01-03 and A01-09 with four
datasets instead of one.
(AUD-08's concern stays valid for real data, where mule reuse is a property of the world and not of a generator.)

### 4.7 Does a trust conclusion depend on the model family? (A18-09)

Recall under each attack of `adversarial.py`, every model at its own validation cost threshold, 676 attacked frauds
pooled over the 12 cells (the shipped split alone reproduces `models/robustness.json` for the HGB):

| Model | clean | partial_drain | consistent_dest | small_amounts | split_transaction | combined |
|---|---|---|---|---|---|---|
| hgb_tuned | 0.93 | 0.88 | 0.83 | **0.27** | 0.74 | 0.56 |
| hgb_default | 0.91 | 0.83 | 0.79 | 0.26 | 0.73 | 0.49 |
| xgboost | 0.94 | 0.88 | 0.83 | 0.33 | 0.77 | 0.55 |
| random_forest | 0.85 | 0.80 | 0.67 | 0.18 | 0.55 | 0.55 |
| rule_scorecard | 0.91 | 0.79 | 0.71 | 0.24 | 0.75 | 0.26 |
| logreg_log | 0.64 | 0.66 | 0.47 | 0.20 | 0.22 | 0.52 |
| logreg_project | 0.46 | 0.36 | 0.46 | 0.26 | 0.29 | 0.35 |
| tree_depth6_unweighted | 0.64 | 0.57 | 0.50 | 0.22 | 0.50 | 0.40 |
| hgb_tuned_no_history | 0.90 | 0.79 | 0.73 | 0.25 | 0.71 | 0.32 |
| heuristic_3rule (= cost_rule) | 0.81 | 0.81 | **0** | 0.27 | 0.66 | **0** |
| rule_dest_unchanged | 0.67 | 0.67 | **0** | **0.67** | 0.67 | **0** |

- **`small_amounts` is not a property of the HGB.** Every learned model loses most of what it catches: the change
  in recall per cell is -0.66 [-0.70, -0.62] for the HGB, -0.61 for XGBoost, -0.66 for the random forest, -0.66 for
  the scorecard, -0.44 and -0.20 for the two logistic regressions (relative losses 44-91% across the nine learned
  models in the table and extra trees; the random forest's and the scorecard's loss equals the HGB's to within
  0.01). Against the HGB on the same frauds the random forest catches fewer (5 vs 65 discordant, exact McNemar
  p = 2e-14), XGBoost more (43 vs 8, p = 7e-7).
  The conclusion "capping the amount evades the model" therefore transfers across families (statistically
  convincing). Even the 3-rule heuristic loses 0.54 because one of its flags is "at least half the balance".
- **What decides it is the signal, not the family.** The single rule "TRANSFER/CASH_OUT and the destination's
  balance did not move" ignores the amount, so it keeps its clean recall (0.67) and catches 325 attacked frauds the
  HGB misses against 54 the other way (p = 3e-48). DR-05 showed this for the booster against the zero-false-positive
  identity; it holds for every learned model here, including a logistic regression on 0/1 flags that *has* the
  destination flag among its inputs. A plausible mechanism, not tested: every training fraud sends at least half of
  the origin's balance (`synth.py:152`), so every model learns the drained share as a fraud signal, and a capped
  transfer from a large balance breaks it even when the destination's books are a fraud signature.
- **The robustness ranking reverses with the threat model.** Under `consistent_dest` and `combined` (the attacker
  makes the destination's books balance) every rule that reads the destination falls to 0, while the learned models
  keep 0.46-0.83 under `consistent_dest` and 0.26-0.56 under `combined` (extra trees 0.28 and 0.07); the HGB keeps
  0.83 and 0.56. AUD-15 and the red-team audit note that a real sender cannot book the destination's balance, so
  `consistent_dest` is an upper bound; under the three realistic attacks the rules hold up at least as well as the
  HGB in relative terms (the 3-rule loses nothing under `partial_drain`, the HGB 0.06).
- **The no-history HGB** loses more under `combined` (0.32 vs 0.56, 18 vs 178 discordant): the history features are
  what keep the HGB working once the destination's books are made consistent.

Caveat: the 676 attacked frauds are not quite independent (section 2); the attacks are the project's legacy ones,
not the red-team audit's adaptive attacker.

### 4.8 XGBoost: not trainable here, and it would change the shipped model where it is (A18-07, confirms REP-01)

`import xgboost` fails in the shared virtualenv (`XGBoostError: ... Library not loaded: @rpath/libomp.dylib`), so
`train.HAS_XGB` is False (`train.py:23-28`) and no artifact of this project was ever produced with it; the README says
so (`README.md:84`). Loaded with scikit-learn's bundled libomp (section 2), it trains in seconds.
`scripts/sprint/a18-baselines/xgboost_selection.py` runs `train.build_models` and `train.fit` exactly as `fraud-train`
would with the library present, on the shipped split (`experiments/results/a18-baselines/xgboost_selection.json`):

| Model (train.py configuration) | Validation PR-AUC (what `train.py:157` ranks) | Test PR-AUC | Test cost at the validation threshold | Recall | Precision |
|---|---|---|---|---|---|
| hist_gradient_boosting (+ tuned_params.json) | 0.8859 | 0.8887 | 89 | 0.914 | 0.576 |
| xgboost (early-stopped on the validation split, `train.py:88`) | **0.9100** | 0.8842 | 93 | 0.914 | 0.552 |

The reproducibility audit found the same flip independently (REP-01: identical scores, threshold 0.0702), and the
independent verification of this document reran the script and got a byte-identical result. A01-12 predicted a
mechanism: XGBoost early-stops on the split that then ranks it (`best_iteration` 199 of 1,000 here), which would
inflate its validation score. The numbers are consistent with that (validation lead +0.024, test -0.005, cost +4) but
do not measure it: on one split with 58 test frauds a validation-to-test drop of 0.026 and a cost gap of 4 are
within noise, so the mechanism is plausible, not shown. Nor is shipping XGBoost shown to be harmful. Section 4.4
suggests that, early-stopped on its own training rows instead, XGBoost is at least as good as the HGB across 12 cells
(directionally suggestive), and validation cost picks XGBoost here too (56 vs 66, `xgboost_selection.json`), so
selecting on validation cost as well as PR-AUC would not change this selection. The fix for REP-01 is therefore not
"keep XGBoost out" but "give it an honest early-stopping split and record which candidates could load". Strength: the
flip itself is a deterministic single run (certain for this split and this OpenMP stand-in); its consequence for
test performance is not distinguishable from zero.

### 4.9 experiments.py could not reweight a Pipeline (A18-08, fixed)

`experiments._configured` switched class weighting by looking for a top-level `class_weight` parameter, which a
scikit-learn Pipeline exposes only as `<step>__class_weight`; `train.py`'s logistic regression is
`StandardScaler -> LogisticRegression`. So for that model the weighting study's "none" row silently kept balanced
weights, and `_fit` passed an unprefixed `sample_weight`, which `Pipeline.fit` rejects, so the "cost" row crashed
(`ValueError: Pipeline.fit does not accept the sample_weight parameter`). A model without any `class_weight`
parameter was reported under "none" and "balanced" with its own fixed weighting. Latent for the shipped run (the best
model is the HGB); live for `fraud-experiments --model models/logistic_regression.joblib` or whenever a pipeline wins
the selection. Fix (`experiments.py:28-61`): weighting and sample weights go to the pipeline's final step; in the
weighting study a model whose weighting cannot be set raises instead of being mislabeled, while the learning curve,
which compares training sizes and not weightings, keeps such a model's own weighting. Regression tests (the first
three tests of the `experiments.py` section of `tests/test_sprint_baselines.py`) pass on the fixed module and fail
on the unfixed one (run against `worktree-sprint`'s `experiments.py` with the same test bodies: the "none" test fails
its assertion that the pipeline's `logisticregression__class_weight` is None, the "cost" test raises `ValueError:
Pipeline.fit does not accept the sample_weight parameter`, and the third fails with "DID NOT RAISE ValueError"; the
independent verification repeated this check). The shipped `experiments.json` is unaffected (its model is the HGB).

**Correction after the independent verification.** The first version of the fix (5ebeed9) raised the `ValueError`
in the learning curve too, so a model without `class_weight` whose learning curve had been valid before the fix
stopped getting one; the verifier called this a behaviour change beyond the Pipeline bug. The error is now confined
to the weighting study (`learning_curve` calls `_configured(..., strict=False)`), and a fourth regression test,
`test_learning_curve_still_runs_for_a_model_without_class_weight`, fails on 5ebeed9's module (`ValueError` from the
learning curve) and passes now. What each version of the module does with three served models, on the tests' small
synthetic draw (`scripts/sprint/a18-baselines/experiments_xgb_check.py` -> `experiments_xgb_check.json`):

| Served model | Unfixed (0adb38d) | First fix (5ebeed9) | Corrected |
|---|---|---|---|
| `train.py`'s logistic regression (a Pipeline) | weighting study crashes at the "cost" row (`Pipeline.fit does not accept the sample_weight parameter`); learning curve runs | both run | both run |
| GaussianNB (no `class_weight`, no early stopping) | both run; "none" and "balanced" are the same fit under two labels | both raise `ValueError` (no `class_weight`) | weighting study raises; learning curve runs |
| `train.py`'s XGBoost (`early_stopping_rounds=50`; the A18-07 scenario) | both crash in XGBoost's early stopping (`Must have at least 1 validation dataset for early stopping`) | both raise `ValueError` (no `class_weight`) | weighting study raises (no `class_weight`); learning curve crashes in early stopping, as before the fix |

`fraud-experiments` runs the weighting study first, so for any served model without `class_weight` it now exits 1
with a `ValueError` that names the problem. For XGBoost, the scenario of A18-07, that is not a new failure: the
command exited 1 before the fix as well, inside XGBoost's early stopping, because `_fit` refits the model without a
validation set (REP-01 found the same error running the whole quick start with xgboost loadable). The verifier's
remark that the command ran before the fix therefore holds for a model like GaussianNB, not for `train.py`'s XGBoost.
Making `fraud-experiments` run with XGBoost needs an early-stopping split in `_fit`; that belongs with REP-01 and is
not attempted here. Also not fixed here, because it is already routed: the weighting study still names its "lowest
cost" row by test cost (A01-10, AUD-35; a strict xfail in `tests/test_sprint_methodology.py` pins it).

### 4.10 POST HOC: how much does the scorecard owe to the generator? (A18-13)

`scorecard_sensitivity.py` refits the scorecard on every cell with one change at a time (same splits, thresholds on
validation, paired with the stored HGB scores on the same bootstrap rows; the unchanged refit reproduces
`run_cell.py`'s scorecard exactly in all 12 cells). Variant minus HGB, all 12 cells:

| Variant | PR-AUC | Cost, pooled | Cost, over datasets | Cells where the HGB is cheaper | Recall @ FPR 1% |
|---|---|---|---|---|---|
| registry scorecard (13 flags) | -0.241 [-0.272, -0.210] | +27 [14, 40] | [-4, 58] | 10 | -0.002 [-0.012, 0.008] |
| without `half_or_more` | -0.274 [-0.306, -0.242] | +50 [35, 64] | [31, 68] | 11 | -0.018 [-0.032, -0.005] |
| `half_or_more` cut at 0.25 / 0.75 / 0.9 of the balance | -0.256 / -0.264 / -0.271 | +42 / +38 / +51 | [36, 49] / [14, 60] / [29, 73] | 12 / 12 / 11 | -0.004 / -0.012 / -0.013 |
| without the three round-number amount cuts | -0.305 [-0.338, -0.273] | +16 [4, 27] | [1, 31] | 10 | -0.021 [-0.037, -0.007] |
| without the destination-ledger flags | -0.787 [-0.809, -0.764] | +407 [373, 441] | [351, 462] | 12 | -0.489 [-0.527, -0.450] |
| POST HOC: plus `dest_funded` and the R_dest identity flag | -0.056 [-0.075, -0.037] | +12 [0, 23] | [6, 18] | 8 | -0.001 [-0.011, 0.009] |
| POST HOC: R_dest alone | -0.330 [-0.366, -0.295] | +162 [137, 189] | [124, 201] | 12 | -0.408 [-0.446, -0.371] |
| POST HOC: ladder (R_dest 1, the three-flag rule 0.5) | -0.219 [-0.249, -0.189] | +82 [63, 100] | [66, 99] | 12 | -0.177 [-0.207, -0.148] |

The fresh draws alone give the same picture (`scorecard_sensitivity.json`, "fresh_draws_only"): registry scorecard
+36 [21, 52], the other cuts +40 to +53, plus the identity flags +13 [-1, 27] (over the three datasets [2, 24]).

- **A constant that matches the generator.** `half_or_more` cuts at 0.5 of the balance, exactly the lower end of the
  generator's partial-drain range (`synth.py:152`, U(0.5, 0.95)). Of the four cuts tried, 0.5 is the best; at 0.25,
  0.75 or 0.9 the scorecard costs 38-51 units more than the HGB instead of 27, and without the flag 50, with every
  dataset-level interval above zero. "At least half" is a natural choice for someone who never read the generator,
  but on data where the drained share is not sharply bounded at one half this flag would lose part of its value. So
  part of how close the scorecard comes to the HGB at the deployed point (A18-01) is the generator's doing
  (directionally suggestive: these are post hoc refits, and the cuts were not compared with one another directly).
- **The destination-ledger flags are the scorecard.** Without them it is close to useless (+407). Almost every rule
  result in this document rests on one fact of this generator: 80% of frauds leave the destination's balance unchanged.
- **Ranking and cost disagree again.** Without the three round-number amount cuts (>= 1k, 10k, 100k) the scorecard
  ranks worse (PR-AUC -0.305 instead of -0.241) but costs less (+16 instead of +27).
- **Post hoc: the identity flags close most of the gap.** With `dest_funded` and the identity (a funded destination
  whose balance did not move) as two more 0/1 inputs, the scorecard can rank the zero-false-positive identity rows
  first, which is exactly where it lagged (section 4.2): PR-AUC within 0.056 [0.037, 0.075] of the HGB and cost
  within 12 [0, 23] (HGB cheaper in 8 of 12 cells; over datasets [6, 18]). On the fresh draws, where the identity is an
  out-of-sample rule, +13 [-1, 27] pooled and [2, 24] over datasets. A 15-flag logistic regression with no
  continuous input, no history and no tuning therefore comes within about 16% of the shipped model's cost on this
  generator, but the identity was found by looking at the shipped file (DR-01), so this is directionally suggestive
  only.

## 5. Claims invalidated or weakened

| Claim (where) | What the evidence says | Strength |
|---|---|---|
| AUD-16: "tuning gain is not distinguishable from noise" | Wrong for PR-AUC (+0.028 [0.016, 0.041], 11/12 cells, also over datasets); right for the deployed cost (-11, dataset-level interval includes 0); raising the early-stopping patience alone gains as much PR-AUC (+0.029), and the two effects overlap rather than add | convincing (PR-AUC); suggestive (cost) |
| README:97: "Hyperparameters come from a seeded random search on the validation split" (implicitly: the tuned model is the better configuration) | Patience 200 alone matches the search; patience 200 plus the search beats the shipped configuration in PR-AUC pooled (+0.016 [0.009, 0.025]) but not over datasets ([-0.005, 0.038]), and in cost not at all (-6 [-13, +0.2] pooled, [-25, +12] over datasets) | suggestive (PR-AUC); not shown (cost) |
| README:94: "`hist_gradient_boosting` wins on validation PR-AUC" read as "the HGB is the best model family" | True among the three models `train.py` trains here (12/12 cells); XGBoost early-stopped honestly is cheaper in 10/12 cells | suggestive |
| README:94: test "PR-AUC 0.8887" read as the value the system adds | On the same split a 13-flag scorecard has PR-AUC 0.635, and in cost the two cannot be told apart (81 vs 89; scorecard minus HGB -8 [-53, +31], p = 0.76, per-cell paired interval). Over 12 cells the HGB is cheaper in 10 (-27 [-40, -13] pooled, [-58, +4] over datasets; on the fresh draws -36 [-52, -21]), and recall at 1% FPR is equal (+0.002 [-0.008, 0.012]): the complexity buys top-of-queue precision more than it changes the decision | convincing (ranking gap; cost gap on the fresh draws); suggestive (cost gap over four datasets); none (cost on the shipped split alone) |
| README:100: "`small_amounts` cuts recall from 91% to 22%" read as a weakness of this model | A property of every learned family tested (HGB, XGBoost, forest, scorecard, logistic regressions, trees) and not of a destination-books rule | convincing |
| POST HOC. DR-02 (data-realism audit): the booster "cannot be told apart" from the bookkeeping rule H1 (47 vs 53 of 58 frauds, p = 0.11) | At H1's alert budget over 676 frauds: 633 vs 546 (103 vs 16 discordant, p = 1e-16, test alerts 1,133 vs 1,138), HGB ahead in 12 of 12 cells; a sample-size effect, as the data-realism audit's verifier (1,170 fresh frauds) already found | convincing |
| `train.py:157` selects on validation PR-AUC (implicitly: the PR-AUC ranking is the decision ranking) | Validation PR-AUC and validation cost pick different models in 3 of 12 cells over all baselines; higher test PR-AUC came with higher test cost in 14% of model pairs; the scorecard trails by 0.24 PR-AUC in every cell, yet cannot be told apart from the HGB in cost on the shipped file (scorecard minus HGB -8 [-53, +31], +10 [-1, +21], -2 [-36, +31] by design) and costs 36 [21, 52] more on the fresh draws | suggestive |

## 6. Claims that survived

- The HGB beats every folklore rule, the cost-aware rule search and every non-boosting family except the scorecard
  in PR-AUC, cost and recall at cost in 12 of 12 cells, and is better or tied at both FPR points in every cell
  (convincing; on this generator).
- "Balance-error features are the most load-bearing group" (README): -0.367 [-0.404, -0.333] on 12 cells; the
  published -0.408 is one of them. All 12 cells use the generator's default bookkeeping: on the bookkeeping-consistent
  variant the group costs nothing detectable (three seeds: -0.016 / +0.029 / -0.017, every interval containing zero;
  account history becomes the top group, DR-16 in `docs/data_realism_audit.md`), and on the open PaySim copy (itself
  synthetic) removing it changes PR-AUC by -0.002 [-0.006, 0.000] (A16-04 in `docs/dataset_research.md`).
- Account history helps (README states only that it is leakage-safe; the ablation's -0.049 is one split): +0.063
  [0.047, 0.081], 12 of 12 cells, all designs.
- AUD-07's "removing step and dayOfMonth costs nothing": confirmed on 12 cells, including the temporal design.
- A01-03 and A01-09 (the random split's mule overlap and its interleaving in time do not inflate performance on
  this generator): confirmed on four datasets.
- The shipped model reproduces exactly from the processed files and the tuned parameters.

## 7. Open uncertainties

- **Synthetic data.** Every comparison is on one generator that writes the folklore red flags into its frauds
  (AUD-20). The scorecard and the identity rules are strong *because* the generator is rule-shaped. How the HGB's
  margin over rules would change on real data is not measured here: nothing was run on real data, and the one
  related result does not suggest that rules are weaker elsewhere. On the open PaySim release (itself synthetic) the
  dataset specialist found `amount == oldbalanceOrg` alone at precision 1.0 / recall 0.978 among TRANSFER and
  CASH_OUT rows (`docs/dataset_provenance.md`), so "rules are strong" may hold there too, for a different rule. (The
  first version of this document said the margin "would be expected to grow" on real data; no evidence here
  supports that.)
- **Four datasets.** The dataset-level intervals have 3 degrees of freedom; cost gaps of 10-30 units per test split
  cannot be established or excluded with them. The pooled bootstrap is narrower but does not cover training-seed
  variance (A01-15, STAT-03), which is large for the HGB (seed-to-seed PR-AUC SD ~0.015).
- **One model seed per dataset.** Each cell trains every model once; the patience and tuning effects are averages
  over 12 training runs, not over many seeds per cell.
- **The scorecard's flags were written by someone who knew PaySim folklore and this generator**, and one of its
  constants matches the generator (`half_or_more` cuts at the 0.5 lower end of the partial-drain range). Section
  4.10 measures how much that matters; a rule writer without that knowledge might have done worse.
- **Cost model.** All costs use `10*FN + FP` per transaction (no review cost, no amount weighting); the cost-ratio
  sweep covers 2:1-100:1 for six models only.
- **Attacks.** The legacy `adversarial.py` attacks, applied once per cell; the adaptive red-team attacker was not run
  against the baselines.
- **Post hoc material** (sections 4.2b and 4.10) was added after the cells were seen and is labelled; its strength
  labels are lower than its intervals suggest.

## 8. Recommendations and methodology proposals

1. **Report the decision, not only the ranking** (A18-01). Next to test PR-AUC, publish cost at the validation
   threshold and recall at a fixed alert budget, each against the scorecard baseline, as a paired comparison over
   several draws (or training seeds) with intervals, not as one split's point values. On this study's evidence that
   headline reads: "the HGB is cheaper than a 13-flag scorecard in 10 of 12 cells (-27 [-40, -13] pooled, [-58, +4]
   over four datasets) and catches the same share of frauds at a 1% false-positive budget". One split cannot carry
   the comparison: on the shipped split the cost difference is -8 [-53, +31].
2. **Keep the scorecard as a standing baseline, not as an attack-robust fallback.** `fraud_detection.baselines`
   builds it in a line; it needs no tuning and explains itself, which makes it a useful shadow model and a
   degradation path when the booster is unavailable. Under attack it degrades like the learned models, and worse
   under `combined` (A18-09): `small_amounts` takes it to 0.24 (HGB 0.27), `consistent_dest` to 0.71 (HGB 0.83) and
   `combined` to 0.26 (HGB 0.56). Only the rules that read the destination's books degrade differently: the
   destination-unchanged rule and the R_dest identity keep their clean recall under `partial_drain`, `small_amounts`
   and `split_transaction` (0.67 and 0.58; the HGB keeps 0.27 under `small_amounts`) and lose all of it under
   `consistent_dest` and `combined` (sections 4.7 and 4.2b), which is why recommendation 6 proposes a rule-OR-model
   combination.
3. **Fix early stopping before tuning more** (A18-03, A01-15). Use a larger, stratified early-stopping hold-out or
   patience 200, then re-run the search with several seeds per trial; expect about +0.015 PR-AUC from the search
   itself (section 4.3), not the +0.073 it reports on validation (A01-05).
4. **Give XGBoost an honest early-stopping split instead of excluding it** (A18-06, A18-07, REP-01): early-stop on a
   slice of the training rows, record which candidates could load, and select on validation cost as well as PR-AUC.
   Selecting on cost would not by itself change the shipped split's choice (validation cost also picks XGBoost, 56 vs
   66); an honest stopping split is what would remove the selection bias A01-12 predicts (plausible, not measured
   here, section 4.8).
5. **Drop `step` and `dayOfMonth`** (AUD-07, A18-05): no measurable cost on 12 cells.
6. **Evaluate evasion per signal, not per model** (A18-09): a robustness claim should say which inputs the attack
   changes and which detector still reads an unchanged signal; the destination-books rule and the booster fail on
   disjoint attacks, so a combination (rule OR model) is the obvious experiment to run next.
7. **`evaluate.tune_threshold` should consider flagging nothing** (A18-10), so a degenerate score cannot be forced to
   flag every row (owner of `evaluate.py`).

## 9. Reproduction

From the worktree root, with the baseline artifacts in `data/` and `models/` (`setup_worktree.sh` copies them), Python
only through the sprint wrapper (`PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`):

```bash
bash scripts/sprint/a18-baselines/run_all.sh                 # 12 cells, one process each (2-7 min per cell here)
$PY scripts/sprint/a18-baselines/run_cell.py --dataset 42 --split random   # one cell; --models to subset
$PY scripts/sprint/a18-baselines/held.py bash scripts/sprint/a18-baselines/finish.sh
#   = summarise.py (-> summary.json), scorecard_sensitivity.py (-> scorecard_sensitivity.json),
#     rules_addendum.py (-> rules_addendum.json), tables.py (-> tables.md, the tables of sections 4.1-4.7 and 4.10)
$PY scripts/sprint/a18-baselines/compare_cells.py --a <old cells dir> --b experiments/results/a18-baselines/cells
$PY scripts/sprint/a18-baselines/xgboost_selection.py        # -> xgboost_selection.json (section 4.8)
$PY scripts/sprint/a18-baselines/experiments_xgb_check.py    # -> experiments_xgb_check.json (section 4.9; seconds)
$PY scripts/sprint/a18-baselines/record_results.py           # registry entries (after committing the code)
$PY -m pytest -q tests/test_sprint_baselines.py
```

`run_cell.py` writes `experiments/results/a18-baselines/cells/<cell>.json` (metrics, per-cell intervals, attack
recalls) and, in the scratch directory named by `A18_SCRATCH` (default `runs/a18-baselines-scratch/`, gitignored),
`<cell>.npz` with every validation and test score, the bootstrap draws and the per-fraud attack outcomes, plus
`<cell>.thresholds.json`. `summarise.py`, `scorecard_sensitivity.py` and `rules_addendum.py` need those files;
rerunning a cell regenerates them deterministically (fixed data, split, model and bootstrap seeds). The fresh draws
are regenerated from `synth.generate(300_000, 0.0013, seed)`. Timings on this shared machine: cells 104-417 s each,
`summarise.py` 9 min, `scorecard_sensitivity.py` 5.5 min, `rules_addendum.py` 2.6 min (`finish.sh` 26 min in all,
peak resident memory 0.6 GB).

## 10. Independent verification

A verifier tried to reproduce and refute the findings at `5ebeed9`. It found the full suite passing (696 passed, 4
skipped, 42 xfailed), ruff clean on `src`, `tests` and `scripts/sprint/a18-baselines/`, all changed paths inside this
study's own files, and a clean merge into `worktree-sprint`. Its recommendation: **merge with fixes**. The numbers
reproduce; several statements were stronger than the evidence.

| Verdict | Findings | The verifier's evidence, in brief |
|---|---|---|
| Confirmed | A18-02, A18-03, A18-04, A18-06, A18-07, A18-08, A18-09, A18-10, A18-13 | Recomputed from the committed cells and json files (for example HGB - `heuristic_3rule` cost -82.4, over datasets [-98.7, -66.1]; tuned - default PR-AUC +0.0283 [0.014, 0.042]; every A18-09 and A18-13 number); `xgboost_selection.py` rerun byte for byte; the three `experiments.py` regression tests fail on the unfixed module and pass on the fix |
| Partially confirmed | A18-01, A18-12 | The numbers reproduce (its own 13-flag scorecard on the shipped split: PR-AUC 0.635, cost 81 against the HGB's 89). But the shipped-file comparison is a non-result read as parity (-8 [-53, +31], p = 0.76), and R_dest's test alerts are not matched (391 against the HGB's 374) |
| Refuted | none | |
| Not checked | A18-05, A18-11 | |

What this version changed in response (each item is a required fix or an overstatement in the verdict):

- **A18-01**: the title, summary item 1, the findings table, section 4.2, section 5 and recommendation 1 lead with the
  four-dataset result (HGB cheaper in 10 of 12 cells, -27 [-40, -13] pooled, [-58, +4] over datasets, the interval
  reaching zero because of dataset 42) and give the shipped file's per-cell intervals; "costs no more than" became
  "cannot be told apart"; severity MEDIUM to LOW. Recommendation 1 now proposes the multi-draw paired comparison.
- **Recommendation 2** no longer calls the scorecard an attack-robust fallback; the claim stays for the
  destination-books rule and the R_dest identity only.
- **A18-03**: summary item 2 carries section 4.3's caveat (the patience-200 model's lead over the shipped one is not
  shown over datasets: PR-AUC [-0.005, 0.038], cost [-25, +12]; XGBoost has the lower mean cost) and "half of it is
  early stopping" is withdrawn (patience alone gains the whole published gain; the effects overlap).
- **A18-07**: the inflation mechanism is marked plausible, not measured; shipping XGBoost is not shown to be harmful;
  selecting on validation cost would not change this pick (56 vs 66).
- **A18-12**: the summary, the table row and section 4.2b state the test alert mismatch (391 against 374) and the
  double counting, and call the R_dest part weak.
- **Section 7**: the unsupported expectation that the HGB's margin would grow on real data is removed.
- **`experiments.py`**: the new `ValueError` is confined to the weighting study, so the learning curve runs again for
  a model without `class_weight`; a fourth regression test fails on `5ebeed9`'s module (section 4.9).

One point where the evidence differs from the verdict: the verdict says that before the fix `fraud-experiments` ran
when XGBoost was the served model. For `train.py`'s XGBoost it did not: both studies crashed in XGBoost's early
stopping (`experiments_xgb_check.json`; REP-01 found the same error). The remark holds for a model without
`class_weight` that does not early-stop, such as GaussianNB, and that is the case the narrowed fix restores. One
code-review note applied in the text only: two scorecard flags, `origin_error` and `origin_consistent`, are exact
complements. That is now stated in sections 2 and 4.1. The scorecard itself is left unchanged, because changing it
would change every scorecard number in this document.

After merging `worktree-sprint` (at `489e6bc`), no module this study's numbers depend on changed: `synth.generate`,
`sequence`, `features`, `data`, `train`, `evaluate` and `stats` are untouched, and `adversarial.py` changed only in a
docstring. So no number above moved. Full suite on this corrected version after the merge: 728 passed, 4 skipped, 42
xfailed (no strict expected failure passes; A18-10's still fails as intended); ruff clean on `src`, `tests` and
`scripts/sprint/a18-baselines/`.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this study or its correction pass. No number was recomputed.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| POSITIONING-05 | Summary, item 1 | "the deployed operating point" defined where it is first used: "(the validation cost threshold, a plain two-way decision; not the three-way deployed decision, section 4.2)" | `experiments/results/orchestrator/digests/a18-baselines.json` (its wording rule: A18's "deployed operating point" and "deployed objective" mean the plain validation cost threshold, and next to the defenses and operations audits, whose deployed decision is calibration + review band + OOD, the text should say "at the validation cost threshold"); `docs/defense_effectiveness_audit.md` (DEPLOYED costs +104 [+72, +132] more than the two-way system B at c_r = 0.25); `docs/project_positioning.md` quotes this item and the A18-01 row (its POSITIONING-03 correction) |
| POSITIONING-05 | Findings, A18-01 | The same definition added after "At the deployed operating point" | as for summary item 1 |
| POSITIONING-05 | Section 4.2, third reading of the scorecard comparison | "The deployed objective" is defined as the plain two-way decision at the validation threshold, not the three-way rule that the README and the defense audit call the deployed decision | `docs/defense_effectiveness_audit.md` (system B: the raw score at the validation threshold, two-way; DEPLOYED: `predict.score`, isotonic calibration + review band + OOD override, which costs +104 [+72, +132] more than B at c_r = 0.25); README.md's opening (the three-way decision blocks 12 of 58 test frauds) and its note on the generated summary ("the deployed three-way decision described at the top") |
| POSITIONING-05 | Section 4.3, first bullet | "For the deployed decision it is not shown" became "For the cost at the validation threshold (the plain two-way decision) it is not shown" | as above |
| POSITIONING-M2 | Section 6, balance-error bullet | The interval printed beside -0.367 had the opposite sign; [0.333, 0.404] became [-0.404, -0.333] | `experiments/results/a18-baselines/summary.json`, `comparisons.all.features.pr_auc`, hgb_tuned minus hgb_tuned_no_balance_errors: pooled 0.3673 [0.3326, 0.4037]; the same numbers as full minus ablated in section 4.5's table (+0.367 [0.333, 0.404]) and as a fall of 0.367 in summary item 3 |
| POSITIONING-11 | Section 6, balance-error bullet | Scope added: all 12 cells use the generator's default bookkeeping; on the bookkeeping-consistent variant the group costs nothing detectable, and on the open PaySim copy 0.002 [0.000, 0.006] PR-AUC | `docs/data_realism_audit.md`, DR-16 (consistent variant, three seeds: -0.016 / +0.029 / -0.017, every interval containing zero; the history group on top at every seed); `docs/dataset_research.md`, A16-04 (PaySim -0.002 [-0.006, 0.000], which its section 9, "Claims invalidated", states as a cost of 0.002 [0.000, 0.006]; its verification reproduced the seed-0 ablation) |
