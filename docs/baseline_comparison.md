# Baseline comparison (sprint A18): does the complexity add value over simple models?

_Branch `sprint/a18-baselines-r4`, 2026-12-15 (cells computed 2026-11-28, recomputed after merging `worktree-sprint`;
all twelve reproduce the first run to 2.2e-16, `experiments/results/a18-baselines/rerun_check.json`). **Every number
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

The question was whether the shipped system's complexity (a tuned HistGradientBoosting on 28 engineered features,
account history included; "the HGB" below) buys anything over simple models. I trained 26 registered baselines on 12
cells (4 datasets x 3 split designs: the project's random split, train-early/test-late, and a split in which every
destination account lives in one split only), chose every operating point on validation, scored each test split once
and compared every model with the HGB on the same resampled test rows. 676 test frauds in total, 40-75 per cell.

1. **Against the folklore rules the HGB wins by a statistically convincing margin; against the best simple model
   the margin at the deployed operating point is small.** Over 12 cells the HGB's test PR-AUC is 0.907 against 0.392
   for the best 2-3 rule heuristic (`heuristic_3rule`) and its cost at the validation threshold (`10*FN + FP` per
   ~45,000 test rows) is 75 against 158: -82 [-101, -65], every cell, every interval. But a points scorecard (a
   logistic regression on 13 hand-written 0/1 red flags: no continuous input, no history, no tuning, fitted in 0.4 s)
   costs 102: the HGB is cheaper by 27 [13, 40] pooled (10 of 12 cells), an interval that includes zero once the
   variation between datasets is counted ([-58, +4] over the four datasets). At a 1% false-positive budget the
   scorecard catches as many frauds as the HGB (0.983 vs 0.985, difference +0.002 [-0.008, 0.012]), and on the
   project's own split it is the cheaper of the two (81 vs 89). What the complexity buys is ranking at the top of the
   queue: precision of the first 25 alerts 0.98 against 0.71, PR-AUC +0.24 [0.21, 0.27] in every cell. PR-AUC, the
   metric `train.py:157` selects by, therefore overstates how much the complexity changes the decision (A18-01).
   POSTHOC_SUMMARY
2. **Tuning (AUD-16): real in PR-AUC, not shown in cost, and half of it is early stopping.** Tuned minus default:
   PR-AUC +0.028 [0.016, 0.041] (11 of 12 cells; dataset-level [0.014, 0.042]); cost -11 [-21, -0.5] pooled but
   [-24, +2] over datasets (Holm p = 0.15). Raising only the default's early-stopping patience from 50 to 200 gains
   +0.029 [0.020, 0.038] on its own; with patience 200 in both, the tuned parameters add +0.015 [0.007, 0.024]. The
   best configuration in the registry is the tuned one with patience 200 (PR-AUC 0.924, cost 69), not the shipped one
   (A18-03; refines AUD-16, A01-05 and A01-15).
3. **History features matter; absolute time does not.** Without the six account-history counts and `destIsNew`
   the HGB loses 0.063 [0.047, 0.081] PR-AUC and costs 23 [12, 34] more, in all 12 cells and on every design,
   including the destination-grouped split where no test destination was seen in training (-0.040 [0.018, 0.064]).
   Dropping `step` and `dayOfMonth` changes nothing measurable (+0.006 [-0.001, 0.012]; cost +3 [-5, +10]) (A18-04,
   A18-05). Without the balance-error features PR-AUC falls by 0.367 [0.333, 0.404] (per cell 0.23-0.54; the README's
   0.408 is the shipped split's).
4. **The `small_amounts` evasion result does not depend on the model family; it depends on which signal the
   decision reads.** Every learned model loses most of its recall: HGB 0.93 -> 0.27, XGBoost 0.94 -> 0.33, random
   forest 0.85 -> 0.19, the 13-flag scorecard 0.91 -> 0.24, the log-scaled logistic regression 0.64 -> 0.20 (676
   attacked frauds pooled over 12 cells; relative losses 44-91% across nine learned models). The one-line rule
   "TRANSFER/CASH_OUT and the destination's balance did not move" loses nothing (0.67 -> 0.67; 325 frauds only it
   catches against 54 only the HGB catches), but it costs seven times as much on clean data. Under `consistent_dest`
   and `combined` the order reverses: every rule that reads the destination's books falls to 0 while the learned
   models keep 0.47-0.83. So "rules are more robust" and "models are more robust" are both true, each under one threat
   model (A18-09; extends DR-05 from the booster to every family).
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
   XGBoost loadable, `fraud-train` would ship XGBoost instead (A18-07, confirms REP-01).
7. **One bug fixed in `experiments.py`** (A18-08): the weighting study could not reweight a scikit-learn Pipeline,
   so `train.py`'s logistic regression was reported as "none" while keeping balanced weights, and its "cost" row
   crashed. Fixed, with three regression tests that fail on the unfixed module. One latent issue outside my files is
   pinned as a strict expected failure (A18-10: `evaluate.tune_threshold` cannot choose to flag nothing).

Strength: findings 1 (against the folklore rules), 3 and 4 are statistically convincing on this generator; the
scorecard's cost gap, the XGBoost result and the cost side of tuning are directionally suggestive; nothing here is
about real fraud.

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
| scorecard | `rule_scorecard` | logistic regression (balanced, C=1) on the 13 0/1 red flags of `baselines.PREDICATES`: no continuous feature, no history, no tuning |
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
at each FPR point and the FPR it realises on test.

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
| A18-01 | MEDIUM | At the deployed operating point the HGB's advantage over a 13-flag points scorecard (no continuous inputs, no history, no tuning) is small and not shown at the dataset level; PR-AUC overstates what the complexity buys for the decision | cost 75 vs 102, HGB - scorecard -27 [-40, -13] pooled, [-58, +4] over datasets, 10/12 cells; recall at 1% FPR 0.985 vs 0.983 (+0.002 [-0.008, 0.012]); scorecard cheaper on the shipped split (81 vs 89); PR-AUC +0.24 [0.21, 0.27] in 12/12; precision of the first 25 alerts 0.98 vs 0.71; higher PR-AUC came with higher test cost in 62 of 431 model pairs (14%) | `summarise.py`, `tables.py` | open; new |
| A18-02 | NOT AN ISSUE | The HGB beats every folklore rule heuristic and the cost-aware rule search | vs `heuristic_3rule`: PR-AUC +0.515 [0.484, 0.544], cost -82 [-101, -65] (over datasets [-99, -66]), recall at cost +0.125 [0.095, 0.156]; vs `cost_rule` cost -117; vs `heuristic_2rule` cost -188; 12/12 cells each | `summarise.py` | claim survives |
| A18-03 | MEDIUM | Tuning gain is real in PR-AUC but not shown in cost, and half of it is early-stopping patience | tuned - default PR-AUC +0.028 [0.016, 0.041] (over datasets [0.014, 0.042]); cost -11 [-21, -0.5], over datasets [-24, +2], Holm 0.15; patience 200 alone +0.029 [0.020, 0.038]; tuning on top of patience 200 +0.015 [0.007, 0.024] | `summarise.py` (family "tuning") | open; refines AUD-16, A01-05, A01-15 |
| A18-04 | NOT AN ISSUE | Account-history features add value on every design | PR-AUC +0.063 [0.047, 0.081] (over datasets [0.035, 0.092]); cost -23 [-34, -12] (over datasets [-34, -12]); 12/12 cells; grouped design +0.040 [0.018, 0.064] | `summarise.py` (family "features") | claim survives (README's -0.049 is one split) |
| A18-05 | LOW | Absolute time (`step`, `dayOfMonth`) adds nothing measurable, also under the temporal split | PR-AUC +0.006 [-0.001, 0.012]; cost +3 [-5, +10]; recall at 1% FPR identical in 12/12 cells | `summarise.py` | confirms AUD-07 (E05) on 12 cells |
| A18-06 | LOW | XGBoost early-stopped on its own training rows is cheaper than the shipped HGB in 10 of 12 cells | HGB - XGBoost cost +9 [1, 17] pooled, Holm 0.026, over datasets [-6, +24]; PR-AUC -0.008 [-0.021, 0.004]; fit 5 s vs 18 s | `summarise.py` (family "families") | open; new; directionally suggestive |
| A18-07 | LOW | With xgboost loadable, `fraud-train` ships xgboost on a validation score inflated by early stopping on validation | val PR-AUC 0.9100 vs 0.8859; test 0.8842 vs 0.8887, cost 93 vs 89 | `xgboost_selection.py` | confirms REP-01 / A01-12 |
| A18-08 | LOW | `experiments.py` could not reweight a Pipeline: "none" kept balanced weights, "cost" crashed, a model without `class_weight` was mislabeled | three regression tests fail on the unfixed module (section 4.9) | `pytest tests/test_sprint_baselines.py` | **fixed** |
| A18-09 | MEDIUM | `small_amounts` evasion holds for every learned family; what decides robustness is whether the decision reads the destination's books, and the ranking reverses under `consistent_dest` | small_amounts: HGB 0.93 -> 0.27, XGB 0.94 -> 0.33, RF 0.85 -> 0.19, scorecard 0.91 -> 0.24, LR 0.64 -> 0.20; destination rule 0.67 -> 0.67 (325 vs 54 discordant); consistent_dest: every destination rule 0, HGB 0.83 | `summarise.py` (evasion) | open; extends DR-05 |
| A18-10 | LOW | `evaluate.tune_threshold` never considers flagging nothing, so a constant or useless score flags every row | cost 5,000 instead of 100 on a constant score; no shipped model affected | strict xfail `test_tune_threshold_can_choose_to_flag_nothing` | open (`evaluate.py` not owned) |
| A18-11 | NOT AN ISSUE | No split-design effect on the HGB across four datasets | temporal - random PR-AUC +0.023 [-0.052, 0.098], grouped - random +0.026 [-0.024, 0.077] | `summarise.py` (design effects) | confirms A01-03, A01-09 |
POSTHOC_FINDINGS

## 4. Results

### 4.1 Reproduction and the cells

The registry's `hgb_tuned` on the shipped random split reproduces the shipped model bit for bit in what is published:
test PR-AUC 0.8887, threshold 0.6053, precision 0.576, recall 0.914 (53 of 58), 161 boosting iterations, and
`small_amounts` recall 0.224 (13 of 58) as in `models/robustness.json` (`summary.json`, "reproduction"). Cells: 12;
test sets 40-75 frauds (676 in all) among ~43,000-45,000 rows; training sets 263-285 frauds. Every cell was computed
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
`rule_origin_error`, `rule_e21`, `random` and the class-weighted depth-3 tree flag nothing at their cost point (each
costs more than flagging nothing would); `rule_origin_error` as folklore states it (`errorBalanceOrig != 0`) has
PR-AUC 0.001 here because on this generator it is the *legitimate* rows whose origin books do not balance.

### 4.2 Does the HGB beat simple rules? (A18-01, A18-02)

Paired differences, HGB minus baseline, all 12 cells (cost: negative = the HGB is cheaper):

| Baseline | PR-AUC | Cost | Recall @ cost | Recall @ FPR 0.1% | Recall @ FPR 1% |
|---|---|---|---|---|---|
| heuristic_2rule | +0.567 [0.532, 0.601] | -188 [-215, -161] | +0.354 [0.312, 0.396] | +0.367 [0.327, 0.407] | +0.406 [0.368, 0.446] |
| heuristic_3rule | +0.515 [0.484, 0.544] | -82 [-101, -65]; over datasets [-99, -66] | +0.125 [0.095, 0.156] | +0.490 [0.466, 0.516] | +0.177 [0.148, 0.208] |
| cost_rule | +0.622 [0.598, 0.648] | -117 [-136, -99] | +0.125 [0.095, 0.156] | +0.946 [0.929, 0.963] | +0.177 [0.148, 0.208] |
| rule_scorecard | +0.242 [0.210, 0.274]; over datasets [0.204, 0.290] | -27 [-40, -13]; over datasets [-58, +4] | +0.027 [0.003, 0.049]; over datasets [-0.021, 0.075] | +0.043 [0.023, 0.065]; over datasets [-0.018, 0.103] | +0.002 [-0.008, 0.012] |

Pooled bootstrap intervals unless marked; Holm-adjusted p < 0.01 for every heuristic comparison in every metric
except the scorecard's recall at 1% FPR (p = 0.68); sign: the HGB is better in 12 of 12 cells for every heuristic
and metric, and against the scorecard 12/12 in PR-AUC, 10/12 in cost, 6/4/2 (better/worse/tied) in recall at cost.

**The folklore heuristics lose clearly** (statistically convincing; A18-02). The best of them, the 3-rule count, is
always used at its top level (all three flags), i.e. it is the cost-aware search's own rule plus "the origin's books
balance": both catch the 80% of frauds that leave the destination unchanged and no others, at about twice the HGB's
cost. Every single folklore rule alone is useless at the cost point, and the earlier audit's E21 rule (recall 0.93,
precision 0.02 in E21) flags nothing at the cost point because its precision is too low to pay.

**The scorecard is the honest simple baseline, and the HGB's lead over it is mostly ranking** (A18-01). Three
readings of the same comparison:

- *Ranking (PR-AUC, top of the queue)*: the HGB is far ahead in every cell. Expected precision of a k-alert queue
  (test split, ties broken at random, mean over 12 cells): first 10 alerts 0.99 vs 0.79, first 25 0.98 vs 0.71,
  first 50 0.88 vs 0.66, first 100 0.53 vs 0.51, first 200 0.275 vs 0.274. Once the queue is long enough to hold every
  fraud (~56 per test split) the two catch the same frauds.
- *A generous alert budget (1% FPR)*: no difference (0.985 vs 0.983, +0.002 [-0.008, 0.012], 7 of 12 cells tied),
  and the scorecard realises only 0.55% test FPR at that point against the HGB's 1.03%.
- *The deployed objective (cost at the validation threshold, 10:1)*: the HGB is cheaper on average by 27 per test
  split, 35% of its own cost (75 vs 102); pooled interval [-40, -13] (Holm p < 0.01), but over datasets [-58, +4],
  and the per-cell interval excludes zero in only 4 of 12 cells. Per design: random -25 [-48, -3], temporal -44
  [-71, -21], grouped -10 [-30, +10]. On the shipped split (the cell every published number comes from) the scorecard
  is cheaper, 81 vs 89, and on the shipped file's grouped split 78 vs 80.

At other cost ratios (thresholds re-chosen on validation for each, 500 paired draws per cell, pooled; `summary.json`
"cost_ratio_sensitivity") the scorecard's excess is +20 [15, 24] at 2:1, +22 [14, 29] at 5:1, +27 [16, 39] at 10:1,
+30 [10, 52] at 25:1, +11 [-39, 56] at 50:1 and +48 [-36, 125] at 100:1: when a missed fraud costs 50-100 false
alarms, the two cannot be told apart. The random forest's excess over the HGB grows with the ratio (+23 at 2:1, +375
at 100:1).

The general point: PR-AUC is what `train.py:157` selects on and what every README number leads with, but over 431
(cell, model pair) combinations of nine main models the model with the higher test PR-AUC also had the higher test
cost in 62 (14%). Strength: the PR-AUC and ranking gap is statistically convincing; that the cost gap is small and
not established at the dataset level is directionally suggestive (four datasets).

POSTHOC_RULES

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
  +0.010-0.014 (statistically convincing). For the deployed decision it is not shown: -11 cost units per test split
  with a dataset-level interval that includes zero (directionally suggestive). AUD-16's "not distinguishable from
  noise" is wrong for PR-AUC and right for cost.
- **Half of it is early stopping.** The default stops after 66-85 iterations with patience 50 and the tuned model
  after 116-289; raising the default's patience to 200 (216-235 iterations) buys as much PR-AUC as the random search
  (+0.029 vs +0.028). The search's parameters (learning rate 0.05, 15 leaves) mostly make the model train longer
  under the same noisy stopping rule (A01-15: the stopping split holds ~27 frauds). With patience 200 in both, the
  tuned parameters still add +0.015 (statistically convincing), about half the published gain.
- **The shipped configuration is not the best in the registry.** `hgb_tuned_patience200` has the highest mean
  PR-AUC (0.924) and the second-lowest mean cost (69, after XGBoost's 66); its PR-AUC lead over the shipped model is
  convincing pooled but not over datasets ([-0.005, 0.038]), and its cost lead is not shown.

### 4.4 Model families (A18-06)

HGB minus each family, all 12 cells, pooled [over datasets]:

| Model | PR-AUC | Cost | Recall @ FPR 0.1% | Fit seconds (mean) |
|---|---|---|---|---|
| xgboost | -0.008 [-0.021, 0.004] [-0.026, 0.009] | +9 [1, 17] [-6, +24] | 0.000 [-0.010, 0.010] | 4.9 (HGB 17.6) |
| random_forest | +0.143 [0.119, 0.166] [0.069, 0.220] | -61 [-76, -48] [-98, -25] | +0.105 [0.081, 0.130] | 12 |
| logreg_log | +0.420 [0.387, 0.458] | -249 [-272, -225] | +0.475 | 2.4 |
| logreg_project | +0.560 [0.524, 0.597] | -296 [-326, -267] | +0.518 | 1.8 |
| tree_depth6_unweighted | +0.364 [0.330, 0.397] | -170 [-194, -147] | +0.327 | 1.9 |
| extra_trees | +0.712 [0.683, 0.739] | -388 [-421, -355] | +0.697 | 4.7 |

- **XGBoost** with `train.py`'s settings but early-stopped on 10% of its training rows is cheaper than the shipped
  HGB in 10 of 12 cells (by 3-35 cost units; per-cell interval excludes zero in 3) and dearer in 2 (d42_random +4,
  d2001_grouped +27). Pooled the HGB costs +9 [1, 17] more (Holm p = 0.026); over datasets [-6, +24]. Per design:
  random +13 [1, 26], temporal +13 [2, 25], grouped 0 [-16, +16]. Directionally suggestive that XGBoost is the
  better choice on this generator; PR-AUC and recall at FPR points are indistinguishable. Validation PR-AUC would
  pick XGBoost over the HGB in 9 of 12 cells (`summary.json` "selection").
- **Everything else is convincingly worse.** The random forest trails by 0.14 PR-AUC and 61 cost units in every
  cell. Linear models on these features are weak (the log-scaled one is better than `train.py`'s raw-scaled one by
  0.14 PR-AUC). Extra trees with the forest's settings collapse (PR-AUC 0.19): a plausible reason, not tested, is that
  random split points almost never isolate the exact-equality identities (a balance that did not move, books that
  balance to the cent) that carry this generator's signal. Class-weighted depth-limited trees learn nothing useful
  (depth 3: PR-AUC 0.03; depth 6: 0.20), unweighted ones somewhat (0.19, 0.54).
- **The project's own selection is sound among what it trains.** Among `train.py`'s three models here (logistic
  regression, random forest, HGB), validation PR-AUC and validation cost both choose the HGB in 12 of 12 cells and it
  is also the cheapest of the three on test in all 12. Across all 26 baselines, validation PR-AUC and validation cost
  pick the same model in 9 of 12 cells, and neither picks the test-cheapest model reliably (the oracle choice was
  XGBoost in 5 cells, a patience-200 HGB in 4, the scorecard once and the untuned HGB once).

### 4.5 Feature groups (A18-04, A18-05)

The shipped configuration with one group removed, all 12 cells (HGB minus ablation; positive PR-AUC = the group
helps):

| Removed | PR-AUC | Cost | Cells (PR-AUC better with the group) | Grouped design only |
|---|---|---|---|---|
| history (6 `*_prior_*` counts, `destIsNew`) | +0.063 [0.047, 0.081] [0.035, 0.092] | -23 [-34, -12] [-34, -12] | 12 of 12 (per-cell interval excludes zero in 11) | +0.040 [0.018, 0.064]; cost -21 [-39, -3] |
| balance errors (errorBalanceOrig/Dest, deltaOrig/Dest, origEmptiedOut) | +0.367 [0.333, 0.404] [0.258, 0.483] | -205 [-229, -182] | 12 of 12 | n/a |
| absolute time (step, dayOfMonth) | +0.006 [-0.001, 0.012] [-0.002, 0.013] | +3 [-5, +10] | 9 of 12 (none excludes zero) | temporal: n/a (pooled all) |

- **History features matter** (statistically convincing; A18-04). They help in all three designs: random +0.062
  [0.038, 0.088], temporal +0.086 [0.052, 0.123], grouped +0.040 [0.018, 0.064]. The grouped result matters most:
  there no test destination ever appears in training, so the gain cannot be memorised mule identities from the
  training split; it is what a destination's (or origin's) earlier activity says about the current transfer, which a
  feature store would know at decision time (the counts use strictly earlier steps only, A01-07, A01-14). The
  published single-split ablation (`models/ablation.json`, "drop history" -0.049) is in the same range.
- **Absolute time adds nothing measurable** (A18-05), including on the temporal design where it could have hurt:
  removing it changes PR-AUC by +0.006 [-0.001, 0.012] and cost by +3 [-5, +10], and leaves recall at 1% FPR identical
  in every cell. This confirms AUD-07's E05 on 12 cells: dropping the features costs nothing (and removes a latent
  train/serve skew).
- **Balance-error features** carry most of the signal (-0.367, per cell 0.23-0.54). The README's "-0.408" is the
  shipped split's value and sits inside that range; the methodology audit's A01-01 caveat (much of the signal comes
  from the destination's booked balance, not available at authorisation time) applies to every model here, rules
  included.

### 4.6 Split designs (A18-11)

Temporal and grouped cells minus the random cell of the same dataset (test sets differ, so paired by dataset only;
t-interval over 4 datasets): the HGB's PR-AUC +0.023 [-0.052, 0.098] (temporal) and +0.026 [-0.024, 0.077] (grouped);
cost per test fraud -0.25 [-1.31, 0.81] and -0.09 [-0.53, 0.34]. No model in the design table shows a split-design
effect in cost; one PR-AUC interval excludes zero (the scorecard on the temporal design, -0.063 [-0.116, -0.010]) among
56 intervals, which is what chance gives. On this generator neither the destination overlap of the random split nor
the interleaving of time inflates the HGB's numbers, confirming A01-03 and A01-09 with four datasets instead of one.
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
  models; the random forest's and the scorecard's loss equals the HGB's to within 0.01). Against the HGB on the same
  frauds the random forest catches fewer (5 vs 65 discordant, exact McNemar p = 2e-14), XGBoost more (43 vs 8, p = 7e-7).
  The conclusion "capping the amount evades the model" therefore transfers across families (statistically
  convincing). Even the 3-rule heuristic loses 0.54 because one of its flags is "at least half the balance".
- **What decides it is the signal, not the family.** The single rule "TRANSFER/CASH_OUT and the destination's
  balance did not move" ignores the amount, so it keeps its clean recall (0.67) and catches 325 attacked frauds the
  HGB misses against 54 the other way (p = 3e-48). DR-05 showed this for the booster against the zero-false-positive
  identity; it holds for all nine learned models, including a logistic regression on 0/1 flags that *has* the
  destination flag among its inputs: trained on frauds that are almost all large, every model learns to discount a
  small transfer even when its destination's books are a fraud signature.
- **The robustness ranking reverses with the threat model.** Under `consistent_dest` and `combined` (the attacker
  makes the destination's books balance) every rule that reads the destination falls to 0, while the learned models
  keep 0.47-0.83 and the HGB keeps 0.83 and 0.56. AUD-15 and the red-team audit note that a real sender cannot book the
  destination's balance, so `consistent_dest` is an upper bound; under the three realistic attacks the rules hold up
  at least as well as the HGB in relative terms (the 3-rule loses nothing under `partial_drain`, the HGB 0.06).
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

The reproducibility audit found the same flip independently (REP-01: identical scores, threshold 0.0702), and A01-12
predicted the mechanism: XGBoost early-stops on the split that then ranks it, so its validation lead (+0.024) does
not survive on test (-0.005, cost +4). What this study adds is section 4.4: early-stopped on its own training rows
instead, XGBoost is at least as good as the HGB across 12 cells, so the fix for REP-01 is not "keep XGBoost out" but
"give it an honest early-stopping split". Strength: the flip is a deterministic single run (certain for this split
and this OpenMP stand-in).

### 4.9 experiments.py could not reweight a Pipeline (A18-08, fixed)

`experiments._configured` switched class weighting by looking for a top-level `class_weight` parameter, which a
scikit-learn Pipeline exposes only as `<step>__class_weight`; `train.py`'s logistic regression is
`StandardScaler -> LogisticRegression`. So for that model the weighting study's "none" row silently kept balanced
weights, and `_fit` passed an unprefixed `sample_weight`, which `Pipeline.fit` rejects, so the "cost" row crashed
(`ValueError: Pipeline.fit does not accept the sample_weight parameter`). A model without any `class_weight`
parameter was reported under "none" and "balanced" with its own fixed weighting. Latent for the shipped run (the best
model is the HGB); live for `fraud-experiments --model models/logistic_regression.joblib` or whenever a pipeline wins
the selection. Fix (`experiments.py:28-55`): weighting and sample weights go to the pipeline's final step, and a
model whose weighting cannot be set raises instead of being mislabeled. Regression tests
(`tests/test_sprint_baselines.py`, last three) fail on the unfixed module: EXPERIMENTS_CHECK The shipped
`experiments.json` is unaffected (its model is the HGB). Not fixed here, because it is already routed: the weighting
study still names its "lowest cost" row by test cost (A01-10, AUD-35; a strict xfail in
`tests/test_sprint_methodology.py` pins it), and with XGBoost as the served model `fraud-experiments` still exits 1
(REP-01); after this fix it stops with a clear `ValueError` (XGBoost has no `class_weight`) instead of inside
XGBoost's early stopping.

SCORECARD_SENSITIVITY

## 5. Claims invalidated or weakened

| Claim (where) | What the evidence says | Strength |
|---|---|---|
| AUD-16: "tuning gain is not distinguishable from noise" | Wrong for PR-AUC (+0.028 [0.016, 0.041], 11/12 cells, also over datasets); right for the deployed cost (-11, dataset-level interval includes 0); half the PR-AUC gain is early-stopping patience | convincing (PR-AUC); suggestive (cost) |
| README: "Tuning ... hyperparameters come from a seeded random search" (implicitly: the tuned model is the better configuration) | Patience 200 alone matches the search; patience 200 plus the search beats the shipped configuration in PR-AUC (+0.016 pooled; not over datasets) | suggestive |
| README "Model: `hist_gradient_boosting` wins on validation PR-AUC" read as "the HGB is the best model family" | True among the three models `train.py` trains here (12/12 cells); XGBoost early-stopped honestly is cheaper in 10/12 cells | suggestive |
| "Test PR-AUC 0.889" read as the value the system adds | A 13-flag scorecard has PR-AUC 0.635 on the same split but a lower cost (81 vs 89) and equal recall at 1% FPR over 12 cells; the complexity buys top-of-queue precision | convincing (ranking gap); suggestive (cost gap) |
| "small_amounts cuts recall 91% -> 22%" read as a weakness of this model | A property of every learned family tested (HGB, XGBoost, forest, scorecard, logistic regressions, trees) and not of a destination-books rule | convincing |
POSTHOC_INVALIDATED

## 6. Claims that survived

- The HGB beats every folklore rule, the cost-aware rule search and every non-boosting family in PR-AUC, cost and
  recall at both FPR points, in 12 of 12 cells (convincing; on this generator).
- "Balance-error features are the most load-bearing group" (README): -0.367 [0.333, 0.404] on 12 cells; the published
  -0.408 is one of them.
- Account history helps (README states only that it is leakage-safe; the ablation's -0.049 is one split): +0.063
  [0.047, 0.081], 12 of 12 cells, all designs.
- AUD-07's "removing step and dayOfMonth costs nothing": confirmed on 12 cells, including the temporal design.
- A01-03 and A01-09 ("the random split's mule overlap and time interleaving do not inflate performance on this
  generator"): confirmed on four datasets.
- The shipped model reproduces exactly from the processed files and the tuned parameters.

## 7. Open uncertainties

- **Synthetic data.** Every comparison is on one generator that writes the folklore red flags into its frauds
  (AUD-20). The scorecard and the identity rules are strong *because* the generator is rule-shaped; on real data
  rules are usually much weaker, and the HGB's margin would be expected to grow. Nothing here was run on real PaySim
  (the dataset specialist found `amount == oldbalanceOrg` alone at precision 1.0 / recall 0.978 on an open PaySim copy,
  so "rules are strong" may hold there too, for a different rule).
- **Four datasets.** The dataset-level intervals have 3 degrees of freedom; cost gaps of 10-30 units per test split
  cannot be established or excluded with them. The pooled bootstrap is narrower but does not cover training-seed
  variance (A01-15, STAT-03), which is large for the HGB (seed-to-seed PR-AUC SD ~0.015).
- **One model seed per dataset.** Each cell trains every model once; the patience and tuning effects are averages
  over 12 training runs, not over many seeds per cell.
- **The scorecard's flags were written by someone who knew PaySim folklore**, and two of its constants match the
  generator (`half_or_more` matches the 0.5 lower end of the partial-drain range). Section 4.10 measures how much
  that matters.
- **Cost model.** All costs use `10*FN + FP` per transaction (no review cost, no amount weighting); the cost-ratio
  sweep covers 2:1-100:1 for six models only.
- **Attacks.** The legacy `adversarial.py` attacks, applied once per cell; the adaptive red-team attacker was not run
  against the baselines.
- **Post hoc material** (sections 4.2b and 4.10) was added after the cells were seen and is labelled; its strength
  labels are lower than its intervals suggest.

## 8. Recommendations and methodology proposals

1. **Report the decision, not only the ranking** (A18-01). Next to test PR-AUC, publish cost at the validation
   threshold and recall at a fixed alert budget, each against the scorecard baseline, with paired intervals. A
   headline that says "PR-AUC 0.889" should also say "a 13-flag scorecard: cost 81 vs 89 on the same split".
2. **Keep the scorecard (and, post hoc, the identity ladder) as a standing baseline and fallback.**
   `fraud_detection.baselines` builds them in a line; they need no tuning, explain themselves and degrade differently
   under attack (A18-09), which makes them useful as a shadow model and a degradation path when the booster is
   unavailable.
3. **Fix early stopping before tuning more** (A18-03, A01-15). Use a larger, stratified early-stopping hold-out or
   patience 200, then re-run the search with several seeds per trial; expect about +0.015 PR-AUC from the search
   itself, not +0.07.
4. **Give XGBoost an honest early-stopping split instead of excluding it** (A18-06, A18-07, REP-01): early-stop on a
   slice of the training rows, record which candidates could load, and select on validation cost as well as PR-AUC.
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
#     rules_addendum.py (-> rules_addendum.json), tables.py (-> tables.md, every table in this document)
$PY scripts/sprint/a18-baselines/compare_cells.py --a <old cells dir> --b experiments/results/a18-baselines/cells
$PY scripts/sprint/a18-baselines/xgboost_selection.py        # -> xgboost_selection.json
$PY scripts/sprint/a18-baselines/record_results.py           # registry entries (after committing the code)
$PY -m pytest -q tests/test_sprint_baselines.py
```

`run_cell.py` writes `experiments/results/a18-baselines/cells/<cell>.json` (metrics, per-cell intervals, attack
recalls) and, in the scratch directory named by `A18_SCRATCH` (default `runs/a18-baselines-scratch/`, gitignored),
`<cell>.npz` with every validation and test score, the bootstrap draws and the per-fraud attack outcomes, plus
`<cell>.thresholds.json`. `summarise.py`, `scorecard_sensitivity.py` and `rules_addendum.py` need those files;
rerunning a cell regenerates them deterministically (fixed data, split, model and bootstrap seeds). The fresh draws
are regenerated from `synth.generate(300_000, 0.0013, seed)`. Timings on this shared machine: cells 104-417 s each,
`summarise.py` 9 min, `scorecard_sensitivity.py` and `rules_addendum.py` RUNTIMES.
