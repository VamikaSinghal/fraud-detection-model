# Baseline comparison (sprint A18): does the complexity add value over simple models?

_Branch `sprint/a18-baselines`, 2026-11-28. **Every number here is from SYNTHETIC PaySim-shaped data**
(`fraud_detection.synth`): the shipped file (300,000 rows, 390 frauds) and three fresh draws from the same generator
(seeds 2001-2003, 300,000 rows and 390 frauds each). None of it is real PaySim. The generator writes the PaySim
folklore red flags into its frauds (`synth.py:70-75`), so hand-written rules are unusually strong here; read every
"a rule gets close" statement as a statement about this generator. Code: `src/fraud_detection/baselines.py`,
`scripts/sprint/a18-baselines/`; results: `experiments/results/a18-baselines/` (`cells/*.json` per cell,
`summary.json`, `tables.md`); registry: `experiments/registry/a18-baselines/`._

SUMMARY_PLACEHOLDER

## 2. Method

**Data and designs (12 cells).** Four datasets x three split designs. Dataset 42 is the shipped file read from
`data/processed/*.parquet` (history already computed by `data.main` on the whole file); datasets 2001-2003 are fresh
draws, `synth.generate(300_000, 0.0013, seed)`, processed the same way (`isFlaggedFraud` dropped, account history on
the whole time-ordered file before splitting; `scripts/sprint/a18-baselines/common.py`). Designs: **random**, the
project's stratified 70/15/15 (`data.split`; seed 42 on the shipped file, so this cell is the project's own split);
**temporal**, steps <= q70 / <= q85 / later (`drift.temporal_split`); **grouped**, every destination account in
exactly one split, 70/15/15 of destinations (A01's `grouped_split`, seed 0 on the shipped file). Test sets hold 49-75
frauds (`tables.md`, "Cells").

**Models (25).** `fraud_detection.baselines.REGISTRY`, fixed before any cell was computed, with one exception: the
two unweighted depth-limited trees were added after the first, partial pass over the first cell showed the
class-weighted trees failing (PR-AUC 0.03-0.04); everything was then rerun from scratch. Model seed: 42 on the shipped
file (the registry's `hgb_tuned` then reproduces `models/best.joblib` exactly: test PR-AUC 0.8887, threshold 0.6053,
recall 0.914, 161 iterations, `small_amounts` recall 0.224 as in `models/robustness.json`), the data seed otherwise.

| Family | Registry names | What it is |
|---|---|---|
| trivial | `majority`, `random` | constant 0; uniform random |
| single rules | `rule_drain`, `rule_origin_error`, `rule_dest_unchanged`, `rule_e21` | TRANSFER/CASH_OUT with amount == oldbalanceOrg; errorBalanceOrig != 0; TRANSFER/CASH_OUT with the destination balance unchanged; the earlier audit's two-line rule (`scripts/audit_reproduce.py` E21) |
| 2-3 rule heuristics | `heuristic_2rule`, `heuristic_3rule` | TRANSFER/CASH_OUT gate, then the count of {drained, destination unchanged} or {>= half the balance, destination unchanged, origin's books balance}: 3 or 4 score levels, threshold on validation |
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
tie-aware: a rule whose tie block overshoots flags nothing rather than exceeding the target). The test split is scored
once per model; reported: PR-AUC (average precision), cost and recall at the cost point, recall at each FPR point and
the FPR it realises on test.

**Uncertainty.** Within a cell, a paired row bootstrap of the test split (1,000 resamples, one weight vector per
resample applied to every model) of each model's difference from `hgb_tuned`; thresholds stay at their validation
values, so this covers test-row noise only. Across the four datasets of a design: (i) **pooled bootstrap**, the mean
over datasets of their paired draws (covers test-row noise in each dataset); (ii) a **t-interval** over the four
observed differences (covers data, split, training run and threshold; 3 degrees of freedom, so wide). Over all twelve
cells the three designs of a dataset share rows, so the t-interval there is over the four dataset means. The
mission's questions were written down as comparison families before pooling (`summarise.py: FAMILIES`), with Holm
adjustment within each family. Strength labels: statistically convincing (pooled interval and dataset-level
t-interval exclude zero, Holm p < 0.05); directionally suggestive (consistent sign, one interval includes zero);
highly uncertain; unsupported.

**Evasion.** The five attacks of `adversarial.py` are applied once per cell to the test frauds, in the order and with
the random stream of `adversarial.recall_under_attack` (seed 42 on the shipped file, which reproduces
`models/robustness.json`; the data seed otherwise), and every model flags at its own validation cost threshold
(`baselines.attacked_frames`, `baselines.caught`; equality with `recall_under_attack` is tested). Frauds are pooled
over cells; models are compared on the same attacked frauds with an exact McNemar test.

**XGBoost.** It does not load in the shared virtualenv: the wheel needs `libomp.dylib`, which the machine does not
have (`XGBoostError: ... Library not loaded: @rpath/libomp.dylib`), so `train.HAS_XGB` is False and the project has
never trained it. `run_cell.py` re-executes its own interpreter with `DYLD_FALLBACK_LIBRARY_PATH` pointing at the
copy of libomp that scikit-learn bundles (`sklearn/.dylibs/`); nothing is installed or changed, and the variable has
to be set by the interpreter itself because the sprint wrapper runs through `/bin/bash` and `nice`, which strip
`DYLD_*`. It is early-stopped on a stratified 10% of the training rows, not on the validation split as `train.py:88`
would (A01-12).

**Compute.** One cell per process, sequentially, through the sprint wrapper (3-10 minutes per cell on the shared
machine). Commands are in section 9.

RESULTS_PLACEHOLDER

### 4.8 XGBoost: not trainable here, and it would change the shipped model where it is (A18-07)

`import xgboost` fails in the shared virtualenv (`XGBoostError: ... Library not loaded: @rpath/libomp.dylib`), so
`train.HAS_XGB` is False (`train.py:23-28`) and no artifact of this project was ever produced with it; the README says
so (`README.md:84`). Loaded with scikit-learn's bundled libomp (section 2), it trains in seconds.
`scripts/sprint/a18-baselines/xgboost_selection.py` runs `train.build_models` and `train.fit` exactly as `fraud-train`
would with the library present, on the shipped split (`experiments/results/a18-baselines/xgboost_selection.json`):

| Model (train.py configuration) | Validation PR-AUC (what `train.py:157` ranks) | Test PR-AUC | Test cost at the validation threshold | Recall | Precision |
|---|---|---|---|---|---|
| hist_gradient_boosting (+ tuned_params.json) | 0.8859 | 0.8887 | 89 | 0.914 | 0.576 |
| xgboost (early-stopped on the validation split, `train.py:88`) | **0.9100** | 0.8842 | 93 | 0.914 | 0.552 |

On any machine with libomp, `fraud-train` would therefore ship XGBoost, and every report, the model card and the
release gate would describe a different model. The validation lead (+0.024) does not survive on test (-0.005, cost
+4): it is the optimism A01-12 predicted from early-stopping on the selection split. Early-stopped on its own training
rows instead (the registry's `xgboost`), it is statistically indistinguishable from the shipped model (section 4.4).
Severity LOW: no number changes on this machine, but the shipped model depends on an optional system library and on a
biased selection score. Strength: the selection flip is a single deterministic run (certain for this split); that it
carries no test advantage is directionally suggestive (one split, 58 frauds).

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
(`tests/test_sprint_baselines.py`, last three) fail on the unfixed module: loaded from `git show
HEAD:src/fraud_detection/experiments.py`, the "none" pipeline kept `balanced`, "cost" raised `ValueError`, and a
`GaussianNB` pipeline was accepted silently. The shipped `experiments.json` is unaffected (its model is the HGB).

## 9. Reproduction

From the worktree root, with the baseline artifacts in `data/` and `models/` (`setup_worktree.sh` copies them), Python
only through the sprint wrapper (`PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`):

```bash
bash scripts/sprint/a18-baselines/run_all.sh                 # 12 cells, one process each (3-10 min per cell here)
$PY scripts/sprint/a18-baselines/run_cell.py --dataset 42 --split random   # one cell; --models to subset
$PY scripts/sprint/a18-baselines/summarise.py                # pools the cells -> summary.json
$PY scripts/sprint/a18-baselines/tables.py                   # -> tables.md (every table in this document)
$PY scripts/sprint/a18-baselines/scorecard_sensitivity.py    # -> scorecard_sensitivity.json
$PY scripts/sprint/a18-baselines/xgboost_selection.py        # -> xgboost_selection.json
$PY scripts/sprint/a18-baselines/record_results.py           # registry entries (after committing the code)
$PY -m pytest -q tests/test_sprint_baselines.py
```

`run_cell.py` writes `experiments/results/a18-baselines/cells/<cell>.json` (metrics, per-cell intervals, attack
recalls) and, in the scratch directory named by `A18_SCRATCH` (default: this session's scratchpad), `<cell>.npz` with
every validation and test score, the bootstrap draws and the per-fraud attack outcomes. `summarise.py` and
`scorecard_sensitivity.py` need those npz files; rerunning a cell regenerates its file deterministically (fixed data,
split, model and bootstrap seeds). The fresh draws are regenerated from `synth.generate(300_000, 0.0013, seed)`.
