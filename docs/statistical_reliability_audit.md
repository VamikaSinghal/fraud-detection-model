# Statistical reliability audit (sprint a03-statistics)

_Branch `sprint/a03-statistics`. Every number below is on **synthetic PaySim-shaped data** from
`fraud_detection.synth` (the project's own generator) unless the line says otherwise; none of it is a statement about
real fraud. Each number comes from a command in section 10 or from the file named next to it. Results:
`experiments/results/a03-statistics/`; provenance records: `experiments/registry/a03-statistics/`._

## 1. Summary: what matters most

1. **The release gate mostly measures threshold luck, and it can almost never promote.** Models trained with the
   shipped recipe on the shipped data, differing only in training seed, get validation-tuned thresholds from 0.61 to
   0.97 (59 validation frauds decide them). The gate compares recall and recall-under-attack at each model's *own*
   threshold, and the champion's 0.61 is the lowest of the nine shipped-recipe models trained on its data. By the gate's own
   rule applied to *population* values (a fresh 1.2M-row pool), every one of the eleven challengers should be held.
   That includes two trained on twice the data that score higher on population PR-AUC (+0.014; +0.005 is within
   about two pool SEs) and two retrains whose population cost looks lower (by 1.5 to 2 SEs). On 30 fresh
   test-sized sets the gate promoted the equivalent retrains 0 of 120 times, the best challenger 7 of 30 times, and
   never promoted any truly worse challenger (0 of 150). The attack-recall check failed in 100% of the
   equivalent-retrain cases. (STAT-01, HIGH, new; section 5.5.)
2. **The README's recall interval covers the truth 87% of the time, not 95%.** I checked coverage against the shipped
   model's true performance on 18 million fresh rows. The project's percentile bootstrap fails whenever 57 or 58 of the
   58 frauds are caught: with 58 of 58 the interval is [1, 1]. Wilson and Clopper-Pearson cover 97%, BCa 95%. The
   PR-AUC interval has the right width but sits slightly too high (92.5%). The precision interval is about a third too
   wide (98.9%), because the bootstrap does not stratify while the split does. (STAT-02, STAT-07, STAT-08; section 5.1.)
3. **"Differences smaller than that are noise" uses the wrong yardstick.** The README sentence compares differences
   with a single model's interval (width 0.145). Two retrains of the same recipe compared on one test split differ
   with SD 0.015 (paired), a 95% noise band of about +/- 0.03, so the sentence treats as noise differences two to
   five times larger than paired noise. Re-running the
   pipeline changes the model itself, and the interval ignores that entirely. Training seed alone moves population
   PR-AUC with SD 0.015, and recall at the validation-chosen threshold by up to 7 points. (STAT-03, STAT-04;
   section 5.2.)
4. **Of the 29 testable comparative claims in the README summary block, 11 survive Holm adjustment.** 5 are
   directionally suggestive, 14 highly uncertain and 3 unsupported. Among the highly uncertain: per-segment threshold
   capping changing disparity (4.19 to 2.84, p = 0.16) and cost (89 to 124, p = 0.15), and all three reasons the gate
   gives for holding the hardened model (p = 0.10, 0.38, 0.17). (STAT-13, extends AUD-17; sections 5.3-5.4.)
5. **Two benchmark verdicts are wrong in opposite directions.** C1 calls a difference only when two 95% intervals do
   not overlap (alpha of about 0.006). On `baf_base` a test of the difference gives p = 0.013, and temporal beats random
   on all three seeds, so the verdict should be "contradicted", not "inconclusive". C7 says PR-AUC is "not stable
   across seeds on the real data" from three seeds (sd 0.0213 against a 0.02 line; the 95% interval of the SD is
   [0.011, 0.134]), which is unsupported. Both are pinned by strict expected-failure tests. (STAT-05, STAT-06;
   section 5.6.)
6. Smaller findings: three of the five "segment disparity" flags are mechanical artifacts of groups that never carry
   fraud (STAT-10); the OOD detector flags fewer frauds after the combined attack than before it, so it does not
   "catch" the attack (STAT-09); two reports quote different attack recalls for the same model (STAT-12). One clear
   bug was fixed: `confidence.md` printed "300 bootstrap resamples" whatever `--boot` was (STAT-11).

What survived: the bootstrap standard error of PR-AUC is accurate (0.0324 against a true sampling SD of 0.0323), and
the estimators are unbiased at 58 frauds. The shipped test split was an ordinary draw: all three headline intervals
contain the truth. The large effects hold up: evasion (p = 2e-12), hardening against seen attacks, the balance-error
ablation, the forest's membership leak, booster vs forest on PR-AUC, and calibration's Brier gain.

## 2. Method

**What "the truth" means here.** The generator is deterministic per seed, so the shipped model's *population*
performance can be approximated as closely as compute allows. Fresh 300k-row files (new seeds) are processed exactly as
`fraud-data` processes its own file (`scripts/sprint/a03-statistics/fresh.py`: `synth.generate`, schema validation,
drop `isFlaggedFraud`, account history on the whole 300k file, stratified split). They are scored and summarised as
exact per-score counts, so the population PR-AUC of 18 million rows is computed without holding them in memory
(`stats.average_precision_from_counts`). The in-memory pipeline reproduces `data/processed/test.parquet` bit for bit
for seed 42 (`fresh.py` exits 0 only if the feature matrices are identical). The retraining recipe reproduces the shipped
model's test scores and threshold exactly (`experiments/results/a03-statistics/gate/recipe_check.json`). Files are
always 300k rows because account history depends on file size: a mule in a bigger file receives more frauds.

**Two truths.** The coverage study (section 5.1) uses 60 files (18M rows, 23,400 frauds; SE of population PR-AUC
0.0015). Experiments that need many models use a smaller fixed pool (`pool.py`: 4 files, 1.2M rows, 1,560 frauds;
SE about 0.007 for an absolute PR-AUC). The champion scores 0.9085 on the pool and 0.8939 on the 18M rows, a gap of
2 pool SEs. Differences between models on the same pool are paired and far more precise (about 0.003).

**Test-sized sets.** Each fresh file is cut into six disjoint sets of 45,000 rows with exactly 58 frauds, the
composition of the shipped test split (`fresh.chunks`). Sets from one file are weakly dependent, so every coverage
figure also comes with an interval that resamples whole files.

**The project's interval, reproduced draw for draw.** `stats.bootstrap_weights` consumes the generator exactly as
`confidence.bootstrap` does: `rng.integers(0, n, n)` per resample, the attacked-fraud resample interleaved, seed 42,
B = 300, percentile 2.5 / 97.5. A unit test checks the reproduction against `confidence.bootstrap` itself.

**A fast exact bootstrap.** `stats.CellBootstrap` evaluates PR-AUC, recall, precision and FPR on a resample from two
things: the multiplicities of the positive rows, and the counts of negatives in "cells" that are interchangeable for
every metric of every model. A row resample's cell counts are multinomial, so 2,000 paired resamples of a 45,000-row
set take about 0.15 s instead of minutes. On any weight vector the metrics equal scikit-learn's to 1e-12 (tested).

**Load.** The machine was shared with about twenty agents (load average 30 to 62 on 8 cores; one booster fit took
134 s instead of the nominal 9 s), so the seed and gate designs are smaller than planned. Each section says what was
cut.

**Strength labels.**

- *Statistically convincing*: survives Holm adjustment across the README family, or an interval far from the
  boundary.
- *Directionally suggestive*: nominal p < 0.05 that does not survive adjustment, or a p-value bracket that straddles
  0.05.
- *Highly uncertain*: the interval comfortably includes no effect, or the effect is below the minimum detectable
  effect.
- *Unsupported*: the evidence offered cannot bear on the claim (wrong baseline, no interval where one is needed, or a
  direction the data contradict).

## 3. Every interval and p-value in the code

| Where | What it estimates | Resampling unit | Stratified | B | Interval | Threshold / calibrator | Pairing |
|---|---|---|---|---|---|---|---|
| `confidence.bootstrap` + `summarise` (`confidence.py:50-72`); feeds README "Confidence", REPORT, MODEL_CARD, `reports/confidence.md` | 95% CI of PR-AUC, recall, precision and FPR at the tuned threshold, and recall under the combined attack | test row | **no**: the fraud count varies per resample (about 58 +/- 7.6), although the split itself is stratified (exactly 58) | 300 | percentile (`np.nanpercentile`, linear) | model and validation-tuned threshold held fixed; raw score (no calibrator) | attacked frauds resampled independently of the row resample; seed fixed at 42 |
| `confidence.paired_bootstrap` (`confidence.py:75-85`) | distribution of (b - a) for PR-AUC, recall, precision | test row, shared by both models | no | 300 (200 from the gate) | none returned; the gate uses its SD | both thresholds fixed | paired |
| `confidence.seed_variance` (`confidence.py:88-97`) | spread of test PR-AUC over 5 training seeds | none | n/a | 5 seeds | min, max, SD; no interval | threshold not re-tuned; PR-AUC only | one test split |
| `release.noise` + `checks` (`release.py:73-110`) | "within noise" flag on the PR-AUC and recall margins | via `paired_bootstrap` | no | 200 | +/- 2 SD | thresholds fixed | paired; **informational only**: `decide` ignores it; attack recall, ECE and disparity have no noise estimate |
| `benchmark.metrics.bootstrap_ci` (`metrics.py:86-95`) | 95% CI of PR-AUC per dataset and split (seed-0 run only) | test row | no; resamples without a positive or a negative are dropped | 200 | percentile | n/a | n/a |
| `benchmark.runner.paired_cis` (`runner.py:88-111`) | 95% CIs of Brier(cal) - Brier(raw), cost(tuned) - cost(0.5), risk@95% - risk@100%, PR-AUC late - early | test row; late and early halves resampled within themselves | by time half (late - early only) | 200 | percentile | calibrator and threshold fixed (fitted on held-out partitions) | paired within a model; halves unpaired |
| `benchmark.report._three` / `_unpaired` / C7 / C8 (`report.py:62-136`) | the eight "holds / contradicted / inconclusive" verdicts | n/a | n/a | n/a | C3, C5, C6: interval of a difference vs 0; **C1, C2: non-overlap of two 95% intervals** (about alpha 0.006); **C7: a 3-seed SD vs 0.02 with no interval**; C8: lower bound > -0.05 | n/a | C1, C2 unpaired |
| `monitor` (`monitor.py:62-78`) | alert-rate shift; drift | n/a | n/a | n/a | binomial z with \|z\| > 3; PSI > 0.10 / 0.25 with no sampling distribution | n/a | n/a |
| `fairness.audit` (`fairness.py:64-82`) | disparity flag | n/a | n/a | n/a | point ratio > 1.25, no interval (AUD-18) | n/a | n/a |
| `conformal.fit_quantiles` | split-conformal sets | n/a | class-conditional | n/a | finite-sample quantile (a coverage guarantee, not a CI) | raw score | n/a |
| `scripts/audit_reproduce.py` | Wilson intervals (E18 and others), destination-cluster bootstrap (E08), paired bootstrap (E09) | row / destination | no | 300 | percentile, Wilson | fixed | E09 paired |

Nothing in the project refits the threshold or the calibrator inside a resample. Every interval is therefore
conditional on the trained model and its validation-chosen operating point. That is a legitimate estimand: how well
does *this* model, at *this* threshold, do on new data? But it is not the uncertainty of the pipeline (section 5.2),
and the README sentence "differences smaller than that are noise" (generated by `report.py:36-39`) treats it as if it
were.

## 4. Findings

Severity is about the effect on conclusions or decisions. "New" means not in `docs/audit_findings.json`.

| ID | Finding | Severity | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| STAT-01 | Release gate: threshold-dependent checks dominate, so it cannot promote. Thresholds of equivalent retrains range 0.61 to 0.97; by the gate's own rule on population values all 11 challengers should be held, including the 2x-data models (+0.014 / +0.005 population PR-AUC). Observed promote rate: 0/120 equivalent retrains, 7/30 best challenger, 0/150 truly worse. Attack-recall check fails 100% for retrains | HIGH (new; related to AUD-33) | `gate/summary.json`, `gate/population.json`; `release.py:84-110` | `gate_sim.py train / population / run / analyse` | open: proposal P1 |
| STAT-02 | Recall CI (percentile bootstrap) covers 0.869 [0.831, 0.900], not 0.95; fails at 57-58 of 58 caught | MEDIUM (new) | `coverage/summary.json`; `confidence.py:50-72` | `coverage.py run ...; coverage.py analyse` | open: proposal P2 |
| STAT-03 | Rerun variability is not in any reported interval: training seed alone moves population PR-AUC with SD 0.015 and recall at own threshold by up to 0.07; the validation-tuned threshold ranges from 0.40 to 0.98 over 11 runs of the shipped recipe and costs 2-20% over the population-optimal one | MEDIUM (new; extends AUD-16 / AUD-17) | `seed_variance/summary.json` | `seed_variance.py run / analyse` | open: proposal P3 |
| STAT-04 | README: "differences smaller than that are noise" compares a difference with one model's interval (width 0.145); the paired SD of a difference between equivalent retrains is 0.015 (95% band +/- 0.03); an unpaired difference has SD sqrt(2) x 0.032 = 0.046 (band +/- 0.09) | MEDIUM (new) | `report.py:36-39`; `gate/summary.json` (`sd_test_delta_pr_auc`) | `gate_sim.py analyse` | open (report text not owned) |
| STAT-05 | Benchmark C1 uses interval overlap (alpha of about 0.006); on `baf_base` the difference test gives p = 0.013 with the same sign on all 3 seeds: "contradicted", not "inconclusive" | MEDIUM (new) | `benchmark/report.py:72-76`; `claims/claims.json` (`benchmark_verdicts`) | `pytest tests/test_sprint_stats_regressions.py -k c1` (strict xfail) | open, pinned |
| STAT-06 | Benchmark C7 has no interval: the README's "not stable across seeds on the real data" rests on sd 0.0213 from 3 seeds, 95% CI [0.011, 0.134] | MEDIUM (new) | `benchmark/report.py:126-128`; README line 147 | `pytest ... -k c7` (strict xfail) | open, pinned |
| STAT-07 | PR-AUC CI covers 0.925 [0.893, 0.948]; misses one-sided (truth below the interval 6.1%, above 1.4%); SE accurate; BCa 0.942 | LOW (new) | `coverage/summary.json` | as STAT-02 | open: proposal P2 |
| STAT-08 | Precision CI 34% too wide (coverage 0.989): unstratified bootstrap vs stratified split; stratified bootstrap 0.944 | LOW (new) | `coverage/summary.json` | as STAT-02 | open: proposal P2 |
| STAT-09 | "OOD catches combined_attack" uses legitimate traffic as the baseline; on the same 58 frauds the attack lowers the flag count 19 to 16 (McNemar p = 0.25) | LOW (new) | `claims/claims.json` (`ood_combined_attack`); `ood.py:207` | `claims.py` | open (not owned) |
| STAT-10 | Segment disparity flags: 3 of 5 are mechanical (merchant destinations, empty origins, CASH_IN / PAYMENT / DEBIT have zero false positives because they never carry fraud here). AUD-18's E18 intervals were too wide because they held the overall FPR fixed | LOW (new; refines AUD-18) | `claims/claims.json` (`fairness`); `models/fairness.json` | `claims.py` | open (not owned) |
| STAT-11 | `confidence.md` said "300 bootstrap resamples" whatever `--boot` was | LOW | `confidence.py:116-118` | `pytest tests/test_sprint_stats_regressions.py -k resample` | **fixed** with a regression test |
| STAT-12 | Same metric, two values: recall under the combined attack 0.5345 (`confidence.md`) vs 0.5517 (`release.md`, `scorecard.json`) for the same model and frauds (two attack draws) | LOW (new) | `confidence.py:165`, `adversarial.py:92-104` | read the two reports | open (cosmetic) |
| STAT-13 | README comparative claims: 11 of 29 testable survive Holm; 14 highly uncertain, including threshold capping and all three of the gate's hold reasons for the hardened model | MEDIUM (confirms AUD-17 with a full table) | `claims/claims_table.csv` | `claims.py; claims_table.py` | open |
| STAT-14 | AUD-33 quantified: when a challenger at or below the champion passes the PR-AUC check, its test PR-AUC on the deciding split is +0.004 to +0.046 above its average; with the current gate promotions are too rare for this to bite | INFO (confirms AUD-33) | `gate/summary.json` (`selection_bias_*`) | `gate_sim.py analyse` | open |
| STAT-15 | AUD-07 checked out of time: the champion's population PR-AUC one month after the training window (step + 744) is 0.912 vs 0.909 in the window; recall 0.931 vs 0.944. No measurable harm from the time features on this synthetic data | INFO (confirms AUD-07's "latent") | `gate/population.json` | `gate_sim.py population` | n/a |

| STAT-16 | AUD-16's "the shipped 0.889 is above every other seed" is a property of the test split, not of the model: in population the champion is third of five seeds (0.9085 vs 0.9116 / 0.9103 / 0.8893 / 0.8784) | INFO (refines AUD-16) | `seed_variance/summary.json` | `seed_variance.py analyse` | n/a |

## 5. Experiments

### 5.1 Do the project's 95% intervals cover the truth? (coverage by simulation)

Fixed model (`models/best.joblib`, threshold 0.6053). Truth from 60 fresh files, 18,000,000 rows, 23,400 frauds:
population PR-AUC **0.8939** (SE 0.0015), recall at the threshold **0.9384** (SE 0.0016), precision **0.5247**, FPR
0.00111. Intervals were computed on 360 fresh test-sized sets (45,000 rows, 58 frauds each). Files:
`experiments/results/a03-statistics/coverage/summary.json` and `chunks_*.csv`.

| Metric | Method | Coverage (nominal 0.95) | Wilson 95% | File-cluster 95% | Truth below interval | Truth above interval | Mean width |
|---|---|---|---|---|---|---|---|
| PR-AUC | **project** (row, B=300, percentile) | **0.925** | [0.893, 0.948] | [0.897, 0.950] | 0.061 | 0.014 | 0.124 |
| PR-AUC | row, B=2000, percentile | 0.933 | [0.903, 0.955] | [0.906, 0.961] | 0.053 | 0.014 | 0.126 |
| PR-AUC | stratified, B=2000, percentile | 0.925 | [0.893, 0.948] | [0.900, 0.950] | 0.058 | 0.017 | 0.120 |
| PR-AUC | BCa (stratified, exact jackknife) | **0.942** | [0.912, 0.962] | [0.917, 0.964] | 0.033 | 0.025 | 0.126 |
| recall | **project** | **0.869** | [0.831, 0.900] | [0.833, 0.900] | **0.114** | 0.017 | 0.115 |
| recall | row, B=2000 | 0.867 | [0.828, 0.898] | [0.833, 0.903] | 0.122 | 0.011 | 0.116 |
| recall | stratified, B=2000 | 0.867 | [0.828, 0.898] | [0.833, 0.900] | 0.122 | 0.011 | 0.114 |
| recall | BCa | 0.953 | [0.926, 0.970] | [0.931, 0.972] | 0.017 | 0.031 | 0.130 |
| recall | Wilson (k of 58) | 0.972 | [0.950, 0.985] | [0.956, 0.986] | 0.000 | 0.028 | 0.129 |
| recall | Clopper-Pearson | 0.972 | [0.950, 0.985] | [0.953, 0.989] | 0.017 | 0.011 | 0.138 |
| precision | **project** | **0.989** | [0.972, 0.996] | [0.972, 1.000] | 0.008 | 0.003 | 0.190 |
| precision | stratified, B=2000 | 0.944 | [0.916, 0.964] | [0.922, 0.967] | 0.044 | 0.011 | 0.144 |
| precision | BCa | 0.950 | [0.922, 0.968] | [0.925, 0.969] | 0.039 | 0.011 | 0.144 |

How the estimators behave across the 360 sets:

| Metric | Mean estimate - truth (SE) | SD across fresh sets | Mean row-bootstrap SD | Mean stratified-bootstrap SD |
|---|---|---|---|---|
| PR-AUC | +0.0003 (0.0017) | 0.0323 | 0.0324 | 0.0309 |
| recall | -0.0005 (0.0017) | 0.0325 | 0.0305 | 0.0302 |
| precision | +0.0012 (0.0019) | 0.0362 | **0.0492** | 0.0368 |

What this shows:

1. **PR-AUC: the width is right, the shape is not.** The bootstrap SD matches the real sampling SD (0.0324 vs 0.0323)
   and the estimator is unbiased. Yet the percentile interval covers 92.5% and misses mostly on one side: the truth
   falls *below* the interval 6.1% of the time against 1.4% above. BCa, which corrects for the skew, covers 94.2% with
   balanced tails. Raising B from 300 to 2,000 recovers less than one point. *Directionally suggestive*: the Wilson
   interval excludes 0.95, the file-cluster interval touches it.
2. **Recall at the fixed threshold: the interval under-covers, 86.9% [83.1%, 90.0%].** *Statistically convincing.*
   The failures are exactly the sets in which 57 or 58 of the 58 frauds are caught. With 57 caught the percentile
   interval is about [0.943, 1.000] and misses the truth 0.938 in 35 of 38 such sets. With 58 caught it is [1, 1], an
   interval of zero width (6 of 6 missed). This is the binomial boundary problem of any Wald-type interval, and its
   size depends on the true recall: at 0.938 with 58 frauds, 57 or 58 are caught 12% of the time; a model with true
   recall nearer 0.9 would fare better, one nearer 1 worse. Wilson and
   Clopper-Pearson cover 97% (conservative), BCa 95%. Any percentile interval for a rate this close to 1 at this size
   would fail the same way (for example temporal recall 51/53, conformal fraud coverage 56/58; the project gives
   neither an interval).
3. **Precision: the interval is about a third too wide (coverage 98.9%).** The row bootstrap lets the number of frauds
   vary from resample to resample, but the test split is stratified and always has 58, and precision depends on that
   count. A stratified bootstrap has the right width (SD 0.0368 vs a real 0.0362; coverage 94.4%). *Statistically
   convincing.*
4. **The shipped test split was an ordinary draw.** All three shipped intervals contain the truth. The point estimates
   are off by 0.2 to 1.4 sampling SDs, in mixed directions:
   - PR-AUC 0.8887 (truth 0.8939);
   - recall 0.9138 (truth 0.9384: 53 caught where 54.4 are expected);
   - precision 0.5761 (truth 0.5247: 39 false positives where about 50 are expected).

   The headline precision overstates this model's precision by 0.05.

### 5.2 Seed variance: the model moves as well as the test sample

Design (`seed_variance.py`), one factor at a time around the shipped run (data seed 42, split seed 42, training seed
42). Each run re-executes the shipped recipe: tuned hyperparameters held fixed (the 12-trial search is not repeated),
threshold tuned on that run's validation split, metrics on that run's test split, and population metrics on the
1.2M-row pool.

- **Training seed:** the champion and seeds 1 to 4 on the shipped split (the gate's seed challengers).
- **Split seed:** split seeds 1, 2 and 3 on the shipped 300k file.
- **Data seed:** fresh files 2001, 2002 and 2003 with split seed 42.

This is 4 + 3 + 3 new runs instead of the 5 x 5 x 5 nested design asked for, because of machine load. In a nested
model, re-using the label "training seed 42" on a different training set is a fresh draw of the training-seed
effect. Var(training family) estimates s2_T, Var(split family) s2_S + s2_T, and Var(data family) s2_D + s2_S + s2_T.
File: `experiments/results/a03-statistics/seed_variance/summary.json`.

| Family (runs) | Population PR-AUC SD [95% CI] | Observed test PR-AUC SD | Population recall SD [95% CI] | Observed recall SD | Population cost SD | Observed cost SD |
|---|---|---|---|---|---|---|
| training seed (5) | **0.0149** [0.009, 0.043] | 0.0147 | 0.025 [0.015, 0.072] | 0.038 | 7.5 [4.5, 21.4] | 16.2 |
| split seed (4) | 0.0140 [0.008, 0.052] | 0.0143 | 0.028 [0.016, 0.105] | 0.056 | 3.6 [2.0, 13.5] | 20.5 |
| data seed (4) | 0.0143 [0.008, 0.053] | 0.0260 | 0.024 [0.014, 0.089] | 0.033 | 9.5 [5.4, 35.5] | 13.0 |
| test sampling only (fixed model, 360 fresh sets, section 5.1) | 0 by construction | 0.0323 | 0 | 0.0325 | 0 | 21 to 27 (bootstrap) |

Cost is 10 x FN + FP per 45,000 rows.

1. **Training seed alone accounts for the model-quality variation.** Population PR-AUC has SD of about 0.014 to 0.015
   in all three families. The extra variance from a new split or new data is not detectable with 3 to 4 degrees of
   freedom: the component estimates are 0.000 and 0.003, with intervals spanning a factor of five. *Highly uncertain*
   as a decomposition; *directionally suggestive* that the seed dominates.
2. **For PR-AUC the reported interval understates rerun variability only modestly.** A full rerun's test PR-AUC has
   SD of about sqrt(0.032^2 + 0.015^2) = 0.035, against 0.032 for test sampling alone (+10%). What the interval
   cannot do is compare runs: two seeds of the same recipe differ in population PR-AUC by up to 0.033 (0.8784 vs
   0.9116).
3. **For recall, precision and cost, the validation-chosen threshold is the main source.** The tuned threshold ranged
   from 0.40 to 0.98 over the 11 runs of the shipped recipe (59 validation frauds pick it). Population precision varies with
   SD 0.073 across training seeds, twice its test-sampling SD (0.036). The ranking itself does not differ: at the
   champion's threshold of 0.605, the four retrains catch 0.946 to 0.958 of frauds against the champion's 0.944.
   *Statistically convincing* that threshold choice, not ranking, separates these models on recall.
4. **The validation-tuned threshold is not the cost-optimal one.** On the pool, each model's own threshold costs 2% to
   20% more than its population-optimal threshold: the champion 81.8 at 0.605 vs 77.7 at 0.750; seed_2 94.4 at 0.974
   vs 78.8 at 0.917. Two retrains (seed_1 75.3, seed_4 77.2) look *cheaper* in population than the champion (81.8)
   at their own thresholds. By a rough paired SE of about 3 per 45,000 rows on the pool, that is 1.5 to 2 SEs:
   *directionally suggestive*. The gate held both of them every time (section 5.5).
5. **The shipped model is a typical member of its seed family (refines AUD-16).** On the shipped test split it beats
   all four retrains by 0.010 to 0.037 (0.8887 vs 0.8785, 0.8514, 0.8607, 0.8738, which reproduces `confidence.json`
   exactly). In population it ranks third of five (0.9085 vs 0.9116, 0.9103, 0.8893, 0.8784). Its lead on the shipped
   split is a draw specific to that split, not a better model. *Directionally suggestive*: the pool's paired SD is
   about 0.003, so the 0.002-0.003 gaps to the two better seeds are within noise, while the 0.010-0.037 test-split
   leads are not mirrored in population.

### 5.3 Power: what can 58 test frauds detect?

Two-sided alpha 0.05, 80% power. Sources: `claims/claims.json` (`power`), `gate/summary.json`.

| Comparison | SE or SD of the difference | Minimum detectable effect |
|---|---|---|
| one recall against a fixed value (recall about 0.91) | 0.037 | **0.103** (6 frauds) |
| one PR-AUC against a fixed value | 0.035 | 0.098 |
| PR-AUC, two models on *different* test sets (e.g. temporal vs random split) | 0.049 | **0.138** |
| PR-AUC, paired: booster vs forest on the same split | 0.044 | 0.123 |
| PR-AUC, paired: hardened vs champion | 0.034 | 0.095 |
| PR-AUC, paired: two retrains of the same recipe (gate simulation) | 0.015 to 0.017 | **about 0.044** |
| recall, paired (exact McNemar), discordance 5% or 10% of frauds | n/a | **none**: no difference reaches 80% power |
| recall, paired, discordance 15% / 20% / 30% / 40% | n/a | 0.141 / 0.165 / 0.204 / 0.239 |

Observed discordance (share of the 58 frauds caught by exactly one model): booster vs forest 12%, hardened vs champion
8.6%, booster vs regression 47%. So no recall comparison in the project between similar models can reach 80% power on
this split, whatever the true difference. A recall difference becomes detectable only if two models disagree on at
least 9 frauds and nearly all of those disagreements go one way.

### 5.4 The README's comparative claims, with Holm and Benjamini-Hochberg

29 of the 33 comparisons in the README summary block (`<!-- summary:start -->`; REPORT.md's executive summary is the
same text) can be tested from the saved models and artifacts. For a claim known only from marginal counts, `p_low` is
the most favourable pairing (every discordant fraud on one side) and `p_used` the unpaired test. Holm and BH are
applied across all 29. File: `experiments/results/a03-statistics/claims/claims_table.csv`.

| ID | README bullet: claim | Effect | Test (n) | p_low | p_used | Holm | BH | Strength |
|---|---|---|---|---|---|---|---|---|
| R1 | Model: booster beats forest on validation PR-AUC | +0.160 | paired bootstrap (59 frauds) | 0.001 | 0.001 | 0.021 | 0.003 | convincing |
| R2 | Scorecard: booster best on PR-AUC (vs forest, test) | +0.144 | paired bootstrap (58) | 0.001 | 0.001 | 0.021 | 0.003 | convincing |
| R3 | Scorecard: booster best on recall (vs forest) | +0.086 | McNemar 6 vs 1 | 0.125 | 0.125 | 1 | 0.21 | highly uncertain |
| R4 | Scorecard: booster loses on precision (0.576 vs 0.608) | -0.032 | paired bootstrap | 0.50 | 0.50 | 1 | 0.51 | highly uncertain |
| R5 | Scorecard: booster best on attack recall (vs forest) | +0.052 | McNemar 6 vs 3 | 0.51 | 0.51 | 1 | 0.51 | highly uncertain |
| R6 | Scorecard: booster loses on privacy (MI AUC 0.538 vs 0.482) | +0.056 | unpaired Mann-Whitney (58+58) | 0.47 | 0.47 | 1 | 0.50 | highly uncertain |
| R7 | Scorecard: booster loses on boundary distance | n/a | distance saturates at 1 (AUD-13) | | | | | unsupported |
| R8 | Features: removing balance errors costs 0.408 PR-AUC | -0.408 | unpaired bound | 2e-6 | 2e-6 | 4e-5 | 1e-5 | convincing (a generator artifact, AUD-20) |
| R9 | Training: balanced + tuned cheapest (89 vs 100 at 0.5) | -11 | paired bootstrap, same model | 0.001 | 0.001 | 0.021 | 0.003 | convincing |
| R10 | Training: ... and cheaper than cost weighting at 0.5 (89 vs 102) | -13 | different models; FN 5 vs 9 alone p in [0.13, 0.25] | | | | | highly uncertain |
| R11 | Evasion: small_amounts cuts recall 0.91 to 0.22 | -0.690 | McNemar 0 vs 40 | 2e-12 | 2e-12 | 5e-11 | 5e-11 | convincing |
| R12 | Evasion: adversarial training recovers it to 0.78 | +0.552 | McNemar 35 vs 3 | 7e-8 | 7e-8 | 2e-6 | 1e-6 | convincing (seen attacks, AUD-14) |
| R13 | Novelty: OOD detector catches combined_attack | -0.052 | McNemar, same frauds before and after (0 vs 3) | 0.25 | 0.25 | 1 | 0.32 | **unsupported** (STAT-09) |
| R14 | Calibration: ECE 0.0019 to 0.0002 | -0.0016 | paired bootstrap | 0.007 | 0.007 | 0.11 | 0.014 | suggestive (ECE degenerate, AUD-10; Brier p 0.007) |
| R15 | Policy: band pays only above 85% analyst accuracy | n/a | no interval; 29 frauds in the band | | | | | highly uncertain |
| R16 | Poisoning: CASH_OUT recall 0.84 to 0.66 | -0.19 | McNemar best case / unpaired (32) | 0.031 | 0.083 | 1 | 0.16 | suggestive |
| R17 | Poisoning: PR-AUC 0.889 to 0.746 | -0.143 | unpaired (paired would be smaller) | 0.004 | 0.004 | 0.068 | 0.009 | suggestive |
| R18 | Time to detect: only ood_rate, review, backlog react | n/a | fires on a null replay (AUD-12) | | | | | unsupported |
| R19 | Feedback: full labels 0.72 vs flagged-only 0.62 | +0.103 | McNemar best case / unpaired (58) | 0.031 | 0.24 | 1 | 0.31 | suggestive at best |
| R20 | Feedback: targeted audit 0.71 vs flagged-only 0.62 | +0.086 | same | 0.063 | 0.33 | 1 | 0.38 | highly uncertain |
| R21 | Time: temporal split PR-AUC 0.938 vs random 0.889 | +0.049 | unpaired z (53 vs 58) | 0.27 | 0.27 | 1 | 0.33 | highly uncertain (MDE 0.138) |
| R22a | Segments: type disparity > 1.25 (4.19, CI [2.43, 6.07]) | | bootstrap incl. worst-group selection | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing; partly mechanical (STAT-10) |
| R22b | Segments: amount_band > 1.25 (3.99, [3.32, 4.60]) | | same | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing |
| R22c | Segments: origin_balance > 1.25 (1.54, [1.43, 1.99]) | | same | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing but mechanical: empty origins have 0 FPs; low vs high is 1.18x |
| R22d | Segments: destination > 1.25 (1.53, [1.52, 1.54]) | | same | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing but mechanical: merchants have 0 FPs, ratio = 1 / customer share |
| R22e | Segments: hour_band > 1.25 (1.44, [1.14, 2.05]) | | same | 0.14 | 0.14 | 1 | 0.22 | highly uncertain |
| R23 | Thresholds: capping moves disparity 4.19 to 2.84 | -1.34 | paired bootstrap | 0.16 | 0.16 | 1 | 0.23 | highly uncertain |
| R24 | Thresholds: ... at cost 89 to 124 | +35 (CI [-11, +86]) | paired bootstrap | 0.15 | 0.15 | 1 | 0.22 | highly uncertain |
| R25 | Privacy: forest MI AUC 0.751 > 0.5 | +0.251 | Mann-Whitney (58+58) | 3e-6 | 3e-6 | 8e-5 | 2e-5 | convincing |
| R26 | Privacy: forest leaks more than the booster (0.751 vs 0.538) | +0.213 | unpaired | 0.005 | 0.005 | 0.087 | 0.011 | suggestive |
| R27 | Release gate: hardened worse on PR-AUC (0.8345 vs 0.8887) | -0.054 | paired bootstrap | 0.10 | 0.10 | 1 | 0.18 | highly uncertain |
| R28 | Release gate: hardened worse on recall (0.862 vs 0.914) | -0.052 | McNemar 1 vs 4 | 0.38 | 0.38 | 1 | 0.42 | highly uncertain |
| R29 | Release gate: hardened worse on disparity (5.88 vs 4.19) | +1.69 | paired bootstrap incl. max selection | 0.17 | 0.17 | 1 | 0.23 | highly uncertain |

Not comparative, listed with their uncertainty:

- 49% of detected frauds are fragile: 26/53, Wilson [0.36, 0.62].
- Conformal fraud coverage 0.966: 56/58, Clopper-Pearson [0.881, 0.996], consistent with the nominal 0.98 but unable
  to distinguish it from 0.90.
- 0 of 6 injection payloads reach the LLM: Clopper-Pearson upper bound 0.46, though isolation is by construction.

Totals: 11 statistically convincing, 5 directionally suggestive, 14 highly uncertain, 3 unsupported. BH at q = 0.05
keeps 14 of the 29 testable comparisons (the 11 below plus R14, R17 and R26); Holm keeps 11. The README also makes comparisons outside this table that
were not tested here:

- the scorecard ranks 3 models on 9 axes (27 placements);
- the fairness report flags 19 groups;
- the benchmark issues 32 verdicts.

None of them carries a multiplicity adjustment.

### 5.5 The release gate under simulation (and AUD-33)

**Design** (`gate_sim.py`). Champion: `models/best.joblib`. Challengers were retrained on the champion's own
training split, as a real retrain would be, each with its threshold tuned on the champion's validation split:

- **seed_1 to seed_4:** the shipped recipe with another training seed, identical up to seed (scenario a).
- **more_data_1, more_data_2:** the recipe on the training split plus a second fresh training split, 2x rows and 546
  frauds (b, expected better).
- **half_data_1, half_data_2:** a stratified half of the training split (c, worse).
- **default_1:** the untuned `train.py` defaults (c, worse per AUD-16).
- **planted_segment:** more_data_1 with logit - 3 on rows whose destination has no prior transaction (d).
- **planted_later:** more_data_1 with logit - 3 on rows after the training window, step > 743 (e).

Population values of every check come from `release._measure` on the 1.2M-row pool, and, for the next month, on the
same pool with step + 744 (account history is unchanged by a constant shift). The **oracle** applies the gate's own
rule to population values. The gate itself (`release.checks` + `release.decide`, unchanged) ran on 30 fresh test-sized
sets (5 files x 6 sets; 60 were planned), each standing in for "the test split". A **proposed rule** was scored on the
same sets: promote if the one-sided 95% lower bound of the stratified paired bootstrap difference exceeds -0.02 for
PR-AUC and -0.05 for recall. The margins are round numbers, written after the population values were known but
before the rule's decisions were computed, and not tuned afterwards.

Champion in population: PR-AUC 0.9085, recall 0.944 at 0.605, attack recall 0.567, ECE 0.0020, disparity 4.97.
Files: `gate/population.json`, `gate/summary.json`, `gate/decisions_3001_3005.csv`, `gate/sequence_3001_3005.csv`.

| Challenger | Threshold | Population delta vs champion: PR-AUC / recall / attack recall | Oracle | Gate promote rate [Wilson 95%] | Checks failed most | Proposed rule |
|---|---|---|---|---|---|---|
| seed_1 | 0.939 | +0.002 / -0.034 / -0.225 | hold | 0/30 [0, 0.11] | attack 100%, recall 77% | 0.07 |
| seed_2 | 0.974 | -0.030 / -0.069 / -0.334 | hold | 0/30 [0, 0.11] | attack 100%, recall 90%, PR-AUC 83% | 0.00 |
| seed_3 | 0.962 | -0.019 / -0.042 / -0.253 | hold | 0/30 [0, 0.11] | attack 100%, recall 70%, PR-AUC 70% | 0.07 |
| seed_4 | 0.852 | +0.003 / -0.023 / -0.147 | hold | 0/30 [0, 0.11] | attack 100%, disparity 53% | 0.13 |
| more_data_1 | 0.915 | **+0.014** / -0.001 / -0.047 | hold | **7/30 = 0.23** [0.12, 0.41] | attack 60%, disparity 20% | 0.37 |
| more_data_2 | 0.941 | +0.005 / -0.001 / -0.110 | hold | 1/30 = 0.03 [0.01, 0.17] | attack 97%, PR-AUC 37% | 0.27 |
| half_data_1 | 0.866 | -0.036 / -0.047 / -0.275 | hold | 0/30 [0, 0.11] | attack 100%, PR-AUC 93% | 0.00 |
| half_data_2 | 0.832 | -0.133 / -0.062 / -0.162 | hold | 0/30 [0, 0.11] | PR-AUC 100%, attack 100% | 0.00 |
| default_1 | 0.123 | -0.015 / -0.069 / -0.181 | hold | 0/30 [0, 0.11] | attack 100%, recall 83% | 0.07 |
| planted_segment | 0.915 | -0.010 / -0.080 / -0.140; new-destination recall 0.715 vs 0.893 for its base | hold | 0/30 [0, 0.11] | recall 97%, attack 93% | 0.00 |
| planted_later | 0.915 | as more_data_1 in the window; **next-month recall 0.775 vs the champion's 0.931** | hold | 7/30 = 0.23 (identical to more_data_1) | as more_data_1 | 0.37 |

What this shows:

1. **No false promotions of worse models** (0 of 150 decisions on seed_2, seed_3, both half-data models and the
   defaults). The decisions share test sets, so the honest bound is per challenger: 0 of 30, Wilson upper bound 0.11.
   The gate is safe in that direction. *Statistically convincing.*
2. **It essentially cannot promote.** The recall-under-attack check fails in 100% of the decisions on every
   equivalent retrain. Both it and the recall check compare each model at its *own* validation-tuned threshold, and
   the champion's 0.605 is the lowest of the nine shipped-recipe models trained on its data (the others range from
   0.83 to 0.97). So the champion
   wins the threshold-dependent checks by the luck of its threshold. Applied to population values, the gate's rule
   holds all 11 challengers, including the two with higher population PR-AUC and two retrains whose population cost
   looks lower (section 5.2). The best challenger gets through 23% of the time, and then only on test sets where
   its attack recall happens to look good.
3. **The PR-AUC tolerance (0.005) is a third of the paired noise.** The SD of a test-split PR-AUC difference between
   two retrains is 0.015 to 0.017 (the bootstrap estimates it well: 0.013 to 0.017). So the PR-AUC check passes an
   equivalent retrain 70% to 73% of the time (seed_1, seed_4: population difference +0.002 / +0.003) and fails it
   otherwise by chance. 67% to 100% of PR-AUC holds would be labelled "within noise" by the gate's own annotation.
4. **(d) and (e): the gate cannot see either defect, by design.** It checks no per-segment recall and nothing
   outside the test window. planted_later's in-window scores are identical to more_data_1's, so its verdicts are
   identical (7/30 promoted). Its next-month recall is 0.775, against 0.931 for the champion. The planted segment
   defect (logit - 3, chosen a priori) turned out strong enough to lower overall recall by 0.08, so the gate held
   planted_segment through the overall recall check. That is incidental, not segment detection. I did not re-tune the
   defect after seeing the result. A weaker defect that keeps overall recall within tolerance (at most a 4-point drop
   on new-destination recall, from the population numbers) would be invisible to the gate.
5. **AUD-33 quantified.** When a challenger at or below the champion passes the PR-AUC check, its test PR-AUC on that
   same split is higher than its average over all splits by +0.004 (seed_4) to +0.046 (half_data_1); about +0.027 for
   seed_2 and seed_3, +0.019 for the defaults. A report that quoted the promoted model's test number from the deciding
   split would overstate it by that much. Because the full gate almost never promotes, the realised effect here is
   small: +0.002 for more_data_1's seven promotions. Gating the four equivalent retrains one after another on the
   same split never replaced the champion (0 of 30 sets).
6. **The proposed rule** promotes the better model 37% of the time and worse ones at most 7% (2 of 30 for default_1,
   whose recall deficit, 0.069, exceeds the 0.05 margin). It is honest about noise but underpowered at 58 frauds. To
   certify non-inferiority within 0.02 PR-AUC with 80% power for an equivalent challenger, the paired SD must fall to
   0.02 / 2.49 = 0.008. That needs about 58 x (0.016 / 0.008)^2, roughly 230 frauds in the gate split: about 180,000
   rows at 0.13%.

### 5.6 Benchmark verdicts that the evidence does not support

From the committed `benchmarks/results/benchmark-v1/within.json`: real-anonymized `ulb_creditcard`, synthetic-from-real
`baf_base`, and the synthetic `handbook_sim` and `synthetic_paysim`. Computed in `claims.py` (`benchmark_verdicts`).

**C1 "random split overstates PR-AUC vs temporal" is decided by interval overlap** (`report.py:72-76`). Two 95%
intervals of similar width fail to overlap only when the difference is about 2.8 SE, a test at alpha of roughly 0.006.
Below, a z-test of the difference, with SE from each interval's width. The two test sets share rows, so the true SE is
smaller and these p-values are conservative.

| Dataset | Random - temporal (seed 0) | p | Same sign on seeds 1, 2? | Verdict with a difference test | Published |
|---|---|---|---|---|---|
| baf_base | -0.024 | **0.013** | yes (-0.021, -0.025) | **contradicted** (temporal higher) | inconclusive |
| synthetic_paysim | -0.129 | 0.042 | yes, but small (-0.017, -0.012) | borderline; seed 0 is an outlier | inconclusive |
| handbook_sim | -0.015 | 0.15 | yes | inconclusive | inconclusive |
| ulb_creditcard | -0.032 | 0.64 | yes | inconclusive | inconclusive |

So "inconclusive at these test sizes" in the README is wrong for BAF: there the temporal split scores *higher*.
Pinned by the strict expected-failure test `test_benchmark_c1_verdict_uses_a_test_of_the_difference`.

**C7 "PR-AUC is stable across seeds (sd < 0.02)" compares a 3-seed SD with 0.02 without an interval.** Chi-square 95%
intervals for the SD (normal model, 2 degrees of freedom):

| Dataset | sd | 95% CI | Verdict with the interval | Published |
|---|---|---|---|---|
| ulb_creditcard (real) | 0.0213 | [0.011, 0.134] | **inconclusive** | contradicted |
| synthetic_paysim | 0.0514 | [0.027, 0.323] | contradicted | contradicted |
| baf_base | 0.0031 | [0.0016, 0.0197] | holds (barely) | holds |
| handbook_sim | 0.0009 | [0.0005, 0.0055] | holds | holds |

The README's "PR-AUC is not stable across seeds on the real data" is unsupported. Pinned by
`test_benchmark_c7_verdict_accounts_for_three_seed_uncertainty`.

The 32 verdicts are not adjusted for multiplicity. The ones that "hold everywhere" (C3: calibration improves Brier;
C6: abstention lowers the error rate) have intervals so far from zero that any adjustment keeps them.

## 6. Claims invalidated or weakened

- **"95% CI ... recall's is [0.83, 0.98]"** as a 95% interval. The procedure covers 87% for this model
  (STAT-02). The interval printed for the shipped split does contain the truth (0.938).
- **"differences smaller than that are noise"** (README "Confidence" bullet). The yardstick is wrong in both
  directions: paired differences are far less noisy (STAT-04), and rerun-to-rerun differences include model variation
  the interval omits (STAT-03).
- **"Release gate: hold"** as evidence that `hardened.joblib` is worse. None of its three hold reasons is
  distinguishable from noise: PR-AUC p = 0.10, recall p = 0.38, disparity p = 0.17 (R27-R29). The gate holds
  equivalent and better models just as reliably (STAT-01).
- **"Capping per-segment FPR moves disparity 4.19 -> 2.84 at cost 89 -> 124"**. Neither change is distinguishable
  from zero on this split (p = 0.16 and 0.15; cost difference 95% CI [-11, +86]).
- **"5 of 5 segments exceed the 1.25x line"**. Hour band is not supported (p = 0.14). Destination and origin balance
  exceed the line mechanically, because one of their groups (merchants, empty origins) never carries fraud and is
  never flagged (STAT-10).
- **"The OOD detector ... catches combined_attack"**. The attack *lowers* the detector's flag rate on the same frauds
  (19 to 16 of 58); the "catch" compares attacked frauds with legitimate traffic (STAT-09).
- **Benchmark: "inconclusive" for random-vs-temporal on BAF** (it is contradicted, p = 0.013), and **"PR-AUC is not
  stable across seeds on the real data"** (unsupported with 3 seeds) (STAT-05, STAT-06).
- **Scorecard placements** on recall, precision, attack recall and privacy vs the runner-up: none is distinguishable
  from a tie (p 0.12 to 0.51).
- **Prior audit, AUD-18 / E18**: its ratio intervals for destination [1.12, 2.10] and origin balance [1.01, 2.35]
  were too wide, because they held the overall FPR fixed while it shares every false positive with the worst group.
  Resampled, they are [1.52, 1.54] and [1.43, 1.99]. The flags are robust, but for a mechanical reason.

## 7. Claims that survived

- The bootstrap SE of PR-AUC is accurate for the fixed model (0.0324 vs a true sampling SD of 0.0323). Point
  estimates are unbiased at 58 frauds (bias +0.0003 +/- 0.0017 for PR-AUC).
- The shipped test split is an ordinary draw: the shipped PR-AUC, recall and precision intervals all contain the
  population values. The prior audit's class-A rating of the intervals (row 3 of its claims table) is right about the
  width, but not about the recall interval's coverage.
- Large effects (Holm-adjusted p < 0.05):
  - booster vs forest on PR-AUC (validation and test);
  - the balance-error ablation (on synthetic data, where the generator writes that rule, AUD-20);
  - the cost-tuned threshold vs 0.5 for the same model;
  - small_amounts evasion;
  - recovery by adversarial training on the attacks it was trained on (AUD-14);
  - the TRANSFER and amount-band disparity flags;
  - the forest's membership leak.
- Calibration improves Brier (paired p = 0.007; CI of the change [-0.00085, -0.00045]).
- The gate never promoted a worse model (0/30 per challenger).
- Out of time on this synthetic data, the time features do no measurable harm: next-month population PR-AUC 0.912
  vs 0.909 (STAT-15; consistent with AUD-07's "latent").

## 8. Open uncertainties

- **Synthetic only.** Every number is on the project's own generator. The real-data dataset (`ulb_creditcard`) enters
  only through the benchmark verdicts in section 5.6.
- **The pool's own error.** The 1.2M-row pool used for the gate and seed experiments has an absolute PR-AUC SE of
  about 0.007: the champion scores 0.9085 there vs 0.8939 on 18M rows. Oracle verdicts depend on paired differences
  (SE about 0.003 for PR-AUC). Every oracle hold rests on at least one check that fails by a wide margin: attack recall
  falls short by 0.047 to 0.33 against a tolerance of 0.02. The closest call is more_data_1, held on attack recall
  alone (-0.047). seed_4's recall shortfall (-0.023 vs -0.02) is within noise of the boundary but does not decide its
  verdict.
- **Small seed designs.** The variance components rest on 3 to 4 degrees of freedom each, and their intervals span a
  factor of five. The training-seed SD (0.015) is the best-determined number, with 4 df.
- **30, not 60, gate test sets.** Per-challenger promote rates have Wilson intervals about +/- 0.15 wide.
- **Hyperparameter search not repeated.** Rerun variability excludes the 12-trial search, which AUD-16 shows adds a
  winner's-curse effect on validation.
- **Bracketed p-values.** For claims known only from published counts (poisoning, feedback) the true p lies between
  the two ends of the bracket only if the two models' errors are not negatively correlated.
- **The disparity bootstrap holds the segment bins fixed** (`amount_band` quantiles and the origin-balance median are
  recomputed per frame in the project, AUD-37), and a bootstrap of a maximum over groups is itself biased upward.
  The p-values for "ratio > 1.25" are therefore somewhat optimistic for the claim.
- **The planted defects are constructed**, not learned. They show what the gate cannot see, not how often such
  models arise.

## 9. Proposals (methodology changes, not applied)

- **P1. Gate on a dedicated split, threshold-free, with paired intervals (STAT-01, STAT-14, AUD-33).**
  - Compare PR-AUC, and recall at a matched alert rate (each model at the threshold that flags the same share of the
    gate split), by the one-sided lower bound of a stratified paired bootstrap against a stated non-inferiority
    margin. `stats.CellBootstrap` does this in well under a second.
  - Drop own-threshold recall and recall-under-attack from the gate, or compare them at matched alert rates.
  - Give the disparity check its paired bootstrap (R29 shows how), and drop ECE (AUD-10).
  - Size the gate split for the margin: about 230 frauds for a 0.02 PR-AUC margin (section 5.5).
  - Add a per-segment recall check (new destinations) and an out-of-time window, which the gate cannot see today.
- **P2. Intervals that cover (STAT-02, STAT-07, STAT-08).**
  - Recall and other proportions at a fixed threshold: Wilson or Clopper-Pearson on k of n frauds
    (`stats.wilson_interval`).
  - PR-AUC: BCa on a label-stratified bootstrap (`stats.bca_interval` with `stats.jackknife_average_precision`), or at
    least B >= 2,000.
  - Every metric: stratify the bootstrap by label, as the split is stratified.
  - Expected effect on the README: the recall interval for 53/58 becomes Wilson [0.81, 0.96] instead of [0.83, 0.98];
    PR-AUC moves slightly down.
- **P3. Report rerun variability and re-tune thresholds honestly (STAT-03, STAT-16).**
  - Report the spread over at least 5 training seeds of the *population* or held-out metric next to the bootstrap
    interval.
  - Choose the cost threshold with more validation frauds, or by smoothing the validation cost curve (for example
    averaging over bootstrap resamples of validation), since 59 frauds put it anywhere between 0.40 and 0.98.
- **P4. Replace "differences smaller than that are noise" (STAT-04)** with the paired SD of the comparison actually
  made (`confidence.paired_bootstrap` already computes it).
- **P5. Benchmark verdicts (STAT-05, STAT-06).** Decide C1 and C2 from an interval of the difference (paired where
  the test sets overlap). Give C7 a chi-square or bootstrap interval for the SD with at least 5 seeds. Adjust the 32
  verdicts with BH, or report them as descriptive.
- **P6. README comparative claims (STAT-13).** Print each comparison's p-value or interval next to it. Drop or
  qualify the 14 highly uncertain ones and the 3 unsupported ones (table in 5.4). Hold the family-wise error with Holm
  when a bullet claims a ranking.

## 10. Reproduction

All commands run from the worktree root with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`.
Fresh files are cached under `scripts/sprint/a03-statistics/_cache/` (about 400 MB, not committed; regenerated
on demand).
Times were measured under load average 30 to 60.

```bash
$PY scripts/sprint/a03-statistics/fresh.py                       # 0 exit = in-memory pipeline reproduces the shipped split
$PY scripts/sprint/a03-statistics/coverage.py run --start 1001 --stop 1021   # three batches of 20 files, ~3 min each
$PY scripts/sprint/a03-statistics/coverage.py run --start 1021 --stop 1041
$PY scripts/sprint/a03-statistics/coverage.py run --start 1041 --stop 1061
$PY scripts/sprint/a03-statistics/coverage.py analyse            # -> experiments/results/a03-statistics/coverage/summary.json
$PY scripts/sprint/a03-statistics/pool.py                        # 1.2M-row pool (seeds 900001-900004)
$PY scripts/sprint/a03-statistics/gate_sim.py train              # 10 fits; ~10-15 min under load
$PY scripts/sprint/a03-statistics/gate_sim.py population
$PY scripts/sprint/a03-statistics/gate_sim.py run --files 3001 3002 3003 3004 3005
$PY scripts/sprint/a03-statistics/gate_sim.py analyse            # -> gate/summary.json
$PY scripts/sprint/a03-statistics/seed_variance.py run --factor split --seeds 1 2 3
$PY scripts/sprint/a03-statistics/seed_variance.py run --factor data --seeds 2001 2002 2003
$PY scripts/sprint/a03-statistics/seed_variance.py analyse       # needs gate_sim.py train first (seed challengers)
$PY scripts/sprint/a03-statistics/claims.py                      # -> claims/claims.json
$PY scripts/sprint/a03-statistics/claims_table.py                # -> claims/claims_table.csv
$PY -m pytest -q tests/test_sprint_stats.py tests/test_sprint_stats_regressions.py
```

Tests added: `tests/test_sprint_stats.py` (13 tests) checks exactness against scikit-learn and brute force, and
Monte-Carlo or exact coverage on known distributions: Wilson / Clopper-Pearson, percentile vs BCa tails,
binormal PR-AUC, Holm FWER, BH FDR and McNemar power. `tests/test_sprint_stats_regressions.py` holds the
STAT-11 regression test and two strict expected-failure tests (STAT-05, STAT-06).
