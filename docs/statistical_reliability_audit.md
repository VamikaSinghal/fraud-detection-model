# Statistical reliability audit (sprint a03-statistics)

_Branch `sprint/a03-statistics`. Every number below is on **synthetic PaySim-shaped data** from
`fraud_detection.synth` (the project's own generator) unless the line says otherwise; none of it is a statement about
real fraud. Each number comes from a command in section 10 or from the file named next to it. Results:
`experiments/results/a03-statistics/`; provenance records: `experiments/registry/a03-statistics/`._

_Corrected after an independent verification (section 11, branch `sprint/a03-statistics-fix`). One conclusion was
refuted and is withdrawn: the benchmark's C1 verdict on `baf_base` is not shown to be wrong (STAT-05). Several
statements were narrowed to what the evidence shows: the release gate's near-total hold is a property of this
champion's low threshold, not of the gate (STAT-01); the combined attack does not raise the OOD flag rate (the first
version said it lowered it; STAT-09); the "mechanical" criterion for segment flags now covers `amount_band`
(STAT-10); the claims totals keep the testable and untestable claims apart (STAT-13). Numbers the verifier measured
are attributed to it. The correction pass added one script that reads committed files only (`corrections.py`,
section 10)._

## 1. Summary: what matters most

1. **The release gate's verdict turns on the two models' validation-tuned thresholds, in either direction.** Models
   trained with the shipped recipe on the shipped data, differing only in training seed, get validation-tuned
   thresholds from 0.61 to 0.97 (59 validation frauds decide them). The gate compares recall and recall-under-attack
   at each model's *own* threshold, and the shipped champion's 0.61 is the lowest of the nine shipped-recipe models
   trained on its data. Against *this* champion, the gate's own rule applied to *population* values (a fresh 1.2M-row
   pool) holds all eleven challengers. That includes two trained on twice the data that score higher on population
   PR-AUC (+0.014; +0.005 is within about two pool SEs) and two retrains whose population cost looks lower (by 1.5 to
   2 SEs). On 30 fresh test-sized sets the gate promoted the equivalent retrains 0 of 120 times and the best challenger
   7 of 30 times; the attack-recall check failed in every equivalent-retrain decision. That near-total hold is a
   property of this champion and its low threshold, not of the gate. Replaying the same recorded measurements with
   one of the four seed retrains as champion (thresholds 0.85 to 0.97), the gate promotes the best challenger 24 to 28
   times in 30, and it also promotes challengers that are worse in population on PR-AUC and cost: 12 of 180 such
   decisions against seed_1, for example the untuned defaults (threshold 0.12; PR-AUC -0.017, cost +17 per 45,000
   rows) 5 times in 30. Against the shipped champion no worse challenger got through (0 of 30 each, so each one's
   promote rate is at most 0.11 by Wilson), but the gate checks no FPR, precision or cost, so that is no general
   safety property. (STAT-01, HIGH, new; section 5.5; the replay was added in the correction pass.)
2. **The README's recall interval covers the truth 87% of the time, not 95%.** I checked coverage against the shipped
   model's true performance on 18 million fresh rows. The project's percentile bootstrap fails whenever 57 or 58 of the
   58 frauds are caught: with 58 of 58 the interval is [1, 1]. An independent binomial simulation by the verifier gave
   88.4%. Wilson and Clopper-Pearson cover 97%, BCa 95%. The PR-AUC interval has the right width but sits slightly too
   high (92.5%). The precision interval is about a third too wide (98.9%), because the bootstrap does not stratify
   while the split does. (STAT-02, STAT-07, STAT-08; section 5.1.)
3. **"Differences smaller than that are noise" uses the wrong yardstick.** The README sentence compares differences
   with a single model's interval (width 0.145). Two retrains of the same recipe compared on one test split differ
   with SD 0.015 (paired), a 95% noise band of about +/- 0.03, so the sentence treats as noise differences two to
   five times larger than paired noise. Re-running the pipeline changes the model itself, and the interval ignores
   that entirely. Training seed alone moves population
   PR-AUC with SD 0.015, and recall at the validation-chosen threshold by up to 7 points. (STAT-03, STAT-04;
   section 5.2.)
4. **Of the 33 comparisons in the README summary block, 29 can be tested, and 11 of those survive Holm
   adjustment.** Of the 29 testable, 5 are directionally suggestive, 12 highly uncertain and 1 unsupported (the OOD
   claim); the 4 that cannot be tested are 2 highly uncertain and 2 unsupported. Among the highly uncertain:
   per-segment threshold capping changing disparity (4.19 to 2.84, p = 0.16) and cost (89 to 124, p = 0.15), and all
   three reasons the gate gives for holding the hardened model (p = 0.10, 0.38, 0.17). (STAT-13, extends AUD-17;
   sections 5.3-5.4.)
5. **One benchmark verdict is unsupported; a second suspicion was refuted.** C7 says PR-AUC is "not stable across
   seeds on the real data" from three seeds (sd 0.0213 against a 0.02 line; the 95% interval of the SD is
   [0.011, 0.134]), which is unsupported; a strict expected-failure test pins it (STAT-06). (Orchestrator's note,
   26 December: fixed in the merge of `sprint/orch-c7-fix` (`ceead1f`). C7 is now decided by that interval, and the
   regenerated `reports/benchmark_datasets.md` calls `ulb_creditcard` inconclusive and `synthetic_paysim`
   contradicted, its interval [0.027, 0.323] excluding 0.02; the test is an ordinary test. P5 is half met: the
   benchmark still has three seeds, not the five P5 asks for, until it is rerun.) C1 calls a difference only
   when two 95% intervals do not overlap, a test at about alpha 0.006 rather than 0.05. On `baf_base` a z-test of the
   difference gives p = 0.013 with temporal ahead, and the first version of this audit called the published
   "inconclusive" wrong. The independent verification refuted that: the result fails Holm (0.051) and
   Benjamini-Hochberg across the four C1 tests; the temporal test set has more fraud (1.40% against 1.10%) and PR-AUC
   rises with prevalence, while the prevalence-free ROC-AUC favours the random split on all three seeds (0.894-0.895
   against 0.889-0.891); and the three seeds reuse the same two frozen test sets. "Inconclusive" stands. (STAT-05,
   refuted; section 5.6.)
6. Smaller findings. Four of the five flagged segments contain groups with neither a test fraud nor a false positive
   (merchant destinations, empty origins, CASH_IN / PAYMENT / DEBIT, the two smallest amount quintiles), which inflates
   the ratio against the overall FPR. Without those groups, destination and origin balance fall to 1.00 and 1.08,
   under the 1.25 line, while type and amount band stay above it at 1.81 and 2.39 (point values, no interval); hour
   band was not supported to begin with (STAT-10). The combined attack does not raise the OOD detector's flag rate on
   the same frauds (19 of 58 flagged before it, 16 after, p = 0.25), so the detector does not "catch" the attack
   (STAT-09). Two reports quote different attack recalls for the same model (STAT-12). One clear bug was fixed:
   `confidence.md` printed "300 bootstrap resamples" whatever `--boot` was (STAT-11).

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
| `benchmark.report._three` / `_unpaired` / C7 / C8 (`benchmark/report.py:62-138`) | the eight "holds / contradicted / inconclusive" verdicts | n/a | n/a | n/a | C3, C5, C6: interval of a difference vs 0; **C1, C2: non-overlap of two 95% intervals** (about alpha 0.006); **C7: a 3-seed SD vs 0.02 with no interval** (a chi-square 95% interval for the SD since `ceead1f`, STAT-06); C8: lower bound > -0.05 | n/a | C1, C2 unpaired |
| `monitor` (`monitor.py:26, 53-67, 98-140`) | alert-rate shift; drift | n/a | n/a | n/a | binomial z with \|z\| > 3 (two-sample since the monitoring study A07; one-sample when this audit was written); PSI > 0.10 / 0.25 with no sampling distribution | n/a | n/a |
| `fairness.audit` (`fairness.py:83-102`) | disparity flag | n/a | n/a | n/a | point ratio > 1.25, no interval (AUD-18) | n/a | n/a |
| `conformal.fit_quantiles` | split-conformal sets | n/a | class-conditional | n/a | finite-sample quantile (a coverage guarantee, not a CI) | raw score | n/a |
| `scripts/audit_reproduce.py` | Wilson intervals (E18 and others), destination-cluster bootstrap (E08), paired bootstrap (E09) | row / destination | no | 300 | percentile, Wilson | fixed | E09 paired |

Nothing in the project refits the threshold or the calibrator inside a resample. Every interval is therefore
conditional on the trained model and its validation-chosen operating point. That is a legitimate estimand: how well
does *this* model, at *this* threshold, do on new data? But it is not the uncertainty of the pipeline (section 5.2),
and the README sentence "differences smaller than that are noise" (generated by `report.py:89-93`) treats it as if it
were.

## 4. Findings

Severity is about the effect on conclusions or decisions. "New" means not in `docs/audit_findings.json`.

| ID | Finding | Severity | Evidence | Reproduce | Status | Independent verification |
|---|---|---|---|---|---|---|
| STAT-01 | Release gate: its verdict turns on the two models' validation-tuned thresholds. Thresholds of equivalent retrains range 0.61 to 0.97. Against the shipped champion (0.605, the lowest of nine), the gate's own rule on population values holds all 11 challengers, including the 2x-data models (+0.014 / +0.005 population PR-AUC); observed promote rate 0/120 equivalent retrains, 7/30 best challenger, 0/30 for each of the five worse ones (Wilson upper bound 0.11 each, against this champion only); attack-recall check fails 100% for retrains. With a seed retrain as champion (0.85 to 0.97), the same gate on the same 30 sets promotes the best challenger 24-28/30 and challengers worse in population on PR-AUC and cost in up to 12 of 180 decisions (default_1 5/30 against seed_1). The gate has no FPR, precision or cost check | HIGH (new; related to AUD-33) | `gate/summary.json`, `gate/population.json`, `corrections/corrections.json` (`gate`); `release.py:84-121` | `gate_sim.py train / population / run / analyse`; `corrections.py` | open: proposal P1 | partially confirmed: oracle and thresholds reproduced; "cannot promote" and "safe" were stated too generally (corrected here; the replay was added in this pass) |
| STAT-02 | Recall CI (percentile bootstrap) covers 0.869 [0.831, 0.900], not 0.95; fails at 57-58 of 58 caught | MEDIUM (new) | `coverage/summary.json`; `confidence.py:50-72` | `coverage.py run ...; coverage.py analyse` | open: proposal P2 | confirmed (independent binomial simulation: coverage 0.884) |
| STAT-03 | Rerun variability is not in any reported interval: training seed alone moves population PR-AUC with SD 0.015 and recall at own threshold by up to 0.07; the validation-tuned threshold ranges from 0.40 to 0.98 over 11 runs of the shipped recipe and costs 2-20% over the population-optimal one | MEDIUM (new; extends AUD-16 / AUD-17) | `seed_variance/summary.json` | `seed_variance.py run / analyse` | open: proposal P3 | partially confirmed: thresholds and population PR-AUCs traced to the files; SD and its interval not recomputed by the verifier (recomputed in the correction pass from the stored values: 0.0149 [0.0090, 0.0429], `corrections.json`, `seed_sd`) |
| STAT-04 | README: "differences smaller than that are noise" compares a difference with one model's interval (width 0.145); the paired SD of a difference between equivalent retrains is 0.015 (95% band +/- 0.03); an unpaired difference has SD sqrt(2) x 0.032 = 0.046 (band +/- 0.09) | MEDIUM (new) | `report.py:89-93`; `gate/summary.json` (`sd_test_delta_pr_auc`) | `gate_sim.py analyse` | open (report text not owned) | confirmed |
| STAT-05 | Benchmark C1 decides by interval overlap, a test at about alpha 0.006 (this point stands). **Refuted**: the first version's conclusion that `baf_base` should be "contradicted" (p = 0.013, same sign on 3 seeds). The gap fails Holm (0.051) and BH across the four C1 tests; the test sets differ in fraud prevalence (temporal 1.40%, random 1.10%) and ROC-AUC favours random (0.894-0.895 vs 0.889-0.891); the 3 seeds reuse the same frozen test sets. No C1 verdict changes under an adjusted difference test | LOW (was MEDIUM; conclusion withdrawn) | `benchmark/report.py:72-76`; `claims/claims.json` (`benchmark_verdicts`); `corrections/corrections.json` (`c1`) | `corrections.py`; `pytest tests/test_sprint_stats_regressions.py -k c1` (ordinary test of the evidence) | conclusion withdrawn; strict xfail removed | refuted (as a conclusion); arithmetic reproduced |
| STAT-06 | Benchmark C7 has no interval: the README's "not stable across seeds on the real data" rests on sd 0.0213 from 3 seeds, 95% CI [0.011, 0.134]; the 3 seeds vary only the model, on fixed test sets | MEDIUM (new) | `benchmark/report.py:126-128`; README line 147 | `pytest ... -k c7` (strict xfail until `ceead1f`, an ordinary test since) | fixed in the merge of `sprint/orch-c7-fix` (`ceead1f`, 26 December): C7 is decided by a chi-square 95% interval for the SD (`benchmark/report.py:150-154`, `sd_interval` at lines 89-97); the regenerated `reports/benchmark_datasets.md` gives `ulb_creditcard` inconclusive and `synthetic_paysim` contradicted (95% CI [0.027, 0.323], excluding 0.02); P5's five seeds wait for a rerun of the benchmark, which has three | confirmed |
| STAT-07 | PR-AUC CI covers 0.925 [0.893, 0.948]; misses one-sided (truth below the interval 6.1%, above 1.4%); SE accurate; BCa 0.942 | LOW (new) | `coverage/summary.json` | as STAT-02 | open: proposal P2 | partially confirmed: traced to the file, not rerun |
| STAT-08 | Precision CI 34% too wide (coverage 0.989): unstratified bootstrap vs stratified split; stratified bootstrap 0.944 | LOW (new) | `coverage/summary.json` | as STAT-02 | open: proposal P2 | partially confirmed: traced to the file, not rerun |
| STAT-09 | "OOD catches combined_attack" used legitimate traffic as the baseline; on the same 58 frauds the attack does not raise the flag count (19 flagged before it, 16 after; McNemar 0 vs 3, p = 0.25) | LOW (new) | `claims/claims.json` (`ood_combined_attack`); `models/ood.json` | `claims.py` | rule fixed by the defense study A05 (`ood.shift_verdicts`, `ood.py:129-143`: an attack built from the test frauds counts as caught only if flagged more often than the same frauds unattacked; commits 467e3c9, 9e70ce6); the committed README still says it "catches ... combined_attack" (line 103) until the documents are regenerated | confirmed (wording corrected from "lowers" to "does not raise") |
| STAT-10 | Segment disparity flags: 4 of 5 flagged segments contain groups with neither a test fraud nor a false positive (merchant destinations; empty origins; CASH_IN, PAYMENT, DEBIT; the two smallest amount quintiles), which inflates the worst-group / overall FPR ratio. Without them: destination 1.00 and origin balance 1.08 (mechanical: under 1.25); type 1.81 and amount band 2.39 (partly mechanical: still above 1.25; point values, no interval); hour band unchanged at 1.44 (not supported, p = 0.14). AUD-18's E18 intervals were too wide because they held the overall FPR fixed | LOW (new; refines AUD-18) | `claims/claims.json` (`fairness`); `models/fairness.json`; `corrections/corrections.json` (`fairness`) | `claims.py`; `corrections.py` | open (not owned) | partially confirmed: zero-FP groups confirmed; amount band had been left out of the criterion (corrected here); resampled intervals not rerun |
| STAT-11 | `confidence.md` said "300 bootstrap resamples" whatever `--boot` was | LOW | `confidence.py:113-117, 178` | `pytest tests/test_sprint_stats_regressions.py -k resample` | **fixed** with a regression test | confirmed: the test fails with the fix reverted |
| STAT-12 | Same metric, two values: recall under the combined attack 0.5345 (`confidence.md`) vs 0.5517 (`release.md`, `scorecard.json`) for the same model and frauds (two attack draws) | LOW (new) | `confidence.py:165`, `adversarial.py:126-139` | read the two reports | open (cosmetic) | confirmed |
| STAT-13 | README comparative claims: 33 in the summary block, 29 testable; 11 of the 29 survive Holm. Of the 29: 5 suggestive, 12 highly uncertain, 1 unsupported; of the 4 untestable: 2 highly uncertain, 2 unsupported. The highly uncertain include threshold capping and all three of the gate's hold reasons for the hardened model | MEDIUM (confirms AUD-17 with a full table) | `claims/claims_table.csv` | `claims.py; claims_table.py` | open | partially confirmed: table internally consistent; the totals mixed the two bases (corrected here); p-values not rerun |
| STAT-14 | AUD-33 quantified: when a challenger at or below the champion passes the PR-AUC check, its test PR-AUC on the deciding split is +0.004 to +0.046 above its average; with the current gate and champion promotions are too rare for this to bite | INFO (confirms AUD-33) | `gate/summary.json` (`selection_bias_*`) | `gate_sim.py analyse` | open | not checked (needs the gate simulation regenerated) |
| STAT-15 | AUD-07 checked out of time: the champion's population PR-AUC one month after the training window (step + 744) is 0.912 vs 0.909 in the window; recall 0.931 vs 0.944. Expected on this generator, which draws `step` uniformly at random for legitimate and fraud rows alike (`synth.py:137, 160`), so the check carries little information | INFO (consistent with AUD-07's "latent"; little information on this generator) | `gate/population.json` | `gate_sim.py population` | n/a | partially confirmed: values traced; "expected on a stationary generator" added here |
| STAT-16 | AUD-16's "the shipped 0.889 is above every other seed" is a property of the test split, not of the model: in population the champion is third of five seeds (0.9085 vs 0.9116 / 0.9103 / 0.8893 / 0.8784) | INFO (refines AUD-16) | `seed_variance/summary.json` | `seed_variance.py analyse` | n/a | partially confirmed: traced to the file, not rerun |

File:line references are to the sprint branch at the time of the correction pass; `report.py`, `ood.py`,
`adversarial.py`, `monitor.py` and `fairness.py` changed after the first version of this audit.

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
   size depends on the true recall: at 0.938 with 58 frauds, 57 or 58 are caught 12.0% of the time
   (`corrections/corrections.json`, `recall_boundary`); a model with true recall nearer 0.9 would fare better, one
   nearer 1 worse. Wilson and Clopper-Pearson cover 97% (conservative), BCa 95%. Any percentile interval for a rate
   this close to 1 at this size would fail the same way (for example temporal recall 51/53, conformal fraud coverage
   56/58; the project gives neither an interval). *Independent verification:* a binomial model of the same procedure
   (caught frauds ~ Binomial(58, 0.938), the fraud count varying as in the unstratified row bootstrap, B = 300,
   percentile limits) gave coverage 0.884 with the truth below the interval 10.6% of the time; at 57 caught the
   interval covered 15% of the time, at 58 never. Wilson for the shipped 53/58 is [0.814, 0.963].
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
| R13 | Novelty: OOD detector catches combined_attack | -0.052 | McNemar, same frauds before and after (0 vs 3) | 0.25 | 0.25 | 1 | 0.32 | **unsupported**: the attack does not raise the flag rate (STAT-09) |
| R14 | Calibration: ECE 0.0019 to 0.0002 | -0.0016 | paired bootstrap | 0.007 | 0.007 | 0.11 | 0.014 | suggestive (ECE degenerate, AUD-10; Brier p 0.007) |
| R15 | Policy: band pays only above 85% analyst accuracy | n/a | no interval; 29 frauds in the band | | | | | highly uncertain |
| R16 | Poisoning: CASH_OUT recall 0.84 to 0.66 | -0.19 | McNemar best case / unpaired (32) | 0.031 | 0.083 | 1 | 0.16 | suggestive |
| R17 | Poisoning: PR-AUC 0.889 to 0.746 | -0.143 | unpaired (paired would be smaller) | 0.004 | 0.004 | 0.068 | 0.009 | suggestive |
| R18 | Time to detect: only ood_rate, review, backlog react | n/a | fires on a null replay (AUD-12) | | | | | unsupported |
| R19 | Feedback: full labels 0.72 vs flagged-only 0.62 | +0.103 | McNemar best case / unpaired (58) | 0.031 | 0.24 | 1 | 0.31 | suggestive at best |
| R20 | Feedback: targeted audit 0.71 vs flagged-only 0.62 | +0.086 | same | 0.063 | 0.33 | 1 | 0.38 | highly uncertain |
| R21 | Time: temporal split PR-AUC 0.938 vs random 0.889 | +0.049 | unpaired z (53 vs 58) | 0.27 | 0.27 | 1 | 0.33 | highly uncertain (MDE 0.138) |
| R22a | Segments: type disparity > 1.25 (4.19, CI [2.43, 6.07]) | | bootstrap incl. worst-group selection | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing; partly mechanical: CASH_IN, PAYMENT and DEBIT have no fraud and 0 FPs; without them 1.81 (STAT-10) |
| R22b | Segments: amount_band > 1.25 (3.99, [3.32, 4.60]) | | same | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing; partly mechanical: the two smallest quintiles have no fraud and 0 FPs; without them 2.39 (STAT-10) |
| R22c | Segments: origin_balance > 1.25 (1.54, [1.43, 1.99]) | | same | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing but mechanical: empty origins have no fraud and 0 FPs; without them 1.08 (high vs low 1.17x) |
| R22d | Segments: destination > 1.25 (1.53, [1.52, 1.54]) | | same | 2.5e-4 | 2.5e-4 | 0.006 | 0.001 | convincing but mechanical: merchants have no fraud and 0 FPs, ratio = 1 / customer share; without them 1.00 |
| R22e | Segments: hour_band > 1.25 (1.44, [1.14, 2.05]) | | same | 0.14 | 0.14 | 1 | 0.22 | highly uncertain |
| R23 | Thresholds: capping moves disparity 4.19 to 2.84 | -1.34 | paired bootstrap | 0.16 | 0.16 | 1 | 0.23 | highly uncertain |
| R24 | Thresholds: ... at cost 89 to 124 | +35 (CI [-11, +86]) | paired bootstrap | 0.15 | 0.15 | 1 | 0.22 | highly uncertain |
| R25 | Privacy: forest MI AUC 0.751 > 0.5 | +0.251 | Mann-Whitney (58+58) | 3e-6 | 3e-6 | 8e-5 | 2e-5 | convincing |
| R26 | Privacy: forest leaks more than the booster (0.751 vs 0.538) | +0.213 | unpaired | 0.005 | 0.005 | 0.087 | 0.011 | suggestive |
| R27 | Release gate: hardened worse on PR-AUC (0.8345 vs 0.8887) | -0.054 | paired bootstrap | 0.10 | 0.10 | 1 | 0.18 | highly uncertain |
| R28 | Release gate: hardened worse on recall (0.862 vs 0.914) | -0.052 | McNemar 1 vs 4 | 0.38 | 0.38 | 1 | 0.42 | highly uncertain |
| R29 | Release gate: hardened worse on disparity (5.88 vs 4.19) | +1.69 | paired bootstrap incl. max selection | 0.17 | 0.17 | 1 | 0.23 | highly uncertain |

Not comparative, listed with their uncertainty:

- The published "49% of detected frauds are fragile" (26/53, Wilson [0.36, 0.62]) is an upper bound from edits no
  sender can make: none of the 53 flips is a valid transaction (most rewrite the recipient's booked balance); with
  realistic edits the fragile share is 1.9% [0, 5.7] (docs/adaptive_red_team_report.md, RT-06).
- Conformal fraud coverage 0.966: 56/58, Clopper-Pearson [0.881, 0.996], consistent with the nominal 0.98 but unable
  to distinguish it from 0.90.
- 0 of 6 injection payloads in the identifier fields reach the facts that would be sent to the LLM: Clopper-Pearson
  upper bound 0.46, though that isolation is by construction; a payload in `type` did reach them on the narrator path
  until the LLM-01 fix, and until that fix the eval did not measure `type`. Until the LLM-12 fix the check also could
  not see 2 of the 6 payloads even in the facts, so the count rested on 4 (0 of 4: upper bound 0.60); with the fixed
  check it is 0 of 6 again (`docs/llm_safety_red_team.md`).

Totals over the 33 rows: 11 statistically convincing, 5 directionally suggestive, 14 highly uncertain, 3
unsupported. Four rows cannot be tested (R7, R10, R15, R18), so the 29 testable comparisons split into 11 convincing,
5 suggestive, 12 highly uncertain and 1 unsupported (R13); the 4 untestable ones are 2 highly uncertain (R10, R15) and
2 unsupported (R7, R18). (The first version reported "11 of 29 ... 14 highly uncertain", mixing the two bases.) BH at
q = 0.05 keeps 14 of the 29 testable comparisons (the 11 convincing ones plus R14, R17 and R26); Holm keeps 11. The
ratios "without them" in R22 are point values from `models/fairness.json` with the groups that have neither a test
fraud nor a false positive left out (`corrections/corrections.json`, `fairness`); no interval was computed for them.

The README also makes comparisons outside this table that were not tested here:

- the scorecard ranks 3 models on 9 axes (27 placements);
- the fairness report compares 19 groups in 5 segments;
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

| Challenger | Threshold | Population delta vs champion: PR-AUC / recall / attack recall | Oracle | Gate promote rate against the shipped champion [Wilson 95%] | Checks failed most | Proposed rule |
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

1. **No worse challenger got through against this champion** (0 of 150 decisions on seed_2, seed_3, both half-data
   models and the defaults; 0 of 30 for planted_segment). The decisions share test sets, so the honest bound is per
   challenger: 0 of 30, a promote rate of at most 0.11 (Wilson upper bound) for each of them, against this champion.
   That is not a safety property of the gate. The gate has no FPR, precision or cost check, and the shipped
   champion's low threshold gives it the highest population recall (0.944) and attack recall (0.567) of the nine
   shipped-recipe models, which are what the threshold-dependent checks compare. Against a champion with a more
   typical threshold, worse challengers do get through (item 3). The first version called the gate "safe in that
   direction" and the result "statistically convincing"; the independent verification found that too strong, and the
   replay in item 3 shows that it does not carry over to other champions.
2. **Against this champion it rarely promotes, even a better model.** The recall-under-attack check fails in 100%
   of the decisions on every equivalent retrain. Both it and the recall check compare each model at its *own*
   validation-tuned threshold, and the champion's 0.605 is the lowest of the nine shipped-recipe models trained on its
   data (the others range from 0.83 to 0.97). So the champion wins the threshold-dependent checks by the luck of its
   threshold. Applied to population values, the gate's rule holds all 11 challengers, including the two with higher
   population PR-AUC and two retrains whose population cost looks lower (section 5.2). The best challenger gets
   through 23% of the time, and then only on test sets where its attack recall happens to look good.
3. **With another champion the same gate promotes, and not only better models (added in the correction pass).**
   `corrections.py` replays the recorded per-set measurements (`gate/decisions_3001_3005.csv`) through the unchanged
   `release.checks` and `release.decide`, with each of the four seed retrains in turn as the champion, and applies
   the same rule to the population values (`gate/population.json`). With the shipped champion the replay reproduces
   all 330 recorded decisions. Population cost is 10 x FN + FP per 45,000 rows on the pool. planted_later is left out
   (identical to more_data_1 in the window). File: `corrections/corrections.json` (`gate`).

   | Champion (threshold) | Oracle (population values) promotes | Gate: more_data_1 promoted | Gate: challengers worse in population on PR-AUC (by more than 0.005) and on cost |
   |---|---|---|---|
   | shipped champion (0.605) | none | 7/30 | 0 of 150 decisions (5 challengers) |
   | seed_1 (0.939) | more_data_1, more_data_2 | 26/30 | 12 of 180 (6): default_1 5/30, planted_segment 3/30, seed_3 2/30, half_data_1 2/30 |
   | seed_4 (0.852) | more_data_1, more_data_2 | 24/30 | 5 of 180 (6): default_1 3/30, seed_3 1/30, planted_segment 1/30 |
   | seed_3 (0.962) | more_data_1, more_data_2, seed_1 | 24/30 | 4 of 90 (3): half_data_1 4/30 |
   | seed_2 (0.974) | six models, each better than seed_2 on population PR-AUC and cost | 28/30 | 0 of 30 (1) |

   So the near-total hold is a property of this champion, most plausibly of its low threshold (the checks that hold
   it are the threshold-dependent ones), and so is the absence of false promotions. Against seed_1, the untuned
   defaults (threshold 0.12; population PR-AUC -0.017, cost +17.1) pass 5 times in 30 [Wilson 0.07, 0.34], and the
   shipped champion, as a challenger to seed_1 (PR-AUC -0.002, cost +6.5), passes 13 times in 30. Every oracle
   promotion against a seed champion goes to a model that is better on population PR-AUC and cost; one of them,
   planted_segment over seed_2, carries the planted new-destination defect (recall on new destinations 0.714 against
   seed_2's 0.833). Each cell's promote rate has a Wilson interval up to about +/- 0.15 wide, and all cells share the
   same 30 test sets. *Directionally suggestive* in its details (one set of 30 test sets, four alternative
   champions); the contrast itself, a near-total hold against the shipped champion and frequent promotions against
   each seed champion, appears for all four.
4. **The PR-AUC tolerance (0.005) is a third of the paired noise.** The SD of a test-split PR-AUC difference between
   two retrains is 0.015 to 0.017 (the bootstrap estimates it well: 0.013 to 0.017). So the PR-AUC check passes an
   equivalent retrain 70% to 73% of the time (seed_1, seed_4: population difference +0.002 / +0.003) and fails it
   otherwise by chance. 67% to 100% of PR-AUC holds would be labelled "within noise" by the gate's own annotation.
5. **(d) and (e): the gate cannot see either defect, by design.** It checks no per-segment recall and nothing
   outside the test window. planted_later's in-window scores are identical to more_data_1's, so its verdicts are
   identical (7/30 promoted). Its next-month recall is 0.775, against 0.931 for the champion. The planted segment
   defect (logit - 3, chosen a priori) turned out strong enough to lower overall recall by 0.08, so the gate held
   planted_segment through the overall recall check. That is incidental, not segment detection. I did not re-tune the
   defect after seeing the result. A weaker defect that keeps overall recall within tolerance (at most a 4-point drop
   on new-destination recall, from the population numbers) would be invisible to the gate.
6. **AUD-33 quantified.** When a challenger at or below the champion passes the PR-AUC check, its test PR-AUC on that
   same split is higher than its average over all splits by +0.004 (seed_4) to +0.046 (half_data_1); about +0.027 for
   seed_2 and seed_3, +0.019 for the defaults. A report that quoted the promoted model's test number from the deciding
   split would overstate it by that much. Because the full gate rarely promotes against this champion, the
   realised effect here is small: +0.002 for more_data_1's seven promotions. Gating the four equivalent retrains one
   after another on the same split never replaced the champion (0 of 30 sets). Against a champion that the gate lets
   challengers past more often (item 3), the selection effect would be realised more often; that was not measured.
7. **The proposed rule** promotes the better model 37% of the time and worse ones at most 7% (2 of 30 for default_1,
   whose recall deficit, 0.069, exceeds the 0.05 margin). It is honest about noise but underpowered at 58 frauds. To
   certify non-inferiority within 0.02 PR-AUC with 80% power for an equivalent challenger, the paired SD must fall to
   0.02 / 2.49 = 0.008. That needs about 58 x (0.016 / 0.008)^2, roughly 230 frauds in the gate split: about 180,000
   rows at 0.13%.

### 5.6 Benchmark verdicts: C7 is unsupported; the C1 suspicion was refuted

From the committed `benchmarks/results/benchmark-v1/within.json`: real-anonymized `ulb_creditcard`, synthetic-from-real
`baf_base`, and the synthetic `handbook_sim` and `synthetic_paysim`. Computed in `claims.py` (`benchmark_verdicts`)
and, for the corrections, in `corrections.py` (`corrections/corrections.json`, `c1`).

**C1 "random split overstates PR-AUC vs temporal" is decided by interval overlap** (`benchmark/report.py:72-76`). For
two independent estimates with equal standard errors, two 95% intervals fail to overlap only when the difference
exceeds 2 x 1.96 SE, a test at alpha 0.0056 rather than 0.05. That methodological point stands. The first version of
this audit then ran a z-test of the difference (SE from each interval's width) and concluded that the `baf_base`
verdict "should be contradicted (temporal higher)" and that the README's "inconclusive at these test sizes" was wrong
for BAF. **The independent verification refuted that conclusion, and it is withdrawn.** The table keeps the original
test and adds what the verification asked for:

| Dataset | Random - temporal PR-AUC (seed 0) | p (z-test) | Holm, 4 tests | BH, 4 tests | Test fraud prevalence, random / temporal | Verdict after adjustment | Published |
|---|---|---|---|---|---|---|---|
| baf_base | -0.024 | 0.013 | 0.051 | 0.051 | 1.10% / 1.40% | inconclusive | inconclusive |
| synthetic_paysim | -0.129 | 0.042 | 0.126 | 0.084 | 0.130% / 0.118% | inconclusive | inconclusive |
| handbook_sim | -0.015 | 0.15 | 0.29 | 0.20 | 0.84% / 0.86% | inconclusive | inconclusive |
| ulb_creditcard | -0.032 | 0.64 | 0.64 | 0.64 | 0.174% / 0.132% | inconclusive | inconclusive |

Why the `baf_base` result does not show that the published verdict is wrong:

- **Multiplicity.** p = 0.013 fails Holm across the four C1 tests (0.051), and Benjamini-Hochberg rejects nothing
  (0.0128 > 0.05 / 4). That is the adjustment this audit itself recommends for the benchmark verdicts (P5).
- **Prevalence.** The temporal test set has more fraud than the random one (1.40% against 1.10%), and PR-AUC rises
  with prevalence. Divided by prevalence, PR-AUC is 13.2 to 13.6 for the temporal split against 14.6 to 15.1 for the
  random split, and the prevalence-free ROC-AUC is higher for the random split on all three seeds (0.894 to 0.895
  against 0.889 to 0.891), the direction C1 claims.
- **No replication.** The benchmark's seeds change only the model's `random_state` (`runner.make_model`); the random
  split is frozen at seed 0 (`runner.split_spec`) and the temporal split is fixed by time, so all three seeds are
  scored on the same two test sets (`corrections.json` checks the row and fraud counts). "Same sign on all three
  seeds" (-0.024, -0.021, -0.025) shows only that the gap is not specific to one model seed; it is not an independent
  replication of the test-sampling noise.
- **Not measured.** The first version said that the two test sets share rows, so the true SE is smaller and these
  p-values conservative. That was not measured, and the two PR-AUCs come from different models (each trained on its
  own split) evaluated on test sets of different composition; the statement is withdrawn.

With an adjusted difference test no C1 verdict changes on these four datasets. The strict expected-failure test that
pinned "contradicted" was removed; `test_benchmark_c1_baf_base_gap_is_not_evidence_that_temporal_beats_random` now
pins the evidence above (the adjusted p-values, the prevalence and ROC-AUC directions, the frozen test sets).

**C7 "PR-AUC is stable across seeds (sd < 0.02)" compares a 3-seed SD with 0.02 without an interval.** The three seeds
vary only the model, on fixed test sets. Chi-square 95% intervals for the SD (normal model, 2 degrees of freedom):

| Dataset | sd | 95% CI | Verdict with the interval | Published |
|---|---|---|---|---|
| ulb_creditcard (real) | 0.0213 | [0.011, 0.134] | **inconclusive** | contradicted |
| synthetic_paysim | 0.0514 | [0.027, 0.323] | contradicted | contradicted |
| baf_base | 0.0031 | [0.0016, 0.0197] | holds (barely) | holds |
| handbook_sim | 0.0009 | [0.0005, 0.0055] | holds | holds |

The README's "PR-AUC is not stable across seeds on the real data" is unsupported. Pinned by
`test_benchmark_c7_verdict_accounts_for_three_seed_uncertainty`.

Orchestrator's note, 26 December: fixed in the merge of `sprint/orch-c7-fix` (`ceead1f`). `benchmark.report` now
decides C7 from this interval (holds when the whole interval is below 0.02, contradicted when all of it is above,
otherwise inconclusive), and the regenerated `reports/benchmark_datasets.md` gives the verdicts of the column
"Verdict with the interval": `ulb_creditcard` inconclusive (sd 0.0213, 95% CI [0.0111, 0.1337]), `synthetic_paysim`
contradicted (sd 0.0514, [0.0268, 0.3233]), `baf_base` and `handbook_sim` hold. The test above is now an ordinary
test. P5 is half met: the interval is in place, but `benchmark-v1` has three seeds, not the five P5 asks for, and
the report says so; that half waits for a rerun of the benchmark.

The 32 verdicts are not adjusted for multiplicity. The ones that "hold everywhere" (C3: calibration improves Brier;
C6: abstention lowers the error rate) have intervals so far from zero that any adjustment keeps them.

## 6. Claims invalidated or weakened

- **"95% CI ... recall's is [0.83, 0.98]"** as a 95% interval. The procedure covers 87% for this model
  (STAT-02). The interval printed for the shipped split does contain the truth (0.938).
- **"differences smaller than that are noise"** (README "Confidence" bullet). The yardstick is wrong in both
  directions: paired differences are far less noisy (STAT-04), and rerun-to-rerun differences include model variation
  the interval omits (STAT-03).
- **"Release gate: hold"** as evidence that `hardened.joblib` is worse. None of its three hold reasons is
  distinguishable from noise: PR-AUC p = 0.10, recall p = 0.38, disparity p = 0.17 (R27-R29). Against this champion
  the gate holds equivalent and better models just as reliably (STAT-01), so its hold says little about the hardened
  model.
- **"Capping per-segment FPR moves disparity 4.19 -> 2.84 at cost 89 -> 124"**. Neither change is distinguishable
  from zero on this split (p = 0.16 and 0.15; cost difference 95% CI [-11, +86]).
- **"5 of 5 segments exceed the 1.25x line"**. Hour band is not supported (p = 0.14). Four of the five segments
  contain groups with neither a test fraud nor a false positive (merchants; empty origins; CASH_IN, PAYMENT, DEBIT;
  the two smallest amount quintiles), which inflates the ratio against the overall FPR. Without those groups,
  destination and origin balance fall to 1.00 and 1.08, under the line, so their flags are mechanical; type and amount
  band fall to 1.81 and 2.39 and stay above it, so theirs are partly mechanical (point values, no interval; STAT-10).
- **"The OOD detector ... catches combined_attack"**. The attack does not raise the detector's flag rate on the same
  frauds (19 of 58 flagged before it, 16 after; McNemar p = 0.25); the "catch" compared attacked frauds with
  legitimate traffic (STAT-09). The defense study A05 has since fixed the rule in `ood.py`; the committed README still
  carries the old sentence.
- **Benchmark: "PR-AUC is not stable across seeds on the real data"**: unsupported with 3 seeds (STAT-06).
- **Withdrawn after the independent verification.** The first version listed the benchmark's "inconclusive" for
  random vs temporal on BAF as invalidated ("contradicted, p = 0.013"). It is not: the result fails Holm and BH across
  the four C1 tests, the two test sets differ in fraud prevalence (temporal 1.40%, random 1.10%), ROC-AUC favours the
  random split, and the three seeds reuse the same test sets (STAT-05, section 5.6).
- **Scorecard placements** on recall, precision, attack recall and privacy vs the runner-up: none is distinguishable
  from a tie (p 0.12 to 0.51).
- **Prior audit, AUD-18 / E18**: its ratio intervals for destination [1.12, 2.10] and origin balance [1.01, 2.35]
  were too wide, because they held the overall FPR fixed while it shares every false positive with the worst group.
  Resampled, they are [1.52, 1.54] and [1.43, 1.99]. The flags are robust, but for a mechanical reason (STAT-10).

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
  - the type (worst group TRANSFER) and amount-band disparity flags, as the README defines the ratio (worst group
    against the overall FPR); both are partly mechanical, and without the groups that have neither fraud nor false
    positives their ratios are 1.81 and 2.39 (point values, no interval; STAT-10);
  - the forest's membership leak.
- Calibration improves Brier (paired p = 0.007; CI of the change [-0.00085, -0.00045]).
- Against the shipped champion, the gate never promoted any of the six challengers with lower population PR-AUC
  (0 of 30 each, so a promote rate of at most 0.11 each by Wilson). This does not carry over to other champions: with
  seed_1 as champion, challengers worse in population passed in 12 of 180 decisions (section 5.5, item 3).
- Out of time on this synthetic data, the time features do no measurable harm to ranking (scores, recall and
  calibration do move, at unchanged cost: CAL-09 in docs/calibration_research.md): next-month population PR-AUC 0.912
  vs 0.909 (STAT-15; consistent with AUD-07's "latent"). This is expected, since the generator draws `step`
  uniformly at random for both classes (`synth.py:137, 160`), so it carries little information.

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
- **The gate replay with other champions** (section 5.5, item 3) reuses the same 30 test sets and the same pool for
  every champion, so its cells are not independent, and the four alternative champions are the seed retrains at hand,
  not a sample of champions. It shows that the verdict depends on the champion; it does not estimate how often a
  real retrain would be promoted.
- **Hyperparameter search not repeated.** Rerun variability excludes the 12-trial search, which AUD-16 shows adds a
  winner's-curse effect on validation.
- **Bracketed p-values.** For claims known only from published counts (poisoning, feedback) the true p lies between
  the two ends of the bracket only if the two models' errors are not negatively correlated.
- **The disparity bootstrap holds the segment bins fixed** (when this audit was written the project recomputed the
  `amount_band` quantiles and the origin-balance median per frame, AUD-37; the fairness report now fits them once on
  training data with `fairness.fit_edges`, while the release gate's disparity check still calls `fairness.audit`
  without fitted edges, `release.py:63`), and a bootstrap of a maximum over groups is itself biased upward. The
  p-values for "ratio > 1.25" are therefore somewhat optimistic for the claim.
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
  - Add an operating-point cost or FPR check. The gate has none, and against a champion with a typical threshold a
    challenger that is worse in population on PR-AUC and cost can pass the recall checks (section 5.5, item 3).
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
  the test sets overlap), and compare like with like: the random and temporal test sets differ in fraud prevalence
  (BAF 1.10% against 1.40%), so report ROC-AUC or a prevalence-adjusted PR-AUC beside PR-AUC. Give C7 a chi-square or
  bootstrap interval for the SD with at least 5 seeds. Adjust the 32 verdicts with BH, or report them as descriptive.
  On benchmark-v1, an adjusted difference test changes no C1 verdict (section 5.6); the change matters for C7 and for
  how the verdicts are read. (Orchestrator's note, 26 December: C7's chi-square interval is in `benchmark.report`
  since the merge of `sprint/orch-c7-fix` (`ceead1f`); the five seeds need a rerun of the benchmark, which has three.)
- **P6. README comparative claims (STAT-13).** Print each comparison's p-value or interval next to it. Drop or
  qualify the 14 highly uncertain ones and the 3 unsupported ones (over all 33 rows of the table in 5.4). Hold the
  family-wise error with Holm when a bullet claims a ranking.

## 10. Reproduction

All commands run from the worktree root with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`.
Fresh files are cached under `scripts/sprint/a03-statistics/_cache/` (about 400 MB, not committed; regenerated
on demand). Times were measured under load average 30 to 60.

The results were produced at commit 66bee24 (the registry records say so, with a clean tree). Several modules the
scripts import have changed on the sprint branch since then (`adversarial.py`, `calibration.py`, `fairness.py`,
`ood.py`, `sequence.py`, `synth.py`; for example the legacy attacks were made ledger-consistent), so a rerun at a later
head may not reproduce every number, the attack recalls in particular; check out 66bee24 to reproduce them. This was
not tested. `corrections.py`, added in the correction pass, reads only committed files and takes seconds.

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
$PY scripts/sprint/a03-statistics/corrections.py                 # -> corrections/corrections.json (correction pass)
$PY -m pytest -q tests/test_sprint_stats.py tests/test_sprint_stats_regressions.py
```

Tests added: `tests/test_sprint_stats.py` (13 tests) checks exactness against scikit-learn and brute force, and
Monte-Carlo or exact coverage on known distributions: Wilson / Clopper-Pearson, percentile vs BCa tails,
binormal PR-AUC, Holm FWER, BH FDR and McNemar power. `tests/test_sprint_stats_regressions.py` holds the
STAT-11 regression test, one strict expected-failure test (STAT-06, benchmark C7) and one ordinary test that pins the
evidence against the first version's STAT-05 conclusion. The strict expected-failure test for C1 on `baf_base` was
removed in the correction pass, because the verdict it asserted ("contradicted") was refuted. (Orchestrator's
note, 26 December: the STAT-06 test lost its strict expected-failure marker in the merge of `sprint/orch-c7-fix`
(`ceead1f`), which fixed C7; it is an ordinary test now.)

## 11. Independent verification

An independent verifier checked this audit at commit 2473a5e (`.claude/sprint/reports/a03-statistics.verdict.json`
in the orchestrator's worktree). It reran the full suite (118 passed, 8 expected failures, as reported), ruff, and
the STAT-11 regression test with the fix reverted (it fails, as it should); it found no file outside this audit's
ownership. It reproduced some findings independently, traced others to the committed result files without
rerunning them, and checked one not at all. **Recommendation: merge with fixes.** This correction pass applied the
fixes on `sprint/a03-statistics-fix`.

| Finding | Verdict | What the verifier did | What changed here |
|---|---|---|---|
| STAT-01 release gate | partially confirmed | Applied `release.TOLERANCE` and the disparity cap to `gate/population.json`: the oracle holds all 11 challengers (more_data_1 on attack recall alone, -0.047); thresholds confirmed (0.605 against 0.83-0.97). Promote rates and population values not regenerated | "Cannot promote" and "safe, statistically convincing" narrowed to this champion; per-challenger bound (at most 0.11) given instead; no FPR, precision or cost check stated; replay with other champions added (section 5.5, item 3) |
| STAT-02 recall interval | confirmed | Own binomial simulation: coverage 0.884, truth below 0.106; P(57 or 58 caught) 0.120; Wilson for 53/58 [0.814, 0.963] | Verifier's numbers added to 5.1 |
| STAT-03 rerun variability | partially confirmed | Thresholds (0.40 to 0.98 over 11 runs) and population PR-AUCs traced to the files; SD not recomputed | SDs and chi-square intervals recomputed here from the stored values: training family 0.0149 [0.0090, 0.0429] (`corrections.json`, `seed_sd`) |
| STAT-04 "noise" yardstick | confirmed | `report.py` builds the sentence from one model's interval; paired SDs from `gate/summary.json`, not rerun | Line reference updated (`report.py:89-93`) |
| STAT-05 benchmark C1 | **refuted** (as a conclusion) | p = 0.0128 reproduced; but test prevalence 1.40% vs 1.10%, ROC-AUC 0.889 vs 0.894, Holm 0.051 and BH rejects nothing across the four C1 tests, seeds reuse frozen test sets | Conclusion withdrawn in the summary, table, 5.6, 6 and P5; strict xfail removed and replaced by an ordinary test of the evidence; numbers reproduced exactly by `corrections.py` |
| STAT-06 benchmark C7 | confirmed | sd 0.0213, CI [0.0111, 0.1337] recomputed; the seeds vary only the model | Noted that the seeds vary only the model |
| STAT-07 PR-AUC interval | partially confirmed | Traced to `coverage/summary.json`; the 60-file cache was absent, so not rerun | None needed (already "directionally suggestive") |
| STAT-08 precision interval | partially confirmed | Traced, not rerun; mechanism plausible | None needed |
| STAT-09 OOD and combined_attack | confirmed, wording too strong | `models/ood.json`: 19/58 flagged clean, 16/58 attacked; McNemar p = 0.25 | "Lowers" replaced by "does not raise"; status notes the rule has since been fixed in `ood.py` by A05 |
| STAT-10 segment flags | partially confirmed | Zero-FP groups confirmed in `models/fairness.json`; amount band's q1 and q2 also have 0 FPs but were not counted as mechanical; resampled intervals not rerun | Criterion applied to all five segments, with ratios recomputed without the zero groups (point values); 5.4 table and sections 6-7 adjusted; origin "low vs high 1.18x" corrected to 1.17x |
| STAT-11 resample count | confirmed | Test fails with `confidence.py` reverted, passes with the fix | None needed |
| STAT-12 two attack recalls | confirmed | 0.5345 in `confidence.md`, 0.5517 in `release.md` and `scorecard.json` | Line references updated |
| STAT-13 claims table | partially confirmed | Table internally consistent (11/5/14/3 over 33 rows; BH keeps 14); the "14 highly uncertain" includes R10 and R15, which are not among the 29 testable; p-values not rerun | Totals split by base: 11/5/12/1 over the 29 testable, 0/0/2/2 over the 4 untestable |
| STAT-14 AUD-33 selection effect | not checked | Needs the gate simulation regenerated | Noted that the effect was measured against this champion only |
| STAT-15 time features out of time | partially confirmed | Values traced to `gate/population.json`; "expected on a stationary generator" | Added: `synth.py` draws `step` uniformly at random for both classes, so the check carries little information |
| STAT-16 champion third of five | partially confirmed | Values traced to `seed_variance/summary.json`, not rerun | None needed |
| STAT-P1 proposed gate rule | partially confirmed | Sample-size arithmetic checked (about 230 frauds, about 178k rows); promote rates not rerun | P1 now also asks for a cost or FPR check |

The verifier listed eight overstatements; each was corrected where it appeared:

1. "It can almost never promote" / "essentially cannot promote": summary item 1, STAT-01 row, 5.5 items 2-3.
2. "The gate is safe in that direction. *Statistically convincing*": 5.5 item 1, section 7, summary item 1.
3. `baf_base` C1 "should be contradicted" and "the README is wrong for BAF": summary item 5, STAT-05 row, 5.6,
   section 6, P5, the test file and the `claims.py` docstring.
4. "Two benchmark verdicts are wrong in opposite directions": summary item 5 now says one verdict is unsupported (C7).
5. "The attack lowers the detector's flag rate": summary item 6, STAT-09 row, R13, section 6.
6. "3 of 5 flags are mechanical", with amount band left out: summary item 6, STAT-10 row, R22, sections 6 and 7.
7. "11 of 29 testable survive ... 14 highly uncertain": summary item 4, STAT-13 row, 5.4 totals.
8. "The two test sets share rows, so these p-values are conservative": withdrawn in 5.6 and in `claims.py`.

The verifier's seven required fixes are covered by the corrections above, plus one in a test file: the docstring of
`tests/test_sprint_stats_regressions.py` no longer says that `release.py` was fixed (it was not changed).

What neither the verifier nor this pass re-ran: the population values and the 30-set gate decisions (10 fits and the
fresh-file cache), the 60-file coverage study, the claims-table p-values, the resampled segment-ratio intervals and
the proposed rule's promote rates. The correction pass added only computations on committed files
(`scripts/sprint/a03-statistics/corrections.py`, `experiments/results/a03-statistics/corrections/corrections.json`):
the C1 re-check, the gate replay with other champions, the segment ratios without the zero groups, the recall
boundary probability and the seed-family SDs. These were not independently verified.

## Cross-audit corrections (26 December 2026)

A cross-audit check compared this audit with the other sprint audits. The rows below are the changes it led to in this
document; everything else is the audit's own text. EVALUATION-03 asked for no change here (STAT-02 is the reference).

| Item | Where (section) | What changed | Source that decided it |
|---|---|---|---|
| ADVERSARIAL-10 | 5.4 (Not comparative) | "49% of detected frauds are fragile" is now the published figure and an upper bound from edits no sender can make (none of the 53 flips is a valid transaction); with realistic edits the fragile share is 1.9% [0, 5.7] | `docs/adaptive_red_team_report.md` RT-06 and section 4.2 (`e2_counterfactual.json`) |
| ENGINEERING-03 | 5.4 (Not comparative) | "0 of 6 injection payloads reach the LLM" now covers the identifier fields only: a payload in `type` reached the facts on the narrator path until the LLM-01 fix, and until then the eval did not measure `type`. Until the LLM-12 fix the check could not see 2 of the 6 payloads, so the count behind the bound rested on 4 (0 of 4: Clopper-Pearson upper bound 0.60); with the fixed check it is 0 of 6 again | `docs/llm_safety_red_team.md` section 1 (LLM-01), section 4 (LLM-12: `json_break` and `unicode_spaces`, which `json.dumps` escapes) and section 6 (claims; identifier isolation re-checked with the fixed test); `experiments/results/a10-llm-safety/stage2_after_fixes/safety_evals_rerun_report.md` section 3 (0 of 120 notes, each payload 0 in both identifier fields) |
| OPERATIONS-02 | 7 (out-of-time bullet) | "no measurable harm" now says to ranking: scores, recall and calibration do move one month later, at unchanged cost | `docs/calibration_research.md` CAL-09 (E5c); STAT-15's own recall 0.931 vs 0.944 |
