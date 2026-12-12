# Calibration research (sprint a19-calibration)

Everything here is measured on synthetic PaySim-shaped data from `fraud_detection.synth`. None of it is evidence
about real payment traffic. Commands use `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`
from the worktree root. Costs are per 45,000 transactions (the size of the test split), 10 per missed fraud and 1 per
false alarm. E/O is expected frauds (the sum of predicted probabilities) over observed frauds; 1 is calibrated.

## What matters most

1. **Isotonic regression is the weaker choice at 59 calibration frauds.** Refitted on 180 fresh
   calibration sets of the shipped size, isotonic loses to two-parameter Platt scaling on the logit of the score:
   log loss +21% (paired +0.30e-3 [0.27e-3, 0.33e-3], worse in 98% of sets), Brier +1.9% (worse in 83%), cost of the
   rule "flag when p >= 1/11" +3.7 [2.7, 4.6] with a worst case of 122 against 86. At 10 frauds its log loss is
   double and its worst set costs 305 against 90. Isotonic only wins from about 400 calibration frauds upward.
   Statistically convincing for the shipped model on this generator; four retrained models agree in direction (E7).
2. **"Calibrated p >= 1/11" under isotonic is the validation-tuned threshold in different clothes**, with the same
   lottery. On the rows it is fitted on, the two rules have identical cost (210 of 210 sets; a property of
   isotonic regression, pinned by a test). Across validation draws the implied raw-score cut ranges over
   [0.45, 0.98] (5% to 95%) and its validation cost understates its population cost by 14.3 [11.0, 17.6], about
   20%. The Platt rule's cut stays in [0.76, 0.88]; it costs 5.0 [3.8, 6.3] less than the tuned threshold and is
   not optimistic about itself.
3. **The three-way decision the system serves depends heavily on which validation split it got.** With the served
   band [0.0091, 0.9) and an isotonic calibrator refitted on another 59-fraud split, the share of frauds blocked
   automatically ranges from 37% to 72% (5% to 95%; shipped: 43%) and the review queue from 56 to 284 rows per
   45,000 (shipped: 144). The repository's own band selection returns the shipped band in 30 of 180 splits.
4. **Under a prevalence shift the cost threshold does not stay right, and isotonic's plateaus limit the repair.**
   At 10 times the fraud rate the uncorrected rule costs 36% (isotonic) to 71% (Platt) more than the best
   threshold. A prior-shift correction with the prior estimated label-free by EM brings Platt and beta to within
   2.4 of the optimum up to 5x. The shipped isotonic map has no fitted value between 0.013 and 0.111, so its
   corrected rule barely moves (raw cut 0.59 to 0.60) for any cost ratio from 8:1 to 77:1 or any fraud-rate
   multiplier up to 7.7: at 5x it stays 17.7 above the optimum, 15.6 [11.0, 20.3] worse than Platt.
5. **Under adversarial drift no calibrator is reliable, and isotonic fails hardest**: it gives exactly zero
   probability to 70% of `small_amounts` frauds and 59% of `split_transaction` rows (0.95% of clean frauds). The
   probabilities account for only 29% to 57% of the frauds present under three of five attacks, and the cost they
   predict for themselves stays between 68 and 110 while the realised cost is 315 to 1,460. Recalibrating on labelled
   attacked frauds restores the level but not the cost: the damage is in the ranking.
6. **The label-free prior correction is not a substitute for calibration.** It recovers 79% of the Brier gain
   (consistent with A17-01) but its probabilities account for half the frauds (E/O 0.504 [0.499, 0.509]; 0.37 to
   0.60 on four retrained models) and its 1/11 rule costs 31.0 [27.6, 34.4] more than isotonic's.
7. Three bugs in `calibration.py` are fixed with regression tests (the scored review band was not the stored one;
   a NaN probability was auto-allowed; counts printed as floats). No published number changes.

What to use instead (proposals, section "Recommended next steps"): Platt or beta scaling while there are fewer than
about 400 calibration frauds; a prior-shift step fed by EM; log loss, E/O, slope and a top-1% equal-mass ECE instead
of the equal-width ECE; and the review band's outcome reported as a distribution over calibration draws.

## Method

- **What is fitted on what (as shipped).** `calibration.py:main` scores the validation and test splits with the
  class-weighted booster in `models/best.joblib`, fits `IsotonicRegression(out_of_bounds="clip")` on the 45,000
  validation rows (59 frauds; `calibration.py:40`), reports Brier and a 15-bin equal-width ECE on the test split
  (58 frauds; `calibration.py:29`), sets the threshold to c_fp / (c_fn + c_fp) = 1/11 on the calibrated
  probability, and picks a review band from a 6 x 7 grid on the same validation rows (lowest automatic-decision
  cost with at most 0.5% of rows in review; review is free and perfect; `calibration.py:49-76`). The served band is
  [0.0091, 0.9), so the 1/11 threshold decides nothing on its own: below 0.0091 is allowed, 0.9 and above is
  blocked, the rest is reviewed. The fitted map has 12 levels and 24 knots; sklearn interpolates linearly between
  knots.
- **Why a population.** 58 test frauds cannot rank calibrators: the test interval of the isotonic Brier score is
  [0.00022, 0.00047]. The evaluation population is 30 fresh files from the same generator (seeds 2000-2029;
  9,000,000 rows; 11,700 frauds), each processed as `fraud-data` processes its own file and scored with the shipped
  model. Another 30 files (seeds 3000-3029) supply calibration sets. This is the test distribution, so it measures
  sampling error, not shift; shifts are constructed in E3 to E5.
- **Calibrators** (`scripts/sprint/a19-calibration/lib.py`), all monotone functions of the raw score s: `raw`;
  `prior` (logit s + log(n1/n0) from the training class counts, no calibration labels); `bias` (logit s + b);
  `temperature` (logit s / T); `platt` (a logit s + b, fitted against Platt's smoothed targets so that a separable
  small set cannot send the slope to infinity); `beta` (a log s - b log(1 - s) + c, a, b >= 0); `isotonic` (the
  shipped one via `calibration.fit_calibrator`; the refit is bit-identical to the calibrator in the bundle).
- **Metrics.** Brier; log loss with probabilities clipped to [1e-6, 1 - 1e-6] (isotonic emits exact 0 and 1, so
  its log loss depends on the clip; the share of frauds at exactly 0 is reported beside it); calibration slope and
  calibration-in-the-large (logistic refit of the label on logit p; the slope shares the clip); mean probability
  among frauds; E/O overall and in the top 10% / 1% / 0.1% of scores; equal-mass ECE over all rows and inside the
  top 1% of scores; the repository's ECE; and for the rule "flag when p >= 1/11" the realised cost, the cost the
  probabilities themselves predict, and the regret against the best raw-score threshold on the population (the
  oracle: 80.5 at raw score 0.777; a bound that uses the population's labels).
- **Uncertainty.** A file is the resampling unit (rows in a file share a mule pool and account histories): cluster
  bootstrap over the 30 files, 1,000 replicates, paired for differences. In E2 and E8 the spread across calibration
  sets is given as percentiles (not confidence intervals), and paired contrasts resample the pool files.
- **No test-set selection.** Calibrators, thresholds and bands are fitted on validation data or pool files only.
  The evaluation population and the test split are only scored.
- **Limits.** One model (the shipped fit) except in E7. One generator, which has no time trend and whose frauds are
  easy (audit AUD-20, docs/data_realism_audit.md). Row-level conclusions carry over to other training seeds only
  as far as E7 shows.

## Findings

Severity is for a reader deciding whether to trust the calibrated probabilities and the decisions built on them.

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| CAL-01 | MEDIUM | Isotonic regression is dominated by Platt / beta scaling at the shipped calibration size (59 frauds) and badly so below it; it wins only from about 400 frauds | E2: at 59 frauds isotonic minus Platt, paired over 180 sets: Brier +6.9e-6 [5.5e-6, 8.3e-6], log loss +0.30e-3 [0.27e-3, 0.33e-3], cost +3.7 [2.7, 4.6]; at 10 frauds cost +16.3 [13.3, 19.5]; at 1,170 frauds Brier -9.1e-6 [-10.0e-6, -8.2e-6]. `calibration.py:40` | `e2_small_sets.py` | proposal |
| CAL-02 | MEDIUM | Isotonic "p >= 1/11" equals the validation-tuned threshold on its own rows, inherits its lottery, and its validation cost is optimistic by about 20% | E8: identical in-sample cost in 180/180 and 30/30 sets; tuned minus Platt +5.0 [3.8, 6.3]; population minus validation cost: tuned +14.3 [11.0, 17.6], Platt -2.0 [-4.8, 0.9]. `evaluate.py:31`, `calibration.py:44` | `e8_threshold.py`; `test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set` | proposal |
| CAL-03 | MEDIUM | The served three-way decision is one draw from a wide distribution over validation splits | E2, band [0.0091, 0.9), isotonic refits: frauds auto-blocked 0.54 mean, [0.37, 0.72], range 0.26-0.83; review rows 140 mean, [56, 284]; own band selection returns [0.0091, 0.9) in 30 of 180 splits | `e2_small_sets.py`, `summarise.py e2` | proposal (extends AUD-36) |
| CAL-04 | MEDIUM | Isotonic gives exactly 0 to frauds below its lowest validation fraud and exactly 1 to legitimate rows above its last knot; under attack most frauds land on the zero | E1: 0.95% [0.78%, 1.13%] of population frauds at p = 0 (2 of 58 on test), 0.45 legitimate rows per 45,000 at p = 1; E2: 1.5% mean, 10% worst at 59 frauds, 7% mean, 52% worst at 10; E4: 69.5% (`small_amounts`), 58.6% (`split_transaction`) | `e1_methods.py`, `e4_adversarial.py` | proposal |
| CAL-05 | MEDIUM | The shipped map has no fitted value between 0.0128 and 0.111, so for every cost ratio from 8:1 to 77:1 and every prior correction up to 7.7x the calibrated rule cuts inside one sliver of raw score (0.588 to 0.605) | `models/policy.json` (shipped): recall 0.9138 and alert rate 0.204% at ratios 10, 20 and 50; E3: corrected raw cut 0.602, 0.594, 0.590 at 1x, 2x, 5x then 0.163 at 10x; regret 17.7 at 5x, isotonic minus Platt +15.6 [11.0, 20.3] | `e3_prevalence.py` | proposal |
| CAL-06 | MEDIUM | Under label shift the uncorrected 1/11 rule is far from optimal; a prior-shift correction with an EM-estimated prior repairs parametric calibrators | E3: regret at 5x 19 / 62 / 46 (isotonic / Platt / beta) on an optimum of 201; at 10x 102 / 202 / 166 on 287; with the EM correction 1.8 / 1.8 at 5x and 8.0 / 3.2 at 10x for Platt / beta; EM prior within +2% to +12% of truth | `e3_prevalence.py` | proposal |
| CAL-07 | MEDIUM | The label-free prior correction (A17-01) leaves probabilities that account for half the frauds, and EM diverges on it | E1: E/O 0.504 [0.499, 0.509], cost +31.0 [27.6, 34.4] against isotonic; E7: E/O 0.37-0.60 on four retrained models; E3: EM prior estimate 0.17x truth at no shift | `e1_methods.py`, `e7_retrained.py` | refines A17-01 |
| CAL-08 | MEDIUM | Under the repository's evasion attacks the calibrated probabilities are not probabilities, and their self-predicted cost does not move | E4: E/O 0.50 (`small_amounts`), 0.29 (`split_transaction`), 0.57 (`combined`); self-predicted cost 68-110, realised 315-1,460; `combined` takes the auto-blocked share of frauds from 43% to 0.1% | `e4_adversarial.py` | open (inherent) |
| CAL-09 | LOW | Deployment on the next month shifts the calibrated level by 11 points through the absolute time features alone | E5c: E/O 1.085 to 0.973 (-0.112 [-0.116, -0.108]); recall at the 1/11 rule -2.0 points [-2.4, -1.7]; false alarms 50.0 to 37.7; cost unchanged (-0.4 [-2.6, +1.9]) | `e5_temporal.py` | extends AUD-07 |
| CAL-10 | LOW | Residual miscalibration by segment that no score-only calibrator can remove | E6 with a calibrator fitted on 11,700 frauds: hour 18-23 E/O 0.91 [0.89, 0.93] against 12-17 1.07 [1.05, 1.09]; new destinations 1.10 [1.08, 1.11]; second amount quintile 0.31 [0.26, 0.37] | `e6_segments.py` | extends A09 |
| CAL-11 | LOW | The equal-width ECE cannot see a factor-two level error; an equal-mass ECE in the top 1% and E/O can | E1: `prior` (E/O 0.50) has repository ECE 0.00065, three times better than raw's 0.0020; top-1% ECE: raw 0.166, prior 0.063, Platt 0.0140, isotonic 0.0116 | `e1_methods.py` | confirms AUD-10 |
| CAL-12 | LOW | Isotonic's own probabilities predict a cost of 73.5 for a rule that costs 84.2 | E1: realised / self-predicted 1.146 [1.123, 1.171] (Platt 0.908 [0.881, 0.940]) | `e1_methods.py` | open |
| CAL-B1 | LOW | `selective_table` scored unrounded band bounds while `main` stored the four-decimal ones | at a 1000:1 cost ratio on the shipped test split the table said the band [0.0, 0.5) reviews 1.34% of rows; decided with the stored bounds it reviews 99.89%. No effect at ratios 1 to 100 with the shipped calibrator. `calibration.py:54-60` | `check_fix_b1.py`; 2 tests | fixed |
| CAL-B2 | LOW | `decide` returned "legit" for a NaN probability | every comparison with NaN is False; `calibration.py:79-84` | 1 test | fixed |
| CAL-B3 | LOW | `write_report` printed counts as floats ("29.0 test frauds") | `reports/calibration.md` as committed; `calibration.py:127-137` | 1 test | fixed |

## E1. Calibrators fitted on the shipped validation split, scored on the population

`$PY scripts/sprint/a19-calibration/e1_methods.py` (1 to 2 minutes) writes
`experiments/results/a19-calibration/e1_methods.json`. A second run reproduced every number bit for bit.
9,000,000 rows, 11,700 frauds; 95% cluster-bootstrap intervals.

| method | Brier x1e6 | log loss x1e3 | slope | E/O | top-1% ECE | cost of p >= 1/11 | cost its own p predicts | frauds at p = 0 |
|---|---|---|---|---|---|---|---|---|
| raw | 1094 [1081, 1108] | 4.626 [4.568, 4.686] | 0.85 | 2.563 [2.551, 2.575] | 0.166 | 165.9 [164.1, 167.6] | 351.6 | 0 |
| prior (label-free) | 512 [504, 521] | 2.189 [2.137, 2.245] | 0.89 | 0.504 [0.499, 0.509] | 0.063 | 115.1 [110.9, 119.2] | 38.5 | 0 |
| temperature | 1098 [1084, 1112] | 4.611 [4.550, 4.675] | 0.80 | 2.441 [2.428, 2.453] | 0.162 | 158.3 [156.5, 160.1] | 284.6 | 0 |
| bias | 374 [364, 384] | 1.455 [1.415, 1.496] | 0.85 | 1.064 [1.056, 1.072] | 0.0193 | 82.7 [80.1, 85.3] | 49.0 | 0 |
| platt | 357 [348, 366] | 1.410 [1.377, 1.444] | 1.05 [1.05, 1.06] | 1.064 [1.057, 1.072] | 0.0140 [0.0131, 0.0152] | 80.9 [78.5, 83.6] | 89.0 | 0 |
| beta | 359 [350, 367] | 1.408 [1.377, 1.442] | 1.07 [1.06, 1.08] | 1.066 [1.059, 1.074] | 0.0157 [0.0148, 0.0168] | 80.8 [78.2, 83.4] | 90.9 | 0 |
| isotonic (shipped) | 359 [351, 368] | 1.527 [1.488, 1.570] | 0.85 [0.84, 0.86] | 1.087 [1.080, 1.095] | 0.0116 [0.0107, 0.0126] | 84.2 [82.2, 86.3] | 73.5 | 0.95% [0.78, 1.13] |

Paired, method minus isotonic: Platt Brier -1.7e-6 [-3.9e-6, +0.5e-6], log loss -0.117e-3 [-0.135e-3, -0.101e-3],
cost -3.3 [-4.7, -1.9]; beta Brier -0.2e-6 [-2.4e-6, +2.0e-6], log loss -0.119e-3 [-0.136e-3, -0.102e-3], cost -3.4
[-4.5, -2.3]; prior Brier +153e-6 [+148e-6, +158e-6], cost +31.0 [+27.6, +34.4].

- **The published Brier claim holds.** Raw 0.00109 to isotonic 0.000359 [0.000351, 0.000368] on the population.
  The test-split value (0.000338) is a little flattering but well inside its own interval. Statistically
  convincing.
- **For this one validation draw, isotonic and Platt tie on Brier; Platt is better on log loss (7.7%) and cost
  (3.3) and never outputs zero; isotonic has the better binned reliability in the top 1% of scores** (ECE 0.0116
  against 0.0140). The picture is mixed for a single draw. E2 shows what happens over many draws.
- **On the 58-fraud test split isotonic looks best on Brier** (338e-6 against 362e-6 for Platt; paired difference
  +24e-6 [-8e-6, +58e-6]). On the population the difference is zero. A calibrator comparison on the test split
  cannot be trusted in either direction.
- **Every calibrator fitted on this validation split overstates fraud by 6% to 9%** (E/O 1.064 to 1.087, the same
  for the one-parameter `bias`). That is the draw, not the method: over 180 other splits the mean E/O is 1.01 and
  the shipped value sits at the 89th percentile (E2). A09 reported the same 9% on its own population
  (docs/fairness_deep_audit.md).
- **Temperature scaling alone is useless here** (T = 0.95): the class-weighted score is wrong in level, not spread.
- **Slope.** Platt and beta are slightly under-confident (1.05, 1.07); isotonic reads 0.85, but that number is
  driven by its exact zeros and ones through the 1e-6 clip and should not be read as a general over-confidence.
- **CAL-11 / AUD-10.** The repository's ECE is 0.00203 for raw and 0.00065 for `prior`, whose probabilities are
  half the truth; isotonic 0.00014, Platt 0.00016, `bias` 0.00022. E/O, log loss and the top-1% equal-mass ECE
  separate these maps; the equal-width ECE does not.

## E2. Calibration-set size and the calibration-set lottery

`$PY scripts/sprint/a19-calibration/e2_small_sets.py` (9 to 18 minutes) writes `e2_small_sets.json` and
`e2_small_sets_fits.csv` (one row per fit). Calibration sets are disjoint stratified pieces of the 30 pool files at
the natural prevalence (10 frauds = 7,692 rows; 59 = 45,385; 390 = one file; 1,170 = three files). The model is the
shipped one, so the spread is calibrator variance only. Mean over sets and [5%, 95%] across sets.

| frauds | sets | method | Brier x1e6 | log loss x1e3 | cost (worst set) | frauds at p = 0 (worst set) | raw-score cut of p >= 1/11 |
|---|---|---|---|---|---|---|---|
| 10 | 180 | isotonic | 421 | 3.20 | 98.9 [80.9, 139.6] (305) | 7.0% (52%) | 0.75 [0.25, 0.99] |
| 10 | 180 | platt | 366 | 1.53 | 82.6 [80.7, 86.1] (90) | 0 | 0.79 [0.66, 0.89] |
| 10 | 180 | beta | 371 | 1.62 | 89.2 [80.9, 109.0] (125) | 0 | 0.82 [0.53, 0.98] |
| 30 | 180 | isotonic | 373 | 2.03 | 90.1 [80.8, 110.7] (150) | 2.7% (13%) | 0.76 [0.38, 0.98] |
| 30 | 180 | platt | 356 | 1.43 | 82.5 [80.7, 86.0] (88) | 0 | 0.81 [0.73, 0.88] |
| 30 | 180 | beta | 358 | 1.46 | 84.5 [80.7, 94.6] (111) | 0 | 0.81 [0.63, 0.95] |
| 59 | 180 | isotonic | 362 | 1.71 | 86.3 [80.7, 98.2] (122) | 1.5% (10%) | 0.77 [0.45, 0.96] |
| 59 | 180 | platt | 355 | 1.41 | 82.6 [80.7, 85.2] (86) | 0 | 0.82 [0.75, 0.88] |
| 59 | 180 | beta | 356 | 1.42 | 83.3 [80.8, 89.0] (93) | 0 | 0.81 [0.66, 0.91] |
| 100 | 90 | isotonic | 356 | 1.56 | 84.6 [80.8, 96.2] (109) | 0.9% (4.5%) | 0.76 [0.54, 0.95] |
| 100 | 90 | platt | 355 | 1.41 | 82.5 [80.8, 84.3] (86) | 0 | 0.82 [0.76, 0.87] |
| 100 | 90 | beta | 356 | 1.41 | 82.4 [80.7, 85.9] (87) | 0 | 0.80 [0.72, 0.89] |
| 390 | 30 | isotonic | 348 | 1.38 | 82.6 [80.9, 85.4] (95) | 0.2% (0.9%) | 0.76 [0.62, 0.88] |
| 390 | 30 | platt | 354 | 1.40 | 82.6 [81.9, 83.5] (84) | 0 | 0.83 [0.81, 0.85] |
| 390 | 30 | beta | 355 | 1.40 | 81.8 [80.7, 83.1] (83) | 0 | 0.81 [0.75, 0.84] |
| 1,170 | 10 | isotonic | 345 | 1.35 | 81.5 [81.0, 82.6] (83) | 0.1% (0.4%) | 0.77 [0.69, 0.84] |
| 1,170 | 10 | platt | 354 | 1.40 | 82.6 [82.3, 83.0] (83) | 0 | 0.83 [0.82, 0.85] |
| 1,170 | 10 | beta | 354 | 1.39 | 81.6 [80.7, 82.6] (83) | 0 | 0.80 [0.78, 0.83] |

Paired, isotonic minus Platt on the same calibration sets (95% interval over pool files; share of sets where
isotonic is worse):

| frauds | Brier x1e6 | log loss x1e3 | cost |
|---|---|---|---|
| 10 | +54.8 [44.9, 65.6] (94%) | +1.67 [1.42, 1.93] (99%) | +16.3 [13.3, 19.5] (88%) |
| 30 | +17.0 [15.0, 19.0] (97%) | +0.59 [0.55, 0.64] (100%) | +7.7 [6.3, 9.1] (77%) |
| 59 | +6.9 [5.5, 8.3] (83%) | +0.30 [0.27, 0.33] (98%) | +3.7 [2.7, 4.6] (65%) |
| 100 | +1.2 [0.2, 2.2] (56%) | +0.15 [0.12, 0.18] (93%) | +2.2 [1.1, 3.4] (62%) |
| 390 | -6.3 [-7.0, -5.7] (0%) | -0.014 [-0.020, -0.007] (23%) | +0.0 [-0.8, +1.1] (37%) |
| 1,170 | -9.1 [-10.0, -8.2] (0%) | -0.045 [-0.051, -0.038] (0%) | -1.0 [-1.4, -0.6] (10%) |

- **How unstable is isotonic with few frauds?** With 10 frauds the map has 2 to 7 levels (mean 3.8), 7% of
  population frauds get probability zero on average and 52% in the worst set, and the 1/11 rule lands anywhere
  between raw score 0.25 and 0.99. With 30 frauds: 2.7% zeros (13% worst), cost 90 against 82.5. With 100 it is
  level with Platt on Brier and still behind on log loss and cost. **Statistically convincing** at every size for
  the shipped model.
- **Where isotonic wins.** From 390 frauds its flexibility pays on Brier and log loss (the two-parameter maps are
  slightly misspecified: Platt's Brier stops improving at 354e-6), and at 1,170 on cost as well. Beta is the best
  compromise from 100 frauds (cost 81.6 to 82.4) but is noisier than Platt at 10 and 30.
- **Where the shipped fit sits among the 180 fits of its size:** Brier at the 48th percentile, cost at the 51st,
  E/O at the 89th, raw cut of the 1/11 rule at the 15th (0.602), auto-block share at the 18th. An ordinary draw on
  quality, a high one on level.
- **The calibrated value of a given raw score is not pinned down by 59 frauds.** Raw 0.99 maps to 0.42 on average
  under isotonic, [0.21, 0.67] across sets, range 0.17 to 0.90 (Platt: 0.54, [0.46, 0.63]). Raw 0.6053, the shipped
  threshold, maps to anything from 0 to 0.16 (Platt 0.022 to 0.067).
- **CAL-03: the three-way decision.** Applying the served band [0.0091, 0.9) to each refit and scoring on the
  population:

  | calibrator | frauds blocked | frauds reviewed | frauds allowed | review rows per 45,000 | legitimate rows blocked per 45,000 |
  |---|---|---|---|---|---|
  | isotonic, 180 refits | 0.54 [0.37, 0.72] | 0.42 [0.24, 0.60] | 0.039 [0.017, 0.073] | 140 [56, 284] | 1.5 [0.2, 4.3] |
  | Platt, 180 refits | 0.33 [0.12, 0.55] | 0.64 [0.42, 0.85] | 0.034 [0.028, 0.042] | 141 [116, 165] | 0.3 [0.0, 1.2] |
  | shipped isotonic | 0.43 | 0.54 | 0.031 | 144 | 0.46 |

  The 0.9 cut sits where 59 frauds say least. Its promise (at least 90% of blocked rows are frauds) holds on
  average for isotonic (realised precision 0.960) but fails in 4% of refits (minimum 0.815); Platt is conservative
  there (0.989, never below 0.945). The published "0.30% of traffic to review" is the middle of a range that runs
  from 0.12% to 0.63% for isotonic. When the repository's band selection is re-run on each calibration set, isotonic
  returns the shipped band in 30 of 180 sets and five other bands at least ten times each; Platt returns it in 106.
  (E2 was run before and after the CAL-B1 fix. The fix changed the selected band in 14 of the 540 band selections
  and nothing else; the committed files and these counts are from the run after the fix.)

## E8. The calibrated rule as a threshold selector

`$PY scripts/sprint/a19-calibration/e8_threshold.py` (3 minutes) writes `e8_threshold.json`. New calibration sets
(another seed): 180 of 59 frauds and 30 of 390. "Tuned" is `evaluate.tune_threshold`, which is what `fraud-evaluate`
stores as the model's threshold.

| frauds | rule | population cost: mean (sd; worst) | regret | raw cut [5%, 95%] | validation cost |
|---|---|---|---|---|---|
| 59 | tuned raw threshold | 87.5 (8.8; 128) | 7.1 | 0.77 [0.45, 0.98] | 73.2 |
| 59 | isotonic p >= 1/11 | 86.9 (7.8; 120) | 6.5 | 0.77 [0.45, 0.98] | 73.2 |
| 59 | Platt p >= 1/11 | 82.5 (1.4; 88) | 2.0 | 0.82 [0.76, 0.88] | 84.5 |
| 59 | beta p >= 1/11 | 83.1 (3.1; 99) | 2.6 | 0.81 [0.69, 0.92] | 83.3 |
| 390 | tuned raw threshold | 82.6 (2.8; 95) | 2.1 | 0.76 [0.62, 0.88] | 80.2 |
| 390 | isotonic p >= 1/11 | 82.6 (2.7; 95) | 2.1 | 0.76 [0.62, 0.88] | 80.2 |
| 390 | Platt p >= 1/11 | 82.6 (0.6; 84) | 2.1 | 0.83 [0.81, 0.85] | 83.7 |
| 390 | beta p >= 1/11 | 81.8 (0.9; 83) | 1.3 | 0.81 [0.75, 0.84] | 83.4 |

- The tuned threshold and the isotonic rule have the same validation cost in every set. Out of sample they differ
  by 0.6 [0.3, 1.1] at 59 frauds, only because sklearn interpolates between knots.
- At 59 frauds the tuned threshold costs 5.0 [3.8, 6.3] more than the Platt rule and 4.4 [3.3, 5.6] more than beta;
  its spread is six times Platt's. At 390 frauds the means are equal and only the spread differs.
- **Winner's curse.** The validation cost of the tuned threshold understates its population cost by 14.3
  [11.0, 17.6] at 59 frauds (2.4 [-0.2, 5.2] at 390). The Platt rule is not optimistic: -2.0 [-4.8, 0.9].
- The shipped threshold 0.6053 costs 84.0 on the population (regret 3.5): a better-than-average draw.
- **Statistically convincing** for the shipped model. It bears on `evaluate.py`, which this agent does not own:
  proposal P2.

## E3. Prevalence shift

`$PY scripts/sprint/a19-calibration/e3_prevalence.py` (6 minutes) writes `e3_prevalence.json`. The population is
re-weighted so that frauds count k times: an exact label shift. "Stale" keeps the probabilities as fitted; "EM"
multiplies the odds by the prior ratio estimated without labels (Saerens et al. 2002) and is indistinguishable from
using the true prior, so one column is shown. Cost (regret against the best threshold on the shifted population).

| k | fraud rate | optimum | raw 0.6053 | isotonic stale | isotonic + EM | Platt stale | Platt + EM | beta stale | beta + EM |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.065% | 55.8 | 66.8 | 67.0 (+11.2) | 60.3 (+4.5) | 57.9 (+2.1) | 56.1 (+0.3) | 59.9 (+4.1) | 56.5 (+0.7) |
| 1 | 0.13% | 80.5 | 84.0 | 84.1 (+3.7) | 84.1 (+3.7) | 80.9 (+0.4) | 80.8 (+0.3) | 80.8 (+0.3) | 81.1 (+0.6) |
| 2 | 0.26% | 117.8 | 118.3 | 118.3 (+0.6) | 118.0 (+0.2) | 126.6 (+8.9) | 118.0 (+0.2) | 122.5 (+4.7) | 119.4 (+1.6) |
| 5 | 0.65% | 201.0 | 220.6 | 220.4 (+19.4) | 218.5 (+17.5) | 263.3 (+62.3) | 202.8 (+1.8) | 246.9 (+45.9) | 202.8 (+1.8) |
| 10 | 1.28% | 286.5 | 389.5 | 388.8 (+102.2) | 292.4 (+5.9) | 488.7 (+202.2) | 294.5 (+8.0) | 452.1 (+165.6) | 289.7 (+3.2) |

- **Does the cost threshold stay right? No.** With probabilities fitted at 0.13%, the 1/11 rule is 19 to 62 above
  the optimum at five times the fraud rate and 102 to 202 above it at ten times (36% to 71%). The stale
  probabilities account for 77% to 83% of the frauds at 5x and 10x.
- **Stale isotonic beats stale Platt under upward shift only because this validation draw put its cut low** (0.602,
  the 15th percentile of E2). That is luck, not a property of isotonic; at 0.5x the same cut costs 11.2 against 2.1.
- **Prior-shift correction works for parametric maps**: within 2.4 of the optimum up to 5x, 3.2 to 8.4 at 10x.
- **CAL-05: isotonic's plateaus.** The corrected isotonic rule cuts at raw 0.602, 0.594 and 0.590 for 1x, 2x and
  5x, then jumps to 0.163 at 10x, because the fitted map has no value between 0.0128 and 0.111 (only an
  interpolated ramp across raw 0.588 to 0.605). At 5x it is 15.6 [11.0, 20.3] worse than Platt (paired). The same
  gap makes the rule nearly inert to the FN:FP ratio between 8 and 77:
  the committed `models/policy.json` shows identical recall (0.9138) and alert rate at ratios 10, 20 and 50, which
  the model card summarises as "moving the FN:FP cost ratio from 1 to 100 moves recall 0.78 -> 0.95".
- **EM prior estimate**, as a ratio to the truth: 1.12 / 1.09 (isotonic / Platt) at no shift, falling to 1.02 /
  1.03 at 10x; it inherits the 6% to 9% over-prediction of this validation draw. On windows of 45,000 unlabeled
  rows the 5% to 95% range is [0.91, 1.38] at no shift and [0.93, 1.09] at 10x, and the resulting cost moves by
  at most 5. **EM needs a calibrated start**: on the label-free `prior` map it converges to 0.17 of the true
  prior at no shift and to zero at 0.5x (cost 293 against an optimum of 56).
- Strength: **statistically convincing** as arithmetic on this population under an exact label shift. Real
  prevalence changes rarely leave the within-class score distributions untouched: **untested**.

## E4. Adversarial drift

`$PY scripts/sprint/a19-calibration/e4_adversarial.py` (2 minutes) writes `e4_adversarial.json`. Every fraud of the
population is edited by one `adversarial.ATTACKS` function and re-scored; legitimate rows are untouched; calibrators
come from the clean validation split. `split_transaction` rows are pieces (2 to 5 per fraud), so its figures are
per row.

| attack | optimum cost | calibrator | mean p among frauds | E/O | frauds at p = 0 | frauds below the band (allowed unseen) | frauds auto-blocked | cost of 1/11 rule | cost its own p predicts |
|---|---|---|---|---|---|---|---|---|---|
| none | 80 | isotonic | 0.766 | 1.09 | 0.9% | 3.1% | 0.431 | 84 | 73 |
| none | 80 | platt | 0.745 | 1.06 | 0 | 3.1% | 0.440 | 81 | 89 |
| partial_drain | 118 | isotonic | 0.674 | 0.99 | 2.9% | 7.4% | 0.327 | 119 | 76 |
| partial_drain | 118 | platt | 0.661 | 0.98 | 0 | 7.3% | 0.329 | 119 | 91 |
| consistent_dest | 154 | isotonic | 0.596 | 0.92 | 4.1% | 12.0% | 0.213 | 157 | 77 |
| consistent_dest | 154 | platt | 0.595 | 0.92 | 0 | 11.9% | 0.227 | 157 | 91 |
| small_amounts | 468 | isotonic | 0.183 | 0.50 | 69.5% | 71.2% | 0.063 | 479 | 68 |
| small_amounts | 468 | platt | 0.183 | 0.50 | 0 | 71.2% | 0.063 | 472 | 82 |
| split_transaction | 1,365 | isotonic | 0.203 | 0.30 | 58.6% | 61.8% | 0.094 | 1,398 | 92 |
| split_transaction | 1,365 | platt | 0.193 | 0.28 | 0 | 61.8% | 0.095 | 1,460 | 107 |
| combined | 288 | isotonic | 0.252 | 0.57 | 11.7% | 30.1% | 0.001 | 315 | 82 |
| combined | 288 | platt | 0.251 | 0.57 | 0 | 30.0% | 0.001 | 340 | 96 |

- **The probabilities stop being probabilities.** Under `small_amounts` they account for half the frauds present,
  under `split_transaction` for under a third. Under `partial_drain` E/O stays near 1 only because the attack's
  9-point drop cancels this draw's 9% over-prediction.
- **Isotonic's zero.** 70% of `small_amounts` frauds and 59% of `split_transaction` rows receive exactly 0: the
  attack moves them below the first non-zero knot of the map (raw 0.0104). A zero is a fixed point of every prior
  correction and every cost ratio, and an unclipped log loss on it is infinite. Platt gives the same rows small
  positive values (they fall below the band either way: 71%).
- **`combined` empties the auto-block region**: 43% of frauds blocked automatically on clean data, 0.1% after the
  attack; 70% go to review, 30% pass unseen.
- **A monitor of the probabilities' own forecast sees nothing.** The cost the calibrated probabilities predict for
  the rule stays between 68 and 110 across all attacks while the realised cost is 119 to 1,460.
- **Recalibration does not buy the cost back.** Refitting on a validation split whose frauds received the same
  attack restores E/O to 1.01-1.12, and leaves the cost within 0 to 16 of the attacked optimum, which is itself 118
  to 1,365. The stale threshold's own share of the damage is 1 to 11 for three attacks and 27 to 95 for
  `combined` and `split_transaction` (again smaller for isotonic because of its lucky low cut). The rest is ranking
  loss, which calibration cannot touch.
- Three of these attacks exist only because of generator artifacts (docs/data_realism_audit.md) and the legacy
  attacks are weaker than an adaptive attacker (docs/adaptive_red_team_report.md). Read the direction, not the
  sizes. **Statistically convincing** on this population for these attack functions; **unsupported** as a statement
  about real evasion.

## E5. Temporal drift

`$PY scripts/sprint/a19-calibration/e5_temporal.py` (2.5 minutes) writes `e5_temporal.json`. The generator has no
time trend, so there is no concept drift to find. Two things do change with time: cumulative account history and
the absolute time features `step` / `dayOfMonth` (AUD-07).

- **a. Within the month: no drift in level.** E/O of the shipped isotonic by week block: 1.077, 1.087, 1.100,
  1.085; last minus first +0.008 [-0.027, +0.042]. The cost of the 1/11 rule falls from 93.6 in the first block to
  79.0 in the last (histories are empty at the start of a file); that is ranking, not calibration.
- **b. Fit early, evaluate late.** Calibrators fitted on 59-fraud sets from steps <= 372 against sets from steps
  > 372, both scored on the late half (90 sets each, paired by file). Platt and beta: no difference in Brier, cost
  or E/O; log loss +0.01e-3 [0.005e-3, 0.015e-3], under 1%. Isotonic: cost +2.4 [0.8, 3.9], E/O +0.023
  [0.004, 0.040], Brier and log loss no difference. Nine contrasts were examined; the isotonic cost effect is
  **directionally suggestive**, the rest is a null.
- **c. Next month.** The first 15 evaluation files with `step` + 744 hours and nothing else changed (hour of day
  and histories identical; six months later gives bit-identical scores). 17% of rows and 61% of frauds get a
  different score.

  | shipped isotonic | this month | next month | paired change [95%] |
  |---|---|---|---|
  | E/O | 1.085 | 0.973 | -0.112 [-0.116, -0.108] |
  | recall of the 1/11 rule | 0.941 | 0.921 | -0.020 [-0.024, -0.017] |
  | false alarms per 45,000 | 50.0 | 37.7 | -12.3 [-12.9, -11.7] |
  | cost | 84.4 | 84.0 | -0.4 [-2.6, +1.9] |
  | frauds auto-blocked | 0.432 | 0.415 | -0.017 [-0.020, -0.014] |
  | review rows per 45,000 | 144.5 | 138.0 | |
  | Brier x1e6 | 361 | 349 | -12 [-17, -7] |

  PR-AUC rises by 0.003 [0.002, 0.004]. So rolling into a new month lowers every score a little: the calibrated
  level drops 11 points with no change in the world, recall and false alarms fall together and the cost does not
  move. For this fit the shift happens to cancel the validation draw's over-prediction. **Statistically
  convincing** for the shipped model; the sign and size for another training run are **unknown** (not tested).

## E6. Per-segment calibration

`$PY scripts/sprint/a19-calibration/e6_segments.py` (3.5 minutes) writes `e6_segments.json`. A09 already measured
this for the shipped calibrator on 3,120 fresh frauds (docs/fairness_deep_audit.md: no group with enough frauds off
by more than 17%, evening against afternoon the largest gap). Added here: 11,700 frauds, and a second calibrator
fitted on the 11,700 pool frauds ("large"), whose overall E/O is 1.009 [1.002, 1.016]. What remains under "large"
cannot be removed by any calibrator that sees only the score. E/O [95%]; * = Holm-adjusted p < 0.05 over the 21
tested groups (the bootstrap floor of the adjusted p-value is 0.021).

| segment | group | frauds | shipped isotonic | large isotonic | large Platt |
|---|---|---|---|---|---|
| type | CASH_OUT | 5,838 | 1.14 [1.12, 1.15]* | 1.04 [1.02, 1.05]* | 1.04 [1.02, 1.05]* |
| type | TRANSFER | 5,862 | 1.04 [1.03, 1.05]* | 0.98 [0.96, 0.99]* | 0.96 [0.95, 0.98]* |
| amount quintile | Q2 | 99 | 0.31 [0.26, 0.37]* | 0.31 [0.26, 0.37]* | 0.57 [0.49, 0.68]* |
| amount quintile | Q3 | 289 | 1.27 [1.20, 1.35]* | 1.12 [1.06, 1.19]* | 1.17 [1.11, 1.24]* |
| amount quintile | Q4 | 921 | 1.09 [1.04, 1.14]* | 0.97 [0.93, 1.01] | 1.00 [0.97, 1.05] |
| amount quintile | Q5 | 10,371 | 1.09 [1.08, 1.10]* | 1.02 [1.01, 1.03]* | 1.01 [1.00, 1.02] |
| hour | 00-05 | 2,870 | 1.07 [1.05, 1.09]* | 1.00 [0.98, 1.02] | 1.01 [0.99, 1.03] |
| hour | 06-11 | 2,996 | 1.14 [1.11, 1.16]* | 1.05 [1.03, 1.07]* | 1.06 [1.04, 1.08]* |
| hour | 12-17 | 2,969 | 1.16 [1.14, 1.19]* | 1.07 [1.05, 1.09]* | 1.08 [1.06, 1.10]* |
| hour | 18-23 | 2,865 | 0.98 [0.96, 1.00]* | 0.91 [0.89, 0.93]* | 0.89 [0.87, 0.91]* |
| destination history | new | 5,315 | 1.22 [1.21, 1.24]* | 1.10 [1.08, 1.11]* | 1.12 [1.10, 1.13]* |
| destination history | 1-2 prior | 3,229 | 0.97 [0.96, 0.98]* | 0.92 [0.91, 0.93]* | 0.91 [0.90, 0.92]* |
| destination history | 3+ prior | 3,156 | 0.98 [0.97, 0.99]* | 0.96 [0.95, 0.96]* | 0.93 [0.93, 0.94]* |
| origin balance | at or below train median | 1,522 | 1.03 [1.00, 1.06]* | 0.92 [0.90, 0.95]* | 0.96 [0.94, 0.99]* |
| origin balance | above train median | 10,178 | 1.10 [1.09, 1.11]* | 1.02 [1.01, 1.03]* | 1.02 [1.01, 1.03]* |
| origin emptied | no | 3,421 | 1.14 [1.12, 1.16]* | 1.02 [1.00, 1.04] | 1.02 [1.00, 1.03] |
| origin emptied | yes | 8,279 | 1.07 [1.06, 1.08]* | 1.00 [1.00, 1.01] | 1.01 [1.00, 1.02] |

PAYMENT, CASH_IN, DEBIT and the smallest amount quintile have 0 to 20 frauds in 9M rows and are not tested. The
four week blocks are tested too and are in E5a.

- Every group of the shipped calibrator is "significant" because the whole map is 9% high. Relative to that, the
  picture matches A09: nothing with at least 100 frauds is off by more than 27%.
- **Structural residue (large calibrator).** Evening (18-23) frauds are under-predicted by 9% and afternoon ones
  over-predicted by 7%. The generator draws the hour independently of fraud, so this is the model's `hourOfDay`
  splits fitted to 273 training frauds: noise learned as signal. New destinations are over-predicted by 10% and
  established ones under-predicted by 4% to 8%.
- **Low-amount frauds.** The 99 frauds in the second amount quintile get a third of the probability they should
  under isotonic (0.31) and 57% under Platt; only 22% of them are flagged by the 1/11 rule. They are 0.8% of
  frauds.
- Strength: **statistically convincing** on this population. Sizes are small except Q2.

## E7. Other fits of the model, and cross-fitted calibration

`$PY scripts/sprint/a19-calibration/e7_retrained.py` (7.5 minutes) writes `e7_retrained.json`. Four replicates of
the whole recipe: a fresh file, the 70/15/15 split, the shipped hyperparameters with a new seed, one validation
split of 58-59 frauds each; evaluation on 10 fresh files (3,900 frauds) scored by that replicate's model. With one
calibration set per model this is a check of direction, not an estimate.

| fit | Brier x1e6 | log loss x1e3 | E/O [min, max] | cost | regret |
|---|---|---|---|---|---|
| validation only, isotonic (the recipe) | 385 | 1.75 | 1.02 [0.92, 1.11] | 87.5 | 8.1 |
| validation only, Platt | 388 | 1.50 | 1.02 [0.93, 1.15] | 84.2 | 4.8 |
| validation only, beta | 390 | 1.49 | 1.02 [0.93, 1.15] | 82.8 | 3.4 |
| out-of-fold train + validation (about 332 frauds), isotonic | 383 | 1.47 | 1.05 [1.01, 1.12] | 83.1 | 3.7 |
| out-of-fold train + validation, Platt | 390 | 1.50 | 1.03 [0.98, 1.09] | 84.9 | 5.5 |
| label-free prior | 538 | 2.28 | 0.52 [0.37, 0.60] | 118.5 | 39.1 |
| unweighted model, raw | 364 | 1.75 | 0.90 [0.86, 0.93] | 100.2 | 16.5 |
| unweighted model, Platt on validation | 366 | 1.56 | 0.99 [0.84, 1.14] | 92.7 | 9.0 |

- **CAL-01 in direction.** Isotonic has the higher log loss than Platt in 4 of 4 replicates (1.50 / 1.99 / 1.64 /
  1.86 against 1.49 / 1.72 / 1.36 / 1.45) and the higher mean cost (87.5 against 84.2; per replicate -3.3, -0.9,
  +13.1, +4.6). Brier is mixed. **Directionally suggestive**, consistent with E2.
- **CAL-07 generalises.** The label-free correction's E/O is 0.60, 0.37, 0.56 and 0.54: every refit under-predicts
  by 40% or more. The class-weighted, early-stopped booster is not a re-weighted posterior.
- **Cross-fitted calibration.** Isotonic on out-of-fold training scores plus validation (5.6 times the frauds)
  reaches log loss 1.47 against 1.75 for validation-only isotonic and 1.50 for validation-only Platt, at cost 83.1.
  Per replicate its Brier and cost against validation-only isotonic are +4.5, +0.8, -6.5, -8.4 (x1e-6) and +6.8,
  -1.2, -13.7, -9.6; its E/O runs 3% to 5% high (fold models are weaker than the final model). **Highly
  uncertain** with four replicates; promising enough to test properly (next steps).
- **Unweighted training.** A17 found the unweighted refit's raw probabilities as good as the calibrated weighted
  ones on Brier. Here too (364 against 383-390), but its 1/11 rule costs 100.2 against 83-88, it under-predicts by
  10%, and its ranking is worse in three of four replicates (population PR-AUC 0.864 / 0.921 / 0.887 / 0.867
  against 0.881 / 0.859 / 0.902 / 0.889). Brier alone does not make it the better system. **Directionally
  suggestive.**

## Bugs fixed in `calibration.py`

Each has a regression test in `tests/test_sprint_calibration.py` that fails on the previous code (4 tests fail
when the file is reverted; see "Reproduction").

- **CAL-B1** `selective_table` built its masks from unrounded band bounds and named the rows with four-decimal
  ones, and `main` stores the named bounds as the served band. The table therefore scored a rule that is not the
  one deployed. `scripts/sprint/a19-calibration/check_fix_b1.py` on the shipped splits: no difference at FN:FP
  ratios 1 to 100 with the shipped isotonic calibrator (so no published number moves), up to 0.04 points of review
  rate with a Platt calibrator, and at 1000:1 the candidate band named [0.0, 0.5) was scored as reviewing 1.34% of
  rows while the stored bounds review 99.89%. The fix scores the rounded bounds. The table's format is unchanged
  (`uncertainty.py:164` and `policy.py:49` look rows up by the four-decimal values).
- **CAL-B2** `decide` returned "legit" for NaN. It now returns "review". No caller passes NaN today
  (`IsotonicRegression.predict` rejects it), so this is hardening.
- **CAL-B3** the report said "it contains 29.0 test frauds" and printed "30.0 | 2.0 | 0.0" in the band table.

Not changed, by design: the calibrator class, the band grid, the selection rule and the metrics are methodology and
are left as proposals.

## Claims invalidated or weakened

- "Isotonic calibration ... so the output can be read as a probability" (`calibration.py` docstring, README table).
  On clean data, yes to within 9% in level, with 1% of frauds at exactly zero. After a 5x prevalence change, next
  month, or any of three evasion attacks, no (E3 to E5). **Weakened.**
- "A cost-derived decision threshold" as something more principled than the tuned threshold. Under isotonic it is
  the same threshold (CAL-02). **Invalidated as a distinction.**
- "Moving the FN:FP cost ratio from 1 to 100 moves recall 0.78 -> 0.95 ... with no retraining" (MODEL_CARD.md:77).
  True end to end; between 10 and 50 nothing moves at all, an artifact of twelve isotonic levels (CAL-05).
  **Weakened.**
- "Review band [0.009, 0.900) sends 0.30% of traffic to a human" (README.md:104). True for this split; another
  validation split of the same size gives 0.12% to 0.63% under the same band, and a different band in 83% of cases
  (CAL-03). **Weakened: a point from a wide distribution.**
- "A label-free prior-shift correction ... recovers 87-100% of the isotonic gain" (docs/research_novelty_audit.md,
  A17-01). On the population it recovers 79% of the Brier and log-loss gain and gets the level wrong by a factor
  of two (CAL-07). **Refined: true of Brier, false of the probabilities' level and of decisions.**
- "ECE 0.0019 -> 0.0002" as evidence of calibration quality (already AUD-10). **Confirmed uninformative** with
  population numbers (CAL-11).

## Claims that survived

- Brier 0.00097 -> 0.00034 after calibration: population 0.00109 -> 0.000359 [0.000351, 0.000368].
- AUD-01 (band chosen on validation) is correctly fixed; the CAL-B1 fix does not change the chosen band.
- A09's population result: no large per-group miscalibration among groups with at least 100 frauds.
- The model card's instruction "recalibrate when the alert rate drifts" is sound; E3 shows what it buys and that a
  label-free prior update gets most of it for a parametric calibrator.
- The shipped threshold 0.6053 and the shipped isotonic fit are ordinary-to-good draws on cost (regret 3.5 and
  3.7); the problem is the procedure's variance, not this outcome.

## Open uncertainties

- Everything is one generator. Whether Platt's two parameters fit a real fraud score as well as they fit this one
  is unknown; beta or a spline may be needed, and the crossover at about 400 frauds will move.
- E1 to E6 and E8 hold the shipped model fixed. E7 has four retrained models with one calibration set each; it
  supports CAL-01 and CAL-07 in direction only. Training-seed variance is large in this project
  (docs/statistical_reliability_audit.md).
- The slope and log loss of isotonic depend on the 1e-6 clip. Brier, cost and E/O do not.
- E3 is an exact label shift. E4 uses the legacy attacks. E5c is a model artifact with unknown sign for other fits.
- The equal-mass ECE uses bin edges fixed on the pooled data; its interval ignores edge uncertainty.
- Cross-fitted calibration (E7) is promising and unproven.
- Review is still costed as free and perfect in the band selection (AUD-36, docs/defense_effectiveness_audit.md);
  nothing here changes that.

## Recommended next steps (proposals; none is implemented)

- **P1. Calibrator.** Fit Platt scaling on the logit of the score (smoothed targets) while the calibration split
  has fewer than about 400 frauds; beta from about 100; isotonic only above about 400, or on cross-fitted scores
  once P5 is settled. Keep isotonic available behind a flag for comparison. Expected effect at the shipped size, on
  this generator: log loss -18%, cost of the 1/11 rule -3.7 [2.7, 4.6], no zero-probability frauds, review queue
  spread cut from [56, 284] to [116, 165].
- **P2. Threshold.** Stop tuning the raw threshold on 59 frauds (`evaluate.tune_threshold`) and stop reporting its
  validation cost as an estimate. Use the Platt rule p >= c_fp / (c_fn + c_fp), or report the tuned threshold with
  the 14-point optimism measured here.
- **P3. Band.** Report the blocked / reviewed / allowed shares by class as a distribution over resampled
  validation splits, not one number; choose the auto-block cut on precision with an interval rather than on a
  calibrated value of 0.9 estimated from the top handful of validation rows.
- **P4. Prevalence.** Add a prior-shift step: estimate the current prior with EM on recent unlabeled scores and
  multiply the odds. Only with a parametric calibrator (isotonic's zeros and plateaus do not move). Alarm when the
  estimate leaves about [0.9, 1.4] of the calibration prior (the 5% to 95% null range of 45,000-row windows in E3;
  it is specific to this validation draw's 6% to 9% over-prediction).
- **P5. Cross-fitting.** Test out-of-fold calibration on 20 or more training replicates before adopting it.
- **P6. Metrics.** Replace the equal-width ECE in `calibration.py`, `scorecard.py` and `release.py:92` with log
  loss, E/O with an interval, and an equal-mass ECE inside the top 1% of scores (AUD-10).
- **P7. Time features.** Remove `step` and `dayOfMonth` (AUD-07) or clip them at training time; they shift the
  calibrated level by 11 points at the month boundary.
- **P8. Under attack.** Do not use the calibrated probabilities' own forecast (expected cost, expected fraud
  count) as a health signal; E4 shows it stays flat while the realised cost multiplies.

## Reproduction

```
$PY scripts/sprint/a19-calibration/run_all.py            # e1..e8, one process at a time, about 35 minutes
$PY scripts/sprint/a19-calibration/check_fix_b1.py       # CAL-B1 on the shipped splits
$PY scripts/sprint/a19-calibration/summarise.py          # the tables of this document from the result files
$PY scripts/sprint/a19-calibration/record_results.py     # registry entries (after committing)
$PY -m pytest -q tests/test_sprint_calibration.py        # 24 tests
```

Result files are in `experiments/results/a19-calibration/`, registry entries in
`experiments/registry/a19-calibration/`. Every experiment is seeded; evaluation files are seeds 2000-2029, pool
files 3000-3029, E7 training files 4001-4004. Peak memory stayed under 1.5 GB per process.
