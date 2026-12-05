# Calibration research (sprint a19-calibration)

_DRAFT checkpoint: E1 and E2 are final; E3 to E8 are queued and their sections are placeholders._

Everything here is measured on synthetic PaySim-shaped data from `fraud_detection.synth`. None of it is evidence
about real payment traffic. Reproduction commands use `PY=.../.claude/sprint/py` from the worktree root.

## Method

- **What is fitted on what (as shipped).** `calibration.py:main` scores the validation and test splits with the
  class-weighted booster in `models/best.joblib`, fits `IsotonicRegression(out_of_bounds="clip")` on the 45,000
  validation rows (59 frauds), reports Brier and a 15-bin equal-width ECE on the test split (58 frauds), sets the
  decision threshold to c_fp / (c_fn + c_fp) = 1/11 on the calibrated probability, and picks a review band from a
  6 x 7 grid on the same validation rows (lowest automatic-decision cost with at most 0.5% of rows in review;
  review counted as free and perfect). The served band is [0.0091, 0.9), so the 1/11 threshold never decides
  anything on its own: below 0.0091 is allowed, 0.9 and above is blocked, everything between is reviewed.
- **Why a population.** 58 test frauds cannot rank calibrators: the test-split interval of the isotonic Brier score
  is [0.00022, 0.00047]. The evaluation population is 30 fresh files from the same generator (seeds 2000-2029;
  9,000,000 rows; 11,700 frauds), each processed as `fraud-data` processes its own file and scored with the shipped
  model. A second set of 30 files (seeds 3000-3029) supplies calibration sets. The files share no row with the
  model's training data. They are the same distribution as the test split, so this measures sampling error, not
  shift; shifts are constructed separately (E3 to E5).
- **Calibrators** (`scripts/sprint/a19-calibration/lib.py`), all functions of the raw score s:
  raw; `prior` (logit s + log(n1/n0) from the training class counts, no calibration labels); `bias` (logit s + b);
  `temperature` (logit s / T); `platt` (a logit s + b, Platt's smoothed targets); `beta` (a log s - b log(1 - s) + c,
  a, b >= 0); `isotonic` (the shipped one, through `calibration.fit_calibrator`; the refit is bit-identical to the
  calibrator in the bundle).
- **Metrics.** Brier; log loss with probabilities clipped to [1e-6, 1 - 1e-6] (isotonic emits exact 0 and 1, so its
  log loss depends on the clip; the share of frauds at exactly 0 is reported next to it); calibration slope and
  calibration-in-the-large (logistic refit of the label on logit p); mean predicted probability among frauds;
  expected / observed frauds (E/O) overall and in the top 10% / 1% / 0.1% of scores; equal-mass ECE over all rows
  and inside the top 1% of scores; the repository's equal-width ECE; and, for the rule "flag when p >= 1/11", the
  realised cost (10 per missed fraud, 1 per false alarm, per 45,000 rows, the size of the test split) against the
  cost the probabilities themselves predict and against the best threshold the ranking allows on the population
  (the oracle: 80.5 per 45,000 rows at raw score 0.777).
- **Uncertainty.** A file is the resampling unit (rows in a file share a mule pool and account histories): cluster
  bootstrap over the 30 files, 1,000 replicates, paired for differences. In E2 and E8 the spread across calibration
  sets is reported as such (percentiles, not confidence intervals), and paired contrasts resample pool files.
- **Limits.** One model (the shipped one) except in E7. One generator. Selection of calibrators, thresholds and
  bands never uses the evaluation population or the test split.

## E1. Calibrators fitted on the shipped validation split, scored on the population

`$PY scripts/sprint/a19-calibration/e1_methods.py` (65 s), results in
`experiments/results/a19-calibration/e1_methods.json`. 9,000,000 rows, 11,700 frauds; 95% intervals.

| method | Brier x1e6 | log loss x1e3 | slope | E/O | top-1% ECE | cost of p >= 1/11 per 45k | cost its own p predicts | frauds at p = 0 |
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

## E2. Calibration-set size and the calibration-set lottery

`$PY scripts/sprint/a19-calibration/e2_small_sets.py` (9 minutes), results in `e2_small_sets.json` and
`e2_small_sets_fits.csv` (one row per fit). Mean over calibration sets, [5%, 95%] across sets.

| frauds | sets | method | Brier x1e6 | log loss x1e3 | cost per 45k (worst set) | frauds at p = 0 (worst set) | raw-score cut of p >= 1/11 |
|---|---|---|---|---|---|---|---|
| 10 | 180 | isotonic | 421 | 3.20 | 98.9 [80.9, 139.6] (305) | 7.0% (52%) | 0.75 [0.25, 0.99] |
| 10 | 180 | platt | 366 | 1.53 | 82.6 [80.7, 86.1] (90) | 0 | 0.79 [0.66, 0.89] |
| 30 | 180 | isotonic | 373 | 2.03 | 90.1 [80.8, 110.7] (150) | 2.7% (13%) | 0.76 [0.38, 0.98] |
| 30 | 180 | platt | 356 | 1.43 | 82.5 [80.7, 86.0] (88) | 0 | 0.81 [0.73, 0.88] |
| 59 | 180 | isotonic | 362 | 1.71 | 86.3 [80.7, 98.2] (122) | 1.5% (10%) | 0.77 [0.45, 0.96] |
| 59 | 180 | platt | 355 | 1.41 | 82.6 [80.7, 85.2] (86) | 0 | 0.82 [0.75, 0.88] |
| 100 | 90 | isotonic | 356 | 1.56 | 84.6 [80.8, 96.2] (109) | 0.9% (4.5%) | 0.76 [0.54, 0.95] |
| 100 | 90 | platt | 355 | 1.41 | 82.5 [80.8, 84.3] (86) | 0 | 0.82 [0.76, 0.87] |
| 390 | 30 | isotonic | 348 | 1.38 | 82.6 [80.9, 85.4] (95) | 0.2% (0.9%) | 0.76 [0.62, 0.88] |
| 390 | 30 | platt | 354 | 1.40 | 82.6 [81.9, 83.5] (84) | 0 | 0.83 [0.81, 0.85] |
| 1,170 | 10 | isotonic | 345 | 1.35 | 81.5 [81.0, 82.6] (83) | 0.1% (0.4%) | 0.77 [0.69, 0.84] |
| 1,170 | 10 | platt | 354 | 1.40 | 82.6 [82.3, 83.0] (83) | 0 | 0.83 [0.82, 0.85] |

## E3 to E8

Pending.
