# Calibration research (sprint a19-calibration)

_DRAFT checkpoint: E1 and E2 are final; E3 to E8 are still running and their sections are placeholders._

All results are on synthetic PaySim-shaped data from `fraud_detection.synth`. Nothing here is evidence about real
payment traffic.

## Method in brief

- The shipped model (`models/best.joblib`, class-weighted HistGradientBoosting) is kept fixed. Calibrators are
  fitted on the shipped validation split (45,000 rows, 59 frauds), as `fraud-calibrate` does.
- The shipped test split has 58 frauds, too few to compare calibrators. The evaluation population is 30 fresh files
  from the same generator (seeds 2000-2029, 9,000,000 rows, 11,700 frauds), processed as `fraud-data` processes its
  own file. A second set of 30 files (seeds 3000-3029) supplies calibration sets.
- Intervals are cluster bootstraps over files. Differences are paired.

## E1: calibrators fitted on the shipped validation split, scored on the population

See `experiments/results/a19-calibration/e1_methods.json`.

## E2: calibration-set size and the calibration-set lottery

See `experiments/results/a19-calibration/e2_small_sets.json`.
