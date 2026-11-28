# 0002. Decide with a cost-derived threshold on a calibrated probability

- Status: accepted, 2026-11-19 (threshold), 2026-11-20 (calibration)
- Evidence: `reports/results.md`, `reports/calibration.md`, `reports/policy.md`

## Context
The default 0.5 threshold is arbitrary, and boosted trees trained with class weights produce scores that are not
probabilities. A missed fraud and a false alarm do not cost the same.

## Decision
Set the cost of a missed fraud to 10 false alarms (`config.COST_FALSE_NEGATIVE`). Tune the raw-score threshold on
validation to minimise that cost. Fit an isotonic calibrator on validation scores; the production decision is the
calibrated probability against the Bayes-optimal threshold 1/(1+10), with a review band around it.

## Alternatives considered
- 0.5 on raw scores: measurably more expensive in `reports/experiments.md`.
- Cost-weighted training instead of thresholding: compared in the same report; the two levers are not equivalent,
  and post-hoc thresholding keeps the trained model independent of the cost assumption.

## Consequences
- The cost ratio is a business number, not a model property. `reports/policy.md` sweeps it so whoever owns the fraud
  budget can see what moving it does to recall and alert rate.
- Calibration is fitted on validation only and must be refitted when the alert rate drifts.
