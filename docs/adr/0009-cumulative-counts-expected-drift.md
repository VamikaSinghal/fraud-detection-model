# 0009. Treat cumulative per-account counts as expected drift

- Status: accepted, 2026-11-23
- Evidence: `reports/drift.md`, `fraud_detection/drift.py: EXPECTED_SHIFT`

## Context
After the tuned retrain the temporal drift check reported a PSI of 1.6 on `dest_prior_txns`. The model was not
broken: a cumulative count can only grow, so the late period always has larger values than the early one.

## Decision
Exclude the cumulative history counts and amounts from the PSI alarm (`EXPECTED_SHIFT`), keep the 24-hour windowed
count in the check, and say so in the model card's limitations.

## Consequences
- The drift alarm fires on real shifts, not on the passage of time.
- A long-lived deployment should prefer the windowed variants or retrain on a rolling window; the cumulative features
  are a known source of slow degradation.
