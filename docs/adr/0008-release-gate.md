# 0008. Promotion goes through a gate with stated, noise-aware tolerances

- Status: accepted, 2026-11-23 (gate), 2026-11-26 (noise-aware)
- Evidence: `reports/release.md`, `reports/confidence.md`

## Context
Retraining is routine. A retrain that is better on PR-AUC can be worse on recall under attack, calibration or the
false-positive burden on one segment, and on a small test split it can look better by chance.

## Decision
`fraud-release` compares a challenger with the champion on the feature contract, PR-AUC, recall, recall under the
combined attack, calibration error and worst segment disparity, each with a written tolerance. PR-AUC and recall
margins are also compared with a paired bootstrap; a failing margin inside two standard deviations is reported as
"not shown to be at least as good" rather than "worse". `--promote` keeps the previous champion for rollback.

## Consequences
- Loosening a tolerance is a visible diff, not a judgement call made at deploy time.
- On the synthetic split a 0.005 PR-AUC tolerance is far inside the noise; the report says so next to it.
