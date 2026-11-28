# 0001. Select and report models by PR-AUC, not accuracy

- Status: accepted, 2026-11-19
- Evidence: `reports/results.md`, `reports/scorecard.md`

## Context
Fraud is about 0.13% of PaySim transactions. A model that never flags anything is 99.87% accurate. The tutorial this
project started from headlines "94% accuracy"; on this base rate that number says nothing about catching fraud.

## Decision
Rank models by validation PR-AUC (average precision), which looks only at how well frauds are ranked above
legitimate traffic. Report precision and recall at the operating threshold next to it. Accuracy is printed for
completeness with a note that it is uninformative.

## Consequences
- Every model in the results table has 99.6%+ accuracy, and the table shows why that is meaningless: logistic
  regression's PR-AUC is under half the booster's.
- PR-AUC is threshold-free, so it cannot be the whole story: the operating point is set separately (ADR 0002), and
  the scorecard shows the PR-AUC winner is not the winner on every axis.
- On a test split with a few dozen frauds PR-AUC is noisy; see ADR 0008 and `reports/confidence.md`.
