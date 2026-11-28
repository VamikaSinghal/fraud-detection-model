# 0005. Three-way decision; novelty forces review

- Status: accepted, 2026-11-20 (review band), 2026-11-23 (OOD)
- Evidence: `reports/calibration.md`, `reports/conformal.md`, `reports/ood.md`, `reports/counterfactual.md`

## Context
A binary block/allow decision forces the model to answer on cases where it has no business answering: scores near
the threshold, and inputs unlike anything in training.

## Decision
Decide `fraud`, `review` or `legit`. Calibrated probabilities inside a cost-optimal band within a review budget go to
a human. An out-of-distribution detector (isolation forest plus a per-feature training envelope) forces `review`
regardless of the score.

## Alternatives considered
Conformal prediction sets and ensemble disagreement as the abstention rule; both are implemented and compared on the
same review-rate vs cost axis. The isotonic band is the default because it is cheapest at a small review budget;
conformal is the option when a coverage guarantee is required.

## Consequences
- Against the full stack an evader has to move roughly ten times further than against the model alone
  (`reports/counterfactual.md`).
- The band only pays if reviewers are accurate on hard cases; `reports/policy.md` gives the break-even accuracy.
