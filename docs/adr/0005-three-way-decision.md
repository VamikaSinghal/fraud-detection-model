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
- Audit note (AUD-13): the "ten times further" comparison used a stricter target for the full stack (auto-allow)
  than for the model alone, on a distance that saturates near 1.0. Against the same target the gap is about 2x, and
  96% of detected frauds can still be edited into an automatic allow.
- Audit note (AUD-09, AUD-26): the deployed rule auto-blocks 21% of test frauds and sends 1.17% of traffic to review,
  because the OOD detector adds its own review load on top of the band's budget.
- The band only pays if reviewers are accurate on hard cases; `reports/policy.md` gives the break-even accuracy.
