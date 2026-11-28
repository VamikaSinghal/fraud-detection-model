# 0010. Do not promote the adversarially hardened model yet

- Status: accepted, 2026-11-23; revisit on the real PaySim run
- Evidence: `reports/release.md`, `reports/robustness.md`, `reports/stability.md`

## Context
Adversarial training on attacked copies of the training frauds lifts recall under the combined evasion attack and
moves the decision boundary further from the frauds. It is the obvious mitigation for the project's largest weakness.

## Decision
Keep the baseline as champion. The release gate holds the hardened model: its PR-AUC and recall are lower (within
bootstrap noise on this split) and its worst false-positive disparity across segments is higher (5.9 vs 4.2). The gate
does not estimate noise for the disparity check, so whether that difference is real is untested (audit).

## Consequences
- The deployed model stays more evadable than it needs to be. The evasion-risk flag from ensemble disagreement and the
  OOD detector are the compensating controls.
- The hardened model leans on different features (`reports/stability.md`), so promoting it later means regenerating
  case notes and rechecking the segment audit, not just swapping a file.
- Revisit when the real data gives a test split large enough to tell the PR-AUC difference from noise.
