# Counterfactual explanations: recourse and fragility

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Greedy search over the actions amount, newbalanceDest, step (books kept consistent: the sender's and a customer destination's new balance follow the amount) for the smallest edit that takes the raw score below the tuned threshold (0.6053). Distance = sum over actions of |new - old| / (|old| + 1), a day = 1.0 for step; a flip within 10% is called fragile.

| Set | Model | n | Flipped | Median distance | Fragile (<= 10%) | One edit enough | Fields edited |
|---|---|---|---|---|---|---|---|
| detected frauds | baseline | 53 | 100% | 0.103 | 49% | 100% | newbalanceDest (41), amount (12) |
| detected frauds | hardened | 49 | 100% | 0.291 | 45% | 100% | newbalanceDest (33), amount (15), step (1) |
| false positives | baseline | 39 | 100% | 0.125 | 46% | 100% | step (16), newbalanceDest (15), amount (8) |

## Fragility of true positives

49% of the frauds the baseline model catches can be hidden by edits totalling no more than 10% relative change, and 100% by editing a single field. The field that most often does it is `newbalanceDest`. This is the per-transaction floor under the fixed attacks in `reports/robustness.md`.

Adversarial training moves the boundary further from the frauds: fragile share 49% -> 45%, median distance 0.103 -> 0.291.

Median-cost example: CASH_OUT of 26,488.59 from a balance of 26,488.59 (score 0.999): newbalanceDest 29,111.58 -> 32,121.69 (score 0.009, distance 0.103)

## Recourse for false positives

100% of wrongly flagged legitimate transactions have a counterfactual within the search budget; the typical one changes `step` with median distance 0.125. Where the only recourse is an edit the customer cannot reasonably make (booking the recipient's balance differently, say), the flag is not something the customer can act on and the review band is the right place for it.

Median-cost example: TRANSFER of 14,395.28 from a balance of 14,395.28 (score 0.685): step 379.00 -> 382.00 (score 0.555, distance 0.125)

Scores are the raw model probability; the calibrated review band and the OOD detector are not part of this search, so an edit that passes here may still land in review.

Figure: `reports/figures/counterfactual.png`.
