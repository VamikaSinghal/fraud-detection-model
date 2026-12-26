# Counterfactual explanations: recourse and fragility

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Greedy search over the actions amount, newbalanceDest, step (books kept consistent: the sender's and a customer destination's new balance follow the amount) for the smallest edit that takes the raw score below the tuned threshold (0.6053). Distance = sum over actions of |new - old| / (|old| + 1), a day = 1.0 for step; a flip within 10% is called fragile.

| Set | Model | n | Flipped | Median distance | Fragile (<= 10%) | One edit enough | Fields edited |
|---|---|---|---|---|---|---|---|
| detected frauds | baseline | 53 | 100% | 0.103 | 49% | 100% | newbalanceDest (42), amount (11) |
| detected frauds | baseline (realistic) | 53 | 100% | 0.542 | 2% | 100% | amount (53) |
| detected frauds | full stack | 53 | 94% | 0.999 | 34% | 94% | amount (25), newbalanceDest (25) |
| detected frauds | hardened | 49 | 100% | 0.165 | 47% | 100% | newbalanceDest (38), amount (10), step (1) |
| false positives | baseline | 39 | 100% | 0.125 | 46% | 100% | step (16), newbalanceDest (14), amount (9) |

## Fragility of true positives

**Read this first.** The unrestricted search below may rewrite how the destination's bank books the transfer, which a sender cannot do. Restricted to what a sender controls (an amount within the available balance with the bank's booking kept, and a delay of up to a day), 2% of the caught frauds can be hidden within 10% relative change and 100% at any distance. The unrestricted figure, 49%, is an upper bound on a capability no real attacker has; quote the realistic one.

49% of the frauds the baseline model catches can be hidden by edits totalling no more than 10% relative change, and 100% by editing a single field. The field that most often does it is `newbalanceDest`. This is the per-transaction floor under the fixed attacks in `reports/robustness.md`.

Adversarial training moves the boundary further from the frauds: fragile share 49% -> 47%, median distance 0.103 -> 0.165.

Median-cost example: CASH_OUT of 26,488.59 from a balance of 26,488.59 (score 0.999): newbalanceDest 29,111.58 -> 32,121.69 (score 0.009, distance 0.103)

## The whole stack, not just the model

Against the deployed decision (calibrated probability in the auto-allow band and no out-of-distribution flag), 94% of the same frauds can still be edited into an automatic allow, 34% within 10% relative change, median distance 0.999 (model alone: 100%, 49%, 0.103). The review band and OOD detector add real protection: an evader must move further, and the rest land in front of a human.

Median-cost example against the full stack: CASH_OUT of 52,764.16 from a balance of 52,764.16 (score 0.867): newbalanceDest 1,771.70 -> 0.00 (score 0.000, distance 0.999)

## Recourse for false positives

100% of wrongly flagged legitimate transactions have a counterfactual within the search budget; the typical one changes `step` with median distance 0.125. Where the only recourse is an edit the customer cannot reasonably make (booking the recipient's balance differently, say), the flag is not something the customer can act on and the review band is the right place for it.

Median-cost example: TRANSFER of 14,395.28 from a balance of 14,395.28 (score 0.685): step 379.00 -> 382.00 (score 0.555, distance 0.125)

Scores in the first table are the raw model probability; the full-stack section uses the deployed decision, including the calibrated review band and the OOD detector.

Figure: `reports/figures/counterfactual.png`.
