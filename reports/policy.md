# Decision-policy sensitivity

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Calibrated test scores; the threshold for a cost ratio r is 1/(1+r); the review band is the cheapest band within a 0.5% review budget.

## 1. The cost ratio is a policy knob

| FN:FP | Threshold | Recall | Precision | Alert rate | Cost, no review | Band | Review rate | Cost, with review |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.500 | 0.776 | 0.882 | 0.113% | 19 | [0.0100, 1.0000) | 0.30% | 3 |
| 2 | 0.333 | 0.793 | 0.821 | 0.124% | 34 | [0.0833, 1.0000) | 0.15% | 10 |
| 5 | 0.167 | 0.897 | 0.642 | 0.180% | 59 | [0.0833, 1.0000) | 0.15% | 25 |
| 10 | 0.091 | 0.914 | 0.576 | 0.204% | 89 | [0.0091, 0.9000) | 0.30% | 30 |
| 20 | 0.048 | 0.914 | 0.576 | 0.204% | 139 | [0.0119, 0.9000) | 0.30% | 60 |
| 50 | 0.020 | 0.914 | 0.576 | 0.204% | 289 | [0.0049, 0.1569) | 0.49% | 179 |
| 100 | 0.010 | 0.948 | 0.337 | 0.362% | 408 | [0.0074, 0.0198) | 0.47% | 339 |

Moving the ratio from 1.0 to 100.0 moves recall 0.78 -> 0.95 and the alert rate 0.11% -> 0.36% without retraining anything. The project's default is 10; whoever owns the fraud budget should own that number.

## 2. Review only helps if the reviewers beat the model where it is unsure

Band [0.0091, 0.9000) sends 0.30% of traffic to review: 29 frauds and 108 legitimate transactions. The model alone gets 70% of those right (cost 59).

| Analyst accuracy | Expected review error cost | Total cost | Total cost if the model decided instead |
|---|---|---|---|
| 60% | 159 | 189 | 89 |
| 70% | 119 | 149 | 89 |
| 80% | 80 | 110 | 89 |
| 90% | 40 | 70 | 89 |
| 95% | 20 | 50 | 89 |
| 100% | 0 | 30 | 89 |

Break-even analyst accuracy: **85%**. Below that the review band costs more than letting the model decide, because the cases in the band are the ones where even the model is close to a coin flip and a tired reviewer is no better.
This is a reason to measure analyst agreement on the band, feed their decisions back as labels, and treat review capacity as part of the model's operating point rather than as a free safety net.

Figure: `reports/figures/policy.png`.
