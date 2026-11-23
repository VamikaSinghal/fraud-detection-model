# Training experiments

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Model class: `hist_gradient_boosting`.

## Cost-sensitive training vs post-hoc thresholding

Cost = 10·FN + 1·FP on the test split.

| Weighting | Threshold | Value | Test cost | PR-AUC | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.5 | 0.5 | 380 | 0.1328 | 0.1743 | 0.6552 | 0.2754 | 180 | 20 |
| none | tuned | 1.0 | 368 | 0.1328 | 0.2023 | 0.6034 | 0.303 | 138 | 23 |
| balanced | 0.5 | 0.5 | 123 | 0.8547 | 0.7833 | 0.8103 | 0.7966 | 13 | 11 |
| balanced | tuned | 0.2471 | 117 | 0.8547 | 0.7385 | 0.8276 | 0.7805 | 17 | 10 |
| cost | 0.5 | 0.5 | 123 | 0.8808 | 0.9388 | 0.7931 | 0.8598 | 3 | 12 |
| cost | tuned | 0.0047 | 99 | 0.8808 | 0.6375 | 0.8793 | 0.7391 | 29 | 7 |

Lowest cost: **cost weighting, tuned threshold** (99).
Tuning the threshold instead of using 0.5 saves up to 24 cost units for the same model; the weighting scheme moves test PR-AUC between 0.133 and 0.881. Both levers matter; neither replaces the other.

## Learning curve

| Train fraction | Rows | Frauds | Val PR-AUC | Test PR-AUC |
|---|---|---|---|---|
| 5% | 10,500 | 14 | 0.2605 | 0.3340 |
| 10% | 21,000 | 27 | 0.6442 | 0.6209 |
| 25% | 52,500 | 68 | 0.7542 | 0.8176 |
| 50% | 105,000 | 136 | 0.7805 | 0.8139 |
| 100% | 210,000 | 273 | 0.8126 | 0.8547 |

Figure: `reports/figures/experiments.png`.
