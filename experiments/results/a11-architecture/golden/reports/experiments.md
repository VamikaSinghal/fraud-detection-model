# Training experiments

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Model class: `hist_gradient_boosting`.

## Cost-sensitive training vs post-hoc thresholding

Cost = 10·FN + 1·FP on the test split.

| Weighting | Threshold | Value | Test cost | PR-AUC | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.5 | 0.5 | 132 | 0.8519 | 0.9574 | 0.7759 | 0.8571 | 2 | 13 |
| none | tuned | 0.011 | 131 | 0.8519 | 0.6076 | 0.8276 | 0.7007 | 31 | 10 |
| balanced | 0.5 | 0.5 | 100 | 0.8887 | 0.5146 | 0.9138 | 0.6584 | 50 | 5 |
| balanced | tuned | 0.6053 | 89 | 0.8887 | 0.5761 | 0.9138 | 0.7067 | 39 | 5 |
| cost | 0.5 | 0.5 | 102 | 0.8824 | 0.8033 | 0.8448 | 0.8235 | 12 | 9 |
| cost | tuned | 0.1277 | 112 | 0.8824 | 0.6098 | 0.8621 | 0.7143 | 32 | 8 |

Lowest cost: **balanced weighting, tuned threshold** (89).
Tuning the threshold instead of using 0.5 saves up to 11 cost units for the same model; the weighting scheme moves test PR-AUC between 0.852 and 0.889. Both levers matter; neither replaces the other.

## Learning curve

| Train fraction | Rows | Frauds | Val PR-AUC | Test PR-AUC |
|---|---|---|---|---|
| 5% | 10,500 | 14 | 0.2293 | 0.2839 |
| 10% | 21,000 | 27 | 0.5702 | 0.5969 |
| 25% | 52,500 | 68 | 0.7539 | 0.8254 |
| 50% | 105,000 | 136 | 0.8000 | 0.7786 |
| 100% | 210,000 | 273 | 0.8859 | 0.8887 |

Figure: `reports/figures/experiments.png`.
