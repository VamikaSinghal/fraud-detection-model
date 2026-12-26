# Epistemic uncertainty (bootstrap ensemble)

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

5 members of `hist_gradient_boosting` trained on bootstrap resamples of the training split.

| | PR-AUC | ROC-AUC |
|---|---|---|
| single model | 0.8887 | 0.9846 |
| ensemble mean | 0.8683 | 0.9974 |

## Do the members disagree more under attack?

| Group | n | Mean score | Mean std | Share with std > 0.1 |
|---|---|---|---|---|
| legit | 20,000 | 0.0036 | 0.0025 | 0.4% |
| clean fraud | 58 | 0.8730 | 0.0370 | 12.1% |
| partial_drain | 58 | 0.8749 | 0.0450 | 13.8% |
| consistent_dest | 58 | 0.7395 | 0.0790 | 25.9% |
| small_amounts | 58 | 0.2019 | 0.0340 | 12.1% |
| split_transaction | 191 | 0.2448 | 0.0480 | 18.8% |
| combined | 58 | 0.5795 | 0.1028 | 41.4% |

Disagreement on the `combined` attack is 40x the disagreement on legitimate traffic. The independent audit found that the ratio mostly reflects the score (the members' spread is near zero when their mean score is near 0 or 1, and attacked frauds get intermediate scores) and that the disagreement adds little beyond the score itself, so spread is not established as an attack signal (audit AUD-11, on the project's synthetic data).

## Abstaining by disagreement

| Review % | Std cutoff | Frauds in review | Auto FN | Auto FP | Auto cost |
|---|---|---|---|---|---|
| 0.10% | 0.2603 | 3 | 8 | 29 | 109 |
| 0.25% | 0.1780 | 5 | 6 | 29 | 89 |
| 0.50% | 0.0656 | 8 | 3 | 12 | 42 |
| 1.00% | 0.0245 | 12 | 2 | 4 | 24 |
| 2.00% | 0.0088 | 13 | 2 | 3 | 23 |

For comparison, isotonic band: review 0.30%, auto cost 30.

For comparison, conformal (chosen alpha): review 0.60%, auto cost 618.

Figure: `reports/figures/uncertainty.png`.
