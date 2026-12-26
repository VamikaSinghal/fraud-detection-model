# Epistemic uncertainty (bootstrap ensemble)

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

5 members of `hist_gradient_boosting` trained on bootstrap resamples of the training split.

| | PR-AUC | ROC-AUC |
|---|---|---|
| single model | 0.8887 | 0.9846 |
| ensemble mean | 0.8891 | 0.9979 |

## Do the members disagree more under attack?

| Group | n | Mean score | Mean std | Share with std > 0.1 |
|---|---|---|---|---|
| legit | 20,000 | 0.0017 | 0.0012 | 0.3% |
| clean fraud | 58 | 0.8714 | 0.0376 | 13.8% |
| partial_drain | 58 | 0.8044 | 0.0553 | 22.4% |
| consistent_dest | 58 | 0.7361 | 0.0720 | 22.4% |
| small_amounts | 58 | 0.1919 | 0.0301 | 12.1% |
| split_transaction | 191 | 0.2540 | 0.0721 | 22.5% |
| combined | 58 | 0.5158 | 0.0988 | 32.8% |

Disagreement on the `combined` attack is 80x the disagreement on legitimate traffic. The independent audit found that the ratio mostly reflects the score (the members' spread is near zero when their mean score is near 0 or 1, and attacked frauds get intermediate scores) and that the disagreement adds little beyond the score itself, so spread is not established as an attack signal (audit AUD-11, on the project's synthetic data).

## Abstaining by disagreement

| Review % | Std cutoff | Frauds in review | Auto FN | Auto FP | Auto cost |
|---|---|---|---|---|---|
| 0.10% | 0.2399 | 4 | 5 | 19 | 69 |
| 0.25% | 0.1128 | 7 | 4 | 7 | 47 |
| 0.50% | 0.0352 | 10 | 2 | 1 | 21 |
| 1.00% | 0.0116 | 14 | 2 | 0 | 20 |
| 2.00% | 0.0046 | 16 | 2 | 0 | 20 |

For comparison, isotonic band: review 0.30%, auto cost 30.

For comparison, conformal (chosen alpha): review 0.60%, auto cost 618.

Figure: `reports/figures/uncertainty.png`.
