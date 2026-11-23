# Epistemic uncertainty (bootstrap ensemble)

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

5 members of `hist_gradient_boosting` trained on bootstrap resamples of the training split.

| | PR-AUC | ROC-AUC |
|---|---|---|
| single model | 0.8547 | 0.9985 |
| ensemble mean | 0.8716 | 0.9816 |

## Do the members disagree more under attack?

| Group | n | Mean score | Mean std | Share with std > 0.1 |
|---|---|---|---|---|
| legit | 20,000 | 0.0006 | 0.0006 | 0.1% |
| clean fraud | 58 | 0.7832 | 0.0620 | 20.7% |
| partial_drain | 58 | 0.6789 | 0.0571 | 17.2% |
| consistent_dest | 58 | 0.5822 | 0.1419 | 39.7% |
| small_amounts | 58 | 0.1319 | 0.0304 | 8.6% |
| split_transaction | 191 | 0.1623 | 0.0726 | 18.8% |
| combined | 58 | 0.2784 | 0.1476 | 55.2% |

Disagreement on the `combined` attack is 250x the disagreement on legitimate traffic. That makes ensemble spread a usable attack signal.

## Abstaining by disagreement

| Review % | Std cutoff | Frauds in review | Auto FN | Auto FP | Auto cost |
|---|---|---|---|---|---|
| 0.10% | 0.1624 | 11 | 8 | 0 | 80 |
| 0.25% | 0.0082 | 18 | 5 | 0 | 50 |
| 0.50% | 0.0017 | 23 | 5 | 0 | 50 |
| 1.00% | 0.0005 | 33 | 3 | 0 | 30 |
| 2.00% | 0.0002 | 42 | 3 | 0 | 30 |

For comparison, isotonic band: review 0.33%, auto cost 70.

For comparison, conformal (chosen alpha): review 0.51%, auto cost 213.

Figure: `reports/figures/uncertainty.png`.
