# Feature-group ablation

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Model class: `hist_gradient_boosting`, same splits and hyperparameters for every row.

| Variant | Features | Val PR-AUC | Test PR-AUC | Delta (test) |
|---|---|---|---|---|
| full | 28 | 0.8126 | 0.8547 | +0.0000 |
| drop balance_errors | 23 | 0.4403 | 0.4697 | -0.3850 |
| only balance_errors | 5 | 0.5160 | 0.3737 | -0.4810 |
| drop amount | 25 | 0.8239 | 0.8495 | -0.0052 |
| only amount | 3 | 0.1467 | 0.1518 | -0.7028 |
| drop raw_balances | 24 | 0.7561 | 0.8267 | -0.0280 |
| only raw_balances | 4 | 0.1792 | 0.1313 | -0.7234 |
| drop type | 23 | 0.7929 | 0.8437 | -0.0110 |
| only type | 5 | 0.0050 | 0.0049 | -0.8498 |
| drop time | 25 | 0.8464 | 0.8581 | +0.0034 |
| only time | 3 | 0.0012 | 0.0013 | -0.8533 |
| drop destination | 26 | 0.8147 | 0.8343 | -0.0204 |
| only destination | 2 | 0.0029 | 0.0040 | -0.8507 |
| drop history | 22 | 0.8172 | 0.7777 | -0.0770 |
| only history | 6 | 0.1174 | 0.2289 | -0.6258 |

Most load-bearing group: **balance_errors** (removing it costs 0.3850 PR-AUC).

Figure: `reports/figures/ablation.png`.
