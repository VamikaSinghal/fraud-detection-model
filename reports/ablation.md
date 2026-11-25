# Feature-group ablation

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Model class: `hist_gradient_boosting`, same splits and hyperparameters for every row.

| Variant | Features | Val PR-AUC | Test PR-AUC | Delta (test) |
|---|---|---|---|---|
| full | 28 | 0.8859 | 0.8887 | +0.0000 |
| drop balance_errors | 23 | 0.4361 | 0.4806 | -0.4081 |
| only balance_errors | 5 | 0.5990 | 0.5458 | -0.3429 |
| drop amount | 25 | 0.8924 | 0.8842 | -0.0045 |
| only amount | 3 | 0.1124 | 0.1429 | -0.7458 |
| drop raw_balances | 24 | 0.8156 | 0.8158 | -0.0729 |
| only raw_balances | 4 | 0.1273 | 0.0977 | -0.7910 |
| drop type | 23 | 0.8424 | 0.8708 | -0.0179 |
| only type | 5 | 0.0050 | 0.0049 | -0.8838 |
| drop time | 25 | 0.8783 | 0.8864 | -0.0023 |
| only time | 3 | 0.0014 | 0.0013 | -0.8874 |
| drop destination | 26 | 0.8816 | 0.8890 | +0.0003 |
| only destination | 2 | 0.0029 | 0.0040 | -0.8847 |
| drop history | 22 | 0.8468 | 0.8399 | -0.0488 |
| only history | 6 | 0.1128 | 0.2101 | -0.6786 |

Most load-bearing group: **balance_errors** (removing it costs 0.4081 PR-AUC).

Figure: `reports/figures/ablation.png`.
