# Temporal validation and drift

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Random split vs time-based split

Same model class, same features. The temporal model is trained on the earliest 70% of steps and tested on the last 15%, which is how it would actually be used.

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|
| random | 0.8054 | 0.9821 | 0.5269 | 0.8448 | 0.649 | 0.0388 |
| temporal | 0.8405 | 0.9423 | 0.4919 | 0.8971 | 0.6354 | 0.0021 |

## Feature drift (PSI, early 70% vs last 15%)

Time-index features (step, dayOfMonth) are excluded: they shift by construction.

No feature crosses the 0.10 moderate-drift line.

| Feature | PSI |
|---|---|
| hourOfDay | 0.0132 |
| errorBalanceOrig | 0.0004 |
| deltaDest | 0.0003 |
| oldbalanceDest | 0.0003 |
| amount | 0.0003 |
| logAmount | 0.0003 |
| deltaOrig | 0.0002 |
| amountToOrigBalance | 0.0002 |
| newbalanceDest | 0.0002 |
| oldbalanceOrg | 0.0002 |

## Daily monitoring (held-out period)

Alert rate and mean score are available without labels, so they are the signals to watch in production. Fraud rate, recall and precision need labels and arrive later.

| Day | Transactions | Fraud rate | Alert rate | Mean score | Recall | Precision |
|---|---|---|---|---|---|---|
| 26 | 5,990.0 | 0.1669% | 0.2003% | 0.0013 | 0.70 | 0.58 |
| 27 | 9,765.0 | 0.1331% | 0.2765% | 0.0013 | 0.92 | 0.44 |
| 28 | 9,677.0 | 0.1240% | 0.2377% | 0.0012 | 1.00 | 0.52 |
| 29 | 9,695.0 | 0.1753% | 0.3198% | 0.0018 | 0.88 | 0.48 |
| 30 | 9,636.0 | 0.1660% | 0.3217% | 0.0015 | 0.94 | 0.48 |

Figure: `reports/figures/drift.png`.
