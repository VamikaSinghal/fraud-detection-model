# Temporal validation and drift

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Random split vs time-based split

Same model class, same features. The temporal model is trained on the earliest 70% of steps and tested on the last 15%, which is how it would actually be used.

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|
| random | 0.8547 | 0.9985 | 0.7385 | 0.8276 | 0.7805 | 0.2471 |
| temporal | 0.9067 | 0.9738 | 0.7164 | 0.9057 | 0.8 | 0.0696 |

## Feature drift (PSI, early 70% vs last 15%)

Time-index features (step, dayOfMonth) are excluded: they shift by construction.

2 feature(s) above the 0.10 moderate-drift line: dest_prior_txns, dest_prior_amount.

| Feature | PSI |
|---|---|
| dest_prior_txns | 1.6141 |
| dest_prior_amount | 0.8370 |
| hourOfDay | 0.0148 |
| deltaOrig | 0.0003 |
| amountToOrigBalance | 0.0003 |
| logAmount | 0.0002 |
| amount | 0.0002 |
| errorBalanceDest | 0.0002 |
| oldbalanceOrg | 0.0002 |
| dest_prior_txns_24h | 0.0002 |

## Daily monitoring (held-out period)

Alert rate and mean score are available without labels, so they are the signals to watch in production. Fraud rate, recall and precision need labels and arrive later.

| Day | Transactions | Fraud rate | Alert rate | Mean score | Recall | Precision |
|---|---|---|---|---|---|---|
| 26 | 5,938.0 | 0.1347% | 0.2021% | 0.0017 | 0.88 | 0.58 |
| 27 | 9,680.0 | 0.0620% | 0.0826% | 0.0011 | 1.00 | 0.75 |
| 28 | 9,704.0 | 0.1958% | 0.2267% | 0.0019 | 0.84 | 0.73 |
| 29 | 9,743.0 | 0.0718% | 0.1129% | 0.0012 | 1.00 | 0.64 |
| 30 | 9,645.0 | 0.1348% | 0.1452% | 0.0016 | 0.92 | 0.86 |

Figure: `reports/figures/drift.png`.
