# Temporal validation and drift

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## Random split vs time-based split

Same model class, same features. The temporal model is trained on the earliest 70% of steps and tested on the last 15%, which is how it would actually be used.

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|
| random | 0.8887 | 0.9846 | 0.5761 | 0.9138 | 0.7067 | 0.6053 |
| temporal | 0.9381 | 0.9816 | 0.6375 | 0.9623 | 0.7669 | 0.7976 |

## Feature drift (PSI, early 70% vs last 15%)

Excluded as shifting by construction: time index (step, dayOfMonth) and cumulative per-account counts (dest_prior_txns, dest_prior_amount, orig_prior_txns, orig_prior_amount), which only grow as history accumulates. The windowed `*_prior_txns_24h` features are the stationary form and are included.

No feature crosses the 0.10 moderate-drift line.

| Feature | PSI |
|---|---|
| hourOfDay | 0.0148 |
| deltaOrig | 0.0003 |
| amountToOrigBalance | 0.0003 |
| logAmount | 0.0002 |
| amount | 0.0002 |
| errorBalanceDest | 0.0002 |
| oldbalanceOrg | 0.0002 |
| dest_prior_txns_24h | 0.0002 |
| newbalanceOrig | 0.0001 |
| errorBalanceOrig | 0.0001 |

## Daily monitoring (held-out period)

Alert rate and mean score are available without labels, so they are the signals to watch in production. Fraud rate, recall and precision need labels and arrive later.

| Day | Transactions | Fraud rate | Alert rate | Mean score | Recall | Precision |
|---|---|---|---|---|---|---|
| 26 | 5,938.0 | 0.1347% | 0.1852% | 0.0034 | 0.88 | 0.64 |
| 27 | 9,680.0 | 0.0620% | 0.1033% | 0.0028 | 1.00 | 0.60 |
| 28 | 9,704.0 | 0.1958% | 0.2782% | 0.0046 | 0.95 | 0.67 |
| 29 | 9,743.0 | 0.0718% | 0.1334% | 0.0027 | 1.00 | 0.54 |
| 30 | 9,645.0 | 0.1348% | 0.1970% | 0.0035 | 1.00 | 0.68 |

Figure: `reports/figures/drift.png`.
