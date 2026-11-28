# Data poisoning: label flipping and sanitisation

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

The attacker inserts jittered copies of training CASH_OUT frauds labelled legitimate, at the doses below, and the model is retrained with the project's own training routine and threshold tuning. Sanitisation drops a training row when a model cross-fitted on the rest gives the opposite label at least 90% probability.

| Dose | Poison rows | Defence | Poison removed | Genuine removed | Target recall | Other recall | Overall recall | FPR | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| 0.00% | 0 | none | 0 | 0 | 0.844 | 1.000 | 0.914 | 0.0868% | 0.8887 |
| 0.05% | 105 | none | 0 | 0 | 0.750 | 1.000 | 0.862 | 0.0935% | 0.8243 |
| 0.05% | 105 | sanitised | 96 | 123 | 0.781 | 1.000 | 0.879 | 0.0690% | 0.8515 |
| 0.10% | 210 | none | 0 | 0 | 0.750 | 0.962 | 0.845 | 0.0734% | 0.8708 |
| 0.10% | 210 | sanitised | 189 | 133 | 0.812 | 1.000 | 0.897 | 0.1357% | 0.5257 |
| 0.50% | 1,050 | none | 0 | 0 | 0.719 | 0.962 | 0.828 | 0.0312% | 0.8590 |
| 0.50% | 1,050 | sanitised | 722 | 141 | 0.781 | 1.000 | 0.879 | 0.0801% | 0.8577 |
| 1.00% | 2,100 | none | 0 | 0 | 0.656 | 0.962 | 0.793 | 0.0957% | 0.7462 |
| 1.00% | 2,100 | sanitised | 1309 | 155 | 0.750 | 0.962 | 0.845 | 0.1424% | 0.7117 |

## What the attack does

- Clean model: target-pattern recall 0.844, other frauds 1.000, PR-AUC 0.8887.
- At 1.00% poison (2,100 rows): target recall 0.656, other frauds 0.962, PR-AUC 0.7462.
- Every dose that hurts the targeted recall also moves test PR-AUC noticeably here; the headline metric would have shown it.

## What sanitisation buys

- Dose 0.05%: removes 96 of 105 poison rows and 123 genuine rows; target recall 0.750 -> 0.781, PR-AUC 0.8243 -> 0.8515.
- Dose 0.10%: removes 189 of 210 poison rows and 133 genuine rows; target recall 0.750 -> 0.812, PR-AUC 0.8708 -> 0.5257.
- Dose 0.50%: removes 722 of 1,050 poison rows and 141 genuine rows; target recall 0.719 -> 0.781, PR-AUC 0.8590 -> 0.8577.
- Dose 1.00%: removes 1309 of 2,100 poison rows and 155 genuine rows; target recall 0.656 -> 0.750, PR-AUC 0.7462 -> 0.7117.

Across doses the sanitiser removes 62% to 91% of the planted rows and 123 to 155 genuine rows. Each dose is a single run on a few dozen target frauds, so the recall changes are within a few frauds of each other (audit AUD-17). The poison is built in feature space from the defender's own training frauds, which flatters a cross-fitted sanitiser (audit AUD-34). Label provenance (who supplied each label) is the stronger control; this measures what a purely statistical defence can do without it.

Figure: `reports/figures/poison.png`.
