# Confidence in the headline numbers

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Test split: 45,000 rows, 58 frauds. 300 bootstrap resamples; 95% percentile intervals.

| Metric | Point | 95% CI | Width | Bootstrap std |
|---|---|---|---|---|
| pr_auc | 0.8887 | [0.8079, 0.9525] | 0.1446 | 0.0361 |
| recall | 0.9138 | [0.8315, 0.9806] | 0.1491 | 0.0375 |
| precision | 0.5761 | [0.4747, 0.6684] | 0.1936 | 0.0526 |
| fpr | 0.0009 | [0.0006, 0.0012] | 0.0006 | 0.0001 |
| attack_recall | 0.5345 | [0.4138, 0.6552] | 0.2414 | 0.0651 |

## What this means for the release gate

- `pr_auc`: tolerance 0.005 against an interval width of 0.145: a difference inside the tolerance cannot be told from noise on this split, and neither can one several times larger. The gate marks such margins as within noise.
- `recall`: tolerance 0.02 against an interval width of 0.149: a difference inside the tolerance cannot be told from noise on this split, and neither can one several times larger. The gate marks such margins as within noise.
- `attack_recall`: tolerance 0.02 against an interval width of 0.241: a difference inside the tolerance cannot be told from noise on this split, and neither can one several times larger. The gate marks such margins as within noise.

## Seed variance

`5` retrains of the best model class with different seeds on identical data: test PR-AUC 0.8514 to 0.8785 (std 0.0111). That spread is comparable to the differences between tuning trials and between models in the scorecard; a single run's PR-AUC should be read to two decimals, not four.

With 58 frauds in the test split, every recall figure in this project moves by one fraud in 58 (~1.7%) for a single changed decision. On the full PaySim test split (about 1,200 frauds) these intervals shrink by a factor of four or so.

Figure: `reports/figures/confidence.png`.
