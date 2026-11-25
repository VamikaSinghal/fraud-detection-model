# Selective labels: the review-queue feedback loop

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

A model trained on 30% of the training split is retrained 4 times on the rest, arriving in chunks in which 50% of the frauds use the combined evasion pattern. Labels come from each policy; the audit policy labels a random 2% of unflagged rows. Every round is scored on the same test split, on the original frauds and on their evasion-pattern versions.

Starting point (round 0): recall 0.845 on original frauds, 0.379 on the evasion pattern.

| Policy | Round | Pool rows | Pool frauds | PR-AUC | Recall | FPR | Evasion-pattern recall |
|---|---|---|---|---|---|---|---|
| oracle | 0 | 63,000 | 90 | 0.8043 | 0.845 | 0.0645% | 0.379 |
| oracle | 1 | 99,750 | 138 | 0.7881 | 0.759 | 0.0445% | 0.414 |
| oracle | 2 | 136,500 | 183 | 0.8302 | 0.845 | 0.0846% | 0.552 |
| oracle | 3 | 173,250 | 226 | 0.8538 | 0.879 | 0.1001% | 0.690 |
| oracle | 4 | 210,000 | 273 | 0.8747 | 0.862 | 0.1068% | 0.724 |
| flagged_only | 0 | 63,000 | 90 | 0.8043 | 0.845 | 0.0645% | 0.379 |
| flagged_only | 1 | 63,047 | 117 | 0.8401 | 0.828 | 0.1001% | 0.517 |
| flagged_only | 2 | 63,111 | 147 | 0.8323 | 0.810 | 0.0690% | 0.552 |
| flagged_only | 3 | 63,174 | 174 | 0.8626 | 0.810 | 0.0334% | 0.500 |
| flagged_only | 4 | 63,223 | 206 | 0.8769 | 0.862 | 0.0979% | 0.621 |
| implicit_negative | 0 | 63,000 | 90 | 0.8043 | 0.845 | 0.0645% | 0.379 |
| implicit_negative | 1 | 99,750 | 117 | 0.8497 | 0.862 | 0.0734% | 0.483 |
| implicit_negative | 2 | 136,500 | 148 | 0.8424 | 0.862 | 0.0801% | 0.603 |
| implicit_negative | 3 | 173,250 | 178 | 0.8602 | 0.879 | 0.0979% | 0.655 |
| implicit_negative | 4 | 210,000 | 216 | 0.8566 | 0.862 | 0.0467% | 0.569 |
| flagged_plus_audit | 0 | 63,000 | 90 | 0.8043 | 0.845 | 0.0645% | 0.379 |
| flagged_plus_audit | 1 | 63,743 | 118 | 0.8245 | 0.810 | 0.1090% | 0.724 |
| flagged_plus_audit | 2 | 64,503 | 152 | 0.8857 | 0.897 | 0.1090% | 0.690 |
| flagged_plus_audit | 3 | 65,328 | 183 | 0.8879 | 0.862 | 0.0712% | 0.655 |
| flagged_plus_audit | 4 | 66,090 | 223 | 0.8674 | 0.828 | 0.0556% | 0.586 |
| flagged_plus_targeted_audit | 0 | 63,000 | 90 | 0.8043 | 0.845 | 0.0645% | 0.379 |
| flagged_plus_targeted_audit | 1 | 63,781 | 135 | 0.8528 | 0.828 | 0.0757% | 0.603 |
| flagged_plus_targeted_audit | 2 | 64,558 | 177 | 0.8593 | 0.862 | 0.0868% | 0.638 |
| flagged_plus_targeted_audit | 3 | 65,371 | 216 | 0.8641 | 0.879 | 0.0957% | 0.707 |
| flagged_plus_targeted_audit | 4 | 66,183 | 263 | 0.8791 | 0.879 | 0.0935% | 0.707 |

## What the loop does

- `oracle` (every label): 273 frauds in the pool; evasion-pattern recall 0.38 -> 0.72, original recall 0.862.
- `flagged_only` (labels only for flagged rows): 206 frauds in the pool; evasion-pattern recall 0.38 -> 0.62, original recall 0.862.
- `implicit_negative` (unflagged rows assumed legitimate): 216 frauds in the pool; evasion-pattern recall 0.38 -> 0.57, original recall 0.862.
- `flagged_plus_audit` (flagged rows plus a 2% random audit): 223 frauds in the pool; evasion-pattern recall 0.38 -> 0.59, original recall 0.828.
- `flagged_plus_targeted_audit` (the same audit budget on the highest-scoring unflagged rows): 263 frauds in the pool; evasion-pattern recall 0.38 -> 0.71, original recall 0.879.

With full labels the model learns the new pattern (72%); labelling only what it flags leaves it at 62%, because the frauds it misses never enter the training data as frauds. Assuming unflagged rows are legitimate is worse still (57%): the model is trained to repeat its own misses. The 2% audit recovers 59%; at this rate a random audit finds too few of the new frauds to matter.
Spending the same budget on the unflagged rows with the highest scores (`flagged_plus_targeted_audit`) gives 71% on the new pattern with 263 frauds in the pool against 223 for the random audit: the model's own near-misses are where the new frauds hide.

The lesson is about the labelling process, not the model: a review queue that only looks at what the model flags is a training set that only contains what the model already knows. Auditing unflagged traffic is the fix, and spending that budget on the model's own near-misses buys far more than spending it at random; either way the audited rows double as the labelled sample that label-free monitoring cannot provide.

Figure: `reports/figures/feedback.png`.
