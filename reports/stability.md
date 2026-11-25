# Explanation stability

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Top-3 reasons compared between each flagged transaction and a copy with its money fields jittered by up to 1%, and between the baseline and hardened models on the same rows.

| Check | n | Mean Jaccard | Same top reason | Mean rank corr. | Share with overlap < 0.5 | Mean score change |
|---|---|---|---|---|---|---|
| perturbation: true positives | 53 | 0.69 | 70% | 0.80 | 9% | 0.5742 |
| perturbation: false positives | 39 | 0.73 | 69% | 0.79 | 0% | 0.5008 |
| baseline vs hardened | 92 | 0.43 | 18% | 0.71 | 24% | - |

## Reading it

On true positives a 1% jitter keeps the same top reason 70% of the time and the same top-3 set with mean overlap 0.69, while the score moves by 0.574 on average; the reasons are at least as stable as the decision.

On false positives the overlap is 0.73 (same top reason 69%), about the same as for true positives.

The baseline and hardened models agree on the top reason 18% of the time (overlap 0.43). Adversarial training changes what the model leans on, so explanations written for one model do not transfer to its replacement; regenerate case notes after a promotion.

Figure: `reports/figures/stability.png`.
