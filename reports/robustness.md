# Robustness to evasion attacks

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Recall on the test-set frauds after each evasion attack, at the model's tuned threshold. `split_transaction` counts a fraud as caught if any of its pieces is flagged.

| Attack | What the fraudster does | Baseline recall | Hardened recall |
|---|---|---|---|
| clean | no change | 0.914 | 0.862 |
| partial_drain | Leave 5-40% of the balance behind instead of emptying the account | 0.914 | 0.862 |
| consistent_dest | Make the destination's books balance, removing the 'money disappeared' signal | 0.776 | 0.793 |
| small_amounts | Cap the amount at an everyday size (1k-10k) so it blends in with normal traffic | 0.224 | 0.776 |
| split_transaction | Split each fraud into 2-5 smaller sequential transfers | 0.741 | 1.000 |
| combined | Partial drain + consistent destination: the two cheapest tricks together | 0.552 | 0.724 |

Hardened recall is measured on attacks the model was trained on; attacks held out of training are recovered less or not at all, and a model hardened without the `combined` family detects `consistent_dest` worse than the unhardened one (`docs/adaptive_red_team_report.md`, E4/E15; `docs/defense_effectiveness_audit.md`, A05-04).

## Cost of hardening on clean traffic

| Model | PR-AUC | Precision | Recall | F1 | FP | Threshold |
|---|---|---|---|---|---|---|
| baseline | 0.8887 | 0.5761 | 0.9138 | 0.7067 | 39 | 0.6053 |
| hardened | 0.8501 | 0.5208 | 0.8621 | 0.6494 | 46 | 0.8613 |

Hardening also raises membership-inference leakage, which this run does not measure: in `docs/privacy_deep_audit.md` (P-08; the booster recipe in ten worlds of synthetic data) offline LiRA tells the hardened model's training frauds from non-member frauds better than the served recipe's, AUC +0.180 [+0.115, +0.249] as a difference of pooled AUCs and +0.158 [+0.094, +0.222] as the mean of the per-world differences.

Figure: `reports/figures/robustness.png`.
