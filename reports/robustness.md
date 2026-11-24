# Robustness to evasion attacks

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Recall on the test-set frauds after each evasion attack, at the model's tuned threshold. `split_transaction` counts a fraud as caught if any of its pieces is flagged.

| Attack | What the fraudster does | Baseline recall | Hardened recall |
|---|---|---|---|
| clean | no change | 0.914 | 0.862 |
| partial_drain | Leave 5-40% of the balance behind instead of emptying the account | 0.862 | 0.862 |
| consistent_dest | Make the destination's books balance, removing the 'money disappeared' signal | 0.776 | 0.759 |
| small_amounts | Cap the amount at an everyday size (1k-10k) so it blends in with normal traffic | 0.224 | 0.776 |
| split_transaction | Split each fraud into 2-5 smaller sequential transfers | 0.603 | 0.862 |
| combined | Partial drain + consistent destination: the two cheapest tricks together | 0.552 | 0.655 |

## Cost of hardening on clean traffic

| Model | PR-AUC | Precision | Recall | F1 | FP | Threshold |
|---|---|---|---|---|---|---|
| baseline | 0.8887 | 0.5761 | 0.9138 | 0.7067 | 39 | 0.6053 |
| hardened | 0.8345 | 0.5155 | 0.8621 | 0.6452 | 47 | 0.6776 |

Figure: `reports/figures/robustness.png`.
