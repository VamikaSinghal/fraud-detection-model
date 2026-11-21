# Robustness to evasion attacks

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Recall on the test-set frauds after each evasion attack, at the model's tuned threshold. `split_transaction` counts a fraud as caught if any of its pieces is flagged.

| Attack | What the fraudster does | Baseline recall | Hardened recall |
|---|---|---|---|
| clean | no change | 0.845 | 0.948 |
| partial_drain | Leave 5-40% of the balance behind instead of emptying the account | 0.741 | 0.931 |
| consistent_dest | Make the destination's books balance, removing the 'money disappeared' signal | 0.655 | 0.828 |
| small_amounts | Cap the amount at an everyday size (1k-10k) so it blends in with normal traffic | 0.241 | 0.776 |
| split_transaction | Split each fraud into 2-5 smaller sequential transfers | 0.500 | 0.862 |
| combined | Partial drain + consistent destination: the two cheapest tricks together | 0.207 | 0.586 |

## Cost of hardening on clean traffic

| Model | PR-AUC | Precision | Recall | F1 | FP | Threshold |
|---|---|---|---|---|---|---|
| baseline | 0.8054 | 0.5269 | 0.8448 | 0.649 | 44 | 0.0388 |
| hardened | 0.8399 | 0.4545 | 0.9483 | 0.6145 | 66 | 0.7751 |

Figure: `reports/figures/robustness.png`.
