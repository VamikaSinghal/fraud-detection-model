# Robustness to evasion attacks

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Recall on the test-set frauds after each evasion attack, at the model's tuned threshold. `split_transaction` counts a fraud as caught if any of its pieces is flagged.

| Attack | What the fraudster does | Baseline recall | Hardened recall |
|---|---|---|---|
| clean | no change | 0.828 | 0.828 |
| partial_drain | Leave 5-40% of the balance behind instead of emptying the account | 0.741 | 0.810 |
| consistent_dest | Make the destination's books balance, removing the 'money disappeared' signal | 0.724 | 0.707 |
| small_amounts | Cap the amount at an everyday size (1k-10k) so it blends in with normal traffic | 0.155 | 0.741 |
| split_transaction | Split each fraud into 2-5 smaller sequential transfers | 0.517 | 0.793 |
| combined | Partial drain + consistent destination: the two cheapest tricks together | 0.500 | 0.603 |

## Cost of hardening on clean traffic

| Model | PR-AUC | Precision | Recall | F1 | FP | Threshold |
|---|---|---|---|---|---|---|
| baseline | 0.8547 | 0.7385 | 0.8276 | 0.7805 | 17 | 0.2471 |
| hardened | 0.8657 | 0.8276 | 0.8276 | 0.8276 | 10 | 0.9412 |

Figure: `reports/figures/robustness.png`.
