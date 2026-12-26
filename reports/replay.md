# Streaming replay: time to detect

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

The test period is replayed one day at a time; the shift starts on day 15. Analyst capacity is 1.5x the pre-shift mean daily review volume. A signal counts as detecting the shift on the first day it leaves its pre-shift mean by more than 3 standard deviations.

## Detection lag in days (blank = never within the replay)

| Signal | population | evasion |
|---|---|---|
| monitor warn | 0 | - |
| monitor alert | 0 | - |
| score_psi | 0 | - |
| alert_rate | 0 | - |
| mean_score | 0 | - |
| ens_std | 0 | 1 |
| ood_rate | 0 | 13 |
| review | 0 | 13 |
| backlog grows | 0 | 13 |
| labels (lag 14d) | - | - |

## What happened to the model

| Scenario | Recall before | Recall after | Alert rate before | Alert rate after | Peak backlog | Days with alert |
|---|---|---|---|---|---|---|
| population | 0.88 | 1.00 | 0.188% | 1.616% | 20001 | 16 |
| evasion | 0.88 | 0.65 | 0.188% | 0.176% | 10 | 0 |

## Reading it

The population shift is visible without labels: monitor warn, monitor alert, score_psi, alert_rate, mean_score, ens_std, ood_rate, review, backlog grows react, the earliest on day 0.

The evasion shift is seen only by ens_std, ood_rate, review, backlog grows: the adapted frauds are a tenth of a percent of traffic, so distributions of scores and features do not move while recall falls. Even labels 14 days late do not accumulate enough frauds to detect it in this window; label latency, not monitoring statistics, is the real time-to-detect for an adaptive adversary. The mitigations that help are the ones measured elsewhere in this project: adversarial training, ensemble disagreement on the flagged cases, and sampling unflagged traffic for review.

Figure: `reports/figures/replay.png`.
