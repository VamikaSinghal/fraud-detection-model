# Artifact lineage

_Checked 2026-11-26T12:27:05+00:00. Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Model `hist_gradient_boosting` in `models/best.joblib`, fingerprint `32dbb8fc4dbd2364`, written 2026-11-24T04:33:26+00:00.
Processed data fingerprint `56e4cae20497e1ce`, written 2026-11-23T04:21:00+00:00.

| Step | JSON | Report | Written | Status |
|---|---|---|---|---|
| evaluate | test_metrics.json | results.md | 2026-11-24T04:33:33+00:00 | fresh |
| attack | robustness.json | robustness.md | 2026-11-24T04:33:52+00:00 | fresh |
| calibrate | calibration.json | calibration.md | 2026-11-24T04:33:54+00:00 | fresh |
| drift | drift.json | drift.md | 2026-11-24T04:35:40+00:00 | fresh |
| fairness | fairness.json | fairness.md | 2026-11-26T11:28:30+00:00 | fresh |
| conformal | conformal.json | conformal.md | 2026-11-24T04:34:11+00:00 | fresh |
| safety-evals | safety_evals.json | safety_evals.md | 2026-11-24T07:30:41+00:00 | fresh |
| ablation | ablation.json | ablation.md | 2026-11-25T06:45:49+00:00 | fresh |
| uncertainty | uncertainty.json | uncertainty.md | 2026-11-24T04:34:46+00:00 | fresh |
| experiments | experiments.json | experiments.md | 2026-11-25T06:45:22+00:00 | fresh |
| thresholds | threshold_policy.json | threshold_policy.md | 2026-11-24T04:34:48+00:00 | fresh |
| ood | ood.json | ood.md | 2026-11-24T07:17:31+00:00 | fresh |
| counterfactual | counterfactual.json | counterfactual.md | 2026-11-26T11:45:29+00:00 | fresh |
| privacy | privacy.json | privacy.md | 2026-11-24T07:25:50+00:00 | fresh |
| release | release.json | release.md | 2026-11-26T12:26:40+00:00 | fresh |
| replay | replay.json | replay.md | 2026-11-25T05:40:05+00:00 | fresh |
| feedback | feedback.json | feedback.md | 2026-11-25T06:39:23+00:00 | fresh |
| poison | poison.json | poison.md | 2026-11-25T05:54:24+00:00 | fresh |
| policy | policy.json | policy.md | 2026-11-25T06:41:02+00:00 | fresh |
| stability | stability.json | stability.md | 2026-11-25T06:41:45+00:00 | fresh |
| scorecard | scorecard.json | scorecard.md | 2026-11-26T11:26:55+00:00 | fresh |
| confidence | confidence.json | confidence.md | 2026-11-26T12:25:54+00:00 | fresh |

| Document | Written | Status |
|---|---|---|
| model card (MODEL_CARD.md) | 2026-11-26T11:46:58+00:00 | stale |
| report (REPORT.md) | 2026-11-26T11:46:59+00:00 | stale |
| datasheet (DATASHEET.md) | 2026-11-25T05:51:46+00:00 | fresh |
| threat model (THREAT_MODEL.md) | 2026-11-26T11:46:58+00:00 | stale |
| readme summary (README.md) | 2026-11-26T12:26:41+00:00 | fresh |

**Stale:** model card, report, threat model. These were written before the current model or data; re-run them before quoting their numbers.


A stale report is not wrong, it is about a different model. The model card and REPORT.md are rebuilt from these artifacts, so they inherit any staleness listed here.
