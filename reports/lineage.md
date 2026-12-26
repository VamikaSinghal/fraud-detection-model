# Artifact lineage

_Checked 2026-12-26T05:24:12+00:00. Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Model `hist_gradient_boosting` in `models/best.joblib`, fingerprint `7a18504a78e7ae0e`, written 2026-12-26T04:37:04+00:00.
Processed data fingerprint `f898d7356c993eb5` (SHA-256 of the three split files' bytes; a Parquet file records the pyarrow and pandas versions that wrote it, so this identifies the files, not the rows), written 2026-12-26T04:34:13+00:00.

Content identifiers: estimator `8ede32ddfdeafc99` (learned parameters and columns), decision `7a18504a78e7ae0e` (estimator plus threshold, review band, calibrator, conformal and OOD attachments), file SHA-256 `6b99d1d3954684fb`. The estimator and decision identifiers did not change with a reload, a new process, the hash seed or the training thread count in the checks made, all on one machine; they are computed from the state the installed libraries store, so they are tied to the library versions, and they leave out the `verbose` and `n_jobs` settings. The fingerprint above, the one `/version` serves, is the decision identifier. Until 25 December 2026 it was a hash of pickle bytes, which also record the training machine's thread count, so values quoted before then differ (`docs/reproducibility_audit.md`).

| Step | JSON | Report | Written | Status |
|---|---|---|---|---|
| evaluate | test_metrics.json | results.md | 2026-12-26T04:37:16+00:00 | fresh |
| attack | robustness.json | robustness.md | 2026-12-26T04:39:54+00:00 | fresh |
| calibrate | calibration.json | calibration.md | 2026-12-26T04:39:56+00:00 | fresh |
| drift | drift.json | drift.md | 2026-12-26T04:40:08+00:00 | fresh |
| fairness | fairness.json | fairness.md | 2026-12-26T04:40:14+00:00 | fresh |
| conformal | conformal.json | conformal.md | 2026-12-26T04:40:16+00:00 | fresh |
| safety-evals | safety_evals.json | safety_evals.md | 2026-12-26T04:40:19+00:00 | fresh |
| ablation | ablation.json | ablation.md | 2026-12-26T04:38:51+00:00 | fresh |
| uncertainty | uncertainty.json | uncertainty.md | 2026-12-26T05:24:04+00:00 | fresh |
| experiments | experiments.json | experiments.md | 2026-12-26T04:39:32+00:00 | fresh |
| thresholds | threshold_policy.json | threshold_policy.md | 2026-12-26T04:41:23+00:00 | fresh |
| ood | ood.json | ood.md | 2026-12-26T04:40:43+00:00 | fresh |
| counterfactual | counterfactual.json | counterfactual.md | 2026-12-26T04:40:45+00:00 | fresh |
| privacy | privacy.json | privacy.md | 2026-12-26T05:23:50+00:00 | fresh |
| release | release.json | release.md | 2026-12-26T04:42:23+00:00 | fresh |
| replay | replay.json | replay.md | 2026-12-26T04:41:21+00:00 | fresh |
| feedback | feedback.json | feedback.md | 2026-12-26T04:44:10+00:00 | fresh |
| poison | poison.json | poison.md | 2026-12-26T04:47:00+00:00 | fresh |
| policy | policy.json | policy.md | 2026-12-26T04:41:25+00:00 | fresh |
| stability | stability.json | stability.md | 2026-12-26T04:40:22+00:00 | fresh |
| scorecard | scorecard.json | scorecard.md | 2026-12-26T04:41:29+00:00 | fresh |
| confidence | confidence.json | confidence.md | 2026-12-26T04:42:17+00:00 | fresh |

| Document | Written | Status |
|---|---|---|
| model card (MODEL_CARD.md) | 2026-12-26T05:24:07+00:00 | fresh |
| report (REPORT.md) | 2026-12-26T05:24:10+00:00 | fresh |
| datasheet (DATASHEET.md) | 2026-12-26T04:42:19+00:00 | fresh |
| threat model (THREAT_MODEL.md) | 2026-12-26T05:24:09+00:00 | fresh |
| readme summary (README.md) | 2026-12-26T05:23:06+00:00 | stale |

**Stale:** readme summary. These were written before the current model or data; re-run them before quoting their numbers.


A stale report is not wrong, it is about a different model. The model card and REPORT.md are rebuilt from these artifacts, so they inherit any staleness listed here.
