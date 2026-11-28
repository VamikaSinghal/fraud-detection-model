# Baseline snapshot (2026-11-28-4e2fb2f)

The documented pipeline re-run from scratch in a clean git worktree at commit `4e2fb2f8d446`, before the sprint
changed anything. `snapshot.json` holds every artifact's numbers. Do not overwrite this folder; a new baseline gets a
new folder.

- **Tests:** 100 passed, 6 xfailed, 3 warnings in 70.81s (0:01:10). **Lint:** ruff clean. **Type checking:** not run (no checker installed).
- **Total pipeline time:** 893 s on a shared 8-core, 8 GB machine. Every step exited 0 except
  `lineage --strict`, run last as the README quick start orders it: `make trust` writes the model card, report and
  threat model before `release`, `feedback` and `poison` run, so the documented order leaves them stale.
  Regenerating the documents afterwards gave "0 stale, 0 missing".
- **Reproducibility:** regenerated synthetic CSV identical to the main checkout's:
  True; tuned parameters identical:
  True; test metrics identical:
  True.
- **Headline (synthetic data):** HGB test PR-AUC 0.8887, precision 0.5761, recall 0.9138 at
  threshold 0.6053 (53 of 58 test frauds caught, 39 false positives).
- **What differs from the committed reports:** generation dates, latency timings (`reports/bench.md`,
  `reports/tuning.md`), and both lineage fingerprints: model `32dbb8fc4dbd2364` -> `d26f74f8446a19e3` and processed
  data `56e4cae20497e1ce` -> `6a07184b6bdb6061`, although the raw CSV is byte-identical and every metric is
  identical. The fingerprints do not identify content (investigated in `docs/reproducibility_audit.md`).
- **Environment:** XGBoost is configured but unavailable here (`train.py` prints "xgboost unavailable"), so three
  models are compared.

| Step | Exit | Seconds | Peak RSS (MB) |
|---|---|---|---|
| synth | 0 | 2 | 242.7 |
| splits | 0 | 1 | 415.2 |
| tune | 0 | 111 | 367.3 |
| train | 0 | 17 | 538.6 |
| evaluate | 0 | 13 | 295.6 |
| ablation | 0 | 81 | 481.0 |
| experiments | 0 | 41 | 417.2 |
| attack | 0 | 27 | 489.4 |
| calibrate | 0 | 2 | 291.4 |
| drift | 0 | 13 | 475.6 |
| explain | 0 | 5 | 289.3 |
| fairness | 0 | 5 | 262.8 |
| conformal | 0 | 2 | 275.3 |
| safety_evals | 0 | 5 | 327.5 |
| stability | 0 | 4 | 308.7 |
| uncertainty | 0 | 75 | 462.5 |
| ood | 0 | 6 | 520.1 |
| counterfactual | 0 | 2 | 296.6 |
| privacy | 0 | 17 | 607.3 |
| replay | 0 | 5 | 305.7 |
| thresholds | 0 | 3 | 299.0 |
| policy | 0 | 2 | 293.1 |
| scorecard | 0 | 4 | 507.5 |
| confidence | 0 | 51 | 448.3 |
| datasheet | 0 | 3 | 308.4 |
| lineage | 0 | 1 | 199.6 |
| model_card | 0 | 0 | 19.8 |
| threat_model | 0 | 0 | 18.6 |
| report | 0 | 0 | 19.7 |
| site | 0 | 2 | 205.2 |
| release | 0 | 5 | 287.1 |
| feedback | 0 | 176 | 407.9 |
| poison | 0 | 203 | 423.0 |
| bench | 0 | 7 | 336.1 |
| lineage_strict | 1 | 2 | 195.1 |
