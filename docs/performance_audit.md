# Performance audit (sprint specialist A14) - DRAFT, measurements still running

All numbers are wall-clock on synthetic PaySim-shaped data, on a shared 8-core / 8 GB Apple M2 that other sprint
agents were loading at the same time (load average 5 to 9 throughout). Results so far; the final text replaces this.

## Established so far

- **PERF-01.** 62% of the wall time of the twelve heaviest pipeline steps (417 s of 672 s, 91 gradient-boosting fits)
  is scikit-learn's `_BinMapper.fit`. With sample weights and at most 200,000 rows, scikit-learn 1.9.1 computes each
  feature's 254 bin edges with 254 separate `_weighted_percentile` calls, each re-sorting the column. Every fit here
  has class weights and 189,000 rows. A one-call replacement (`scripts/sprint/a14-performance/binning_patch.py`)
  gives bit-identical thresholds, iteration counts and test scores and takes the shipped fit from 9.73 s to 2.94 s
  (median of 3 alternating fits; `experiments/results/a14-performance/binning.json`).
- **Serving.** `api._score` for one row: 22.2 ms shipped, 17.5 ms with the feature matrix computed once, 8.3 ms with
  the three prototypes (array-based features, compiled isolation forest, cached SHAP explainer), responses identical
  on all 45,000 test rows (`experiments/results/a14-performance/fast_paths.json`).
- **Threads.** With eight OpenMP threads a single decision took 78 ms; with two, 21 ms. A run-time thread limit does
  not reach the API's worker threads.

See `scripts/sprint/a14-performance/` and `tests/test_sprint_perf.py`.
