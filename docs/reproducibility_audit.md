# Reproducibility audit (sprint A15) - WORKING DRAFT

_Draft notes, written as results arrive so a machine restart loses nothing. The final document replaces this._
_All results on synthetic PaySim-shaped data (300,000 rows, 58 test frauds) unless stated._

## Established so far (each with the command that produced it)

- **Fingerprint mystery solved.** `32dbb8fc4dbd2364` (committed) vs `d26f74f8446a19e3` (regenerated): the two
  estimators predict bit for bit the same on the 45,000 test rows and differ in ONE fitted attribute,
  `_bin_mapper.n_threads` (8 on the owner's run, 2 under the sprint wrapper's `OMP_NUM_THREADS=2`). scikit-learn stores
  the OpenMP thread count of the training machine in the fitted booster and `lineage.model_fingerprint` hashes pickle
  bytes. `scripts/sprint/a15-reproducibility/fingerprint_forensics.py`,
  `experiments/results/a15-reproducibility/fingerprint_forensics_hgb.json`. Causal check: the same pipeline at 2 and
  at 8 threads (`ws.py --threads`), `compare_threads_2_vs_8.json`: fingerprints differ, predictions identical.
- **Data fingerprint was size + mtime.** Three byte-identical regenerations gave three data fingerprints
  (`compare_hashseed_0_vs_123.json`). Fixed in `lineage.py` (content hash).
- **Random forest scoring is not bit-reproducible.** 8 calls of `predict_proba` on one loaded forest gave 8 distinct
  outputs (max difference 2.2e-16, 89 of 45,000 rows), 1 distinct output with `n_jobs=1`. No decision and no 4-decimal
  metric changed. `rf_determinism.json`.
- **`pickle.dumps` and `joblib.hash` of a reloaded forest differ in every process** (4 of 4 fresh processes): the node
  table has 7 padding bytes per 64-byte node whose content changes; field-by-field content is identical.
  `rf_hash_mechanism.json`. So SEC-07's proposed fix (`joblib.hash`) is not stable for forests.
- **PYTHONHASHSEED 0 vs 123** (100,000 rows, 17 pipeline steps): 44 of 51 text artifacts byte-identical, the rest
  differ only in timings and the mtime-based data fingerprint; data files, model files and 16 figures byte-identical.
- **Static seed audit**: 61 randomness sites in 60 modules, all seeded. `seed_audit.json`.
- **Environment**: uv.lock forks on Python version (numpy 2.4.6 / 2.5.5, scipy, shap, xgboost); on Intel macOS it pins
  numba 0.53.1 (2021, source only). `make setup`, CI and Dockerfile do not install from the lock (SEC-11 already
  reported CI and Dockerfile). `env_audit.json`.
- **Benchmark manifest** records `"dirty": true` and commit `5bf4f3b`; the run started 3 seconds before `964e886` was
  committed, so the recorded commit is the parent of the code that ran.

## Pending

- xgboost-enabled platform: which model wins; literal README order vs tuned-first, full size; committed vs regenerated.
