# Reproducibility audit: can another researcher rebuild this project from the repository?

_Sprint agent a15-reproducibility, 4 December 2026. Branch `sprint/a15-reproducibility`, based on `worktree-sprint`
at `c94feb0`. Machine: macOS 26.6 on arm64, 8 cores, Python 3.11.16, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
xgboost 3.2.0 (installed, but it cannot load here without an OpenMP runtime). Every number below is on the project's
**synthetic** PaySim-shaped data (300,000 rows, 390 frauds, 58 in the test split) unless a line says otherwise, and
comes from a command in section 10 or from a file named next to it. Nothing here is a benchmark. "Committed" means
the reports and documents in git, which are the same at the sprint base `4e2fb2f` and at this branch's head.
"Baseline" means the orchestrator's clean regeneration at `4e2fb2f` (`.claude/sprint/baseline`). Result files are in
`experiments/results/a15-reproducibility/`, registry records in `experiments/registry/a15-reproducibility/`, scripts
in `scripts/sprint/a15-reproducibility/`, tests in `tests/test_sprint_repro.py`._

## 1. Summary: what matters most

**Short answer.** The pipeline itself is deterministic, and the committed numbers can be regenerated exactly, but not
by following the README, and not on most other machines. Three conditions have to hold, and the repository states
none of them: tune before you train, have no working xgboost, and use Python 3.11 with the locked library versions.

1. **Which model ships depends on whether an OpenMP runtime is installed (REP-01, HIGH, new).** `train.py` adds
   xgboost to the candidates only when the library can load. On the author's Mac it cannot (no `libomp`), so three
   models compete and `hist_gradient_boosting` wins validation at 0.8859. With the runtime available (the README
   itself recommends `brew install libomp`; Linux wheels of xgboost normally ship their own, which I did not check)
   xgboost scores 0.9100 on validation, becomes `models/best.joblib`, and the headline becomes test PR-AUC 0.8842,
   precision 0.5521, recall 0.9138 at threshold 0.0702 instead of 0.8887, 0.5761, 0.9138 at 0.6053. Run to the end,
   that pipeline prints different numbers in 20 of the 24 README bullets (evasion 91% to 36%, recovered to 60%,
   against 22% and 78%; membership-inference AUC of the served model 0.651 against 0.538; review band from 0.091
   instead of 0.009), and `fraud-experiments` crashes, because it refits the served model without the validation
   set xgboost's early stopping needs. The README sentence "`hist_gradient_boosting` wins on validation PR-AUC" is
   true only among three candidates. The two models are not distinguishable on 58 test frauds; the point is that
   the selection, and with it every downstream report, flips on a system library that no artifact records. Tested
   on this Mac by lending xgboost the OpenMP runtime inside the scikit-learn wheel; not tested on Linux.
2. **Following the README quick start literally reproduces none of the 30 documents it regenerates (REP-02;
   confirms and extends ARC-04 and ARC-14).** In a fresh copy of the repository the printed order (train, evaluate,
   then tune) gives PR-AUC 0.8547, precision 0.7385, recall 0.8276 at threshold 0.2471; 27 documents differ from the
   committed ones in substance and 3 in timings only, and 20 of the 24 README bullets print different numbers:
   evasion 83% to 16% (committed 91% to 22%), ensemble disagreement 250x (80x), conformal alpha 0.05 with fraud
   coverage 0.879 (0.02 and 0.966), membership-inference AUC 0.610 (0.538), top-reason stability 38% (70%). The run's own README then says "_Not run: `make poison`, `make feedback`,
   `make release`_" although all three ran, because the documents are written before them, and the last command of
   the quick start, `make lineage STRICT=1`, exits 1. With `tune` moved before `train` the same code reproduces
   every number of 17 of the 24 bullets; the other 7 differ because of fixes made during this sprint or because of
   the document order, not because of nondeterminism.
3. **The model fingerprint mystery is solved: it records the training machine's thread count (REP-03, MEDIUM, new;
   fixed for the lineage report, one line from fixed everywhere).** The committed `32dbb8fc4dbd2364` and the
   regenerated `d26f74f8446a19e3` belong to two estimators that predict bit for bit the same on all 45,000 test rows
   and differ in exactly one fitted attribute, `_bin_mapper.n_threads`: 8 on the author's run, 2 under the sprint
   wrapper's `OMP_NUM_THREADS=2`. scikit-learn stores the OpenMP thread count inside a fitted histogram booster and
   `lineage.model_fingerprint` hashes pickle bytes. So lineage was noisy in the sense the mission asked about: the
   identifier changed while the model did not. The new `lineage.estimator_fingerprint` is `0fb7aed76a11d215` for both
   files, and `lineage.decision_fingerprint` (estimator plus threshold, review band, calibrator, conformal quantiles
   and OOD detector) is `3e71173464d3bebc` for both the author's current `models/best.joblib` and the regenerated
   one: the deployed decision rule was reproduced exactly from a clean tree.
4. **Neither `pickle.dumps` nor `joblib.hash` identifies a tree model (REP-04, MEDIUM; extends SEC-07).** One
   unchanged `random_forest.joblib` gave 4 different pickle fingerprints and 4 different `joblib.hash` values in 4
   fresh processes. The cause is 7 padding bytes in each 64-byte tree node whose content differs per process; the
   node table is identical field by field. SEC-07 proposed `joblib.hash` as the fix; it would not have worked for
   forests or for the isolation forest in the OOD detector. The content fingerprint reads record arrays field by
   field and gave one value in every process.
5. **The data fingerprint was a hash of file size and modification time (REP-05, MEDIUM, new, fixed).** Three
   byte-identical regenerations of the data gave three fingerprints, and a file changed in place with the same size
   and timestamp kept its fingerprint. It is a content hash now.
6. **The lock file is not what installs the environment, and it does not pin one environment (REP-06, MEDIUM;
   extends SEC-11).** `make setup`, CI and the Dockerfile all resolve the `>=` ranges in `pyproject.toml` afresh.
   `uv.lock` itself forks on the Python version: 3.11 gets numpy 2.4.6, scipy 1.17.1, shap 0.51.0, xgboost 3.2.0;
   3.12 and later get numpy 2.5.5, scipy 1.18.1, shap 0.54.1, xgboost 3.4.1, a stack nobody ran. For Intel Macs on
   Python 3.11 it pins numba 0.53.1 and llvmlite 0.36.0 from March 2021, source distributions only, which I expect
   cannot be built there (read from the lock, not tried).
7. **No report says which code, data or model produced it (REP-07, MEDIUM, new).** The committed reports were
   written over four days at 11 different points of the history (the newest commit before each file was written;
   39 commits from first to last, 31 of them touching `src/`), and
   the benchmark manifest records `"dirty": true` with a commit that is the parent of the code that actually ran.
   The regeneration shows the mosaic is consistent; the repository alone cannot show it.
8. **What is solid.** No randomness source in the repository's own code is unseeded (60 call sites, read from the
   syntax tree). The generator is byte-identical for five seeds across process environments. `PYTHONHASHSEED` 0
   against 123 changed no data file, no model, no figure and no number in a 17-step run. Thread count (2 against 8)
   changed no prediction. The baseline regeneration at `4e2fb2f` differs from the committed documents only in
   timings, dates and the two noisy identifiers. Two things are not bit-reproducible even between two runs of the
   same commit in the same environment, and neither moves a printed number: random-forest scoring (one unit in the
   last place, no decision affected; it reached one stored value, a training loss in `models/privacy.json`, in the
   17th significant digit), and one figure, `shap_summary.png`, which shap draws with numpy's unseeded global
   generator (REP-17, LOW, new).

Fixed here, in the two files this agent owns, each with regression tests: content-based data fingerprint; stable
estimator and decision fingerprints, in `lineage.audit()`, `models/lineage.json` and `reports/lineage.md`; a run
log that records whether the tree was dirty, the data fingerprint, the tuned parameters on disk, the model it
produced and the library versions. Added: `make reproduce`, the one order that regenerates the committed numbers on
a machine with or without xgboost. Run as the same module calls with xgboost loadable, another hash seed and
another thread count, it gave every study's JSON byte for byte as the plain tuned run, 19 of the 24 README bullets
exactly as committed (the other 5 are the sprint's code fixes), and a passing strict lineage check. Run a second
time in its final order (35 steps, all exit 0), it left a README with every bullet present and no "Not run" line,
and matched the first run in every data file, every model file, every report and every stored number except the
one last-digit loss above, timings, and the SHAP figure.

## 2. Method

- **Throw-away workspaces.** `scripts/sprint/a15-reproducibility/ws.py` unpacks `git archive HEAD` into a scratch
  directory (exactly what a fresh clone contains: no data, no models, no `models/tuned_params.json`), runs each
  pipeline step as its own process with that directory as the repository root, and collects the SHA-256 of every
  file written, the test-split predictions of every saved model, exit codes and the text artifacts. Plans mirror the
  Makefile targets with `uv run` replaced by the interpreter. One step at a time. In git: each run's
  `snapshot.json` (hashes of every file written, exit codes, environment, prediction hashes) under
  `experiments/results/a15-reproducibility/runs/<name>/`, added by explicit path because the repository's
  `.gitignore` excludes every directory named `runs/`. Not in git: the copies of each run's reports and logs that
  `compare_runs.py` reads (845 files, 5 MB); the committed `compare_*.json` and `readme_bullets.json` hold what was
  derived from them, and `ws.py` regenerates them in about 20 minutes per full-size run.
- **Comparison.** `compare_runs.py` compares two runs, or a run with the committed documents, file by file; JSON by
  key path, Markdown by line. A difference counts as timing only when the JSON key is one of eight exact names
  (`fit_seconds`, `seconds`, `checked_at`, `written`, ...) or the line carries a timestamp, a latency or the seconds
  column of the tuning table; everything else is substantive. `readme_bullets.py` compares the numbers printed in
  each README bullet.
- **One factor at a time for determinism**, on a 100,000-row file (20 test frauds) and 17 steps: `PYTHONHASHSEED` 0
  against 123; 2 against 8 threads. Then all factors at once at full size as a check of the final recipe.
- **xgboost without installing anything.** The xgboost wheel cannot find `libomp.dylib` here. The scikit-learn
  wheel ships one. `ws.py --xgboost` sets `DYLD_FALLBACK_LIBRARY_PATH` to that directory for the child processes, so
  xgboost loads against the runtime scikit-learn already uses. This stands in for a Mac with `brew install libomp`
  or for Linux; it is not either of them.
- **Static audits.** `seed_audit.py` walks the syntax tree of all 60 modules. `env_audit.py` parses `uv.lock`,
  `pyproject.toml`, the Makefile, the Dockerfile and the CI workflow. `artifact_commits.py` maps the timestamps in the
  committed `reports/lineage.md` to the newest commit made before each.
- **Not run:** `uv`, `make`, `docker`, pip, any download. So "the Makefile target does X" is read from the Makefile
  and verified through the equivalent module calls, never through `make` itself; claims about `uv` behaviour are
  from its documentation; nothing about Docker was built.
- **Read-only use of the owner's main checkout:** `models/hist_gradient_boosting.joblib`, `models/best.joblib` and
  `runs/runs.jsonl` there were read (never written) to compare the model the committed reports describe with the
  regenerated one.

## 3. Findings

Severity is about reproducibility: HIGH means a researcher following the documentation gets different results
without being told. "New" means not in `docs/audit_findings.json` or another specialist's document.

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| REP-01 | HIGH | The selected model, and so every headline number, depends on whether xgboost can load | Without: HGB wins validation 0.8859, test PR-AUC 0.8887, P 0.5761, R 0.9138, threshold 0.6053. With: xgboost 0.9100 on validation, test 0.8842, P 0.5521, R 0.9138, threshold 0.0702 (TP 53, FP 43, FN 5). Same result in README order (HGB untuned 0.8126 on validation). `train.py:23-28, 61-75, 157`; README line 84. `train.py:129` prints "xgboost available/unavailable" to the terminal and writes it nowhere. A01-12 predicted the mechanism (xgboost early-stops on the split that selects the model) without being able to run it. Whole quick start with xgboost loadable: 20 of 24 README bullets differ from committed and `fraud-experiments` exits 1 (`experiments.py` refits the served model without a validation set) | `ws.py --plan tune_train_eval --xgboost`; `ws.py --plan tuned_first --xgboost`; `runs/xgb_tune_train_eval/`, `runs/xgb_train_only/`, `runs/xgb_tuned_first/` | open (`train.py` not owned); strict xfail `test_training_records_which_candidate_models_were_unavailable`; `make reproduce` names the candidates |
| REP-02 | HIGH | The README quick start, followed literally from a fresh clone, reproduces none of the 30 documents it regenerates, leaves a README that says three studies were not run, and ends with a failing command | 27 documents differ substantively, 3 in timings only; 20 of 24 README bullets print other numbers; `lineage --strict` exit 1 (stale: model card, report, readme summary). ARC-04 found the untuned model (0.8547); ARC-14 the document order | `ws.py --plan literal`; `compare_literal_vs_committed_4e2fb2f.json`; `readme_bullets.json` | open (README, Makefile targets `trust`/`real` not owned); `make reproduce` added |
| REP-03 | MEDIUM | `lineage.model_fingerprint` changes with the training machine's thread count | Committed `32dbb8fc4dbd2364` vs regenerated `d26f74f8446a19e3`: predictions bit-identical on 45,000 rows, one fitted attribute differs, `_bin_mapper.n_threads` 8 vs 2. Same pipeline at 2 and 8 threads: different fingerprints and model file bytes, identical predictions and metrics. xgboost has the same property by another route: its pickled booster embeds the training configuration, so one toy model fitted with `n_jobs` 1, 2 and 4 has 3 legacy fingerprints, 1 raw model and 1 set of predictions. `lineage.py:41-45` (old) | `fingerprint_forensics.py`; `compare_threads_2_vs_8.json`; `xgb_fingerprint_probe.py` | fixed for lineage (`estimator_fingerprint`, same value for both files); **open** for `/version`, `X-Model-Fingerprint` and the generated documents, which still call the legacy function (strict xfail; see section 5) |
| REP-04 | MEDIUM | Pickle bytes and `joblib.hash` of a reloaded tree model differ in every process, so SEC-07's proposed fix is not stable either | 4 processes, one file: 4 pickle fingerprints, 4 `joblib.hash` values, 1 content fingerprint. Node table raw bytes differ, field-by-field bytes do not; 7 padding bytes per 64-byte node, 31,122 nodes | `rf_determinism.py`; `rf_hash_mechanism.py` | fixed (content fingerprint reads fields); extends SEC-07 |
| REP-05 | MEDIUM | `lineage.data_fingerprint` hashed size and modification time | 3 regenerations of byte-identical splits: 3 fingerprints (`09f2f59f62cf9823`, `c47ff8d0d133f81b`, `70d6c33736951c85`); the committed `56e4cae20497e1ce` vs baseline `6a07184b6bdb6061` for identical files; one byte flipped with size and time kept: fingerprint unchanged. `lineage.py:48-56` (old) | `compare_hashseed_0_vs_123.json`; tests | **fixed** (SHA-256 of the three splits) |
| REP-06 | MEDIUM | The lock is not used by any install path and forks by Python version and platform | `make setup`, CI: `uv pip install -e ".[dev,serve,llm]"`; Dockerfile: `uv pip install -e ".[serve]"`, no `COPY uv.lock`, `python:3.11-slim` by tag (SEC-11 reported CI and Docker). 8 packages locked at two versions; `requires-python >=3.11` admits the untested 3.12+ stack; numba 0.53.1 and llvmlite 0.36.0 (2021, no wheels) for x86_64 macOS on 3.11. Installed versions equal the lock's 3.11 branch for all 11 numerical packages checked | `env_audit.py`; `env_audit.json` | open (proposal; `pyproject.toml` dependency pins are outside this agent's permission) |
| REP-07 | MEDIUM | Reports carry no commit, data or model identity; the committed set spans 11 commits; the benchmark was run from an uncommitted tree | 25 of 27 reports carry a data-source sentence and nothing else about their origin; none names a commit, and only `reports/lineage.md` carries a fingerprint. Artifact timestamps in the committed `reports/lineage.md` run from 24 to 28 November and map to 11 commits, 39 apart, 31 touching `src/`. `benchmarks/results/benchmark-v1/manifest.json`: `"commit": "5bf4f3b", "dirty": true`, started 3 s before `964e886` was committed | `artifact_commits.py`; `artifact_commits.json` | open; strict xfail `test_results_report_names_the_data_it_was_computed_from`; `lineage` now offers the identifiers to stamp |
| REP-08 | LOW | The run log could not tell two runs apart | One line per training run with a short commit and no dirty flag, no data identity, no record of `models/tuned_params.json` (not in git, changes the fit), no library versions. `runs/` is not in git, so the log of the run behind the committed numbers exists only on the author's disk (`767ad51`, 24 November, consistent with REP-07's reconstruction) | tests | **fixed** (`runlog.record`, `fraud-runs`) |
| REP-09 | LOW | Random-forest scoring is not bit-reproducible | 8 calls on one loaded forest: 8 distinct outputs, largest difference 2.2e-16, 89 of 45,000 rows; with `n_jobs=1`: 1 output. No decision at the validation threshold changed (nearest score is 5e-4 away), PR-AUC 0.7451 in all 8. Downstream, two runs of the same commit in the same environment differ in one stored number: `models/privacy.json` `sweep[3].train_loss` (a forest retrained with `min_samples_leaf=100`) 0.0210045948428151 vs 0.021004594842815104; `reports/privacy.md` prints four decimals and is identical | `rf_determinism.py`; `compare_reproduce_final_vs_reproduce_xgb_present.json` | open, harmless here; set `n_jobs=1` when scoring if bit-identical outputs are ever required |
| REP-10 | LOW | The processed splits every specialist was given are not what the branch's code generates | Baseline splits (from `4e2fb2f`) and splits generated at this head differ in `dest_prior_amount` on 44% of rows by at most 3.4e-7 (relative 1.5e-8) and in `orig_prior_amount` on 44 rows; nothing else. Cause: `eb8430f` changed the order of a running sum. The trained estimator differs in content (`8ede32ddfdeafc99` vs `0fb7aed76a11d215`); test metrics are identical to four decimals; the logistic-regression threshold moves in the 13th decimal | `baseline_vs_head_processed_data.json`; `compare_tuned_first_vs_baseline_4e2fb2f_code.json` | open (informational); refresh the sprint baseline before final verification |
| REP-11 | LOW | The synthetic file's identity is checked nowhere | SHA-256 `ccd154d7...` appears only in experiment records; nothing fails if a library upgrade changes the generator's output | test | **fixed** in tests (`test_default_synthetic_data_is_the_file_the_committed_numbers_were_computed_on`, skipped off the recorded platform) |
| REP-12 | LOW | The scoring image cannot be built from a fresh clone and can load a model under other library versions than it was trained with | `COPY models/best.joblib` of a file that is not in git; the image installs the newest scikit-learn satisfying `>=1.5` at build time while the pickle comes from the host. Read from the Dockerfile; not built | `env_audit.json` | open (extends SEC-11) |
| REP-13 | NOT AN ISSUE | Hypothesis: outputs depend on `PYTHONHASHSEED` | 100,000 rows, 17 steps: 10 of 10 data and model files and 16 of 16 figures byte-identical; 44 of 51 text artifacts identical, 4 timing only, 3 differ only in the old size-and-time data fingerprint | `ws.py --plan core --hashseed`; `compare_hashseed_0_vs_123.json` | refuted |
| REP-14 | NOT AN ISSUE | Hypothesis: a randomness source is unseeded | 60 call sites in 60 modules (31 `random_state`, 28 numpy generators, 1 CV splitter): all seeded; no `hash()`, no iteration over a `set` into an output, no stdlib `random`, no global numpy state | `seed_audit.py`; `seed_audit.json` | refuted for the repository's own code; a static pass over `src/` cannot see what a library does with the global generator, and one library call does use it (REP-17) |
| REP-15 | NOT AN ISSUE | Hypothesis: thread count changes results | 2 vs 8 threads: predictions of all 5 boosted and linear models bit-identical, all reports identical apart from timings and the two legacy identifiers | `compare_threads_2_vs_8.json` | refuted for HGB and logistic regression; see REP-09 for the forest |
| REP-16 | NOT AN ISSUE | Hypothesis: the synthetic data is not byte-stable | Seeds 42, 0, 1, 2, 123 at 300,000 rows, each generated in two processes (hash seed 0 with 2 threads, hash seed 123 with 8): 5 of 5 pairs byte-identical, 5 distinct files, 390 frauds each; seed 42 equals the file behind the committed numbers (`ccd154d7...`). Processed splits byte-identical across all four full-size runs at this head | `data_determinism.py`; run snapshots | refuted on this platform |
| REP-17 | LOW | `reports/figures/shap_summary.png` is a different file on every run | Three full-size runs with the same served model (equal estimator fingerprint), byte-identical `shap_bar.png` and identical attribution table: three different `shap_summary.png` (`2bbb6cd1...`, `2ee4ee8f...`, `7bed41f0...`), two of them from the same environment. `explain.py:119` calls `shap.summary_plot` without `rng`; shap 0.51.0 then shuffles and jitters the points with `np.random.shuffle` and `np.random.randn` on the unseeded global generator (`shap/plots/_beeswarm.py:792-793, 812-813`). A picture, not a number: no report text depends on it. The other 26 figures are byte-identical | run snapshots (`files` -> `reports/figures/shap_summary.png`); `compare_reproduce_final_vs_reproduce_xgb_present.json` | open (`explain.py` not owned); strict xfail `test_shap_summary_figure_is_the_same_file_on_every_run`; fix: pass `rng=np.random.default_rng(seed)` |

Prior findings confirmed with new evidence: ARC-04 (literal order evaluates an untuned model: reproduced, 0.8547),
ARC-05 and ARC-06 (not re-tested; cited), ARC-14 (document order: its concrete end state measured), SEC-07 (two
fingerprints for one file: reproduced, and extended by REP-03 and REP-04), SEC-11 (lock unused by CI and image:
confirmed by `env_audit.py`), A01-12 (xgboost selection bias: realised, REP-01).

## 4. Experiments

All single runs of a deterministic pipeline unless stated; the uncertainty that matters is named per experiment.

### 4.1 The fingerprint pair (REP-03)

`fingerprint_forensics.py --a models/hist_gradient_boosting.joblib --b <owner's file>`: files differ (same size,
324,300 bytes); pickle length equal (308,601); `get_params()` equal; predictions on 45,000 test rows bit-identical
(max difference 0.0); one differing attribute, `_bin_mapper.n_threads` (2 vs 8). Each file also shows SEC-07's
effect: first-load and second-load fingerprints differ (`d26f74f8446a19e3` / `14d996807a2b53a1`, and
`32dbb8fc4dbd2364` / `80b9cce964809f0f`), so four legacy fingerprints exist for one model. Causal check on a second
dataset (100,000 rows): the pipeline at `OMP_NUM_THREADS` 2 and 8 gives legacy fingerprints `5e47222a133ab2dd` and
`e3e98a5faddda686`, four model files with different bytes, and bit-identical predictions for all of them.
Deterministic; no sampling uncertainty. Statistically convincing is the wrong category for a deterministic fact: it
is **reproduced exactly**. What is not shown: that no other environment property (BLAS, CPU, library version)
also leaks into the pickle. The content fingerprint excludes six named execution attributes and reads an xgboost
booster through its raw model instead of its pickled state; the second rule exists because my first version failed
this very check for xgboost (`xgb_fingerprint_probe.py`: three content fingerprints for `n_jobs` 1, 2, 4 before the
rule, one after). An estimator type I did not try may hide machine state somewhere else.

### 4.2 xgboost availability (REP-01)

| Run (300,000 rows, seed 42) | Candidates | Best on validation | Val PR-AUC of best | Test PR-AUC | Precision | Recall | Threshold |
|---|---|---|---|---|---|---|---|
| tune, train, evaluate; no xgboost (`tuned_first`) | LR, RF, HGB | HGB | 0.8859 | 0.8887 | 0.5761 | 0.9138 | 0.6053 |
| tune, train, evaluate; xgboost loadable | LR, RF, HGB, XGB | xgboost | 0.9100 | 0.8842 | 0.5521 | 0.9138 | 0.0702 |
| train, evaluate (README order); no xgboost (`literal`) | LR, RF, HGB | HGB | 0.8126 | 0.8547 | 0.7385 | 0.8276 | 0.2471 |
| train, evaluate (README order); xgboost loadable | LR, RF, HGB, XGB | xgboost | 0.9100 | 0.8842 | 0.5521 | 0.9138 | 0.0702 |

HGB's own row is unchanged by xgboost's presence (0.8887 in both tuned runs). One training seed, 58 validation and
58 test frauds: the orchestrator measured test PR-AUC 0.862 +/- 0.016 over twenty other training seeds
(`.claude/sprint/STATUS.md`), so 0.8887 against 0.8842 says nothing about which model is better (**unsupported** as a ranking). That the selection flips is a
deterministic fact on this machine (**reproduced exactly**, two runs). That a Linux machine gets the same xgboost
scores is **directionally suggestive** only: same library version, different OpenMP runtime, not run. xgboost's own
predictions are bit-identical at 2 and at 8 threads (`compare_xgb_threads_2_vs_8.json`), so the thread count is not
a second source of variation.

The whole quick start with xgboost loadable (`runs/xgb_tuned_first/`, tune first, 40 steps): `fraud-experiments`
exits 1 (`ValueError: Must have at least 1 validation dataset for early stopping`; `experiments.py` refits a clone
of the served model, and the xgboost candidate is configured with `early_stopping_rounds=50`), every other step
exits 0 except the closing strict lineage check, and the run's README says "_Not run: `make experiments`,
`make poison`, `make feedback`, `make release`_". 20 of 24 bullets print other numbers than the committed README:

| Bullet | Committed (HGB) | xgboost loadable |
|---|---|---|
| Model: PR-AUC / precision / recall / threshold | 0.8887 / 0.5761 / 0.9138 / 0.6053 | 0.8842 / 0.5521 / 0.9138 / 0.0702 |
| Confidence: PR-AUC interval; recall interval | [0.81, 0.95]; [0.83, 0.98] | [0.80, 0.96]; [0.84, 0.98] |
| Features: PR-AUC lost without balance errors | 0.408 | 0.353 |
| Evasion: recall before, under `small_amounts`, after hardening | 91%, 22%, 78% | 91%, 36%, 60% |
| Uncertainty: disagreement ratio; ensemble PR-AUC | 80x; 0.889 | 269x; 0.898 |
| Calibration: ECE before, after; review band; review share | 0.0019, 0.0002; [0.009, 0.900); 0.30% | 0.0004, 0.0002; [0.091, 0.900); 0.15% |
| Policy: analyst break-even; model alone | 85%; 70% | 86%; 38% |
| Conformal (alpha 0.02): fraud coverage; ambiguous | 0.966; 0.60% | 0.931; 1.22% |
| Time: temporal vs random PR-AUC | 0.9381 vs 0.8887 | 0.9223 vs 0.8842 |
| Thresholds: disparity before, after; cost before, after | 4.19, 2.84; 89, 124 | 3.80, 2.50; 93, 115 |
| Privacy: MI AUC of the served model | 0.538 | 0.651 |
| Explanations: top reason survives jitter; models agree | 70%; 18% | 60%; 82% |
| Scorecard | 3 models, HGB best on 6 of 9 axes | 4 models, xgboost best on 4 of 9 |

These are single-run numbers about a different model, not a claim that either model is better; several of them
(the evasion and explanation rows) also contain the sprint's code changes. The pinned `reproduce` order on the same
xgboost-enabled environment gives the HGB numbers (section 4.4).

### 4.3 The README order, the tuned order and the committed documents (REP-02)

Numbers printed in the README's summary bullets (`readme_bullets.json`; an asterisk marks a difference from the
committed README):

| Bullet | Committed | Tune first, this head | README order, this head |
|---|---|---|---|
| Model: PR-AUC / precision / recall / threshold | 0.8887 / 0.5761 / 0.9138 / 0.6053 | same | 0.8547 / 0.7385 / 0.8276 / 0.2471 * |
| Confidence: PR-AUC interval; recall interval | [0.81, 0.95]; [0.83, 0.98] | same | [0.77, 0.93]; [0.72, 0.93] * |
| Features: PR-AUC lost without balance errors | 0.408 | same | 0.385 * |
| Training: lowest test cost | 89 (`balanced`) | same | 99 (`cost`) * |
| Evasion: recall before, under `small_amounts`, after hardening | 91%, 22%, 78% | same | 83%, 16%, 76% * |
| Uncertainty: disagreement ratio; ensemble PR-AUC | 80x; 0.889 | same | 250x; 0.872 * |
| Calibration: ECE before, after; review share | 0.0019, 0.0002; 0.30% | same | 0.0004, 0.0003; 0.45% * |
| Policy: analyst break-even; model alone | 85%; 70% | same | 87%; 90% * |
| Conformal: alpha; legit / fraud coverage; ambiguous | 0.02; 0.981 / 0.966; 0.60% | same | 0.05; 0.957 / 0.879; 3.92% * |
| Time: temporal vs random PR-AUC; largest PSI | 0.9381 vs 0.8887; 0.015 | 0.9381 vs 0.8887; 0.022 * | 0.9067 vs 0.8547; 0.022 * |
| Thresholds: disparity before, after; cost before, after | 4.19, 2.84; 89, 124 | same | 2.96, 2.84; 117, 129 * |
| Privacy: MI AUC forest; served model | 0.751; 0.538 | same | 0.751; 0.610 * |
| Explanations: top reason survives jitter; models agree | 70%; 18% | 70%; 17% * | 38%; 63% * |
| Fragility: frauds hidden under 10% change | 49% | 2% realistic, 49% unrestricted * | 8% realistic, 52% unrestricted * |
| Scorecard: axes won by HGB | 6 of 9 | same | 7 of 9 * |
| Safety: deletion-test ratio | 2.1 | same | 1.9 * |
| Poisoning, Feedback loop, Release gate | present | absent *, "Not run" | absent *, "Not run" |

Counts: 20 of 24 bullets differ in README order (only Tuning, Time to detect and Segments print the same numbers; the
Lineage bullet prints a fingerprint, which also differs); 7 of 24 in the tuned order. Of those 7, four are the effect of code
fixed during the sprint (Fragility: the realistic search; Novelty: the OOD "caught" rule; Time: PSI now covers
binary features; Explanations: the hardened model changed because the legacy attacks were made ledger-consistent)
and three are bullets that are missing because the quick start writes the documents before `release`, `feedback`
and `poison` run. With the documents written last (the `reproduce` order, section 7) the three return: Poisoning
and Feedback loop print the committed numbers, and Release gate prints the hardened model as the sprint's fixed
attacks now train it (test PR-AUC 0.8501 instead of 0.8345, disparity 6.2803 instead of 5.8795, verdict hold in
both). That run differs from the committed README in 5 of 24 bullets, all five traceable to sprint code changes.

File level, the 30 Markdown documents and reports the pipeline regenerates (`compare_*_vs_committed_4e2fb2f.json`;
the two benchmark reports are not regenerated by the quick start and are left out):

| Run | Byte-identical to committed | Timing only | Substantive |
|---|---|---|---|
| README order, this head | 0 | 3 (datasheet date, tuning seconds, latency) | 27 |
| Tune first, this head | 12 | 3 | 15 |
| Baseline (orchestrator, code of `4e2fb2f`, tune first) | 22 | 8 (timings, dates, the two identifiers) | 0 |

The baseline row is the orchestrator's diff (`.claude/sprint/baseline/regenerated_docs/diff_vs_committed.patch`),
which I read line by line: every changed line is a timing, a date, a latency, the model fingerprint (REP-03), the
data fingerprint (REP-05) or the staleness line. So at the commit the reports were committed from, a clean
regeneration reproduces them. The 15 substantive files in the tuned-first row are the sprint's own fixes showing
through: the committed reports have not been regenerated since (`docs/autonomous_sprint_status.md` says so).

The two orders differ in almost everything else as well: 52 of 61 text artifacts substantively, and 4 of the 6
models both runs save are different models (the served model, the booster, the hardened and the temporal one; the
logistic regression and the forest do not depend on the tuned parameters and are the same files).

### 4.4 Determinism: hash seed, threads, seeds, data (REP-13 to REP-16)

- `PYTHONHASHSEED` 0 vs 123, 100,000 rows, steps synth, splits, tune (3 trials), train, evaluate, attack, calibrate,
  drift, fairness, conformal, safety-evals, stability, ood, counterfactual, replay, thresholds, policy, datasheet,
  lineage, model card, threat model, report: data files 4 of 4 identical, model files 6 of 6, figures 16 of 16, text
  artifacts 44 of 51 identical, 4 timing only, 3 differing only in the data fingerprint (REP-05). The forest's
  predictions differ in the last bit (REP-09), which is independent of the hash seed.
- Threads 2 vs 8, same plan: data 4 of 4, figures 16 of 16; 4 of 6 model files differ in bytes (the stored thread
  count); predictions identical for all models except the forest's last bit; text artifacts 42 identical, 4 timing
  only, 5 differing only in the two legacy identifiers.
- Modules not covered by these two runs (they are slow): uncertainty, privacy, feedback, poison, experiments,
  ablation, confidence, scorecard, release, explain, bench, site. The next item covers them.
- Static: `seed_audit.py` finds 60 randomness call sites, all seeded. A static pass cannot prove a seeded generator
  is not shared in an order-dependent way; the runs above are the evidence for that.
- Full size, everything changed at once: the `reproduce` run (xgboost loadable, hash seed 123, 4 threads) against
  the tuned run (no xgboost, hash seed 0, 2 threads), 300,000 rows, every module including uncertainty, privacy,
  feedback, poison, experiments, ablation, confidence, scorecard and release. Every `models/*.json` except
  `lineage.json` is byte-identical (so is every number in every study); 50 of 61 text artifacts identical, 5 timing
  only; the 6 others differ in what the different document order changes (three README bullets present instead of
  "Not run", the staleness lines) and in the legacy fingerprint (`52def63ff3941bbf` vs `311e9a1710b77be5`, the
  thread count again). Estimator and decision fingerprints are equal for all 6 models; predictions are bit-identical
  for 5 and differ in the last bit for the forest. 26 of 27 figures are byte-identical; `shap_summary.png` is not
  (REP-17: it differs between any two runs).
- Full size, nothing changed: the `reproduce` plan a second time in the same environment (`reproduce_final` against
  `reproduce_xgb_present`; xgboost loadable, hash seed 123, 4 threads both times; the second run has the corrected
  order with a `lineage` pass before the documents, 35 steps, all exit 0, strict lineage exit 0). All 11 data and
  model files byte-identical, the legacy fingerprint included (`52def63ff3941bbf` twice: same thread count, same
  load order); 49 of 61 text artifacts identical, 7 timing only; of the 5 others, 4 are the documents that now
  carry the lineage line instead of "Not run: `make lineage`", and the fifth is `models/privacy.json`, where one
  training loss of a retrained forest differs in the 17th significant digit (REP-09). 26 of 27 figures identical,
  `shap_summary.png` not. This is the only same-environment repeat at full size: one pair, so "run-to-run
  identical apart from these two things" rests on two runs.
- Data: `data_determinism.py` generated seeds 42, 0, 1, 2 and 123 (300,000 rows, 390 frauds each) twice each, in
  processes differing in hash seed (0, 123) and thread count (2, 8): 5 of 5 pairs byte-identical, 5 distinct files,
  and seed 42 is the file behind the committed numbers and the one on disk. The three processed splits have the same
  SHA-256 in all four full-size runs at this head. The two downloaded benchmark files match
  `benchmarks/datasets.lock.json` (`b7efcb35...` for ULB, `217e2fbd...` for BAF, checked with `shasum`). The two
  generated benchmark datasets are identified by a content fingerprint in the manifest. The Elliptic and PaySim-mirror
  entries of the lock were not checked: those files are not on this machine.

### 4.5 Forest scoring and hashing (REP-04, REP-09)

`rf_determinism.py` on the baseline forest (150 trees, 31,122 nodes): 8 repeated `predict_proba` calls give 8
distinct outputs with the saved `n_jobs=-1` (largest difference 2.2e-16, 89 rows) and 1 with `n_jobs=1`. The forest
adds its trees' votes into one array from worker threads, so the order of additions follows scheduling. No decision
vector and no four-decimal PR-AUC changed in 8 calls; the nearest test score is 5e-4 from the threshold, 12 orders
of magnitude more than the noise. In 4 fresh processes (hash seeds 0, 0, 123, 123): 4 `joblib.hash` values, 4
pickle fingerprints, 1 prediction hash with `n_jobs=1`. `rf_hash_mechanism.py` over 3 processes: the node table's
raw bytes change, the same table hashed field by field does not, nor do the value arrays or any scalar.

### 4.6 Environment (REP-06, REP-12)

`env_audit.py`: 178 locked packages, 170 names, 8 with two versions (numpy, scipy, shap, xgboost, numba, llvmlite,
contourpy, soupsieve); every wheel carries a hash; the lock's own record of the project's dependencies matches
`pyproject.toml`. For the 3.11 branch, xgboost 3.2.0 has wheels for macOS arm64 and x86_64, Linux x86_64 and aarch64
and Windows amd64; scikit-learn, numpy, scipy, pandas, pyarrow and shap cover the same platforms. The installed
environment equals the lock's 3.11 arm64 branch for numpy, pandas, scikit-learn, scipy, xgboost, shap, pyarrow,
joblib, imbalanced-learn, matplotlib and seaborn (11 of 11), and for numba 0.68.1 on its non-Intel branch. None of the three install paths names the lock. Per uv's
documentation `uv run` synchronises the project environment with `uv.lock` before running, which would bring the
locked packages back to their locked versions on the first `make` target after `make setup`; I did not run `uv`, so
that is **unverified here**. A user who installs with pip and runs `python -m fraud_detection...` gets whatever is
newest.

### 4.7 Provenance (REP-07, REP-08)

`artifact_commits.py` at `4e2fb2f`: model written 24 November 04:33:26 UTC (commit `767ad51`, which is also the
`git_sha` in the author's `runs/runs.jsonl`); 22 artifacts written between 24 and 28 November; newest commit before
each: 11 distinct commits from `767ad51` to `fdfb3d4`. The reconstruction is an upper bound on the code's age (the
newest commit before the file was written) and cannot see uncommitted edits. The committed `reports/lineage.md`
itself lists the model card, report and threat model as stale. Every README bullet is produced by `report.py` from
one `models/*.json`, each written by one module with one Makefile target, so each number can be traced to a command;
what cannot be traced is the commit, the data and the model the command ran against.

## 5. What was fixed, and what was deliberately not

Fixed in `src/fraud_detection/lineage.py`:

- `data_fingerprint()` is the SHA-256 of the three split files' bytes.
- `estimator_fingerprint(bundle)`: a canonical walk of the fitted estimator (class names, parameters, arrays by
  dtype, shape and element bytes, record arrays field by field, dictionaries in sorted order, no memo, no object
  identity), skipping six execution-only attributes (`n_threads`, `_n_threads`, `n_jobs`, `nthread`, `verbose`,
  `_sklearn_version`), plus the column list. An xgboost booster goes in as its raw model (`save_raw()`), because its
  pickled state embeds the thread count. Same value for every load, process, hash seed and training thread count
  (checked for the histogram booster, the forest and xgboost); different when one leaf value moves by 1e-9, a column
  is reordered, a hyperparameter or the seed changes.
- `decision_fingerprint(bundle)`: the estimator fingerprint plus threshold, cost threshold, review band, calibrator,
  conformal quantiles and OOD detector. This is the second half of SEC-07 (the fingerprint ignored the decision
  rule).
- `file_sha256(path)`; `audit()`, `models/lineage.json` and `reports/lineage.md` carry all three next to the legacy
  value.

Fixed in `src/fraud_detection/runlog.py`: each entry adds `git_dirty`, `data_fingerprint`, `tuned_params_on_disk`,
`best_model` (name, estimator and decision fingerprints) and `environment` (Python, platform, seven library
versions, CPU count, `OMP_NUM_THREADS`, `PYTHONHASHSEED`); `fraud-runs` shows the data fingerprint, whether tuned
parameters were present, and marks dirty commits.

Added to the `Makefile`: `reproduce` (section 7). Its recipe was run in its final form, as the same module calls
in the same order (`ws.py --plan reproduce`, run `reproduce_final`): 35 steps, every exit code 0 including the
closing strict lineage check; the README it leaves has all 24 bullets, the lineage bullet among them, and no "Not
run" line; 19 of the 24 bullets print the committed numbers and the other 5 (Fragility, Novelty, Time, Release
gate, Explanations) are the sprint's code changes, the same 5 as in the first `reproduce` run. An earlier version
of the recipe wrote the documents before any `lineage` pass, and its documents said "Not run: `make lineage`";
that is why `lineage` appears twice in the target. `make` itself was not run.

**Not changed: `lineage.model_fingerprint`.** It still hashes pickle bytes, so `/version`, `X-Model-Fingerprint`,
the dashboard and the generated documents still quote a value that depends on thread count and load order. The fix
is one line (`return estimator_fingerprint(bundle)`), and I did not apply it for one reason: it would turn the
strict expected-failure test `test_fingerprint_is_the_same_for_every_load_of_a_file` in
`tests/test_sprint_security.py`, a file this agent may not edit, into an unexpected pass and so fail the suite. The
orchestrator should apply the line and remove that marker together. `tests/test_sprint_repro.py` pins the open state
with its own strict xfail, which will then also need removing. The second SEC-07 test
(`test_fingerprint_changes_when_the_decision_rule_changes`) is answered by `decision_fingerprint`, which the API
does not serve yet.

Tests: `tests/test_sprint_repro.py`, 20 tests: 15 passed, 1 skipped (the xgboost test, where xgboost cannot load)
and 4 strict expected failures here (legacy fingerprint, REP-03; unrecorded candidates, REP-01; unstamped reports,
REP-07; SHAP figure, REP-17). With xgboost loadable the file gave 16 passed and 3 expected failures; that run
predates the fourth expected-failure test, which does not involve xgboost. Full suite on this branch: 359 passed,
3 skipped, 34 expected failures; ruff clean. The first full run failed one test of `tests/test_trust.py`
because my run-log test appended to the log of the workspace all tests share (the AUD-39 kind of mistake); the test
now uses its own directory. I checked that the two data-fingerprint tests fail against the
previous `lineage.py` (copy with new modification time: old value changes; one byte flipped at equal size and time:
old value does not change).

## 6. Claims

Invalidated or weakened:

| Claim | Where | Verdict |
|---|---|---|
| "`hist_gradient_boosting` wins on validation PR-AUC" | README summary, `reports/results.md` | True among three candidates. With xgboost loadable it loses validation 0.8859 to 0.9100 (REP-01) |
| The quick start produces the reported results | README lines 57-78 | It produces an untuned model, 20 of 24 different bullets, a "Not run" line for three studies that ran, and a failing last command (REP-02; ARC-04, ARC-14) |
| "Model fingerprint `32dbb8fc4dbd2364`" identifies the model | README, MODEL_CARD, REPORT, THREAT_MODEL | It identifies the model as pickled on an 8-thread machine on a first load; the same model has at least three other values (REP-03, SEC-07) |
| The lineage report "fingerprints the processed data" | `lineage.py` docstring | It hashed size and modification time (REP-05; fixed) |
| "an append-only experiment log ... every training run with git sha and metrics" | README lines 21, 66 | The sha did not say whether the tree was dirty, and the log is not in git (REP-08; the first part fixed) |
| `joblib.hash` is a stable replacement for the fingerprint | docs/security_audit.md, SEC-07 | Not for forests: 4 values in 4 processes (REP-04) |
| "requires-python >=3.11" | `pyproject.toml` | Only the 3.11 branch of the lock has ever been run; 3.12+ resolves to a different numerical stack (REP-06) |

Survived:

| Claim | Evidence |
|---|---|
| The synthetic data is deterministic | 5 seeds x 2 process environments byte-identical; seed 42 equals the committed file's SHA-256 (one platform) |
| The hyperparameter search is seeded and reproducible | Same chosen parameters and the same 13 validation scores in the committed `reports/tuning.md`, the baseline, and both full-size runs here (`models/tuned_params.json` identical across runs) |
| The committed numbers are regenerable | At `4e2fb2f`, tune first, no xgboost: 22 of 30 regenerated documents byte-identical, the other 8 differ in timings, dates and identifiers only |
| The deployed decision rule is the one the reports describe | Decision fingerprint `3e71173464d3bebc` for both the author's current `models/best.joblib` and the regenerated baseline |
| Benchmark datasets are checksum-locked | Both files on this machine match the lock |
| "The bullets ... are regenerated by `fraud-report` from the artifacts" | True; each bullet maps to one JSON and one module (section 4.7) |
| Every random draw that feeds a number is seeded | 60 of 60 call sites in `src/` (static), no output moved under a different hash seed, and a same-environment repeat of the whole pipeline moved no printed number. Not true of one figure (REP-17) |

## 7. Reproduce-this-project checklist

To regenerate the committed synthetic-data numbers from a fresh clone:

1. Python 3.11 exactly (`.python-version` says 3.11; `pyproject.toml` allows more). Install from the lock, not from
   the ranges: `uv sync --locked --all-extras` instead of `make setup` (proposal; not run here). Expected versions:
   numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.17.1, pyarrow 26.0.1.
2. Run `make reproduce`. It is the quick start with three changes: `tune` before `train`; the candidate models named
   (`--models logistic_regression random_forest hist_gradient_boosting`), so an installed OpenMP runtime cannot add
   xgboost; documents written after every study, then `make lineage STRICT=1`. About 20 minutes on 8 cores.
3. Check the data before trusting anything else: `shasum -a 256 data/raw/synthetic.csv` must start `ccd154d720c0`;
   `fraud-lineage` prints the data fingerprint, which must be the same on any machine for the same code.
4. Check the model by content, not by the legacy fingerprint: `models/lineage.json` -> `model.estimator_fingerprint`
   and `model.decision_fingerprint`. For the code of `4e2fb2f` they are `0fb7aed76a11d215` and `3e71173464d3bebc`;
   for this branch's head `8ede32ddfdeafc99` and `7a18504a78e7ae0e` (the head computes one history sum in another
   order, REP-10).
5. Compare `reports/results.md` first: HGB 0.8887 / 0.5761 / 0.9138 at 0.6053, forest 0.7451, logistic regression
   0.3453. If the table has a fourth row, xgboost was trained and nothing downstream will match.
6. Expect to differ: every timing (`reports/bench.md`, the seconds column of `reports/tuning.md`), the datasheet's
   date, timestamps in `reports/lineage.md`, and the legacy model fingerprint unless your machine has 8 cores and no
   `OMP_NUM_THREADS`.
7. `fraud-runs` shows, for each training run, the commit (with `*` if the tree was dirty), the data fingerprint and
   whether tuned parameters were on disk.
8. The benchmark: `fraud-benchmark download` verifies checksums against `benchmarks/datasets.lock.json`;
   `fraud-benchmark run benchmarks/configs/benchmark.toml` checks the frozen test splits and writes a manifest with
   commit, dirty flag, versions and data fingerprints. Not re-run in this audit.

The same order without `make`, as this audit ran it:
`$PY scripts/sprint/a15-reproducibility/ws.py --name check --plan reproduce --rows 300000 --work <scratch dir>`,
then `$PY scripts/sprint/a15-reproducibility/readme_bullets.py committed check`.

## 8. Open uncertainties

- **Other platforms.** Everything ran on one macOS arm64 machine. I did not show that Linux, an Intel Mac or
  Windows produce the same data bytes, the same HGB or the same xgboost model. The generator rounds to two decimals
  after `libm` calls, which makes a cross-platform difference unlikely, not impossible.
- **xgboost stand-in.** xgboost ran against scikit-learn's bundled LLVM OpenMP runtime, not Homebrew's `libomp` and
  not GNU `libgomp`. The selection flip does not depend on the runtime's identity; the exact scores might.
- **Python 3.12+ and the Intel-Mac pins** are read from the lock; neither was installed.
- **`uv`, `make` and Docker were not run.** The `reproduce` target was verified through the same module calls in the
  same order with the same arguments, not through `make`.
- **Library upgrades.** The content fingerprint walks an estimator's pickled state, so a scikit-learn release that
  renames or adds a fitted attribute changes it for an unchanged model. That is a version stamp by other means; it
  is not a defect I can remove without choosing which attributes "are" the model.
- **Execution-only attributes** are a list of six names plus one rule for xgboost boosters, found by trying three
  estimator types. An estimator that stores environment state under another name would make the content fingerprint
  machine-dependent again; xgboost did exactly that until I tested it.
- **Hash-seed and thread tests at 100,000 rows** cover 17 of the pipeline's steps one factor at a time. The
  full-size check changes hash seed, thread count and xgboost availability together, once: it shows that none of
  them matters, and would not have said which one did. Two hash seeds are not all hash seeds.
- **Run-to-run repeatability at full size rests on one pair of runs.** The pair differs in one last-digit loss and
  one figure; a third run could surface another forest-derived last digit somewhere else. The figure's cause
  (REP-17) is read from shap's source and from three differing files; I did not run the one-line fix to confirm
  the files then agree.
- **Notebooks** were not examined.

## 9. Recommended next steps

1. Decide the candidate set explicitly (REP-01): either drop xgboost from the default candidates or make its absence
   an error unless `--models` is given, write the candidate list and what was skipped into `metrics_val.json` and
   `results.md`, and fix A01-12 (early stopping on the selection split) before letting it compete.
2. Replace the quick start with `make reproduce`, or reorder it: tune before train, documents last (REP-02).
3. Apply the one-line switch of `model_fingerprint` to `estimator_fingerprint`, serve `decision_fingerprint` from
   `/version`, and remove the two strict xfail markers (section 5).
4. Stamp every `models/*.json` and report with commit, dirty flag, data fingerprint and estimator fingerprint
   (`runlog.git_sha`, `runlog.git_dirty`, `lineage.data_fingerprint`, `lineage.estimator_fingerprint` exist for
   this), and let `fraud-lineage` compare stamps instead of modification times (REP-07).
5. Install from the lock everywhere: `uv sync --locked` in `make setup` and CI, `COPY uv.lock` and
   `uv sync --locked --no-dev` in the image; narrow `requires-python` to `>=3.11,<3.12` or test the 3.12 branch;
   re-lock so Intel Macs do not get a 2021 numba (REP-06, SEC-11).
6. Regenerate the committed reports once at the merged head with `make reproduce` and commit them with the run-log
   line, so the repository's numbers and code agree again (REP-07, REP-10).
7. Record `OMP_NUM_THREADS` and the CPU count wherever timings are reported; `reports/bench.md` is the only report
   that should differ between machines.
8. Pass `rng=np.random.default_rng(seed)` to `shap.summary_plot` in `explain.py` and remove the strict xfail marker
   (REP-17); score forests with `n_jobs=1` in `privacy.py` if stored values are ever compared bit for bit (REP-09).

## 10. Experiments and commands

`PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`, run from the worktree root;
`S=scripts/sprint/a15-reproducibility`; `R=experiments/results/a15-reproducibility`; `W` is any scratch directory.

| Experiment | Command | Size | Result | Uncertainty |
|---|---|---|---|---|
| Fingerprint pair | `$PY $S/fingerprint_forensics.py --a models/hist_gradient_boosting.joblib --b <owner's file> --out $R/fingerprint_forensics_hgb.json` | 2 files, 45,000 test rows | 1 differing attribute, predictions identical, estimator fingerprints equal | deterministic |
| Hash seed | `$PY $S/ws.py --name core_h0 --plan core --rows 100000 --work $W` and `--name core_h123 --hashseed 123`; `$PY $S/compare_runs.py core_h0 core_h123` | 100,000 rows, 20 test frauds, 17 steps | no data, model, figure or number differs | 12 slow modules not covered at this size |
| Threads | `... --name core_h0_t8 --hashseed 0 --threads 8`; `compare_runs.py core_h0 core_h0_t8` | same | predictions identical; legacy fingerprint and model bytes differ | same |
| Forest determinism | `$PY $S/rf_determinism.py`; `$PY $S/rf_hash_mechanism.py` | 1 file, 8 calls, 4 + 3 processes | 8 outputs, 2.2e-16; 4 hashes; padding bytes | scheduling-dependent: counts vary run to run, the bound does not |
| xgboost present | `$PY $S/ws.py --name xgb_tune_train_eval --plan tune_train_eval --xgboost --work $W`; `--name xgb_train_only --plan train_only` | 300,000 rows | xgboost selected in both orders | one seed; macOS stand-in runtime |
| xgboost present, whole quick start | `$PY $S/ws.py --name xgb_tuned_first --plan tuned_first --xgboost --work $W`; `readme_bullets.py committed xgb_tuned_first` | 300,000 rows, 40 steps | xgboost served; `experiments` exit 1; 20 of 24 bullets differ | one seed; macOS stand-in runtime |
| README order | `$PY $S/ws.py --name literal --plan literal --work $W`; `compare_runs.py literal ref:4e2fb2f` | 300,000 rows, 40 steps | of 30 regenerated documents: 0 identical, 3 timing, 27 substantive; last step exit 1 | deterministic |
| Tuned order | `... --name tuned_first --plan tuned_first`; `compare_runs.py tuned_first ref:4e2fb2f`; `compare_runs.py tuned_first <baseline dir>` | same | 12 identical, 3 timing, 15 substantive (sprint fixes); last step exit 1 | deterministic |
| Bullets | `$PY $S/readme_bullets.py committed tuned_first literal` | 24 bullets | 7 and 20 differ | numbers compared as printed |
| Recipe | `$PY $S/ws.py --name reproduce_xgb_present --plan reproduce --xgboost --hashseed 123 --threads 4 --work $W`; `compare_runs.py reproduce_xgb_present tuned_first`; `readme_bullets.py committed tuned_first literal reproduce_xgb_present` | 300,000 rows, 34 steps | all study JSON identical to the tuned run; strict lineage exit 0; 5 of 24 bullets differ from committed (sprint fixes) | one run; the three environment changes are confounded by design |
| Recipe, final order, repeated | `$PY $S/ws.py --name reproduce_final --plan reproduce --xgboost --hashseed 123 --threads 4 --work $W`; `compare_runs.py reproduce_final reproduce_xgb_present`; `compare_runs.py reproduce_final tuned_first`; `compare_runs.py reproduce_final ref:4e2fb2f`; `readme_bullets.py committed literal tuned_first reproduce_xgb_present xgb_tuned_first reproduce_final` | 300,000 rows, 35 steps | all exit 0; no "Not run" line; same environment twice: 11 of 11 data and model files identical, 1 stored number differs in its last digit, 1 figure differs; against the committed documents 14 identical, 3 timing, 15 substantive (sprint fixes), 5 of 24 bullets differ | one pair of runs |
| Data | `$PY $S/data_determinism.py` | 5 seeds x 2 environments, 300,000 rows | 5 of 5 identical; default seed equals the committed file | one platform |
| Processed data drift | inline comparison, saved as `$R/baseline_vs_head_processed_data.json` | 300,000 rows | 44% of rows differ by <= 3.4e-7 in one column | deterministic |
| xgboost identifiers | `$PY $S/xgb_fingerprint_probe.py` | toy model, 4 fits | 3 legacy fingerprints, 1 content fingerprint, 1 prediction hash | toy data; identifiers only |
| Seeds | `$PY $S/seed_audit.py` | 60 modules | 60 of 60 seeded | static |
| Environment | `$PY $S/env_audit.py` | `uv.lock` and 4 files | section 4.6 | static; nothing installed |
| Artifact commits | `$PY $S/artifact_commits.py` | 27 rows | 11 commits | upper bound on code age |
| Registry | `$PY $S/record_results.py [name ...]` | 10 records | `experiments/registry/a15-reproducibility/`; `fraud-registry validate --study a15-reproducibility`: 10 of 10 with complete provenance, each recorded from a clean commit | |
| Tests | `$PY -m pytest -q tests/test_sprint_repro.py`; `$PY -m pytest -q` | 20 tests; whole suite | 15 passed, 1 skipped, 4 xfailed; 359 passed, 3 skipped, 34 xfailed | |
