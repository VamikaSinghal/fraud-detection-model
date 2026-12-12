# Performance audit: where the pipeline and the scoring service spend their time

_Sprint agent a14-performance, 2026-12-04, branch `sprint/a14-performance`, starting point commit `c94feb0`. Everything
here is wall-clock time on **synthetic PaySim-shaped data** (300,000 rows, 28 features, the baseline bundle: gradient
boosting + isotonic calibrator + review band + OOD detector, 5-member ensemble) on one machine: Apple M2, 8 logical
CPUs, 8 GB, macOS, Python 3.11.16, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.4.6. Other sprint agents were using the
same machine the whole time (load average 5 to 9), so absolute numbers are noisy; every comparison that carries a
conclusion is paired (the two variants alternate call by call, or run back to back from the same artifacts) and says
how many repetitions it rests on. No number here is a benchmark of a deployment: there is no network, no real HTTP
server and no idle machine in any of it. Scripts: `scripts/sprint/a14-performance/`. Result files:
`experiments/results/a14-performance/`. Registry records: `experiments/registry/a14-performance/`. Tests:
`tests/test_sprint_perf.py`._

`$PY` below is the sprint's Python wrapper; it sets `OMP_NUM_THREADS=2` unless told otherwise, which matters (PERF-02).

## 1. Summary: what matters most

1. **More than half of the pipeline's run time is one redundant loop inside scikit-learn (PERF-01, HIGH, new; an
   output-identical fix is prototyped).** Ten of the twelve slowest pipeline steps fit gradient-boosting models,
   91 fits in all, and 62% of those twelve steps' wall time (417 s of 672 s) is spent in `_BinMapper.fit`, the
   step that computes histogram bin edges before any tree is grown. The cause is specific and avoidable. Every
   model here is fitted with `class_weight="balanced"` on 189,000 rows (210,000 minus the 10% early-stopping
   hold-out). With sample weights and at most 200,000 rows, scikit-learn 1.9.1 computes each feature's 254 bin
   edges by calling `_weighted_percentile` once per edge, and every call re-sorts the whole column: 7,112 sorts of a
   189,000-element array per fit instead of 28. Calling it once with all 254 ranks gives bit-identical bin edges,
   iteration counts and test scores and takes the shipped model's fit from 9.73 s to 2.94 s (median of 3
   alternating fits; 8.83 s to 2.83 s in a second run; 12.2 s to 5.3 s with eight threads on a busier machine). On
   whole pipeline steps, run back to back from the same artifacts without a profiler: `tune` 123 s to 33 s,
   `ablation` 84 s to 34 s, `confidence` 51 s to 16 s, `uncertainty` 71 s to 21 s, with byte-identical JSON
   artifacts; the six slowest steps together go from about 590 s to 195 s. All pipeline timings used two threads
   (the sprint wrapper's setting); on idle cores the share may differ. Above 200,000 rows scikit-learn subsamples and the slow path is not taken, so this is a property
   of this 300,000-row configuration, not of real PaySim. scikit-learn's development branch has already replaced
   the loop; 1.9.1, the latest release today, has not.
2. **The published latency, 63 ms for one decision, is what an all-core OpenMP thread pool costs; the same call
   takes 21 ms with one or two threads (PERF-02, HIGH, new).** With `OMP_NUM_THREADS` at 1, 2 and 8 (one fresh
   process each) a single `/predict` took 20.6, 21.8 and 73.7 ms at the median, and a 500-row batch 49, 47 and
   103 ms: on this loaded machine more threads never helped and eight made every call 2 to 4 times slower. The
   published run recorded neither its threads nor its load, so "is" here means: only the all-core setting
   reproduces a number in that range (74 and 79 ms in two runs). One row gives a thread
   pool nothing to share, and scikit-learn opens a parallel region once per tree: 1,068 times per decision across
   the served model and the five ensemble members. The Dockerfile sets no thread variable, so a container uses
   every core it can see. A run-time limit does not fix it: OpenMP's thread count is per thread, and the API runs
   its handlers in worker threads that start from the environment's value (an in-process sweep of limits 1 to 8
   gave 77, 82, 82, 69 ms, and a thread started under a limit of 1 still reports the environment's count). The size of the penalty on an idle machine was not measured.
3. **At sane thread settings one decision's 21 ms splits three ways: a feature matrix computed twice, the
   isolation forest, and the ensemble (PERF-03, PERF-04, PERF-05; MEDIUM).** The model itself is 4 to 5% of the call.
   `api._score` engineers every request twice (and a third time when reasons are asked for). The out-of-distribution
   check costs five times what the model costs for one row and about three quarters of a 45,000-row
   `predict.score`. The ensemble
   costs as much again and feeds only `evasion_risk`, which earlier audits found to be a proxy for the score
   (AUD-11, `docs/defense_effectiveness_audit.md`). A minimal patch that only removes repeated work (one feature
   pass, ensemble columns aligned once, no `iterrows`) takes one decision from 23.3 ms to 18.2 ms and a
   1,000-row batch from 72 ms to 48 ms; with three prototypes (array-based features, a compiled isolation forest, a
   cached SHAP explainer) they take 8.8 ms and 35 ms, and the responses are equal, value for value, on all 45,000
   test rows.
4. **"SHAP reasons add 25 ms, so reasons belong on the analyst's click" is a conclusion drawn from an avoidable
   cost (PERF-07, MEDIUM).** Reasons add 20 to 24 ms because a new `TreeExplainer` is built on every call and the
   request is engineered and scored once more. With one cached explainer and the shared matrix they add about
   1 ms (0.4 and 1.6 ms in two runs).
5. **What is not a problem.** `sequence.add_history` handles 6 million rows in 9.4 s (the "6M rows take seconds"
   claim holds), peaking at 1.2 GB. No pipeline step needs more than 610 MB. The service is ready 2.2 s after the
   interpreter starts and holds 301 MB. Report, model card, threat model and site generation take 0 to 2 s each.
   The 9.8 MB bundle loads in 31 to 38 ms. `predict.py` itself was never the problem: rewriting `predict.score`
   to build its columns as arrays changes its run time by 2% or less in either direction.

What changed in files this agent owns: `predict.score_with_matrix` (so a caller can stop recomputing the matrix;
`predict.score` returns the identical frame, checked on the whole test split), and `bench.py`, which now warms up,
repeats, reports median / p95 / p99 / throughput, records the machine and thread settings, breaks a decision into
steps, and no longer leaves the request log switched off behind it (PERF-12). Everything else is a prototype plus a
patch description, because the hot spots are in files this agent may not edit.

## 2. Method

1. **Rank the steps.** The sprint baseline (`.claude/sprint/baseline/steps.tsv`: step, exit code, seconds, peak
   memory; 35 steps, 893 s in total) ranked the steps; the twelve that matter were re-run under `cProfile`
   (`profile_step.py`), which reports each step's wall and CPU time, peak resident memory, and the cumulative time
   of every project function and every library `fit` / `predict_proba` that takes at least 1% of the run. The
   profiler sees only the main thread and inflates Python-level loops, so the heavy steps were then re-timed without
   it (`shim_pipeline.py`).
2. **Find the cause, not just the place.** For each hot spot the library source was read down to the statement
   that spends the time; the cause stated in each finding is a specific line.
3. **Change only what profiling justifies, and prove nothing else changed.** "Identical" below means equal, never
   close: `pandas.testing.assert_frame_equal(check_exact=True)` on frames, `np.array_equal` on arrays, `==` on
   response dicts, log lines and JSON artifacts.
4. **Pair every timing.** Variants alternate call by call after warm-up calls (`compare_fast_paths.py`), or run back
   to back from the same artifacts (`shim_pipeline.py`, `compare_binning.py`). Medians and 95th percentiles are
   reported with the number of calls. There are no significance tests: the effects that carry conclusions are
   factors of 1.3 to 14 with non-overlapping ranges; the ones that are not are labelled as such.
5. **One reproducible benchmark.** `fraud-bench` (owned file `src/fraud_detection/bench.py`):

   ```
   $PY -m fraud_detection.bench --repeats 60 --threads 1 2 8 --offline \
       --json experiments/results/a14-performance/bench.json --no-report
   ```

   prints median, p95 and throughput after warm-up, over repeated calls, with the machine, library versions, thread
   variables and load average, a per-step breakdown of one decision, a sweep over `OMP_NUM_THREADS` (one child
   process per value) and the batch-side hot paths. Without `--json` / `--no-report` it writes `models/bench.json`
   and `reports/bench.md` as before.

A practical note for whoever reproduces this: the sprint wrapper hands out two compute slots, and each invocation
queued for up to ten minutes. `run_queue.py` runs the scripts in sequence under one slot.

## 3. Findings

Severity is about cost to the owner (time, latency, wrong published numbers), not about correctness: no finding
here changes a model output. "Strength" classifies the evidence: SC statistically convincing, DS directionally
suggestive, HU highly uncertain.

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| PERF-01 | HIGH | Weighted bin edges are computed with 254 separate sorts per feature; this is 62% of the heavy pipeline steps | 91 fits, 417.2 s of 671.6 s in `binning.py:212(fit)` (`steps_summary.json`); per fit 6.81 s of 9.73 s; with one call per feature 0.34 s of 2.94 s, same thresholds / iterations / test scores (`binning.json`; second run 6.51 of 8.83 s and 0.32 of 2.83 s; with eight threads 6.15 of 12.2 s and 0.52 of 5.3 s, `binning_8_threads.json`); scikit-learn `binning.py:96-100`, `train.py:54-56` | `bash scripts/sprint/a14-performance/profile_pipeline.sh`; `$PY scripts/sprint/a14-performance/compare_binning.py --reps 3`; `$PY scripts/sprint/a14-performance/shim_pipeline.py <scratch>` | Open. Shim prototyped (`binning_patch.py`), pinned by a strict expected failure. SC |
| PERF-02 | HIGH | All-core OpenMP makes a single decision 3.6x slower; only that setting reproduces the published 63 ms | `OMP_NUM_THREADS` 1 / 2 / 8: 20.6 / 21.8 / 73.7 ms median, 21.8 / 24.0 / 90.6 ms p95 (60 calls each); 500-row batch 49 / 47 / 103 ms (`bench.json`); a second all-core run: 78.5 ms; in-process limits 1 / 2 / 4 / 8: 77 / 82 / 82 / 69 ms (`bench_all_cores_inprocess_limit.json`); under `threadpool_limits(1)` worker threads still report the environment's thread count (`extras.json`, `thread_limit_scope`); `Dockerfile:12,24` set nothing | the `fraud-bench` command above | Open (Dockerfile and Makefile are not this agent's). `bench.py` now records and sweeps threads. SC on this loaded machine; HU for an idle one |
| PERF-03 | MEDIUM | The ensemble is the largest or second-largest step of every decision and buys a known score proxy | 4.8 to 6.2 ms of 18.8 to 21.9 ms at 1 to 2 threads (26 to 28%), 57 ms of 78 ms at 8 threads; 907 trees in 5 members against 161 in the served model, about 6 microseconds per tree per call (`extras.json`, `tree_dispatch`); `api.py:283` | `fraud-bench`; `$PY scripts/sprint/a14-performance/extras.py tree_dispatch` | Open; a design decision, not an optimisation. SC for the cost; the value judgement rests on AUD-11 |
| PERF-04 | MEDIUM | `api._score` engineers each request twice, three times with reasons | `api.py:278` (`score`) then `api.py:279` (`matrix` again); `explain.py:86` a third time; 2.8 to 3.1 ms per pass for one row, 29 to 31% of the call | `$PY scripts/sprint/a14-performance/compare_fast_paths.py`; `pytest tests/test_sprint_perf.py -k engineers` | `predict.score_with_matrix` shipped (owned file). `api.py` patch described in section 6; pinned by a strict expected failure. SC |
| PERF-05 | MEDIUM | The OOD isolation forest costs 5x the model for one row and about three quarters of batch scoring | one row: 4.6 to 5.3 ms against 0.7 to 1.0 ms for the model; 45,000 rows: 336 to 356 ms of a 454 to 485 ms `predict.score` (two runs); 96.5% of the bundle's bytes; `ood.py:49,56`; compiled prototype 0.36 ms against 4.97 ms for one row (x13.7), 9.6 against 15.1 ms for 1,000 (x1.6), x1.08 for 45,000; scores and flags equal on train, val and test (300,000 rows) and on 1,056 single rows | `compare_fast_paths.py --sections ood` | Open. Prototype `CompiledOOD`. SC |
| PERF-06 | LOW | Feature engineering for a small request is pandas bookkeeping | one row 3.12 ms, prototype 0.63 ms (x5.0); 1,000 rows 3.63 against 1.13 ms (x3.2) in the quieter run; in the final run, under about twice the load (`fast_paths.json` as committed): 5.76 against 1.18 ms (x4.9), 8.72 against 2.52 ms (x3.5), 45,000 rows 8.04 against 4.54 ms (x1.8), the raw 300,000-row file with history 865 against 488 ms (x1.8); frames equal on train, val, test, the raw file, 45 batches and 1,056 single rows | `compare_fast_paths.py --sections features` | Open. Prototype `matrix_fast` / `engineer_fast`. SC for small requests |
| PERF-07 | MEDIUM | A new SHAP explainer per call; reasons look an order of magnitude more expensive than they are | `explain.py:67` builds `shap.TreeExplainer` on every call, `explain.py:86-87` re-engineers and re-scores; reasons add 19.9 ms (`bench.json`) to 23.7 ms (first paired run; 20.5 ms in `fast_paths.json` as committed); cached: 0.4 to 1.6 ms | `compare_fast_paths.py --sections api`; `pytest tests/test_sprint_perf.py -k explainer` | Open. Prototype `CachedExplainer`; pinned by a strict expected failure. SC |
| PERF-08 | MEDIUM | Concurrent clients do not add throughput | all-core: 10.4, 10.6, 11.6, 9.3 decisions/s with 1, 2, 4, 8 client threads, median latency 85 to 846 ms; one OpenMP thread: 52, 44, 38, 33 decisions/s, 19 to 233 ms | `OMP_NUM_THREADS=1 $PY -m fraud_detection.bench --concurrency 1 2 4 8 --no-stages --no-report --json out.json` | Open. Measured without the HTTP layer. DS |
| PERF-09 | LOW | The response loop and the request log are a quarter of a large batch each | "response objects" (`api.py:288`, `DataFrame.iterrows`, eight scalar look-ups per row) 11.5 to 15.0 ms of a 43 to 45 ms 500-row call; request log (`api.py:269-272`, `DataFrame.to_dict` then one `json.dumps` per row) 10.5 ms more for 500 rows, 16.1 ms for 1,000, 0.5 ms for one; 848 bytes per row | `fraud-bench`; `compare_fast_paths.py --sections api log` | Open. Prototype `score_request` / `log_lines` (x6 for one row, x1.15 for 1,000: `json.dumps` is what is left). SC |
| PERF-10 | LOW | `GET /monitor` is dominated by parsing its own log | 16 / 72 / 301 ms for the last 1,000 / 5,000 / 20,000 rows, 39 to 50% of it `json.loads` per line, 14 to 22% the monitoring check itself; linear, so about 1.5 s at the 100,000-row maximum (extrapolated) | `$PY scripts/sprint/a14-performance/extras.py monitor_endpoint` | Open; fine at the default of 1,000. SC up to 20,000 rows |
| PERF-11 | MEDIUM | The shipped benchmark could not support the numbers it printed | batches timed once, cold (`bench.py:60` at `c94feb0`); no record of threads, machine or load; the reasons path measured with a per-call explainer; request log switched off although it is on by default | `git show c94feb0:src/fraud_detection/bench.py` | Fixed in `bench.py` |
| PERF-12 | LOW | `bench.run` left `FRAUD_LOG_REQUESTS=0` in the process environment | `bench.py:48` at `c94feb0`: set, never restored, so anything scored later in the same process was not logged | `pytest tests/test_sprint_perf.py -k leaves_request_logging` | Fixed, with a regression test |
| PERF-13 | NOT AN ISSUE | Account history at scale | 0.31 / 1.06 / 4.30 / 9.39 s for 0.3M / 1M / 3M / 6M rows (both account columns), peak 242 / 391 / 730 / 1,187 MB; 71% of the function is three binary searches with unsorted queries (108 of 153 ms at 300,000 rows); prototype 0.18 / 0.66 / 2.64 / 5.94 s, equal up to 3M rows | `extras.py history_scale history_breakdown history_scale_prototype` | Claim holds. Prototype `history_arrays` |
| PERF-14 | NOT AN ISSUE | Memory, cold start, bundle load, document generation, `predict.py` itself | peak 607 MB (privacy; MB here is 2^20 bytes) over 35 baseline steps; serving process 265 MB after imports, 301 MB after the first requests; ready in 2.2 s (1.9 s imports, of which scikit-learn 0.94 s); bundle load 31 to 38 ms; report / model card / threat model / site 0 to 2 s (baseline, not re-measured); `predict.score` new against shipped: 10.7 against 11.0 ms for one row, 23.0 against 23.2 ms for 1,000, 464 against 454 ms for 45,000 (no real difference) | `extras.py cold_start bundle_anatomy`; `steps.tsv` | None needed |

### PERF-01 in detail

`train.build_models` gives the gradient-boosting model `class_weight="balanced"`, `early_stopping=True` and
`validation_fraction=0.1` (`train.py:54-56`). scikit-learn turns the class weights into sample weights, holds out
10% of the 210,000 training rows and fits its bin mapper on the remaining 189,000. `_BinMapper.fit` draws a
weighted subsample and then ignores the weights only when it has more than 200,000 rows
(`sklearn/ensemble/_hist_gradient_boosting/binning.py:240`, `subsample=int(2e5)` at `:199`); below that the weights
reach `_find_binning_thresholds`, whose weighted branch is a list comprehension over the 254 percentile ranks
(`binning.py:96-100`), one `_weighted_percentile` call each. `_weighted_percentile` accepts an array of ranks: it
sorts once and then loops over the ranks (`sklearn/utils/stats.py:117`, `:143`). Called with one rank at a time it
repeats the argsort, the gather of the weights and the cumulative sum 254 times per feature. For 28 features that is
7,112 sorts of 189,000 values per fit.

| Step (ranked by re-measured time; 2 threads) | Baseline s | Re-measured s, profiled | CPU s | Peak MB | Boosting fits | Fit s | of which bin mapper s | Bin mapper share of step |
|---|---|---|---|---|---|---|---|---|
| poison | 203 | 157.0 | 271 | 459 | 21 | 151.3 | 110.9 | 71% |
| tune | 111 | 107.5 | 197 | 451 | 13 | 106.2 | 80.2 | 75% |
| feedback | 176 | 105.1 | 185 | 381 | 21 | 96.2 | 61.9 | 59% |
| ablation | 81 | 83.2 | 153 | 442 | 15 | 79.3 | 51.5 | 62% |
| uncertainty | 75 | 53.9 | 97 | 469 | 5 | 50.4 | 35.6 | 66% |
| confidence | 51 | 44.2 | 79 | 400 | 5 | 41.4 | 31.1 | 70% |
| experiments | 41 | 41.1 | 74 | 391 | 8 | 38.6 | 25.5 | 62% |
| privacy | 17 | 26.8 | 51 | 550 | 0 | 0 | 0 | 0% (random forest fits: 23.5 s) |
| train | 17 | 20.1 | 36 | 436 | 1 | 9.2 | 6.6 | 33% (random forest fit: 9.3 s) |
| attack (`--harden`) | 27 | 19.2 | 35 | 493 | 1 | 16.3 | 7.5 | 39% |
| drift | 13 | 10.0 | 18 | 469 | 1 | 8.8 | 6.4 | 64% |
| counterfactual | 2 | 3.5 | 4 | 272 | 0 | 0 | 0 | 0% |
| **twelve steps** | **814** | **671.6** | | | **91** | **597.8** | **417.2** | **62%** |

These twelve steps are 91% of the baseline pipeline's 893 s. The other 23 steps take 79 s together (the largest:
evaluate 13 s, bench 7 s, ood 6 s) and were not profiled. The baseline column was measured by the orchestrator on a more heavily loaded machine;
the two columns are not a before / after.

The replacement (`binning_patch.find_binning_thresholds_vectorised`) is scikit-learn's function with the list
comprehension replaced by one call that passes all the ranks. The arithmetic per rank is the same statements in the
same order, so equality is expected, and it was checked rather than assumed:

| Check | Result |
|---|---|
| Shipped configuration, full training split: all 28 features' thresholds equal | yes |
| Same number of boosting iterations (161) | yes |
| `predict_proba` on all 45,000 test rows equal bit for bit | yes |
| The stock refit reproduces the shipped `models/hist_gradient_boosting.joblib` on the test split, and so does the patched one | yes, both |
| Three other seeds and row subsamples (105,000, 52,500 and 189,000 rows): thresholds, iterations (163, 99, 118), test scores | equal in all three |
| Unit level: five kinds of column (heavy-tailed, 40 distinct values, normal, 30% missing, rounded) x four kinds of weight (class weights, random, 20% zero, none) x 255 and 16 bins | equal (`tests/test_sprint_perf.py`) |

| Fit of the shipped configuration (3 alternating repetitions per run) | Stock | Vectorised |
|---|---|---|
| Whole fit, s, first run (commit `58d3765`) | 9.91, 9.62, 9.73 (median 9.73) | 2.91, 3.40, 2.94 (median 2.94) |
| Bin mapper inside it, s | 6.74, 6.81, 6.85 | 0.34, 0.35, 0.34 |
| Whole fit, s, second run (`binning.json` as committed) | 8.83, 8.44, 9.87 (median 8.83) | 2.67, 3.14, 2.83 (median 2.83) |
| Bin mapper inside it, s | 6.51, 6.24, 7.35 | 0.32, 0.32, 0.34 |

The bin mapper is 70 to 74% of a stock fit and the whole fit is 3.1 to 3.3 times faster without the repeated sorts.

Whole pipeline steps, each started from the same baseline artifacts and run without a profiler
(`shim_pipeline.py`):

| Step | Stock s | With the shim s | Factor | JSON artifacts |
|---|---|---|---|---|
| tune | 123.5 | 32.5 | 3.8 | `tuned_params.json` byte-identical (paired runs) |
| ablation | 84.4 | 33.9 | 2.5 | `ablation.json` byte-identical (paired runs) |
| confidence | 50.8 | 16.1 | 3.2 | `confidence.json` byte-identical (paired runs) |
| uncertainty | 70.6 | 20.9 | 3.4 | `uncertainty.json` byte-identical (paired runs) |
| poison | 157.0 (profiled run) | 48.4 | 3.2 | `poison.json` byte-identical to the earlier stock run |
| feedback | 105.1 (profiled run) | 42.6 | 2.5 | `feedback.json` byte-identical to the earlier stock run |

One sample per cell. The stock numbers for poison and feedback come from the profiled runs an hour earlier, so
those two factors include profiler overhead and load drift; for `tune` the profiled run (107.5 s) was faster than
the later unprofiled one (123.5 s) and for `uncertainty` it was 53.9 s against 70.6 s, which says load drift (15 to
30%) is larger than profiler overhead. The six steps add up to about 590 s stock and 195 s with the shim.
Extrapolating to the whole pipeline (four more steps with 46 s of bin mapper between them, not re-run) suggests
roughly 13 minutes becoming 6: an estimate, not a measurement.

Four things limit this finding. Every pipeline timing above was taken with two threads
(`OMP_NUM_THREADS=2`, the sprint wrapper's setting, which also caps the bin mapper's thread pool). scikit-learn
spreads the features over its threads, so more cores could have hidden the cost. They do not: with
`OMP_NUM_THREADS=8` the bin mapper still took 6.6 and 5.7 s per stock fit (0.55 and 0.49 s with the shim), 51% of
a 12.2 s fit, and the shim made the fit 2.3 times faster (13.6, 10.7 s against 5.5, 5.2 s; thresholds, iterations
and test scores equal again; `binning_8_threads.json`). The per-rank loop is Python-level and does not parallelise.
That run had a load average of 12.7, and the whole fit was slower with eight threads than with two (PERF-02's
effect again), so the factor on eight idle cores is still unmeasured; it is 2.3 to 3.3 on everything measured here.
It is a property of scikit-learn 1.9.1 (the weighted branch arrived in 1.8,
which was not checked) with sample weights and at most 200,000 rows after the early-stopping split: on real PaySim (4.4 million training rows) the bin mapper subsamples
and never takes this path, so nothing here says the real pipeline would speed up. The shim replaces a private
function; it checks a hash of that function's source and refuses to install on anything else. And scikit-learn's
development branch (read on 4 December 2026) already computes all ranks in one call through a new helper,
`_weighted_percentile_1d_sorted`; whether that release will reproduce 1.9.1's edges bit for bit could not be tested
because it is not installed. As a proxy, an independent single-pass implementation that never re-sorts
(`binning_patch.find_binning_thresholds_single_pass`, written from the definition of the weighted percentile, not
copied from scikit-learn) reproduces 1.9.1's thresholds, iteration counts and test scores exactly on the shipped
configuration and on the three other seeds and subsamples. That makes a bit-identical upgrade likely on this data
(directionally suggestive: it is this agent's implementation of the approach, not the release itself).

### PERF-02 in detail

| `OMP_NUM_THREADS` (one child process each, 60 calls) | 1 | 2 | 8 |
|---|---|---|---|
| `/predict`, median / p95 ms | 20.6 / 21.8 | 21.8 / 24.0 | 73.7 / 90.6 |
| `/predict?explain=true`, median / p95 ms | 39.2 / 41.8 | 43.2 / 60.2 | 116.6 / 136.4 |
| `/predict/batch`, 10 rows, median ms | 21.4 | 22.3 | 86.2 |
| `/predict/batch`, 100 rows, median ms | 29.6 | 27.9 | 77.5 |
| `/predict/batch`, 500 rows, median ms | 48.9 | 46.9 | 102.8 |
| Served model, one row, ms | 0.73 | 0.91 | 8.11 |
| Five ensemble members, one row, ms | 4.80 | 6.15 | 57.45 |
| Feature matrix (x2) + OOD check, one row, ms | 10.3 | 11.5 | 12.4 |
| Load average when the child started | 5.0 | 4.8 | 4.9 |

The whole difference is in the six boosted models: 5.5 ms at one thread, 65.6 ms at eight. Everything that is not
OpenMP (features, isolation forest) is unchanged. scikit-learn's `predict_proba` walks the boosting iterations in a
Python loop and enters an OpenMP parallel region for each tree; with one row there is nothing to divide, and on a
machine whose cores are busy the region waits for eight threads to be scheduled, 1,068 times per decision.

What this does and does not show. It shows that on a contended 8-core machine the default (all cores) is 3.6 times
slower for one decision and 2.2 times slower for a 500-row batch than one thread, in two independent all-core runs
(73.7 and 78.5 ms) against three low-thread runs (20.6, 21.5, 21.8 ms). It shows that the number in
`reports/bench.md` and `REPORT.md` (63 ms; the shipped benchmark recorded neither threads nor load) is reproduced
by the all-core setting and not by one or two threads. It does not show what happens on an idle machine, on Linux
(a different OpenMP runtime), or in a container with a CPU quota, where the mismatch between visible and usable
cores is the usual reason for the same symptom. The safe reading: one thread was within 6% of two threads on
every row of the table and 2 to 4 times faster than eight.

A limit set at run time does not help. The first version of the sweep used `threadpoolctl.threadpool_limits`
in the main thread and measured 77, 82, 82 and 69 ms for limits 1, 2, 4 and 8: no effect. FastAPI runs synchronous
handlers in worker threads, and OpenMP's thread count is a per-thread setting that a new thread takes from the
environment, not from the thread that set a limit. Checked directly (`extras.py thread_limit_scope`, with
`OMP_NUM_THREADS=2`): under `threadpool_limits(1)` scikit-learn reports 1 thread in the main thread and 2 in a
thread started inside the block and in all four tasks of a thread pool. `bench.py --threads` therefore starts a
child process per value, and a fix has to be the environment variable, not a call at start-up.

### PERF-03, PERF-04, PERF-05: where a 21 ms decision goes

Median of 30 calls per step, each step timed on its own on the same inputs (`bench.stage_breakdown`), request log
off; `OMP_NUM_THREADS=2`, with the one-thread child in brackets. "Response objects" is the remainder of the whole
call: the per-row loop that builds the response models, plus `predict.score`'s frame handling.

| Step | One row, ms | Share | 500 rows, ms | Share |
|---|---|---|---|---|
| Whole `api._score` call | 20.4 (18.8) | | 42.8 (42.6) | |
| Feature matrix, computed twice | 6.28 (5.62) | 31% | 7.56 (5.99) | 18% |
| Ensemble disagreement, 5 models | 5.57 (4.80) | 27% | 10.34 (12.84) | 24% |
| Out-of-distribution check | 5.30 (4.65) | 26% | 10.11 (9.54) | 24% |
| Response objects | 2.14 (2.86) | 10% | 11.97 (11.50) | 28% |
| Model score | 0.96 (0.73) | 5% | 1.95 (1.98) | 5% |
| Request frame, calibration and decision | 0.15 | 1% | 0.91 | 2% |
| Request log, when on (the default) | +0.53 | | +10.49 | |

The model, the thing the service exists to run, is a twentieth of the call. The published sentence "Batching
amortises feature engineering" is half right: what a batch amortises is every fixed per-call cost, and the largest
of those are per-tree dispatch in six boosted models and two hundred isolation trees, not feature engineering,
which is 18% of a 500-row call.

Paired timings of the whole call, shipped against three levels of patch (`compare_fast_paths.py`; the variants
alternate; both sides build the `Scored` response models; "shipped" uses the `predict.score` that shipped):

| `api._score`, median ms (p95) | Shipped | Minimal patch | + array features | + compiled OOD | All three |
|---|---|---|---|---|---|
| 1 row (120 calls) | 23.3 (26.5) | 18.2 (22.0) | 14.5 (16.3) | 12.1 (14.1) | 8.8 (11.9) |
| 100 rows (60 calls) | 27.2 (28.6) | 20.2 (24.5) | 16.5 (17.7) | 14.2 (16.6) | 10.8 (12.1) |
| 1,000 rows (20 calls) | 72.2 (110.7) | 47.9 (72.7) | 42.2 (64.3) | 39.0 (55.4) | 35.4 (57.4) |
| 1 row with reasons (30 calls) | 43.8 (47.9) | 39.3 (43.9) | | | 9.2 (10.9) |
| Factor against shipped, 1 / 100 / 1,000 rows | | 1.28 / 1.35 / 1.51 | 1.60 / 1.65 / 1.71 | 1.92 / 1.91 / 1.85 | 2.66 / 2.53 / 2.04 |

An earlier run of the same comparison, before the timings built the response models on the prototype side, gave
22.2 / 17.5 / 14.0 / 11.7 / 8.3 ms for one row: the same factors (1.27, 1.58, 1.90, 2.66) in two separate runs.

The minimal patch uses only shipped functions, each called once: `predict.score_with_matrix`, the ensemble's column
alignment hoisted out of the per-member loop, arrays instead of `iterrows`. "All three" adds the prototypes of
PERF-05, PERF-06 and PERF-07. Equality of the responses with the shipped `api._score`, as `Scored.model_dump()`
dicts: all 45,000 test rows in 45 batches of 1,000, and 1,056 single-row requests (1,000 random rows plus all 58
test frauds), for each of the four variants; with reasons on 150 single rows and two 200-row batches. Every
comparison is equal.

### PERF-07 in detail

`explain.attributions` constructs `shap.TreeExplainer(model)` inside the call (`explain.py:67`), which walks every
tree of the model to build SHAP's own copy, and `explain_rows` first re-engineers the request and re-scores it
(`explain.py:86-87`). Reasons therefore add 19.9 ms to a 21.5 ms decision (`bench.json`; 23.7 ms in the paired run).
A cold-start probe shows it is not a first-call effect: the first and the second request with reasons took 37 and
39 ms (`extras.json`, `cold_start`). With one explainer per model and the matrix the scoring pass already has, the
reasons are equal (same features, values, contributions and directions on 150 single rows and two 200-row batches)
and they add 0.4 ms (9.2 against 8.8 ms; 1.6 ms in the earlier run), against 20.5 ms shipped. The sentence in
`reports/bench.md`, "SHAP reasons add 25 ms, so reasons belong on the analyst's click, not in the hot path", reports
a real measurement of an implementation detail; the recommendation it draws does not follow once the explainer is
cached. Whether reasons belong in the hot path is then a product question, not a latency one.

### PERF-08 in detail

`bench.concurrency_sweep` scores single rows from 1, 2, 4 and 8 Python threads through `api._score` (no HTTP),
which is how one server process serves concurrent clients.

| Client threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| All-core OpenMP: decisions / s | 10.4 | 10.6 | 11.6 | 9.3 |
| All-core OpenMP: median latency ms | 85 | 184 | 335 | 846 |
| One OpenMP thread: decisions / s | 52.2 | 43.7 | 37.5 | 33.3 |
| One OpenMP thread: median latency ms | 18.9 | 43.8 | 102.3 | 232.6 |

200 calls per cell (`bench_all_cores_inprocess_limit.json`, `bench_omp1_concurrency.json`; load average 6 to 8).
One OpenMP thread gives five times the throughput of the all-core default at every level of concurrency. In both
settings more client threads lower total throughput (52 to 33 decisions per second from one to eight threads) while
latency grows more than in proportion (19 to 233 ms). The likely reason, not isolated here, is that the scoring
path is Python and pandas bookkeeping that holds the interpreter lock, so threads queue and pay for switching. One
process serves about 50 single decisions per
second on this machine; more capacity has to come from more processes or from batching (a 500-row batch scores
10,000 rows per second). This is directionally suggestive: one run per setting, no HTTP layer, a loaded machine,
and the eight-by-eight all-core cell put 64 runnable threads on 8 cores, which is why it was not repeated.

### PERF-13 in detail (not an issue, with one cheap improvement)

`sequence.py:6` says the history computation is "fully vectorised ... so 6M rows take seconds". On the synthetic
ledger tiled to size (each tile with its own account names, so accounts repeat exactly as often as in the original)
both account columns take 0.31 s at 300,000 rows, 1.06 s at 1 million, 4.30 s at 3 million and 9.39 s at 6 million,
with peak resident memory of 242, 391, 730 and 1,187 MB (one process per size). The claim holds; growth is slightly
faster than linear, as a sort-based method should be. In the pipeline it is 0.28 s of the `splits` step.

Statement by statement at 300,000 rows (destination accounts, 153 ms in all): the four `np.searchsorted` calls take
108 ms (71%), the stable argsort 17 ms, ranking the steps 13 ms, the factorisation 10 ms, the per-account running
sum 3 ms, and the frame copy and three column inserts 3 ms. Three of the searches look up 300,000 keys in file order
in a sorted array, so each lookup lands on a different cache line. Two of them ask where a row's run of equal keys
begins and where its account begins, which the sorted order already knows; the third can issue its queries in
sorted order. The prototype (`fast_paths.history_arrays`) does that and drops a frame copy: 0.18 s against
0.29 s at 300,000 rows, 0.66 against 1.17 s at 1 million, 2.64 against 4.38 s at 3 million, with all three columns
equal for both account columns at each of those sizes, and 5.9 s against 9.4 s at 6 million (timing only: holding
both results would pass the memory budget). A factor of 1.6 on a step that takes a quarter of a second in this
pipeline: worth taking with the feature rewrite, not worth a change of its own.

## 4. Experiments

All on synthetic PaySim-shaped data. n is the number of timed calls or runs behind each number.

| Experiment | Command | Result | Uncertainty |
|---|---|---|---|
| Step profile | `bash scripts/sprint/a14-performance/profile_pipeline.sh` then `$PY scripts/sprint/a14-performance/summarise_steps.py` | table in PERF-01; `steps/*.json`, `steps_summary.json` | one profiled run per step; shares are within a run and do not depend on load; absolute seconds vary about 15% between runs |
| Bin thresholds, fit level | `$PY scripts/sprint/a14-performance/compare_binning.py --reps 3` | 9.73 s to 2.94 s and 8.83 s to 2.83 s, bit-identical | two runs of 3 alternating repetitions, ranges do not overlap; equality exact on 4 configurations |
| The same with eight threads | `OMP_NUM_THREADS=8 LOKY_MAX_CPU_COUNT=8 $PY scripts/sprint/a14-performance/compare_binning.py --reps 2 --out experiments/results/a14-performance/binning_8_threads.json` | 12.2 s to 5.3 s, bit-identical | 2 alternating repetitions at load average 12.7; ranges do not overlap |
| Bin thresholds, pipeline level | `$PY scripts/sprint/a14-performance/shim_pipeline.py <scratch>` and `... <scratch> --paired uncertainty --shim-only` | table in PERF-01; `shim_outputs.json` | one run per cell; four steps paired, two compared with an earlier stock run |
| Serving benchmark | `fraud-bench` command in section 2 | tables in PERF-02 and PERF-03 to 05; `bench.json` | 60 calls per single-call row, 12 per batch row, 30 per step; one child process per thread count |
| First all-core run | `OMP_NUM_THREADS=8 LOKY_MAX_CPU_COUNT=8 $PY -m fraud_detection.bench --repeats 100 --threads 1 2 4 8 --concurrency 1 2 4 8` at commit `58d3765` (the in-process sweep, since replaced) | 78.5 ms; limits had no effect; `bench_all_cores_inprocess_limit.json` | 100 calls; it pushed the load average to 38, so it was not repeated |
| Fast paths: equality and paired timings | `$PY scripts/sprint/a14-performance/compare_fast_paths.py` | 32 equality checks, all equal; `fast_paths.json` | 120 / 60 / 20 alternating calls for 1 / 100 / 1,000 rows; 5 for whole-split calls |
| History at scale, cold start, `/monitor`, bundle, per-tree cost, memory, scope of a run-time thread limit | `$PY scripts/sprint/a14-performance/extras.py` | PERF-10, PERF-13, PERF-14; `extras.json` | one process per history size; 3 processes for cold start; 5 to 10 calls per `/monitor` size |

Registry: `$PY scripts/sprint/a14-performance/record_results.py` writes the headline results to
`experiments/registry/a14-performance/` (commit, environment, data fingerprint).

Tests (`tests/test_sprint_perf.py`, on the test suite's small synthetic workspace): `predict.score` against the
shipped version for five bundle shapes, three frame shapes and two thresholds, including a caller-supplied
`decision` column; the benchmark's environment handling, machine record and step breakdown; each prototype against
the shipped function (features, history including a property-based test on random small ledgers, the compiled OOD
detector, the patched request scoring with and without reasons, the log lines, the bin thresholds and a model fitted
with them). Three strict expected failures pin the open items in files this agent may not edit: `api._score`
engineers a request once (PERF-04), one SHAP explainer per model (PERF-07), and one sort per feature in weighted
binning (PERF-01; it will start passing, and so fail as an unexpected pass, on a scikit-learn release that contains
the upstream fix, which is the signal to delete the shim).

Not regenerated: `reports/bench.md`, `models/bench.json` and the benchmark section of `REPORT.md` still hold the
old numbers. Specialists do not commit regenerated reports; `make bench && make report` with the new `bench.py`
replaces them, and the new report states the machine and thread settings it ran under.

## 5. Claims invalidated, claims that survived

Invalidated or weakened:

- **"A single decision with calibration, OOD check and ensemble disagreement takes 63 ms at the median"**
  (`reports/bench.md`, `REPORT.md:855`). True of an all-core OpenMP pool on a busy machine; 21 ms with one or two
  threads. The benchmark that produced it recorded neither. (SC here; HU for an idle host.)
- **"SHAP reasons add 25 ms, so reasons belong on the analyst's click, not in the hot path."** The measurement
  reproduces (20 to 24 ms); the cause is a per-call explainer and a third feature pass, and the cost with a cached
  explainer is about 1 ms. (SC.)
- **"Batching amortises feature engineering."** Batching amortises all fixed per-call work; feature engineering is
  18% of a 500-row call, and it is that large only because it runs twice. (SC.)
- **The batch throughput table** (155 / 1,481 / 6,084 rows per second at 10 / 100 / 500 rows). Each was one cold
  call. Repeated and at two threads: 445 / 3,384 / 10,263; at eight threads 116 / 1,290 / 4,864. (SC.)

Survived:

- **`sequence.py`: "fully vectorised ... so 6M rows take seconds."** 9.4 s for both columns at 6 million rows.
- **`bench.py`: "Every safety feature in the API ... runs in the request path."** Confirmed, and now itemised.
- **The pipeline fits in the sprint's memory budget**: no step above 610 MB (2^20 bytes) in the baseline, 550 MB
  in the re-run.
- **The rewrite of `predict.score` changes nothing it returns**: equal frames (values, dtypes, column order,
  index) on the whole test split as one batch, in 45 batches of 1,000, on 1,056 single rows, with a threshold
  override and for a bundle without attachments.

## 6. Patches for files this agent does not own

Each is prototyped in `scripts/sprint/a14-performance/` and held to exact equality with the shipped function by
`tests/test_sprint_perf.py` (small data) and `compare_fast_paths.py` / `compare_binning.py` (full data).

1. **`train.py` (PERF-01).** Wrap the fit in `binning_patch.installed()`, or move the shim into the package:

   ```python
   def fit(model, name, X_tr, y_tr, X_val, y_val):
       ...
       with vectorised_bin_thresholds():      # no-op unless scikit-learn's function hashes to a checked version
           model.fit(X_tr, y_tr, **kwargs)
   ```

   Every step that fits through `train.fit` (poison, tune, feedback, ablation, uncertainty, confidence, drift,
   attack, train) benefits; `experiments._fit` calls `model.fit` directly and needs the same line. Remove it when
   scikit-learn ships the fix, after re-running `compare_binning.py` against the shipped model. The alternative
   that needs no shim, dropping `class_weight` or changing the hold-out so more than 200,000 rows remain, changes
   the models and is a methodology decision.
2. **`Dockerfile`, `Makefile` `serve` (PERF-02).** `ENV OMP_NUM_THREADS=1` (Dockerfile line 12) and
   `OMP_NUM_THREADS=1 uv run uvicorn ...`. Scale with worker processes, not threads inside a request.
3. **`api.py` (PERF-04, PERF-09).** In `_score`:

   ```python
   s, X = score_with_matrix(df, bundle)                    # was: s = score(df, bundle); X = matrix(bundle, df)
   Xe = X if ens["columns"] == list(X.columns) else X.reindex(columns=ens["columns"], fill_value=0)
   P = np.column_stack([m.predict_proba(Xe)[:, 1] for m in ens["members"]])   # reindex once, not per member
   ```

   and build the responses from column arrays (`.tolist()`) instead of `s.iterrows()`; `fast_paths.score_request`
   is the whole function. `_log` can take the rows from `X.to_numpy().tolist()` (`fast_paths.log_lines`).
4. **`explain.py` (PERF-07).** Keep one `TreeExplainer` per model object; let `explain_rows` accept the matrix the
   caller already has (`fast_paths.CachedExplainer`, `reasons_from`).
5. **`ood.py` (PERF-05).** Compile the detector once per loaded bundle (`fast_paths.CompiledOOD`: per-tree leaf
   tables and the envelope as two arrays), keep `ood.flag` as the fallback and the reference in a test. It reads
   three private attributes of scikit-learn's `IsolationForest`.
6. **`features.py`, `sequence.py` (PERF-06, PERF-13).** `fast_paths.engineer_fast` / `matrix_fast` /
   `history_arrays` as the single definition, not as a second one beside it: the architecture review's point that
   `features.matrix` is the one definition of the model's input should survive the optimisation.
7. **Design questions, not patches.** Whether the ensemble belongs in the request path at all (PERF-03): it is a
   quarter of the latency for a flag that tracks the score. Whether the isolation forest needs 200 trees with 4,096
   samples each (105,484 nodes, 96.5% of the bundle): a smaller forest changes which rows are flagged, so it needs
   the OOD study re-run, not a benchmark.

## 7. Open uncertainties

- **Load.** Nothing was measured on an idle machine. Ratios from alternating calls are robust to it; absolute
  latencies and the size of the thread penalty are not.
- **Platform.** macOS on Apple silicon with LLVM's OpenMP runtime. Linux with GNU OpenMP, x86, and containers with
  CPU quotas were not measured; PERF-02's direction is expected to carry over, its size is unknown.
- **No real server.** FastAPI's in-process test client, one process. uvicorn, HTTP parsing, TLS and the network are
  on top. Concurrency was measured by calling the scoring function from threads.
- **One model, one dataset size.** PERF-01 depends on the row count (it disappears above 200,000 rows after the
  hold-out). The multi-dataset benchmark layer (`fraud_detection.benchmark`) was not profiled; a dataset with fewer
  than 200,000 training rows and class weights would take the same slow path.
- **The next scikit-learn release.** Its bin edges may or may not equal 1.9.1's bit for bit. An independent
  single-pass implementation does on four configurations here, which is a proxy, not a test of the release.
- **Private scikit-learn attributes.** The binning shim and the compiled isolation forest both depend on internals
  of 1.9.1; each has a fallback or a guard and a test that compares it with the public path.
- **Thread count of the pipeline timings.** Two threads throughout (the wrapper's setting). One fit-level
  comparison with eight threads, on a machine at load average 12.7, gave a factor of 2.3 instead of 3.1 to 3.3;
  eight idle cores were not available.
- **Profiler coverage.** `cProfile` sees the main thread; time in worker threads appears as waiting. The shares in
  PERF-01 are the cumulative wall time of `_BinMapper.fit` as seen from the main thread, which includes waiting for
  its worker threads; the fit-level and step-level timings without the profiler agree with them.
- **Not profiled in depth:** `dashboard.py` (Streamlit), the benchmark layer, `narrate.py` with a real LLM (no API
  calls were made), `adaptive_attack.py`, the test suite's own run time.

## 8. Recommended next steps, in order of value for effort

1. Install the bin-threshold shim in `train.fit` and `experiments._fit` (patch 1). About 7 of the pipeline's 13
   minutes, identical artifacts. Every other agent's multi-seed experiment on this data gets the same factor of 3.
2. Set `OMP_NUM_THREADS=1` for serving (patch 2) and regenerate `reports/bench.md` with the new `fraud-bench`, which
   prints what it ran on.
3. Apply the minimal `api._score` patch (patch 3) and cache the SHAP explainer (patch 4): only shipped functions,
   responses verified equal on 45,000 rows.
4. Decide whether the ensemble stays in the request path (patch 7).
5. Then, if single-decision latency still matters: the compiled isolation forest and array-based features.
6. Re-run `fraud-bench --threads 1 2 8` on an idle Linux host before quoting any latency outside this repository.
