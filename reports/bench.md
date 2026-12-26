# Serving benchmark

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark. In-process FastAPI test client, one call at a time, model `hist_gradient_boosting`, attachments: calibrated, ensemble, ood_detector._

Machine: Apple M2, 8 logical CPUs, 8.0 GB, macOS-26.6.1-arm64-arm-64bit; Python 3.11.16, scikit-learn 1.9.1, pandas 3.1.1; OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=2, MKL_NUM_THREADS=2, LOKY_MAX_CPU_COUNT=2; scikit-learn uses 2 OpenMP thread(s); load average 6.03 when the run started, 5.87 when it ended.

Each row is 50 timed calls after 5 warm-up calls (batches: 10 calls). Throughput is back-to-back calls from one client.

| Call | n | p50 ms | p95 ms | max ms | Decisions / s |
|---|---|---|---|---|---|
| predict | 50 | 22.4 | 26.5 | 29.6 | 44 |
| predict + reasons | 50 | 40.9 | 52.0 | 58.6 | 24 |
| predict, request log on | 50 | 21.5 | 22.6 | 22.9 | 46 |

| Batch size | Calls | Median ms | p95 ms | Per row ms | Rows / s |
|---|---|---|---|---|---|
| 10 | 10 | 22 | 23 | 2.16 | 463 |
| 100 | 10 | 25 | 26 | 0.25 | 3984 |
| 500 | 10 | 43 | 50 | 0.09 | 11585 |

## Where the time goes: 1 row per call

The scoring call takes 18.82 ms at the median (request log off).

| Step | ms per call | Calls per request | ms per request | Share |
|---|---|---|---|---|
| request validation | 0.001 | 1 | 0.001 | before the call |
| request frame | 0.112 | 1 | 0.112 | 1% |
| feature matrix | 3.187 | 2 | 6.373 | 34% |
| model score | 0.929 | 1 | 0.929 | 5% |
| calibration and decision | 0.045 | 1 | 0.045 | 0% |
| out-of-distribution check | 5.170 | 1 | 5.170 | 27% |
| ensemble disagreement | 4.653 | 1 | 4.653 | 25% |
| remainder (not timed) | 1.536 | 1 | 1.536 | 8% |
| request log (when on) | 0.521 | 1 | 0.521 | extra |

## Where the time goes: 500 rows per call

The scoring call takes 37.11 ms at the median (request log off).

| Step | ms per call | Calls per request | ms per request | Share |
|---|---|---|---|---|
| request validation | 0.514 | 1 | 0.514 | before the call |
| request frame | 0.800 | 1 | 0.800 | 2% |
| feature matrix | 3.459 | 2 | 6.918 | 19% |
| model score | 1.691 | 1 | 1.691 | 5% |
| calibration and decision | 0.061 | 1 | 0.061 | 0% |
| out-of-distribution check | 9.648 | 1 | 9.648 | 26% |
| ensemble disagreement | 7.569 | 1 | 7.569 | 20% |
| remainder (not timed) | 10.426 | 1 | 10.426 | 28% |
| request log (when on) | 6.608 | 1 | 6.608 | extra |

A single decision with calibrated, ensemble, ood_detector takes 22 ms at the median; SHAP reasons add 18 ms as currently implemented (read docs/performance_audit.md, PERF-07, before taking that as what reasons have to cost). For one row the largest timed steps are feature matrix (34%), out-of-distribution check (27%), ensemble disagreement (25%). 8% of that call is not accounted for by the timed steps (frame handling, the response loop and timing noise; a difference of medians, not a measurement). A batch spreads the fixed per-call work over its rows: 0.09 ms per row at 500 rows. These are application numbers on a shared machine; add network, auth and the process model of the deployment on top.
