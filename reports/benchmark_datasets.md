# Multi-dataset benchmark: within-dataset results

_Generated from `benchmarks/configs/benchmark.toml` (run `benchmark-v1`), code `5bf4f3b724` with uncommitted changes in src/, finished 2026-11-28T03:11:09+00:00. Seeds [0, 1, 2]. Reproduce: `uv run fraud-benchmark run benchmarks/configs/benchmark.toml` then `uv run fraud-benchmark report benchmarks/configs/benchmark.toml`._

Central question: how much of the fraud-detection performance, and of the project's trust conclusions, survives when the data-generating process changes? Every table is split by what the data is. A result on synthetic data is a statement about that generator; only rows marked REAL describe real transactions.

## Datasets

| Dataset | Nature | Domain | Rows | Frauds | Prevalence | Status | Entities | Time of day |
|---|---|---|---|---|---|---|---|---|
| `synthetic_paysim` | SYNTHETIC | mobile-money transfers | 300,000 | 390 | 0.130% | run | origin account, destination account | uninformative-by-construction |
| `handbook_sim` | SYNTHETIC | card payments at terminals | 1,793,204 | 15,083 | 0.841% | run | customer, terminal | uninformative-by-construction |
| `ulb_creditcard` | REAL (anonymized) | European card transactions, September 2013 | 284,807 | 492 | 0.173% | run | none | unknown-origin |
| `baf_base` | SYNTHETIC (from real) | bank account opening applications | 1,000,000 | 11,029 | 1.103% | run | none | absent |
| `paysim` | SYNTHETIC | mobile-money transfers | - | - | - | unavailable (credentials); no results produced | origin account, destination account | unknown-origin |
| `ieee_cis` | REAL (anonymized) | e-commerce card-not-present transactions | - | - | - | unavailable (competition-rules); no results produced | heuristic card/address id | unknown-origin |

Unavailable datasets produce no numbers; see `docs/dataset_provenance.md` for how to obtain them.

## REAL (anonymized) data

### Ranking and threshold metrics (mean ± sd over seeds; threshold chosen on validation)

| Dataset | Split | Features | PR-AUC | PR-AUC 95% CI (seed 0) | Prevalence | ROC-AUC | Precision | Recall | F1 | FP / 1,000 | Cost / 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | temporal | native | 0.768 ± 0.021 | [0.656, 0.845] | 0.0013 | 0.958 ± 0.007 | 0.804 ± 0.132 | 0.716 ± 0.050 | 0.750 ± 0.037 | 0.26 ± 0.24 | 4.01 ± 0.42 |
| `ulb_creditcard` | temporal | common | 0.004 ± 0.000 | [0.002, 0.007] | 0.0013 | 0.701 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.68 ± 0.39 | 14.85 ± 0.39 |
| `ulb_creditcard` | random | native | 0.723 ± 0.001 | [0.620, 0.807] | 0.0017 | 0.949 ± 0.007 | 0.892 ± 0.027 | 0.721 ± 0.012 | 0.797 ± 0.016 | 0.15 ± 0.04 | 5.01 ± 0.23 |
| `ulb_creditcard` | random | common | 0.014 ± 0.001 | [0.007, 0.027] | 0.0017 | 0.749 ± 0.007 | 0.091 ± 0.006 | 0.091 ± 0.000 | 0.091 ± 0.003 | 1.59 ± 0.11 | 17.39 ± 0.11 |

### Operating points

| Dataset | Split | Features | Recall @ P 0.5 | Recall @ P 0.8 | Recall @ P 0.9 | Precision @ R 0.5 | Precision @ R 0.8 | Precision @ R 0.9 |
|---|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | temporal | native | 0.787 ± 0.013 | 0.716 ± 0.008 | 0.649 ± 0.020 | 0.977 ± 0.024 | 0.460 ± 0.180 | 0.021 ± 0.009 |
| `ulb_creditcard` | temporal | common | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 |
| `ulb_creditcard` | random | native | 0.781 ± 0.015 | 0.747 ± 0.017 | 0.687 ± 0.044 | 0.914 ± 0.010 | 0.351 ± 0.132 | 0.039 ± 0.011 |
| `ulb_creditcard` | random | common | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.006 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 |

### Calibration and selective prediction (calibrator fitted on the calibration partition)

| Dataset | Split | Features | Brier raw | Brier calibrated | Log loss raw | Log loss calibrated | ECE raw | ECE calibrated | Adaptive ECE calibrated | Risk @ 100% | Risk @ 95% | Risk @ 90% | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | temporal | native | 0.00160 ± 0.00019 | 0.00052 ± 0.00002 | 0.0170 ± 0.0031 | 0.0044 ± 0.0007 | 0.0143 ± 0.0030 | 0.0003 ± 0.0000 | 0.0002 ± 0.0000 | 0.0007 ± 0.0001 | 0.0004 ± 0.0001 | 0.0004 ± 0.0000 | 0.0015 ± 0.0005 |
| `ulb_creditcard` | temporal | common | 0.14296 ± 0.00047 | 0.00131 ± 0.00000 | 0.4428 ± 0.0054 | 0.0103 ± 0.0003 | 0.3040 ± 0.0086 | 0.0002 ± 0.0000 | 0.0005 ± 0.0001 | 0.0013 ± 0.0000 | 0.0012 ± 0.0000 | 0.0010 ± 0.0000 | 0.0006 ± 0.0001 |
| `ulb_creditcard` | random | native | 0.00222 ± 0.00014 | 0.00064 ± 0.00003 | 0.0306 ± 0.0015 | 0.0041 ± 0.0002 | 0.0274 ± 0.0015 | 0.0003 ± 0.0000 | 0.0003 ± 0.0000 | 0.0010 ± 0.0002 | 0.0006 ± 0.0003 | 0.0006 ± 0.0003 | 0.0028 ± 0.0018 |
| `ulb_creditcard` | random | common | 0.16300 ± 0.00232 | 0.00172 ± 0.00000 | 0.4895 ± 0.0102 | 0.0118 ± 0.0001 | 0.3351 ± 0.0146 | 0.0000 ± 0.0000 | 0.0005 ± 0.0001 | 0.0017 ± 0.0000 | 0.0015 ± 0.0000 | 0.0012 ± 0.0001 | 0.0007 ± 0.0000 |

## SYNTHETIC (from real) data

### Ranking and threshold metrics (mean ± sd over seeds; threshold chosen on validation)

| Dataset | Split | Features | PR-AUC | PR-AUC 95% CI (seed 0) | Prevalence | ROC-AUC | Precision | Recall | F1 | FP / 1,000 | Cost / 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baf_base` | temporal | native | 0.188 ± 0.003 | [0.175, 0.201] | 0.0140 | 0.890 ± 0.001 | 0.238 ± 0.021 | 0.290 ± 0.041 | 0.260 ± 0.004 | 13.25 ± 3.41 | 112.88 ± 2.35 |
| `baf_base` | random | native | 0.165 ± 0.003 | [0.148, 0.175] | 0.0110 | 0.895 ± 0.001 | 0.161 ± 0.006 | 0.382 ± 0.012 | 0.226 ± 0.004 | 22.00 ± 1.56 | 90.17 ± 0.45 |

### Operating points

| Dataset | Split | Features | Recall @ P 0.5 | Recall @ P 0.8 | Recall @ P 0.9 | Precision @ R 0.5 | Precision @ R 0.8 | Precision @ R 0.9 |
|---|---|---|---|---|---|---|---|---|
| `baf_base` | temporal | native | 0.046 ± 0.002 | 0.005 ± 0.002 | 0.003 ± 0.002 | 0.146 ± 0.002 | 0.060 ± 0.001 | 0.038 ± 0.001 |
| `baf_base` | random | native | 0.046 ± 0.009 | 0.003 ± 0.001 | 0.002 ± 0.000 | 0.121 ± 0.001 | 0.050 ± 0.000 | 0.032 ± 0.001 |

### Calibration and selective prediction (calibrator fitted on the calibration partition)

| Dataset | Split | Features | Brier raw | Brier calibrated | Log loss raw | Log loss calibrated | ECE raw | ECE calibrated | Adaptive ECE calibrated | Risk @ 100% | Risk @ 95% | Risk @ 90% | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baf_base` | temporal | native | 0.10762 ± 0.00107 | 0.01247 ± 0.00003 | 0.3429 ± 0.0022 | 0.0552 ± 0.0002 | 0.2218 ± 0.0003 | 0.0023 ± 0.0003 | 0.0018 ± 0.0003 | 0.0279 ± 0.0020 | 0.0172 ± 0.0009 | 0.0150 ± 0.0015 | 0.0439 ± 0.0050 |
| `baf_base` | random | native | 0.11222 ± 0.00234 | 0.00996 ± 0.00002 | 0.3560 ± 0.0074 | 0.0452 ± 0.0001 | 0.2281 ± 0.0058 | 0.0004 ± 0.0001 | 0.0005 ± 0.0000 | 0.0215 ± 0.0013 | 0.0152 ± 0.0020 | 0.0104 ± 0.0017 | 0.0331 ± 0.0079 |

## SYNTHETIC data

### Ranking and threshold metrics (mean ± sd over seeds; threshold chosen on validation)

| Dataset | Split | Features | PR-AUC | PR-AUC 95% CI (seed 0) | Prevalence | ROC-AUC | Precision | Recall | F1 | FP / 1,000 | Cost / 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `handbook_sim` | temporal | native | 0.762 ± 0.001 | [0.747, 0.776] | 0.0086 | 0.908 ± 0.002 | 0.620 ± 0.017 | 0.760 ± 0.004 | 0.683 ± 0.009 | 4.00 ± 0.30 | 24.58 ± 0.11 |
| `handbook_sim` | temporal | common | 0.291 ± 0.001 | [0.278, 0.307] | 0.0086 | 0.646 ± 0.004 | 0.654 ± 0.033 | 0.273 ± 0.001 | 0.385 ± 0.004 | 1.24 ± 0.18 | 63.51 ± 0.07 |
| `handbook_sim` | temporal_grouped | native | 0.711 ± 0.004 | [0.673, 0.746] | 0.0079 | 0.886 ± 0.001 | 0.589 ± 0.055 | 0.717 ± 0.012 | 0.646 ± 0.028 | 4.01 ± 0.97 | 26.30 ± 0.23 |
| `handbook_sim` | temporal_grouped | common | 0.210 ± 0.001 | [0.175, 0.238] | 0.0079 | 0.608 ± 0.003 | 0.650 ± 0.104 | 0.194 ± 0.003 | 0.298 ± 0.009 | 0.87 ± 0.43 | 64.43 ± 0.23 |
| `handbook_sim` | random | native | 0.748 ± 0.002 | [0.731, 0.761] | 0.0084 | 0.907 ± 0.001 | 0.685 ± 0.018 | 0.733 ± 0.005 | 0.708 ± 0.007 | 2.83 ± 0.26 | 25.32 ± 0.19 |
| `handbook_sim` | random | common | 0.307 ± 0.000 | [0.291, 0.324] | 0.0084 | 0.669 ± 0.002 | 0.773 ± 0.023 | 0.280 ± 0.002 | 0.411 ± 0.001 | 0.70 ± 0.09 | 61.23 ± 0.08 |
| `synthetic_paysim` | temporal | native | 0.844 ± 0.051 | [0.832, 0.955] | 0.0012 | 0.983 ± 0.009 | 0.844 ± 0.049 | 0.826 ± 0.016 | 0.835 ± 0.025 | 0.18 ± 0.07 | 2.23 ± 0.20 |
| `synthetic_paysim` | temporal | common | 0.051 ± 0.007 | [0.027, 0.072] | 0.0012 | 0.926 ± 0.005 | 0.117 ± 0.049 | 0.244 ± 0.064 | 0.149 ± 0.026 | 2.56 ± 1.36 | 11.48 ± 0.70 |
| `synthetic_paysim` | random | native | 0.791 ± 0.026 | [0.645, 0.863] | 0.0013 | 0.990 ± 0.008 | 0.656 ± 0.124 | 0.786 ± 0.032 | 0.709 ± 0.068 | 0.58 ± 0.35 | 3.36 ± 0.24 |
| `synthetic_paysim` | random | common | 0.075 ± 0.017 | [0.030, 0.097] | 0.0013 | 0.935 ± 0.005 | 0.133 ± 0.003 | 0.162 ± 0.007 | 0.146 ± 0.003 | 1.38 ± 0.08 | 12.27 ± 0.04 |

### Operating points

| Dataset | Split | Features | Recall @ P 0.5 | Recall @ P 0.8 | Recall @ P 0.9 | Precision @ R 0.5 | Precision @ R 0.8 | Precision @ R 0.9 |
|---|---|---|---|---|---|---|---|---|
| `handbook_sim` | temporal | native | 0.776 ± 0.001 | 0.724 ± 0.001 | 0.659 ± 0.000 | 0.990 ± 0.001 | 0.294 ± 0.008 | 0.017 ± 0.000 |
| `handbook_sim` | temporal | common | 0.280 ± 0.001 | 0.264 ± 0.002 | 0.257 ± 0.001 | 0.015 ± 0.001 | 0.009 ± 0.000 | 0.009 ± 0.000 |
| `handbook_sim` | temporal_grouped | native | 0.733 ± 0.005 | 0.652 ± 0.013 | 0.599 ± 0.002 | 0.981 ± 0.004 | 0.064 ± 0.010 | 0.013 ± 0.000 |
| `handbook_sim` | temporal_grouped | common | 0.198 ± 0.001 | 0.189 ± 0.001 | 0.187 ± 0.001 | 0.011 ± 0.001 | 0.008 ± 0.000 | 0.008 ± 0.000 |
| `handbook_sim` | random | native | 0.762 ± 0.003 | 0.701 ± 0.002 | 0.651 ± 0.009 | 0.990 ± 0.002 | 0.207 ± 0.010 | 0.017 ± 0.001 |
| `handbook_sim` | random | common | 0.294 ± 0.000 | 0.278 ± 0.001 | 0.267 ± 0.003 | 0.017 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.000 |
| `synthetic_paysim` | temporal | native | 0.911 ± 0.022 | 0.803 ± 0.110 | 0.723 ± 0.081 | 0.961 ± 0.038 | 0.880 ± 0.079 | 0.542 ± 0.131 |
| `synthetic_paysim` | temporal | common | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.037 ± 0.007 | 0.009 ± 0.001 | 0.006 ± 0.000 |
| `synthetic_paysim` | random | native | 0.863 ± 0.020 | 0.726 ± 0.020 | 0.265 ± 0.237 | 0.896 ± 0.016 | 0.628 ± 0.054 | 0.354 ± 0.161 |
| `synthetic_paysim` | random | common | 0.051 ± 0.046 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.029 ± 0.009 | 0.009 ± 0.000 | 0.007 ± 0.001 |

### Calibration and selective prediction (calibrator fitted on the calibration partition)

| Dataset | Split | Features | Brier raw | Brier calibrated | Log loss raw | Log loss calibrated | ECE raw | ECE calibrated | Adaptive ECE calibrated | Risk @ 100% | Risk @ 95% | Risk @ 90% | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `handbook_sim` | temporal | native | 0.03969 ± 0.00133 | 0.00303 ± 0.00001 | 0.2081 ± 0.0049 | 0.0176 ± 0.0001 | 0.1730 ± 0.0040 | 0.0003 ± 0.0000 | 0.0007 ± 0.0001 | 0.0056 ± 0.0008 | 0.0035 ± 0.0002 | 0.0036 ± 0.0002 | 0.0106 ± 0.0010 |
| `handbook_sim` | temporal | common | 0.16136 ± 0.00077 | 0.00640 ± 0.00001 | 0.5124 ± 0.0016 | 0.0385 ± 0.0001 | 0.3889 ± 0.0010 | 0.0004 ± 0.0000 | 0.0007 ± 0.0002 | 0.0071 ± 0.0006 | 0.0063 ± 0.0001 | 0.0063 ± 0.0002 | 0.0081 ± 0.0006 |
| `handbook_sim` | temporal_grouped | native | 0.04104 ± 0.00317 | 0.00332 ± 0.00001 | 0.2125 ± 0.0118 | 0.0215 ± 0.0006 | 0.1764 ± 0.0098 | 0.0012 ± 0.0001 | 0.0018 ± 0.0002 | 0.0073 ± 0.0007 | 0.0045 ± 0.0008 | 0.0046 ± 0.0009 | 0.0145 ± 0.0038 |
| `handbook_sim` | temporal_grouped | common | 0.16345 ± 0.00174 | 0.00646 ± 0.00000 | 0.5157 ± 0.0040 | 0.0399 ± 0.0004 | 0.3904 ± 0.0028 | 0.0008 ± 0.0001 | 0.0014 ± 0.0002 | 0.0070 ± 0.0002 | 0.0067 ± 0.0003 | 0.0067 ± 0.0004 | 0.0093 ± 0.0020 |
| `handbook_sim` | random | native | 0.03700 ± 0.00135 | 0.00312 ± 0.00003 | 0.1987 ± 0.0053 | 0.0177 ± 0.0001 | 0.1660 ± 0.0044 | 0.0003 ± 0.0000 | 0.0003 ± 0.0001 | 0.0052 ± 0.0004 | 0.0033 ± 0.0008 | 0.0033 ± 0.0008 | 0.0094 ± 0.0036 |
| `handbook_sim` | random | common | 0.16177 ± 0.00112 | 0.00621 ± 0.00002 | 0.5130 ± 0.0026 | 0.0373 ± 0.0001 | 0.3900 ± 0.0019 | 0.0003 ± 0.0000 | 0.0004 ± 0.0001 | 0.0067 ± 0.0001 | 0.0061 ± 0.0001 | 0.0061 ± 0.0001 | 0.0076 ± 0.0005 |
| `synthetic_paysim` | temporal | native | 0.00138 ± 0.00055 | 0.00032 ± 0.00007 | 0.0153 ± 0.0096 | 0.0024 ± 0.0007 | 0.0123 ± 0.0086 | 0.0003 ± 0.0001 | 0.0001 ± 0.0001 | 0.0005 ± 0.0003 | 0.0004 ± 0.0003 | 0.0004 ± 0.0004 | 0.0023 ± 0.0020 |
| `synthetic_paysim` | temporal | common | 0.06602 ± 0.00190 | 0.00114 ± 0.00000 | 0.2107 ± 0.0100 | 0.0071 ± 0.0001 | 0.1298 ± 0.0106 | 0.0004 ± 0.0001 | 0.0002 ± 0.0001 | 0.0045 ± 0.0000 | 0.0005 ± 0.0001 | 0.0003 ± 0.0000 | 0.0001 ± 0.0000 |
| `synthetic_paysim` | random | native | 0.00139 ± 0.00025 | 0.00044 ± 0.00002 | 0.0179 ± 0.0056 | 0.0023 ± 0.0002 | 0.0148 ± 0.0055 | 0.0002 ± 0.0001 | 0.0001 ± 0.0001 | 0.0017 ± 0.0003 | 0.0008 ± 0.0004 | 0.0009 ± 0.0004 | 0.0049 ± 0.0022 |
| `synthetic_paysim` | random | common | 0.05232 ± 0.00307 | 0.00125 ± 0.00001 | 0.1714 ± 0.0133 | 0.0074 ± 0.0002 | 0.1056 ± 0.0105 | 0.0001 ± 0.0001 | 0.0003 ± 0.0001 | 0.0025 ± 0.0001 | 0.0006 ± 0.0001 | 0.0005 ± 0.0001 | 0.0005 ± 0.0006 |

## Performance under temporal shift

Native features. 'Random' is the stratified random split the main pipeline uses; 'temporal' trains on the past and tests on the future; 'grouped' also keeps test entities out of training. Early and late are the two halves of the temporal test window.

| Dataset | Nature | Random PR-AUC | Temporal PR-AUC | Grouped PR-AUC | Random - temporal | Test early | Test late |
|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | REAL (anonymized) | 0.723 | 0.768 | - | -0.045 | 0.832 | 0.642 |
| `baf_base` | SYNTHETIC (from real) | 0.165 | 0.188 | - | -0.024 | 0.174 | 0.208 |
| `handbook_sim` | SYNTHETIC | 0.748 | 0.762 | 0.711 | -0.014 | 0.771 | 0.754 |
| `synthetic_paysim` | SYNTHETIC | 0.791 | 0.844 | - | -0.053 | 0.779 | 0.904 |

Splits not run: `synthetic_paysim` temporal_grouped (too few frauds in ['val', 'cal', 'test']).

## Do the trust conclusions survive?

Each conclusion is one the project drew from its own synthetic data. It is re-tested here on every dataset with the same code. Verdicts come from 95% bootstrap intervals on the test set: **holds**, **contradicted** (the interval excludes the claim) or **inconclusive** (the test set cannot tell). C1 and C2 compare different test sets (the random split tests on all periods, the grouped split only on held-out entities), so they measure how much the evaluation design changes the headline number, not a paired difference.

C7 is decided differently: from the spread of test PR-AUC over the 3 seeds (temporal split, native features), with a chi-square 95% interval for the standard deviation (normal model, 2 degrees of freedom). The seeds change only the model's random state and every seed is scored on the same test set, so the spread is training randomness alone, without test-set sampling noise. With 3 seeds the interval runs from 0.52 to 6.28 times the sample sd, so C7 holds only when the whole interval is below 0.02, is contradicted only when all of it is above, and is otherwise inconclusive (the seeds cannot tell). The statistics audit asks for at least 5 seeds (`docs/statistical_reliability_audit.md`, P5); with 5 the interval would run from 0.60 to 2.87 times the sample sd.

| Conclusion | `ulb_creditcard` (REAL (anonymized)) | `baf_base` (SYNTHETIC (from real)) | `handbook_sim` (SYNTHETIC) | `synthetic_paysim` (SYNTHETIC) |
|---|---|---|---|---|
| C1 random split overstates PR-AUC vs temporal | **inconclusive**: random 0.723 [0.620, 0.807], temporal 0.755 [0.656, 0.845] | **inconclusive**: random 0.161 [0.148, 0.175], temporal 0.185 [0.175, 0.201] | **inconclusive**: random 0.747 [0.731, 0.761], temporal 0.762 [0.747, 0.776] | **inconclusive**: random 0.770 [0.645, 0.863], temporal 0.899 [0.832, 0.955] |
| C2 entity-grouped split lowers PR-AUC vs temporal | **n/a**: no entities, or too few test frauds | **n/a**: no entities, or too few test frauds | **holds**: grouped 0.707 [0.673, 0.746] | **n/a**: no entities, or too few test frauds |
| C3 isotonic calibration on a held-out split improves Brier | **holds**: Brier 0.00160 -> 0.00052, delta CI [-0.0011, -0.0009] | **holds**: Brier 0.10762 -> 0.01247, delta CI [-0.0956, -0.0941] | **holds**: Brier 0.03969 -> 0.00303, delta CI [-0.0372, -0.0368] | **holds**: Brier 0.00138 -> 0.00032, delta CI [-0.0007, -0.0003] |
| C4 ECE and Brier agree on whether calibration helped | **holds**: ECE 0.0143 -> 0.0003 | **holds**: ECE 0.2218 -> 0.0023 | **holds**: ECE 0.1730 -> 0.0003 | **holds**: ECE 0.0123 -> 0.0003 |
| C5 a cost-tuned threshold beats 0.5 on test cost | **inconclusive**: cost 222 -> 228, delta CI [-29.0750, +73.0000] | **holds**: cost 37467 -> 23141, delta CI [-14997.4250, -13417.9500] | **holds**: cost 11644 -> 8814, delta CI [-3229.0250, -2745.8500] | **inconclusive**: cost 144 -> 134, delta CI [-31.0250, +50.0750] |
| C6 abstaining on the 5% least certain lowers the error rate | **holds**: risk 0.0007 -> 0.0004, delta CI [-0.0006, -0.0003] | **holds**: risk 0.0279 -> 0.0172, delta CI [-0.0080, -0.0073] | **holds**: risk 0.0056 -> 0.0035, delta CI [-0.0028, -0.0025] | **holds**: risk 0.0005 -> 0.0004, delta CI [-0.0003, -0.0001] |
| C7 PR-AUC is stable across seeds (sd < 0.02) | **inconclusive**: sd 0.0213 over 3 seeds, 95% CI [0.0111, 0.1337] | **holds**: sd 0.0031 over 3 seeds, 95% CI [0.0016, 0.0197] | **holds**: sd 0.0009 over 3 seeds, 95% CI [0.0005, 0.0055] | **contradicted**: sd 0.0514 over 3 seeds, 95% CI [0.0268, 0.3233] |
| C8 no decay inside the test window (late - early PR-AUC) | **inconclusive**: early 0.832, late 0.642, delta CI [-0.4274, +0.0317] | **holds**: early 0.174, late 0.208, delta CI [+0.0078, +0.0586] | **holds**: early 0.771, late 0.754, delta CI [-0.0467, +0.0122] | **inconclusive**: early 0.779, late 0.904, delta CI [-0.0921, +0.1891] |

## Answer to the central question

- **Performance does not transfer as a number.** With one fixed model configuration and a forward-in-time split, test PR-AUC ranges from 0.188 (`baf_base`, SYNTHETIC (from real)) to 0.844 (`synthetic_paysim`, SYNTHETIC). A single dataset's PR-AUC says more about its generator than about the method.
- **random split overstates PR-AUC vs temporal**: inconclusive on 4. On real data: inconclusive.
- **entity-grouped split lowers PR-AUC vs temporal**: n/a on 3, holds on 1. On real data: n/a.
- **isotonic calibration on a held-out split improves Brier**: holds on 4. On real data: holds.
- **ECE and Brier agree on whether calibration helped**: holds on 4. On real data: holds.
- **a cost-tuned threshold beats 0.5 on test cost**: inconclusive on 2, holds on 2. On real data: inconclusive.
- **abstaining on the 5% least certain lowers the error rate**: holds on 4. On real data: holds.
- **PR-AUC is stable across seeds (sd < 0.02)**: holds on 2, contradicted on 1, inconclusive on 1. On real data: inconclusive.
- **no decay inside the test window (late - early PR-AUC)**: inconclusive on 2, holds on 2. On real data: inconclusive.
- Conclusions that hold only on the synthetic generators are properties of those generators until a real dataset reproduces them.
