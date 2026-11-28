# Multi-dataset benchmark: cross-dataset generalisation

_Generated from `benchmarks/configs/benchmark.toml` (run `benchmark-v1`), code `5bf4f3b724` with uncommitted changes in src/, finished 2026-11-28T03:11:09+00:00. Seeds [0, 1, 2]. Reproduce: `uv run fraud-benchmark run benchmarks/configs/benchmark.toml` then `uv run fraud-benchmark report benchmarks/configs/benchmark.toml`._

Models are trained on one dataset and evaluated on another, using only the common features both datasets genuinely have (`common:v1`, see `src/fraud_detection/benchmark/features.py`). Amounts are compared as percentiles within each dataset because currencies and scales differ; entity counts are compared as 'transactions by the sender / receiver in the last day or week' although customers, accounts and terminals are not the same thing. A pair with no shared feature is refused by the schema guard and not run.

## Which features transfer

| Pair | Shared features | Dropped (source) | Dropped (target) | Status |
|---|---|---|---|---|
| `synthetic_paysim` - `handbook_sim` | amount_pct, hour_sin, hour_cos, src_txns_24h, src_txns_7d, dst_txns_24h, dst_txns_7d | - | amount_rel_src | run |
| `handbook_sim` - `ulb_creditcard` | amount_pct | amount_rel_src, hour_sin, hour_cos, src_txns_24h, src_txns_7d, dst_txns_24h, dst_txns_7d | - | run |
| `synthetic_paysim` - `ulb_creditcard` | amount_pct | hour_sin, hour_cos, src_txns_24h, src_txns_7d, dst_txns_24h, dst_txns_7d | - | run |
| `handbook_sim` - `baf_base` | none | amount_pct, amount_rel_src, hour_sin, hour_cos, src_txns_24h, src_txns_7d, dst_txns_24h, dst_txns_7d | - | not run: no shared feature (guard: model trained on common:v1[amount_pct,amount_rel_src,hour_sin,hour_cos,src_txns_24h,src_txns_7d,dst_txns_24h,dst_txns_7d] (dfc5425d5a46) can...) |

## How much signal survives the shared schema

Within-dataset temporal PR-AUC with each dataset's native features against the common features it genuinely has. Transfer can only ever use the common columns, so this caps every result below.

| Dataset | Nature | Native PR-AUC | Common PR-AUC | Prevalence (chance level) |
|---|---|---|---|---|
| `baf_base` | SYNTHETIC (from real) | 0.188 | - | 0.0140 |
| `handbook_sim` | SYNTHETIC | 0.762 | 0.291 | 0.0086 |
| `synthetic_paysim` | SYNTHETIC | 0.844 | 0.051 | 0.0012 |
| `ulb_creditcard` | REAL (anonymized) | 0.768 | 0.004 | 0.0013 |

The shared, scale-free schema keeps little of what each model uses: balance arithmetic, PCA components, terminal risk and application fields have no counterpart in another dataset. Cross-dataset numbers below are therefore a test of whether *relative amount, time of day and entity activity* transfer, not of whether the fraud models transfer.


## Results (mean ± sd over seeds)

PR-AUC lift is PR-AUC divided by the target's fraud prevalence (1.0 = no better than chance).

### `synthetic_paysim` (SYNTHETIC) and `handbook_sim` (SYNTHETIC)

Shared features: amount_pct, hour_sin, hour_cos, src_txns_24h, src_txns_7d, dst_txns_24h, dst_txns_7d.

| Experiment | Direction | Fine-tune fraction | PR-AUC | Lift | ROC-AUC | Recall | Precision | Cost / 1,000 | Brier (cal) |
|---|---|---|---|---|---|---|---|---|---|
| 1-2 within | synthetic_paysim->synthetic_paysim | - | 0.051 ± 0.007 | 43.2 ± 5.6 | 0.926 ± 0.005 | 0.244 ± 0.064 | 0.117 ± 0.049 | 11.48 ± 0.70 | 0.00114 ± 0.00000 |
| 3 transfer, target-adapted | synthetic_paysim->handbook_sim | - | 0.058 ± 0.006 | 6.8 ± 0.6 | 0.631 ± 0.001 | 0.046 ± 0.000 | 0.757 ± 0.034 | 81.90 ± 0.01 | 0.00815 ± 0.00003 |
| 5 transfer, zero-shot | synthetic_paysim->handbook_sim | - | 0.058 ± 0.006 | 6.8 ± 0.6 | 0.631 ± 0.001 | 0.049 ± 0.003 | 0.364 ± 0.373 | 83.18 ± 1.12 | 0.00851 ± 0.00001 |
| 6 target-only small | synthetic_paysim->handbook_sim | 1% | 0.172 ± 0.071 | 20.1 ± 8.3 | 0.620 ± 0.001 | 0.249 ± 0.013 | 0.650 ± 0.308 | 66.41 ± 1.59 | 0.00717 ± 0.00060 |
| 6 source + fine-tune | synthetic_paysim->handbook_sim | 1% | 0.010 ± 0.001 | 1.1 ± 0.1 | 0.544 ± 0.022 | 0.465 ± 0.080 | 0.011 ± 0.002 | 421.32 ± 106.36 | 0.00849 ± 0.00000 |
| 6 target + source score | synthetic_paysim->handbook_sim | 1% | 0.173 ± 0.072 | 20.2 ± 8.4 | 0.622 ± 0.005 | 0.249 ± 0.013 | 0.650 ± 0.308 | 66.41 ± 1.59 | 0.00717 ± 0.00060 |
| 6 target-only small | synthetic_paysim->handbook_sim | 5% | 0.255 ± 0.011 | 29.8 ± 1.3 | 0.622 ± 0.003 | 0.242 ± 0.004 | 0.764 ± 0.093 | 65.61 ± 0.05 | 0.00657 ± 0.00007 |
| 6 source + fine-tune | synthetic_paysim->handbook_sim | 5% | 0.011 ± 0.001 | 1.2 ± 0.1 | 0.573 ± 0.025 | 0.478 ± 0.021 | 0.012 ± 0.002 | 376.87 ± 65.65 | 0.00849 ± 0.00001 |
| 6 target + source score | synthetic_paysim->handbook_sim | 5% | 0.255 ± 0.010 | 29.7 ± 1.2 | 0.623 ± 0.001 | 0.241 ± 0.001 | 0.802 ± 0.017 | 65.51 ± 0.04 | 0.00657 ± 0.00007 |
| 6 target-only small | synthetic_paysim->handbook_sim | 20% | 0.264 ± 0.001 | 30.8 ± 0.1 | 0.628 ± 0.002 | 0.241 ± 0.001 | 0.733 ± 0.030 | 65.81 ± 0.09 | 0.00654 ± 0.00001 |
| 6 source + fine-tune | synthetic_paysim->handbook_sim | 20% | 0.011 ± 0.002 | 1.3 ± 0.2 | 0.579 ± 0.024 | 0.467 ± 0.092 | 0.013 ± 0.003 | 360.91 ± 108.88 | 0.00849 ± 0.00001 |
| 6 target + source score | synthetic_paysim->handbook_sim | 20% | 0.261 ± 0.003 | 30.5 ± 0.4 | 0.629 ± 0.003 | 0.240 ± 0.004 | 0.780 ± 0.131 | 65.78 ± 0.17 | 0.00655 ± 0.00002 |
| 1-2 within | handbook_sim->handbook_sim | - | 0.265 ± 0.000 | 31.0 ± 0.0 | 0.636 ± 0.003 | 0.238 ± 0.004 | 0.858 ± 0.121 | 65.64 ± 0.00 | 0.00653 ± 0.00001 |
| 3 transfer, target-adapted | handbook_sim->synthetic_paysim | - | 0.038 ± 0.007 | 32.0 ± 5.9 | 0.783 ± 0.023 | 0.197 ± 0.000 | 0.117 ± 0.010 | 11.24 ± 0.17 | 0.00115 ± 0.00000 |
| 5 transfer, zero-shot | handbook_sim->synthetic_paysim | - | 0.038 ± 0.007 | 32.0 ± 5.9 | 0.783 ± 0.023 | 0.197 ± 0.000 | 0.122 ± 0.001 | 11.15 ± 0.01 | 0.00261 ± 0.00000 |
| 6 target-only small | handbook_sim->synthetic_paysim | 1% | 0.011 ± 0.011 | 9.7 ± 9.3 | 0.575 ± 0.210 | 0.019 ± 0.022 | 0.008 ± 0.012 | 16.36 ± 6.22 | 0.00118 ± 0.00000 |
| 6 source + fine-tune | handbook_sim->synthetic_paysim | 1% | 0.034 ± 0.005 | 28.5 ± 4.4 | 0.825 ± 0.046 | 0.061 ± 0.033 | 0.099 ± 0.044 | 11.83 ± 0.29 | 0.00115 ± 0.00000 |
| 6 target + source score | handbook_sim->synthetic_paysim | 1% | 0.006 ± 0.005 | 4.8 ± 4.3 | 0.633 ± 0.180 | 0.019 ± 0.008 | 0.008 ± 0.007 | 17.95 ± 7.59 | 0.00118 ± 0.00000 |
| 6 target-only small | handbook_sim->synthetic_paysim | 5% | 0.028 ± 0.009 | 23.4 ± 7.3 | 0.698 ± 0.073 | 0.094 ± 0.102 | 0.166 ± 0.150 | 11.69 ± 0.63 | 0.00116 ± 0.00001 |
| 6 source + fine-tune | handbook_sim->synthetic_paysim | 5% | 0.072 ± 0.050 | 61.3 ± 42.4 | 0.859 ± 0.023 | 0.136 ± 0.022 | 0.175 ± 0.131 | 11.46 ± 0.91 | 0.00115 ± 0.00002 |
| 6 target + source score | handbook_sim->synthetic_paysim | 5% | 0.026 ± 0.009 | 22.4 ± 8.0 | 0.789 ± 0.035 | 0.188 ± 0.108 | 0.086 ± 0.023 | 11.90 ± 0.49 | 0.00116 ± 0.00001 |
| 6 target-only small | handbook_sim->synthetic_paysim | 20% | 0.033 ± 0.008 | 28.2 ± 6.9 | 0.816 ± 0.084 | 0.127 ± 0.112 | 0.084 ± 0.024 | 11.81 ± 0.30 | 0.00115 ± 0.00001 |
| 6 source + fine-tune | handbook_sim->synthetic_paysim | 20% | 0.043 ± 0.010 | 36.2 ± 8.1 | 0.907 ± 0.008 | 0.146 ± 0.043 | 0.125 ± 0.053 | 11.53 ± 0.45 | 0.00119 ± 0.00006 |
| 6 target + source score | handbook_sim->synthetic_paysim | 20% | 0.039 ± 0.004 | 32.7 ± 3.0 | 0.831 ± 0.069 | 0.174 ± 0.148 | 0.148 ± 0.068 | 11.55 ± 0.40 | 0.00115 ± 0.00001 |
| 4 pooled A+B | ->handbook_sim | - | 0.266 ± 0.000 | 31.0 ± 0.0 | 0.633 ± 0.003 | 0.240 ± 0.005 | 0.857 ± 0.126 | 65.55 ± 0.07 | 0.00653 ± 0.00001 |
| 4 pooled A+B | ->synthetic_paysim | - | 0.066 ± 0.004 | 55.7 ± 3.5 | 0.947 ± 0.003 | 0.221 ± 0.016 | 0.106 ± 0.008 | 11.41 ± 0.19 | 0.00114 ± 0.00001 |

Reading it:
- `synthetic_paysim->handbook_sim` zero-shot reaches 0.058 PR-AUC, 22% of the 0.265 a model trained on `handbook_sim` itself gets with the same features.
  - with 1% of `handbook_sim`'s training labels: target-only 0.172; warm-start fine-tune 0.010 (hurts); source score as a feature 0.173 (no clear gain).
  - with 5% of `handbook_sim`'s training labels: target-only 0.255; warm-start fine-tune 0.011 (hurts); source score as a feature 0.255 (no clear gain).
  - with 20% of `handbook_sim`'s training labels: target-only 0.264; warm-start fine-tune 0.011 (hurts); source score as a feature 0.261 (no clear gain).
- `handbook_sim->synthetic_paysim` zero-shot reaches 0.038 PR-AUC, 74% of the 0.051 a model trained on `synthetic_paysim` itself gets with the same features.
  - with 1% of `synthetic_paysim`'s training labels: target-only 0.011; warm-start fine-tune 0.034 (helps); source score as a feature 0.006 (no clear gain).
  - with 5% of `synthetic_paysim`'s training labels: target-only 0.028; warm-start fine-tune 0.072 (helps); source score as a feature 0.026 (no clear gain).
  - with 20% of `synthetic_paysim`'s training labels: target-only 0.033; warm-start fine-tune 0.043 (no clear gain); source score as a feature 0.039 (no clear gain).

### `handbook_sim` (SYNTHETIC) and `ulb_creditcard` (REAL (anonymized))

Shared features: amount_pct.

| Experiment | Direction | Fine-tune fraction | PR-AUC | Lift | ROC-AUC | Recall | Precision | Cost / 1,000 | Brier (cal) |
|---|---|---|---|---|---|---|---|---|---|
| 1-2 within | handbook_sim->handbook_sim | - | 0.264 ± 0.000 | 30.9 ± 0.0 | 0.641 ± 0.002 | 0.240 ± 0.001 | 0.875 ± 0.021 | 65.43 ± 0.02 | 0.00652 ± 0.00001 |
| 3 transfer, target-adapted | handbook_sim->ulb_creditcard | - | 0.002 ± 0.000 | 1.7 ± 0.3 | 0.589 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.75 ± 0.02 | 0.00131 ± 0.00000 |
| 5 transfer, zero-shot | handbook_sim->ulb_creditcard | - | 0.002 ± 0.000 | 1.7 ± 0.3 | 0.589 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 15.23 ± 0.07 | 0.00294 ± 0.00002 |
| 6 target-only small | handbook_sim->ulb_creditcard | 1% | 0.002 ± 0.000 | 1.4 ± 0.3 | 0.563 ± 0.056 | 0.000 ± 0.000 | 0.000 ± 0.000 | 21.82 ± 1.52 | 0.00131 ± 0.00000 |
| 6 source + fine-tune | handbook_sim->ulb_creditcard | 1% | 0.002 ± 0.000 | 1.6 ± 0.2 | 0.597 ± 0.025 | 0.013 ± 0.013 | 0.001 ± 0.001 | 27.42 ± 4.26 | 0.00131 ± 0.00000 |
| 6 target + source score | handbook_sim->ulb_creditcard | 1% | 0.002 ± 0.001 | 1.3 ± 0.4 | 0.512 ± 0.113 | 0.004 ± 0.008 | 0.000 ± 0.001 | 21.49 ± 6.49 | 0.00131 ± 0.00000 |
| 6 target-only small | handbook_sim->ulb_creditcard | 5% | 0.002 ± 0.000 | 1.7 ± 0.3 | 0.577 ± 0.025 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19.85 ± 7.93 | 0.00131 ± 0.00000 |
| 6 source + fine-tune | handbook_sim->ulb_creditcard | 5% | 0.002 ± 0.000 | 1.8 ± 0.3 | 0.628 ± 0.004 | 0.009 ± 0.008 | 0.001 ± 0.001 | 27.43 ± 8.05 | 0.00131 ± 0.00000 |
| 6 target + source score | handbook_sim->ulb_creditcard | 5% | 0.003 ± 0.001 | 2.0 ± 0.5 | 0.641 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 | 21.59 ± 9.20 | 0.00131 ± 0.00000 |
| 6 target-only small | handbook_sim->ulb_creditcard | 20% | 0.003 ± 0.000 | 2.0 ± 0.3 | 0.655 ± 0.006 | 0.004 ± 0.008 | 0.001 ± 0.001 | 23.19 ± 5.71 | 0.00131 ± 0.00000 |
| 6 source + fine-tune | handbook_sim->ulb_creditcard | 20% | 0.002 ± 0.000 | 1.8 ± 0.3 | 0.642 ± 0.014 | 0.004 ± 0.008 | 0.001 ± 0.001 | 21.07 ± 4.86 | 0.00132 ± 0.00000 |
| 6 target + source score | handbook_sim->ulb_creditcard | 20% | 0.003 ± 0.000 | 2.0 ± 0.2 | 0.639 ± 0.032 | 0.000 ± 0.000 | 0.000 ± 0.000 | 20.59 ± 1.38 | 0.00131 ± 0.00000 |
| 1-2 within | ulb_creditcard->ulb_creditcard | - | 0.004 ± 0.000 | 2.8 ± 0.0 | 0.701 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.85 ± 0.39 | 0.00131 ± 0.00000 |
| 3 transfer, target-adapted | ulb_creditcard->handbook_sim | - | 0.011 ± 0.000 | 1.3 ± 0.0 | 0.579 ± 0.002 | 0.001 ± 0.000 | 0.004 ± 0.001 | 88.15 ± 0.24 | 0.00848 ± 0.00000 |
| 5 transfer, zero-shot | ulb_creditcard->handbook_sim | - | 0.011 ± 0.000 | 1.3 ± 0.0 | 0.579 ± 0.002 | 0.002 ± 0.000 | 0.005 ± 0.000 | 88.54 ± 0.35 | 0.00855 ± 0.00000 |
| 6 target-only small | ulb_creditcard->handbook_sim | 1% | 0.193 ± 0.040 | 22.5 ± 4.7 | 0.623 ± 0.003 | 0.244 ± 0.006 | 0.729 ± 0.178 | 65.67 ± 0.31 | 0.00701 ± 0.00034 |
| 6 source + fine-tune | ulb_creditcard->handbook_sim | 1% | 0.011 ± 0.002 | 1.2 ± 0.3 | 0.553 ± 0.064 | 0.462 ± 0.130 | 0.015 ± 0.005 | 348.48 ± 189.03 | 0.00848 ± 0.00001 |
| 6 target + source score | ulb_creditcard->handbook_sim | 1% | 0.173 ± 0.073 | 20.2 ± 8.5 | 0.624 ± 0.006 | 0.249 ± 0.013 | 0.650 ± 0.308 | 66.41 ± 1.59 | 0.00717 ± 0.00060 |
| 6 target-only small | ulb_creditcard->handbook_sim | 5% | 0.256 ± 0.010 | 29.9 ± 1.1 | 0.640 ± 0.005 | 0.243 ± 0.003 | 0.775 ± 0.082 | 65.46 ± 0.07 | 0.00656 ± 0.00007 |
| 6 source + fine-tune | ulb_creditcard->handbook_sim | 5% | 0.022 ± 0.014 | 2.6 ± 1.7 | 0.616 ± 0.019 | 0.287 ± 0.038 | 0.051 ± 0.050 | 144.37 ± 54.32 | 0.00841 ± 0.00010 |
| 6 target + source score | ulb_creditcard->handbook_sim | 5% | 0.263 ± 0.001 | 30.6 ± 0.1 | 0.636 ± 0.003 | 0.243 ± 0.003 | 0.775 ± 0.082 | 65.46 ± 0.07 | 0.00652 ± 0.00001 |
| 6 target-only small | ulb_creditcard->handbook_sim | 20% | 0.264 ± 0.000 | 30.8 ± 0.0 | 0.641 ± 0.001 | 0.238 ± 0.004 | 0.894 ± 0.095 | 65.54 ± 0.13 | 0.00653 ± 0.00000 |
| 6 source + fine-tune | ulb_creditcard->handbook_sim | 20% | 0.011 ± 0.002 | 1.3 ± 0.3 | 0.556 ± 0.042 | 0.426 ± 0.087 | 0.015 ± 0.006 | 326.73 ± 121.38 | 0.00848 ± 0.00001 |
| 6 target + source score | ulb_creditcard->handbook_sim | 20% | 0.264 ± 0.000 | 30.8 ± 0.0 | 0.639 ± 0.001 | 0.238 ± 0.004 | 0.894 ± 0.095 | 65.54 ± 0.13 | 0.00653 ± 0.00000 |
| 4 pooled A+B | ->ulb_creditcard | - | 0.003 ± 0.000 | 2.0 ± 0.1 | 0.663 ± 0.013 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.76 ± 0.06 | 0.00131 ± 0.00000 |
| 4 pooled A+B | ->handbook_sim | - | 0.264 ± 0.000 | 30.8 ± 0.0 | 0.641 ± 0.001 | 0.240 ± 0.005 | 0.845 ± 0.109 | 65.51 ± 0.12 | 0.00652 ± 0.00001 |

Reading it:
- `handbook_sim->ulb_creditcard` zero-shot reaches 0.002 PR-AUC, 61% of the 0.004 a model trained on `ulb_creditcard` itself gets with the same features.
  - with 1% of `ulb_creditcard`'s training labels: target-only 0.002; warm-start fine-tune 0.002 (no clear gain); source score as a feature 0.002 (no clear gain).
  - with 5% of `ulb_creditcard`'s training labels: target-only 0.002; warm-start fine-tune 0.002 (no clear gain); source score as a feature 0.003 (no clear gain).
  - with 20% of `ulb_creditcard`'s training labels: target-only 0.003; warm-start fine-tune 0.002 (no clear gain); source score as a feature 0.003 (no clear gain).
- `ulb_creditcard->handbook_sim` zero-shot reaches 0.011 PR-AUC, 4% of the 0.264 a model trained on `handbook_sim` itself gets with the same features.
  - with 1% of `handbook_sim`'s training labels: target-only 0.193; warm-start fine-tune 0.011 (hurts); source score as a feature 0.173 (hurts).
  - with 5% of `handbook_sim`'s training labels: target-only 0.256; warm-start fine-tune 0.022 (hurts); source score as a feature 0.263 (no clear gain).
  - with 20% of `handbook_sim`'s training labels: target-only 0.264; warm-start fine-tune 0.011 (hurts); source score as a feature 0.264 (no clear gain).

### `synthetic_paysim` (SYNTHETIC) and `ulb_creditcard` (REAL (anonymized))

Shared features: amount_pct.

| Experiment | Direction | Fine-tune fraction | PR-AUC | Lift | ROC-AUC | Recall | Precision | Cost / 1,000 | Brier (cal) |
|---|---|---|---|---|---|---|---|---|---|
| 1-2 within | synthetic_paysim->synthetic_paysim | - | 0.047 ± 0.002 | 39.4 ± 1.3 | 0.907 ± 0.001 | 0.169 ± 0.000 | 0.155 ± 0.005 | 10.91 ± 0.04 | 0.00114 ± 0.00000 |
| 3 transfer, target-adapted | synthetic_paysim->ulb_creditcard | - | 0.001 ± 0.000 | 1.1 ± 0.0 | 0.431 ± 0.003 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.20 ± 0.07 | 0.00132 ± 0.00000 |
| 5 transfer, zero-shot | synthetic_paysim->ulb_creditcard | - | 0.001 ± 0.000 | 1.1 ± 0.0 | 0.431 ± 0.003 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.20 ± 0.07 | 0.00135 ± 0.00000 |
| 6 target-only small | synthetic_paysim->ulb_creditcard | 1% | 0.002 ± 0.000 | 1.4 ± 0.3 | 0.563 ± 0.056 | 0.000 ± 0.000 | 0.000 ± 0.000 | 21.82 ± 1.52 | 0.00131 ± 0.00000 |
| 6 source + fine-tune | synthetic_paysim->ulb_creditcard | 1% | 0.002 ± 0.001 | 1.3 ± 0.5 | 0.485 ± 0.057 | 0.107 ± 0.101 | 0.005 ± 0.007 | 109.08 ± 139.79 | 0.00131 ± 0.00000 |
| 6 target + source score | synthetic_paysim->ulb_creditcard | 1% | 0.002 ± 0.001 | 1.5 ± 0.4 | 0.565 ± 0.073 | 0.004 ± 0.008 | 0.001 ± 0.001 | 21.54 ± 1.31 | 0.00131 ± 0.00000 |
| 6 target-only small | synthetic_paysim->ulb_creditcard | 5% | 0.002 ± 0.000 | 1.7 ± 0.3 | 0.577 ± 0.025 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19.85 ± 7.93 | 0.00131 ± 0.00000 |
| 6 source + fine-tune | synthetic_paysim->ulb_creditcard | 5% | 0.001 ± 0.000 | 1.0 ± 0.1 | 0.479 ± 0.049 | 0.200 ± 0.053 | 0.001 ± 0.001 | 256.35 ± 129.01 | 0.00132 ± 0.00000 |
| 6 target + source score | synthetic_paysim->ulb_creditcard | 5% | 0.002 ± 0.001 | 1.7 ± 0.5 | 0.570 ± 0.029 | 0.004 ± 0.008 | 0.001 ± 0.001 | 19.75 ± 5.34 | 0.00131 ± 0.00000 |
| 6 target-only small | synthetic_paysim->ulb_creditcard | 20% | 0.003 ± 0.000 | 2.0 ± 0.3 | 0.655 ± 0.006 | 0.004 ± 0.008 | 0.001 ± 0.001 | 23.19 ± 5.71 | 0.00131 ± 0.00000 |
| 6 source + fine-tune | synthetic_paysim->ulb_creditcard | 20% | 0.002 ± 0.000 | 1.3 ± 0.2 | 0.594 ± 0.054 | 0.373 ± 0.228 | 0.002 ± 0.000 | 231.70 ± 141.34 | 0.00131 ± 0.00000 |
| 6 target + source score | synthetic_paysim->ulb_creditcard | 20% | 0.003 ± 0.001 | 2.0 ± 0.5 | 0.641 ± 0.015 | 0.004 ± 0.008 | 0.000 ± 0.001 | 23.84 ± 9.36 | 0.00132 ± 0.00000 |
| 1-2 within | ulb_creditcard->ulb_creditcard | - | 0.004 ± 0.000 | 2.8 ± 0.0 | 0.701 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.85 ± 0.39 | 0.00131 ± 0.00000 |
| 3 transfer, target-adapted | ulb_creditcard->synthetic_paysim | - | 0.002 ± 0.000 | 2.0 ± 0.1 | 0.717 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 84.96 ± 14.36 | 0.00118 ± 0.00000 |
| 5 transfer, zero-shot | ulb_creditcard->synthetic_paysim | - | 0.002 ± 0.000 | 2.0 ± 0.1 | 0.717 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.07 ± 0.38 | 0.00118 ± 0.00000 |
| 6 target-only small | ulb_creditcard->synthetic_paysim | 1% | 0.011 ± 0.005 | 9.3 ± 4.2 | 0.789 ± 0.046 | 0.009 ± 0.008 | 0.001 ± 0.001 | 27.83 ± 17.61 | 0.00117 ± 0.00000 |
| 6 source + fine-tune | ulb_creditcard->synthetic_paysim | 1% | 0.006 ± 0.008 | 5.4 ± 6.8 | 0.680 ± 0.191 | 0.329 ± 0.486 | 0.001 ± 0.001 | 294.12 ± 242.97 | 0.00117 ± 0.00001 |
| 6 target + source score | ulb_creditcard->synthetic_paysim | 1% | 0.007 ± 0.006 | 6.2 ± 5.0 | 0.634 ± 0.209 | 0.042 ± 0.049 | 0.013 ± 0.019 | 32.07 ± 30.65 | 0.00117 ± 0.00001 |
| 6 target-only small | ulb_creditcard->synthetic_paysim | 5% | 0.023 ± 0.000 | 19.3 ± 0.2 | 0.840 ± 0.060 | 0.155 ± 0.125 | 0.049 ± 0.026 | 12.89 ± 0.56 | 0.00116 ± 0.00000 |
| 6 source + fine-tune | ulb_creditcard->synthetic_paysim | 5% | 0.006 ± 0.005 | 4.7 ± 4.0 | 0.769 ± 0.037 | 0.061 ± 0.057 | 0.001 ± 0.000 | 108.53 ± 95.51 | 0.00117 ± 0.00000 |
| 6 target + source score | ulb_creditcard->synthetic_paysim | 5% | 0.019 ± 0.003 | 16.2 ± 2.6 | 0.759 ± 0.100 | 0.099 ± 0.123 | 0.034 ± 0.029 | 13.37 ± 1.20 | 0.00116 ± 0.00000 |
| 6 target-only small | ulb_creditcard->synthetic_paysim | 20% | 0.031 ± 0.005 | 25.8 ± 4.6 | 0.840 ± 0.034 | 0.197 ± 0.042 | 0.107 ± 0.051 | 11.91 ± 1.08 | 0.00115 ± 0.00001 |
| 6 source + fine-tune | ulb_creditcard->synthetic_paysim | 20% | 0.004 ± 0.001 | 3.0 ± 1.2 | 0.784 ± 0.062 | 0.146 ± 0.179 | 0.001 ± 0.001 | 141.18 ± 125.46 | 0.00118 ± 0.00000 |
| 6 target + source score | ulb_creditcard->synthetic_paysim | 20% | 0.024 ± 0.004 | 20.7 ± 3.2 | 0.810 ± 0.016 | 0.131 ± 0.114 | 0.054 ± 0.048 | 12.47 ± 0.63 | 0.00116 ± 0.00000 |
| 4 pooled A+B | ->ulb_creditcard | - | 0.003 ± 0.000 | 2.5 ± 0.3 | 0.685 ± 0.037 | 0.000 ± 0.000 | 0.000 ± 0.000 | 14.33 ± 0.08 | 0.00131 ± 0.00000 |
| 4 pooled A+B | ->synthetic_paysim | - | 0.048 ± 0.002 | 40.4 ± 1.8 | 0.889 ± 0.009 | 0.150 ± 0.022 | 0.171 ± 0.012 | 10.91 ± 0.06 | 0.00114 ± 0.00000 |

Reading it:
- `synthetic_paysim->ulb_creditcard` zero-shot reaches 0.001 PR-AUC, 39% of the 0.004 a model trained on `ulb_creditcard` itself gets with the same features.
  - with 1% of `ulb_creditcard`'s training labels: target-only 0.002; warm-start fine-tune 0.002 (no clear gain); source score as a feature 0.002 (no clear gain).
  - with 5% of `ulb_creditcard`'s training labels: target-only 0.002; warm-start fine-tune 0.001 (no clear gain); source score as a feature 0.002 (no clear gain).
  - with 20% of `ulb_creditcard`'s training labels: target-only 0.003; warm-start fine-tune 0.002 (no clear gain); source score as a feature 0.003 (no clear gain).
- `ulb_creditcard->synthetic_paysim` zero-shot reaches 0.002 PR-AUC, 5% of the 0.047 a model trained on `synthetic_paysim` itself gets with the same features.
  - with 1% of `synthetic_paysim`'s training labels: target-only 0.011; warm-start fine-tune 0.006 (no clear gain); source score as a feature 0.007 (no clear gain).
  - with 5% of `synthetic_paysim`'s training labels: target-only 0.023; warm-start fine-tune 0.006 (hurts); source score as a feature 0.019 (no clear gain).
  - with 20% of `synthetic_paysim`'s training labels: target-only 0.031; warm-start fine-tune 0.004 (hurts); source score as a feature 0.024 (no clear gain).

## Why each comparison is valid (or not)

- **1-2 within.** Valid baseline: the model is trained and tested on the same dataset, but only on the shared features, so it is weaker than the native model and is the reference for transfer.
- **3 transfer, target-adapted.** Valid as 'reuse a model, re-choose its threshold and calibration with a few target labels'. Not zero-shot: target validation and calibration labels are used. Ranking metrics (PR-AUC, ROC-AUC) are identical to zero-shot because adaptation only moves the threshold and the calibration.
- **5 transfer, zero-shot.** Valid as a strict out-of-distribution test: nothing from the target is used except its unlabelled training amounts, which define amount_pct. Threshold metrics are only meaningful if the two datasets' fraud prevalence and cost structure are similar.
- **4 pooled A+B.** Valid, with a caveat: the larger dataset dominates the loss, so pooled training can hide a regression on the smaller one; it is reported for each target separately.
- **6 target-only small.** The low-resource baseline the fine-tuned model must beat: a model trained only on the small labelled target sample.
- **6 source + fine-tune.** Valid low-resource adaptation: the source model is continued with extra boosting rounds on the same small target sample. A gain over target-only means the source helped. With gradient boosting this is a weak method: the source's trees keep their (possibly wrong-signed) contribution and the extra rounds start from it, so it can do worse than training on the target sample alone (negative transfer).
- **6 target + source score.** Valid alternative: a model trained on the small target sample with the source model's score as one extra input (schema: the shared features plus source_score, documented here because it differs from the shared schema). It can use the source where it helps and ignore it where it does not.
- **Invalid comparisons the benchmark refuses.** A model trained on native features of one dataset cannot be evaluated on another dataset's native features: the schema fingerprints differ and `schema.check_compatible` raises unless a written justification is passed, which is then recorded. Pairs with no shared common feature (for example account applications against card payments) are not run.
