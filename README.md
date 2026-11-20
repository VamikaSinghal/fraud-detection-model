# Fraud Detection Model

End-to-end fraud detection on the PaySim mobile-money dataset: feature engineering, four classifiers
compared on identical splits, cost-based threshold tuning, and a CLI to score new transactions.

Full design in [SPEC.md](SPEC.md).

## Quick start

```bash
make setup                                   # uv venv with Python 3.11 + deps
make data                                    # needs ~/.kaggle/kaggle.json; downloads PaySim to data/raw/
make splits                                  # stratified 70/15/15 parquet splits
make train                                   # all models; add TRAIN_ARGS="--search 10" to tune xgboost
make evaluate                                # threshold tuning, test metrics, figures, results.md
uv run fraud-predict new.csv scored.csv      # score raw PaySim-format rows with the best model
make test
```

No Kaggle account yet? `make synth` writes a 300k-row PaySim-shaped synthetic CSV, then
`make splits INPUT=data/raw/synthetic.csv` and continue from `make train`.

## Models

| Model | Imbalance handling |
|---|---|
| Logistic Regression (baseline) | `class_weight="balanced"`, scaled inputs |
| Random Forest | `class_weight="balanced_subsample"` |
| HistGradientBoosting (scikit-learn) | `class_weight="balanced"`, early stopping |
| XGBoost | `scale_pos_weight`, early stopping on validation PR-AUC |

XGBoost needs the OpenMP runtime on macOS (`brew install libomp`). Without it the pipeline skips
XGBoost and still runs the other three.

The decision threshold is not 0.5. It is chosen on the validation set to minimise
`10 * false_negatives + 1 * false_positives` (weights in `config.py`), then frozen for the test set.

## Results

Real PaySim results go in [reports/results.md](reports/results.md) once `make evaluate` has run on the
Kaggle data. Figures land in `reports/figures/`, which is git-ignored so synthetic runs never get committed;
add the real ones with `git add -f reports/figures/*.png`.

Smoke run on the synthetic data (300k rows, 0.13% fraud), for shape only, not a benchmark:

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| HistGradientBoosting | 0.81 | 0.98 | 0.53 | 0.84 | 0.65 | 0.9988 |
| Random Forest | 0.70 | 0.998 | 0.59 | 0.81 | 0.69 | 0.9990 |
| Logistic Regression | 0.11 | 0.99 | 0.12 | 0.33 | 0.18 | 0.9961 |

The point of that table: every model has 99.6%+ accuracy, and the baseline is still useless.
PR-AUC and recall at the tuned threshold are what matter.

## Layout

```
src/fraud_detection/
  config.py     paths, seed, split ratios, cost weights
  data.py       load raw CSV, drop leakage column, stratified splits -> parquet
  features.py   balance-error, ratio, time and merchant features (pure functions)
  train.py      fit all models, rank by validation PR-AUC, save joblib bundles
  evaluate.py   cost-tuned thresholds, test metrics, PR/ROC/confusion/importance figures
  predict.py    score a CSV with the saved best model
  synth.py      PaySim-shaped synthetic data for running without Kaggle
tests/          unit tests for features and splitting, plus an end-to-end pipeline test
notebooks/      01_eda, 02_features, 03_modeling (to be written against the real data)
reports/        results table and figures
```

## Status

- [x] Spec, layout, config, data loading, feature engineering
- [x] Training, evaluation, threshold tuning, inference CLI, synthetic data
- [x] Tests (6 passing) and lint
- [ ] Run on real PaySim data and fill in results
- [x] EDA, feature and modelling notebooks (run them after `make data` to fill in outputs)
- [ ] Stretch: FastAPI endpoint, SHAP, time-based drift split
