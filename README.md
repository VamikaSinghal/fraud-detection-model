# Fraud Detection Model

End-to-end fraud detection on the PaySim mobile-money dataset: feature engineering, three classifiers
(Logistic Regression, Random Forest, XGBoost), cost-based threshold tuning, and a CLI to score new transactions.

Full design in [SPEC.md](SPEC.md).

## Quick start

```bash
make setup          # uv venv with Python 3.11 + deps
make data           # needs ~/.kaggle/kaggle.json; downloads PaySim to data/raw/
uv run python -m fraud_detection.data   # write train/val/test parquet
make train
make evaluate
make test
```

## Results

See [reports/results.md](reports/results.md). Figures land in `reports/figures/`.

## Layout

```
src/fraud_detection/   data.py → features.py → train.py → evaluate.py → predict.py
notebooks/             01_eda, 02_features, 03_modeling
tests/                 unit tests for features and splitting
reports/               results table and figures
```

## Status

- [x] Spec, repo layout, config, data loading, feature engineering, tests
- [ ] Training (`train.py`)
- [ ] Evaluation and threshold tuning (`evaluate.py`)
- [ ] Inference CLI (`predict.py`)
- [ ] Notebooks and figures
