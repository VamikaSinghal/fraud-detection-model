# Fraud Detection Model

[![ci](https://github.com/VamikaSinghal/fraud-detection-model/actions/workflows/ci.yml/badge.svg)](https://github.com/VamikaSinghal/fraud-detection-model/actions/workflows/ci.yml)

Fraud detection on the PaySim mobile-money dataset, built the way a model that affects real customers
should be built: a strong classifier, and then the work that asks whether it can be trusted.

Full design in [SPEC.md](SPEC.md). Generated model card in [MODEL_CARD.md](MODEL_CARD.md).

## What is in it

**Base pipeline.** Feature engineering from balance arithmetic, four classifiers compared on identical
stratified splits (Logistic Regression, Random Forest, HistGradientBoosting, XGBoost), a decision threshold
chosen by business cost rather than defaulting to 0.5, and a CLI that scores new transactions.

**Trustworthy-ML layer.** Each question below has a module, a report with numbers, and tests.

| Question | What the code does | Report |
|---|---|---|
| Can a fraudster evade it? | Five evasion attacks (partial drain, consistent books, small amounts, split transfers, combined). Measures recall under each, then retrains on attacked frauds and measures again. | `reports/robustness.md` |
| Is the score a probability? When should it defer to a human? | Isotonic calibration, ECE and Brier before/after, a cost-derived threshold, and an abstain band that routes uncertain cases to review within a review budget. | `reports/calibration.md` |
| Does it survive time? | Time-based split instead of random, population stability index per feature, day-by-day alert rate and recall through the held-out period. | `reports/drift.md` |
| Why this transaction? | SHAP global summaries and per-transaction reasons in log-odds, with a model-agnostic fallback. | `fraud-explain` |
| Can an LLM write the case note safely? | Claude writes an analyst note via structured output from the facts the model produced. A faithfulness check rejects any note that cites a number or a signal not in the evidence, or overrides the decision. | `fraud-narrate` |
| Is it documented honestly? | A model card generated from the artifacts, with sections that say "not run" rather than disappearing. | `MODEL_CARD.md` |
| Can it be served? | FastAPI with pydantic validation, three-way decisions, optional reasons, batch endpoint. | `fraud_detection/api.py` |

## Quick start

```bash
make setup                                   # uv venv (Python 3.11) + all extras
make data                                    # needs ~/.kaggle/kaggle.json; downloads PaySim
make splits && make train && make evaluate   # base pipeline -> reports/results.md
make trust                                   # attack, calibrate, drift, explain, model card
make narrate INPUT=some.csv                  # template case notes; add LLM=1 with ANTHROPIC_API_KEY set
make serve                                   # http://localhost:8000/docs
make test
```

No Kaggle account yet? `make synth` writes a 300k-row PaySim-shaped synthetic CSV; then
`make splits INPUT=data/raw/synthetic.csv` and continue from `make train`.

XGBoost needs the OpenMP runtime on macOS (`brew install libomp`); without it the other three models still run.

## What the synthetic smoke run shows

These numbers are from the synthetic data and exist to show the shape of the results, not to claim performance.
Real PaySim numbers land in the reports once `make data` has been run.

- **Accuracy is a lie here.** Every model scores 99.6%+ accuracy. Logistic Regression's PR-AUC is 0.11.
- **The model is evadable.** Combining two cheap tricks (leave some balance behind, keep the destination's
  books consistent) drops the booster's recall from 0.84 to 0.21. Adversarial training lifts it back to 0.59,
  at the price of about 50% more false positives.
- **Deferring helps.** Sending 0.15% of traffic to a human reviewer cuts the cost of automatic mistakes by a third.
- **Time-based evaluation holds.** PR-AUC on the temporal split matches the random split, and no feature
  drifts, which is what you expect from a stationary simulator and what you should verify on real data.

## Layout

```
src/fraud_detection/
  config.py        paths, seed, split ratios, cost weights
  data.py          load raw CSV, drop leakage column, stratified splits -> parquet
  features.py      balance-error, ratio, time and merchant features (pure functions)
  train.py         fit all models, rank by validation PR-AUC, save joblib bundles
  evaluate.py      cost-tuned thresholds, test metrics, figures, results table
  predict.py       score a CSV (probability, calibrated probability, legit/review/fraud)
  synth.py         PaySim-shaped synthetic data for running without Kaggle
  adversarial.py   evasion attacks, robustness report, adversarial training
  calibration.py   isotonic calibration, ECE/Brier, cost threshold, human-review band
  drift.py         temporal split, PSI, daily monitoring
  explain.py       SHAP global figures and per-transaction reasons
  narrate.py       LLM/template case notes with a faithfulness check
  model_card.py    MODEL_CARD.md generator
  api.py           FastAPI scoring service
notebooks/         01_eda, 02_features, 03_modeling
tests/             17 tests: features, splits, end-to-end pipeline, every trust module, the API
reports/           markdown reports; figures/ is generated and git-ignored
```

## Resume summary

Built an end-to-end fraud-detection system in Python (pandas, scikit-learn, XGBoost, SHAP, FastAPI) on 6M
PaySim transactions with 0.13% fraud. Beyond the classifier: an evasion-attack suite with adversarial
training, isotonic calibration with a cost-optimal human-review abstain band, time-based drift monitoring,
SHAP explanations, LLM-written case notes gated by an automated faithfulness check, and a generated model card.
