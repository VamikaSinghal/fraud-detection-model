# Fraud Detection Model — Project Spec

Binary classification of fraudulent financial transactions with classical machine learning in Python.
Modelled on the "Fraud Detection Using Machine Learning" project by Data Science with Onur (YouTube)
and the credit-card fraud post by Mariia | ML (Instagram).

## 1. Goal

Build an end-to-end, reproducible pipeline that takes raw transaction data, engineers features,
trains and compares several classifiers, tunes the decision threshold for the business cost of fraud,
and exposes a saved model that can score new transactions.

The deliverable is a portfolio-grade repository: clean code in `src/`, narrative notebooks, a results
table, and a README that explains the decisions.

## 2. Dataset

**Primary: PaySim synthetic mobile-money transactions** (Kaggle `ealaxi/paysim1`, file `PS_20174392719_1491204439457_log.csv`).

| Property | Value |
|---|---|
| Rows | ~6.36 million |
| Fraud rate | ~0.13% (8,213 fraud rows) |
| Size on disk | ~470 MB CSV |
| Licence | CC BY-SA 4.0 |

Columns: `step` (hour index), `type` (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER), `amount`,
`nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`,
`isFraud` (target), `isFlaggedFraud` (rule-based flag from the simulator, dropped as leakage).

Why PaySim: it matches the chart in the reference video (fraud only occurs in TRANSFER and CASH_OUT),
the features are human-readable so feature engineering is teachable, and the class imbalance is realistic.

**Alternative (smaller, faster): ULB credit-card dataset** (Kaggle `mlg-ulb/creditcardfraud`,
284,807 rows, 0.17% fraud, 28 PCA features + Time + Amount). Same pipeline applies; swap the loader.

Data is never committed. `make data` downloads it with the Kaggle CLI into `data/raw/`.

## 3. Scope

In scope:
- Exploratory data analysis with saved figures (fraud rate by type, amount distributions, balance errors).
- Feature engineering: balance deltas and error terms, amount ratios, type one-hot, hour-of-day from `step`,
  merchant-destination flag, log amount. No customer-ID features (they leak and don't generalise).
- Stratified train/validation/test split (70/15/15) with a fixed seed.
- Three models compared on identical splits: Logistic Regression (baseline), Random Forest, XGBoost.
- Imbalance handling via class weights / `scale_pos_weight`. SMOTE is an optional experiment, not the default.
- Threshold optimisation on the validation set against a cost function (false negative cost >> false positive cost).
- Evaluation on the untouched test set: precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix.
- Feature importance (gain + permutation) for the winning model.
- Model persisted with joblib; a `predict.py` CLI scores a CSV of new transactions.

Out of scope for v1:
- Deployment (API, Docker). Listed as a stretch goal.
- Deep learning / LLMs. The reference thumbnail mentions "build your own large language model" and
  "embeddings, tokenization, NLP", but the actual project is tabular classification. Those skills are not
  part of this spec. See stretch goals for an honest NLP add-on.

## 4. Pipeline

```
data/raw/*.csv
   └─ src/fraud_detection/data.py        load, type-cast, drop leakage, split
        └─ features.py                   engineer features, fit/transform preprocessor
             └─ train.py                 train LR / RF / XGB, log metrics, save best model
                  └─ evaluate.py         threshold tuning, test metrics, figures, results table
                       └─ predict.py     load model, score new CSV
```

Each stage is a pure function with a CLI entry point so the whole thing runs as `make all`.

## 5. Models and settings

| Model | Library | Imbalance handling | Notes |
|---|---|---|---|
| Logistic Regression | scikit-learn | `class_weight="balanced"` | baseline, needs scaling |
| Random Forest | scikit-learn | `class_weight="balanced_subsample"` | 200 trees, max_depth tuned |
| XGBoost | xgboost | `scale_pos_weight = neg/pos` | expected winner, early stopping on validation PR-AUC |

Hyperparameters tuned with a small randomised search (budget: ~20 configs) on the validation split only.

## 6. Metrics and success criteria

Accuracy is reported but not used for decisions: predicting "never fraud" already scores 99.87%.

Primary metric: **PR-AUC** (average precision). Secondary: recall at the tuned threshold, F1, ROC-AUC.

Targets on the held-out test set for the best model:

| Metric | Target |
|---|---|
| PR-AUC | ≥ 0.80 |
| Recall | ≥ 0.85 |
| Precision at that recall | ≥ 0.80 |
| ROC-AUC | ≥ 0.99 |

Status (synthetic data, audit 2026-11-27): PR-AUC 0.889 and raw-threshold recall 0.914 meet their targets; precision
0.576 and ROC-AUC 0.985 do not. The deployed three-way decision auto-blocks 21% of frauds and routes most of the rest to
review (`docs/independent_audit.md`).

## 7. Tech stack

- Python 3.11 managed with `uv` (system Python is 3.9, too old for current xgboost/sklearn).
- pandas, numpy, scikit-learn, xgboost, imbalanced-learn (optional SMOTE), joblib.
- matplotlib, seaborn for figures. Jupyter for notebooks.
- kaggle CLI for data download. pytest for unit tests. ruff for linting.

## 8. Repository layout

```
fraud-detection-model/
├── README.md            quick start, results table, figures
├── SPEC.md              this file
├── pyproject.toml       deps + ruff config
├── Makefile             data / train / evaluate / test targets
├── .gitignore           data/, models/, venv, notebooks checkpoints
├── data/
│   ├── raw/             downloaded CSVs (ignored)
│   └── processed/       parquet splits (ignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   └── 03_modeling.ipynb
├── src/fraud_detection/
│   ├── __init__.py
│   ├── config.py        paths, seed, split ratios, cost weights
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/              saved .joblib (ignored)
├── reports/
│   ├── figures/         saved PNGs (generated, git-ignored)
│   └── results.md       final metrics table
└── tests/
    ├── test_features.py
    └── test_data.py
```

## 9. Milestones

1. **Setup** — repo, env, data download, EDA notebook with the fraud-rate-by-type chart.
2. **Features** — `features.py` with tests; parquet splits written.
3. **Baseline** — Logistic Regression trained and evaluated; results table started.
4. **Tree models** — Random Forest and XGBoost; randomised search; early stopping.
5. **Threshold + report** — cost-based threshold, test-set evaluation, figures, README results.
6. **Inference** — `predict.py` CLI, saved model, final README.

## 10. Phase 2: trustworthy ML layer (implemented)

The model alone is a standard project. Phase 2 asks the questions an AI-safety reviewer would ask of a
deployed classifier and answers each with code, a report, and a test.

| Question | Module | Output |
|---|---|---|
| Can a fraudster who understands the model evade it? | `adversarial.py` | five evasion attacks, recall under each, adversarial training, `reports/robustness.md` |
| Does the score mean what it says, and does the model know when to defer? | `calibration.py` | isotonic calibration, ECE/Brier, cost-derived threshold, human-review abstain band, `reports/calibration.md` |
| Does it still work next month? | `drift.py` | time-based split, per-feature PSI, day-by-day monitoring, `reports/drift.md` |
| Why did it flag this transaction? | `explain.py` | SHAP global plots and per-row reasons (log-odds), CLI and JSON |
| Can an LLM write the analyst note without inventing evidence? | `narrate.py` | Claude structured output + faithfulness check with template fallback |
| Who bears the errors? | `fairness.py` | per-segment FPR/FNR, disparity vs overall with a 1.25x flag, `reports/fairness.md` |
| Is there a guarantee behind abstaining? | `conformal.py` | class-conditional conformal sets, coverage per class, compared to the isotonic band, `reports/conformal.md` |
| How is it watched without labels? | `monitor.py` | frozen reference; score/feature PSI and alert-rate z-test with ok/warn/alert |
| Are the safety mechanisms themselves tested? | `safety_evals.py` | red-team corpus for the narrative gate, deletion test for explanations, `reports/safety_evals.md` |
| Is it documented honestly? | `model_card.py` | `MODEL_CARD.md` generated from the artifacts above |
| Can it be served safely? | `api.py` | FastAPI: validated input, API-key auth, three-way decision, evasion risk, reasons, request log, `/monitor`; Dockerfile |
| Can someone see it work? | `dashboard.py` | Streamlit demo with presets for fraud, legit and evasion |
| Which features matter? | `ablation.py` | drop-one / only-one PR-AUC per feature family, `reports/ablation.md` |
| Is the input what we think it is? | `schema.py` | validation gate before splitting and scoring |
| Does it know what it doesn't know? | `uncertainty.py` | bootstrap ensemble; disagreement under attack; abstention by disagreement, `reports/uncertainty.md` |
| Weighting or thresholding? How much data? | `experiments.py` | cost-sensitive vs post-hoc threshold; learning curve, `reports/experiments.md` |
| Can thresholds fix the disparity? | `thresholds.py` | global vs FPR cap vs per-segment cost, `reports/threshold_policy.md` |
| Are the hyperparameters defensible? | `tune.py` | seeded random search on validation, every trial reported, `reports/tuning.md` |
| Can a reviewer read it in one sitting? | `report.py` | executive summary computed from artifacts + all reports, `REPORT.md` |
| What was trained, when, on what? | `runlog.py` | append-only JSONL run log with git sha and metrics |
| Has it seen inputs like this before? | `ood.py` | isolation forest + per-feature envelope attached to the model; OOD forces review; shift catalogue, `reports/ood.md` |
| What is the smallest change that flips the decision? | `counterfactual.py` | consistent-books counterfactual search; recourse for false positives, fragility of detected frauds, `reports/counterfactual.md` |
| Does it leak its training data? | `privacy.py` | loss-threshold membership inference per model and class; leaf-size privacy/utility sweep, `reports/privacy.md` |
| May a retrain replace the champion? | `release.py` | gate on feature contract, PR-AUC, recall, attack recall, ECE, disparity; promote/hold with rollback, `reports/release.md` |
| How long until a shift is noticed? | `replay.py` | day-by-day replay with population and evasion shifts; detection lag per signal; review backlog, `reports/replay.md` |
| Does the review queue seal the model's blind spots? | `feedback.py` | selective-labels retraining loop under five labelling policies incl. a targeted audit, `reports/feedback.md` |
| How much of the operating point is policy? | `policy.py` | cost-ratio sweep; analyst-accuracy break-even for the review band, `reports/policy.md` |
| Can the reasons be trusted? | `stability.py` | explanation overlap under input jitter and across models, `reports/stability.md` |
| Do the reports describe this model? | `lineage.py` | model/data fingerprints, stale/missing artifacts, strict mode, `reports/lineage.md` |
| Is the selected model best on every axis? | `scorecard.py` | all saved models ranked on nine trust axes, `reports/scorecard.md` |
| Is the probability equally honest per group? | `fairness.py` (calibration parity) | per-group ECE and over/understatement verdict |
| Who can hurt it and what is left? | `threat_model.py` | `THREAT_MODEL.md` generated from the artifacts |
| How sure are the numbers? | `confidence.py` | bootstrap CIs, seed variance, paired bootstrap used by the release gate, `reports/confidence.md` |
| What does a decision cost? | `bench.py` | API latency percentiles and batch throughput, `reports/bench.md` |
| Can poisoned labels blind it to a pattern? | `poison.py` | label-flip poisoning dose curve, per-pattern vs headline metrics, loss-based sanitisation, `reports/poison.md` |
| What was it trained on? | `datasheet.py` | `DATASHEET.md` computed from the data (Gebru et al.) |
| Can text in the input steer the LLM? | `safety_evals.py` (section 3) | injection payloads in identifier fields: isolation, containment, schema rejection |

Design rules for this layer:
- Every safety behaviour is measured, not asserted: each module writes a markdown report with numbers.
- Nothing in this layer changes the base model's training; hardened and temporal models are saved separately.
- The LLM never decides. It writes prose from facts the model produced, and its prose is checked against those facts.

## 11. Phase 3: multi-dataset benchmark (implemented)

Research question: how much of the performance, and of the trust conclusions, survives when the data-generating
process changes? `fraud-benchmark` runs one fixed model configuration on every available dataset (two simulators, one
real anonymized card dataset, one synthetic-from-real application dataset), with temporal, entity-grouped and random
splits, separate calibration data and frozen test sets, and re-tests eight of the project's conclusions on each. Cross-
dataset experiments train on one dataset and test on another through a common, scale-free feature schema.
Provenance: `docs/dataset_provenance.md`; results: `reports/benchmark_datasets.md`, `reports/benchmark_transfer.md`.

## 11b. Phase 4: unified defense evaluation (implemented)

Research question: which defenses work, which fail, which are redundant, and which only work under unrealistic
assumptions? `fraud-defense` tests thirteen defenses (nine decision-time, four process-layer) on the four benchmark
datasets against progressively stronger threat models (none, non-adaptive, defense-aware, adaptive with limited
budget, adaptive with realistic constraints, the same without knowledge of the defenses, unconstrained adaptive, and a
white-box bound), in a staged design: each defense alone, a 128-run resolution VI fractional factorial for main
effects and two-factor interactions, then confirmation of the selected systems and every leave-one-out ablation on
seeds the selection never saw. Results: `docs/defense_comparison.md`, `docs/defense_ablation_report.md`,
`defenses/results/<run>/`.

## 12. Stretch goals

- Group fairness on a dataset with real customer segments (PaySim has none).
- Real PaySim run and a results write-up once Kaggle credentials are in place.
- NLP add-on (to honour the thumbnail's claim): synthesise short transaction memo strings, tokenise them,
  embed with a small sentence-transformer, and test whether text features add lift. Clearly labelled as an experiment.
