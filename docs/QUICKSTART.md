# Quickstart: five minutes on synthetic data

From a fresh clone to a trained model, its test metrics, a calibrated three-way decision, a scored file and a
running API, with the output you should see at each step. Everything runs on data generated on your machine: a
300,000-row synthetic, PaySim-shaped dataset (`fraud_detection.synth`, 0.13% fraud). No Kaggle account, no API
key, no download beyond the Python packages.

**What the numbers mean.** They describe this synthetic generator, not real fraud; the test split has 58 frauds,
so one fraud moves recall by 1.7 points. The generator writes fraud with a bookkeeping pattern that a one-line rule
already finds (`docs/data_realism_audit.md`), and the decision the system takes auto-blocks far fewer frauds than
the model-level recall suggests (step 5). Read the numbers as "the pipeline works and is reproducible", not as
"this catches 91% of fraud".

Every command and output below was run from a clean copy of the repository (the sprint branch at `1431b4c` plus
this guide; `scripts/sprint/a20-portfolio/quickstart.steps`); the sprint commits merged since change no output shown
here, and the README's full quick start gave the same test metrics at `c598b08`. The check ran the command each `make` target runs, in
a shared virtualenv instead of `uv`; `make` and `uv` themselves were not run. The data and all seeds are fixed, so
on the same library versions, and where xgboost cannot load (REP-01), your numbers should match to the last digit;
with other versions of scikit-learn or numpy they may not (`docs/reproducibility_audit.md`). Lines marked `...` are shortened. The eight steps took 2.5
minutes of wall time, 112 seconds of it in `make tune`.

## 0. Install (about a minute with a warm cache)

```bash
make setup          # uv venv --python 3.11 && uv pip install -e ".[dev,serve,llm]"
```

Without uv, a Python 3.11 virtualenv with `pip install -e ".[dev,serve]"` should work (the package builds with
hatchling), but that path was not exercised by this check. XGBoost needs the OpenMP runtime on
macOS (`brew install libomp`); without it the pipeline compares the other three models and says
`xgboost unavailable`, which is how the outputs below were made. Once xgboost loads, `make train` adds it as a
candidate: in the reproducibility audit's runs (one Mac with a stand-in OpenMP runtime; Linux not run) it won
validation, became `models/best.joblib` and changed the headline numbers (test PR-AUC 0.8842 instead of 0.8887;
`docs/reproducibility_audit.md`, REP-01).

## 1. Generate the data (seconds)

```bash
make synth
```

```
wrote 300,000 rows (0.1300% fraud) to .../data/raw/synthetic.csv
```

The file is byte-identical on every run (seed 42).

## 2. Validate and split (seconds)

```bash
make splits INPUT=data/raw/synthetic.csv
```

```
train: 210,000 rows, fraud rate 0.1300%
val: 45,000 rows, fraud rate 0.1311%
test: 45,000 rows, fraud rate 0.1289%
```

This checks the schema, adds each account's history from strictly earlier transactions, and writes
`data/processed/{train,val,test}.parquet`.

## 3. Tune, train and evaluate (about two and a half minutes)

Tune first: `fraud-train` applies `models/tuned_params.json` only if it already exists.

```bash
make tune
make train
make evaluate
```

`make tune` runs 12 random-search trials of HistGradientBoosting on the validation split and ends with

```
searching hist_gradient_boosting (12 trials)
  default: 0.8126
  trial  1: 0.8405  {...}
  ...
  trial  7: 0.8859  {'learning_rate': 0.05, 'max_leaf_nodes': 15, 'min_samples_leaf': 10, 'l2_regularization': 0.1, 'max_iter': 1000}
  ...
  trial 12: 0.7500  {...}
wrote reports/tuning.md; tuned params for ['hist_gradient_boosting'] saved to models/tuned_params.json (fraud-train applies them)
```

`make train` fits logistic regression, random forest and HistGradientBoosting and picks the best by validation
PR-AUC:

```
train 210,000 rows, val 45,000 rows, 28 features, pos_weight 768.2, xgboost unavailable
applied tuned params to hist_gradient_boosting: {'l2_regularization': 0.1, 'learning_rate': 0.05, 'max_iter': 1000, 'max_leaf_nodes': 15, 'min_samples_leaf': 10}
  logistic_regression: val PR-AUC 0.3177, ROC-AUC 0.9916, ...
  random_forest: val PR-AUC 0.7263, ROC-AUC 0.9977, ...
  hist_gradient_boosting: val PR-AUC 0.8859, ROC-AUC 0.9995, ...
best model by val PR-AUC: hist_gradient_boosting
```

`make evaluate` tunes each model's threshold on validation (a missed fraud costs ten false alarms) and scores the
test split once:

```
logistic_regression: thr 0.9986 | test PR-AUC 0.3453 P 0.3023 R 0.4483 F1 0.3611
random_forest: thr 0.5420 | test PR-AUC 0.7451 P 0.6076 R 0.8276 F1 0.7007
hist_gradient_boosting: thr 0.6053 | test PR-AUC 0.8887 P 0.5761 R 0.9138 F1 0.7067
wrote reports/results.md and figures; best = hist_gradient_boosting
```

These are the README's headline numbers: PR-AUC 0.8887, precision 0.5761, recall 0.9138 at threshold 0.6053 (53 of
58 test frauds caught, 39 false alarms out of 44,942 legitimate transactions). If you trained before tuning you will
see the untuned model instead (test PR-AUC 0.8547 at threshold 0.2471); run `make train && make evaluate` again.

## 4. Calibrate: the three-way decision (seconds)

```bash
make calibrate
```

```
Brier raw 0.00097 -> cal 0.00034; ECE raw 0.0019 -> cal 0.0002
cost threshold 0.0909; review band [0.0091, 0.9) = 0.30% of traffic, auto cost 30 (no-review cost 89)
```

This attaches an isotonic calibrator, a cost threshold and a review band to `models/best.joblib`. From now on a
transaction is `legit`, `review` (an analyst looks at it) or `fraud` (blocked).

## 5. Score a file (seconds)

```bash
head -n 2001 data/raw/synthetic.csv > sample.csv
fraud-predict sample.csv scored.csv
```

```
schema warning: fraud rate 0.0000% is outside the expected range (0, 5%]
hist_gradient_boosting scored 2,000 rows -> 1 flagged (threshold 0.6053)
decisions: {'legit': 1994, 'review': 6}
```

`scored.csv` has `fraud_probability`, `calibrated_probability` and `decision` for each row. The schema warning is
expected: the first 2,000 rows of the file happen to contain no fraud, so the one flagged row is a false alarm.
Note the gap between the last two lines: `flagged` counts rows over the raw-score threshold (0.6053), the decisions
are what the system does. Here nothing is blocked (blocking needs a calibrated probability of at least 0.9) and six
rows, the flagged one among them, go to an analyst. On the whole test split, after the full pipeline (which adds an
out-of-distribution check that also forces review), the three-way rule blocks 12 of the 58 frauds automatically,
sends 43 to review and lets 3 through (audit AUD-09).

The transaction in step 6 has the shape of a PaySim fraud (a transfer of the sender's whole balance; on the
open PaySim copy `amount == oldbalanceOrg` alone finds 97.8% of frauds and no legitimate transfer or cash-out,
`docs/dataset_research.md`)
and gets `review`, not `fraud`, with a raw score of 0.30. The synthetic generator marks its frauds with a different
bookkeeping pattern (`docs/data_realism_audit.md`), a reminder that the model learned this generator, not PaySim.

## 6. Serve it (seconds)

```bash
make serve          # uvicorn on http://127.0.0.1:8000; interactive docs at /docs
```

In another terminal:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"step": 10,
  "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
  "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}'
```

```
{"status":"ok","model":"hist_gradient_boosting","threshold":0.6053428547829771,"calibrated":true,
 "review_band":[0.0091,0.9],"ensemble":false,"ood_detector":false,"auth":false,"auth_required":false}
{"decision":"review","fraud_probability":0.302593361821839,"calibrated_probability":0.01282051282051282,
 "evasion_risk":null,"out_of_distribution":null}
```

The API is open when `FRAUD_API_KEY` is unset, which is fine on localhost; the Docker image refuses to score until
a key is configured. `evasion_risk` appears only when `models/ensemble.joblib` exists (`make uncertainty`), and
`GET /monitor` needs the monitoring reference (`make monitor BATCH=sample.csv`); until then it answers 503.

## Where to go next

- The whole pipeline, trust layer and documents, in the order that regenerates the README summary and reproduces
  the published test metrics where xgboost cannot load (`docs/reproducibility_audit.md`, REP-01):
  [README quick start](../README.md#quick-start).
- How to run and record an experiment, read the reports and add a module: [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md).
- What is known to be wrong, with reproduction commands: [critical_issues.md](critical_issues.md) and the audits
  listed in the [README](../README.md#audits).
