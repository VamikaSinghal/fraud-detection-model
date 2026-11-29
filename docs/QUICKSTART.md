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

Every command and output below was run from a clean copy of the repository at commit `31ce390`
(`scripts/sprint/a20-portfolio/quickstart.steps`; the sprint ran the command each `make` target runs, with a shared
virtualenv instead of `uv`). The data and all seeds are fixed, so your numbers should match to the last digit; your
timings will differ.

## 0. Install (about a minute with a warm cache)

```bash
make setup          # uv venv --python 3.11 && uv pip install -e ".[dev,serve,llm]"
```

Without uv, a Python 3.11 virtualenv with `pip install -e ".[dev,serve]"` should work (the package builds with
hatchling), but that path was not exercised by this check. XGBoost needs the OpenMP runtime on
macOS (`brew install libomp`); without it the pipeline compares the other three models and says
`xgboost unavailable`.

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

## 3. Tune, train and evaluate (about two minutes)

Tune first: `fraud-train` applies `models/tuned_params.json` only if it already exists.

```bash
make tune
make train
make evaluate
```

`make tune` runs 12 random-search trials of HistGradientBoosting on the validation split and ends with

```
<<PENDING-tune>>
```

`make train` fits logistic regression, random forest and HistGradientBoosting and picks the best by validation
PR-AUC:

```
<<PENDING-train>>
```

`make evaluate` tunes each model's threshold on validation (a missed fraud costs ten false alarms) and scores the
test split once:

```
<<PENDING-evaluate>>
```

These are the README's headline numbers: PR-AUC 0.8887, precision 0.5761, recall 0.9138 at threshold 0.6053 (53 of
58 test frauds caught, 39 false alarms out of 44,942 legitimate transactions). If you trained before tuning you will
see the untuned model instead (test PR-AUC 0.8547 at threshold 0.2471); run `make train && make evaluate` again.

## 4. Calibrate: the three-way decision (seconds)

```bash
make calibrate
```

```
<<PENDING-calibrate>>
```

This attaches an isotonic calibrator, a cost threshold and a review band to `models/best.joblib`. From now on a
transaction is `legit`, `review` (an analyst looks at it) or `fraud` (blocked).

## 5. Score a file (seconds)

```bash
head -n 2001 data/raw/synthetic.csv > sample.csv
fraud-predict sample.csv scored.csv
```

```
<<PENDING-predict>>
```

`scored.csv` has `fraud_probability`, `calibrated_probability` and `decision` for each row. Note the gap between the
two lines: `flagged` counts rows over the raw-score threshold, the decisions are what the system does. On the whole
test split, after the full pipeline (which adds an out-of-distribution check that forces review), the three-way rule
blocks 12 of the 58 frauds automatically and sends 43 to review (audit AUD-09).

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
<<PENDING-serve>>
```

The API is open when `FRAUD_API_KEY` is unset, which is fine on localhost; the Docker image refuses to score until
a key is configured. `evasion_risk` appears only when `models/ensemble.joblib` exists (`make uncertainty`), and
`GET /monitor` needs the monitoring reference (`make monitor BATCH=sample.csv`); until then it answers 503.

## Where to go next

- The whole pipeline, trust layer and documents, in the order that reproduces the README summary:
  [README quick start](../README.md#quick-start).
- How to run and record an experiment, read the reports and add a module: [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md).
- What is known to be wrong, with reproduction commands: [critical_issues.md](critical_issues.md) and the audits
  listed in the [README](../README.md#audits).
