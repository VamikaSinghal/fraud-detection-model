# Architecture

The reasons behind the main choices are recorded in [docs/adr](docs/adr/README.md).

How the pieces fit, what each one reads and writes, and the rules that keep forty-odd modules from
turning into one. Read this before changing anything; read [SPEC.md](SPEC.md) for why the project exists and
[REPORT.md](REPORT.md) for what it found.

## One idea

The project is a classifier plus a set of **independent, measured answers** to the questions a reviewer asks
before trusting a classifier with real customers. Every answer is a module with the same shape:

```
fraud-<name>  ->  reads models/best.joblib and data/processed/*.parquet
              ->  writes models/<name>.json      (numbers, for machines)
              ->  writes reports/<name>.md       (numbers in prose, for people)
              ->  writes reports/figures/<name>.png
```

`model_card.py`, `report.py` and `lineage.py` never compute anything about the model; they read the JSON files
and assemble them. That is what makes the model card honest: a section it cannot find says "not run" instead
of quietly disappearing, and `fraud-lineage` can tell when a report predates the model it claims to describe.

## Layers

```
 data/raw/*.csv ──> schema.py ──> data.py (+ sequence.py history) ──> data/processed/{train,val,test}.parquet
                                                                           │
                              features.py  engineer() + to_matrix() + matrix(bundle, df)  <─┘   (one definition of "the model's input")
                                                                           │
   tune.py ──tuned_params.json──> train.py ──> models/<model>.joblib ──> evaluate.py ──> models/best.joblib + thresholds
                                                                                               │
          ┌────────────────────────────────────────────────────────────────────────────────────┘
          │  trust layer (each module independent; order matters only where noted)
          │
          ├─ attaches to best.joblib:   calibration.py (calibrator, cost_threshold, review_band)
          │                              conformal.py   (class-conditional quantiles)
          │                              ood.py         (isolation forest + feature envelope)
          │
          ├─ measures only:            adversarial.py  counterfactual.py  poison.py   drift.py   replay.py
          │                              uncertainty.py (writes ensemble.joblib)  fairness.py  thresholds.py
          │                              privacy.py  stability.py  ablation.py  experiments.py  policy.py
          │                              feedback.py  safety_evals.py  scorecard.py
          │
          ├─ gates:                    release.py (champion vs challenger; --promote)   lineage.py (--strict)
          │
          └─ documents:                model_card.py -> MODEL_CARD.md    report.py -> REPORT.md (+ README summary)
                                       site.py -> site/index.html        threat_model.py -> THREAT_MODEL.md
                                       datasheet.py  -> DATASHEET.md     runlog.py  -> runs/runs.jsonl

 serving:  predict.py (score())  <─ api.py (FastAPI)  <─ monitor.py (label-free checks on the request log)
                                 <─ dashboard.py (Streamlit)     narrate.py (+ explain.py) for case notes
```

Every module that scores raw rows calls `features.matrix(bundle, df)` (or `features.proba`), which drops labels,
leakage columns and attack bookkeeping, engineers the features and aligns them to the bundle's training columns.
There is no second definition of the model's input anywhere in the codebase.

## The benchmark layer

`src/fraud_detection/benchmark/` runs the same modelling code against several datasets without any dataset-specific
code reaching the model. Each loader turns a dataset into one canonical frame (`event_time`, `label`, `amount`,
`src_id`, `dst_id`, plus `raw__` native columns); `features.py` builds either that dataset's native features or the
small common schema; `splits.py` freezes temporal, grouped and random splits with separate train, validation,
calibration and test parts; `runner.py` trains, thresholds on validation, calibrates on the calibration split and
evaluates once on test, then runs the cross-dataset experiments. Every feature matrix carries a `FeatureSchema` whose
fingerprint must match the model's, or `schema.check_compatible` raises unless a written justification is recorded.
The registry (`registry.py`) states each dataset's nature (synthetic, synthetic-from-real, real-anonymized), and every
result and report is grouped by it. Provenance: `docs/dataset_provenance.md`.

## The defense layer

`src/fraud_detection/defenses/` measures defenses as parts of a system rather than one at a time. `featurize.py`
recomputes every dataset's native features for edited transactions against the real timeline (identical to the
benchmark's features for unedited rows, tested), so an attack can split, delay or reroute a fraud and the model sees
what it would see in production. `surfaces.py` says what an attacker can change per dataset, realistic or not, as a
finite grid of plans; `attacks.py` turns the grid into seven threat models, from a random playbook to an
unconstrained adaptive attacker, plus a white-box bound of the grid. `system.py` builds a defended system from nine
decision-time factors under one review capacity (a cap each system uses only where it lowers validation cost), the
same way for the defender and for the attacker's surrogate. `design.py` is the staged design (singles, a 128-run
resolution VI fraction, confirmation on fresh seeds), `process.py` the training-, monitoring- and release-time
defenses with paired deterministic refits, `stats.py` the paired cluster bootstrap and the confirmation selection,
`runner.py` the run (configuration schema, code-hash-stamped results), and `report.py` writes
`docs/defense_comparison.md` and `docs/defense_ablation_report.md` from stored per-row outcomes.

## The operations simulator

`src/fraud_detection/opsim/` runs the saved bundles inside a simulated fraud operation, day by day, to compare
decision policies under operating conditions rather than on a fixed test split. `config.py` holds every parameter
with its source (measured, repository convention or assumed); `traffic.py` the legitimate stream (the legitimate
half of `synth.generate`, with history features computed as the pipeline computes them, tested equal), customers and
legitimate drift; `fraudsters.py` the archetypes, their adaptation and novel waves; `models.py` scoring and
retraining from the labels that have arrived; `reviewers.py` the review team (capacity, shift, fatigue, errors,
overflow); `labels.py` the label regimes; `monitoring.py` label-free drift checks; `policies.py` the ten policies;
`engine.py` the day loop; `metrics.py` the cost model; `experiments.py` the resumable runner and its SQLite store;
`analysis.py` and `report.py` the statistics, tables and figures. Method and results:
`docs/operations_simulation.md`.

## The red-team layer

`src/fraud_detection/redteam/` attacks the system as a fraud gang would, and counts an attack only if every
transaction it produces could exist. `constraints.py` is the capability model (what the attacker chooses, what the
ledger decides) and a validator (transaction rules V1-V16, plan rules P0-P4), in two worlds: the recorded world
reproduces how this data records fraud destinations, the ledger world records them correctly. `simulator.py` turns a
victim and a plan (type, share taken, cap per transaction, gap, mule kind, rotation) into ledger-consistent rows with
exact account history and real-time origin counts. `systems.py` builds eight decision systems from the saved models;
`harness.py` computes exact expected outcomes over recording variants and analyst catches, with sequential stopping,
and the two-stage bootstrap. `attacks.py` defines the attacks by knowledge tier over one plan space, `online.py` an
attacker that learns over a month from delayed victim reports, `analysis.py` the failure analysis, `runner.py` the run
(per-seed checkpoints; every campaign, valid or not, goes to SQLite) and `report.py` writes `docs/red_team_report.md`
and `docs/red_team_threat_models.md`. Neither this package nor `defenses/` imports the other.

## The bundle

`models/best.joblib` is a plain dict. Everything downstream reads it through `predict.score()`, which applies
each attachment if present and ignores it if not:

| Key | Written by | Used by |
|---|---|---|
| `name`, `model`, `columns` | `train.py` (via `evaluate.py`) | everything |
| `threshold` | `evaluate.py` (cost-tuned on validation) | `score()`, every report |
| `calibrator`, `cost_threshold`, `review_band` | `calibration.py` | `score()` -> `calibrated_probability`, `decision` |
| `conformal` | `conformal.py` | `conformal.decide`, dashboard |
| `ood` (`detector`, `cutoff`, `bounds`) | `ood.py` | `score()` -> `is_ood`, forces `decision = review` |
| `promoted_from`, `promoted_at` | `release.py --promote` | `lineage.py`, `/version` |

Other bundles: `hardened.joblib` (adversarial training), `temporal.joblib` (time-based split), `ensemble.joblib`
(bootstrap members), `<model>.joblib` for each trained class, `best.previous.joblib` after a promotion.

## Decision path for one transaction

```
raw row ─> schema check ─> engineer() ─> model.predict_proba ─> raw score
                                                 │
                           calibrator ─> calibrated p ─> cost threshold + review band ─> legit | review | fraud
                                                 │
                           ood detector ─> is_ood ─────────────────────────────────────> review (overrides)
                                                 │
                           ensemble (API only) ─> disagreement ─> evasion_risk low | elevated | high
                                                 │
                           explain.py ─> SHAP reasons ─> narrate.py facts ─> template or LLM note ─> faithfulness gate
```

The LLM never decides. It writes prose from the facts the model produced, and the prose is checked against
those facts (numbers, signals, action, meta-text, structured text) before anyone sees it.

## Rules

1. **Nothing in the trust layer changes training.** Hardened and temporal models are saved under their own names.
   The only path to a new `best.joblib` estimator is `evaluate.py` or `release.py --promote`.
2. **Every safety claim is a number in a report**, computed by a module with a test. Prose that cannot be traced
   to a JSON field does not go in the model card.
3. **Reports are stamped** with the data source (`config.data_source()`), so synthetic numbers cannot be mistaken
   for PaySim numbers.
4. **Identifiers never leave the process.** `nameOrig`/`nameDest` are dropped before modelling, never logged by
   the API, and never passed to the LLM.
5. **The pipeline must run without the real data.** `synth.py` produces a PaySim-shaped file; CI runs the whole
   stack on it.

## Where to start when something breaks

| Symptom | Look at |
|---|---|
| a report quotes a number the model card does not | `fraud-lineage` (stale artifact) then rerun that module |
| the API returns `review` for everything | `/version` -> `ood_detector`; the envelope may be too tight for the new data |
| recall fine on the test set, poor in production | `reports/replay.md` and `reports/feedback.md`: label latency and selective labels |
| a retrain looks better but the gate holds it | `reports/release.md` names the failing check |
| the LLM note was discarded | `violations` in `reports/case_notes.json`; the gate is deliberately strict |

## Adding a module

Copy the shape: a docstring that says what question it answers and what it does not cover, functions that take
data and return frames (so they can be tested without files), a `write_report()` that writes prose from the
numbers it is given, a `main()` that wires files, a `fraud-<name>` entry in `pyproject.toml`, a Makefile target,
a row in `lineage.MODEL_ARTIFACTS`, a test on the tiny synthetic workspace, and a line in the model card and
README tables. Then run `make lineage STRICT=1`.
