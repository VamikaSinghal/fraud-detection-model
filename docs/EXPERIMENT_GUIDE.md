# Experiment guide

How to run an experiment in this repository, record where its numbers came from, read the reports, and add a
module. Everything here runs on the synthetic PaySim-shaped data from `fraud_detection.synth` unless you supply
the PaySim file (itself synthetic: the output of another simulator); say which in every result you publish. For the
shortest path to a first result, see [QUICKSTART.md](QUICKSTART.md).

## 1. The shape of every experiment

Each pipeline step is a module with a command-line entry point. `fraud-<name>` (installed by `make setup`) and
`python -m fraud_detection.<module>` run the same `main()`:

```
fraud-<name>  ->  reads models/best.joblib and data/processed/{train,val,test}.parquet
              ->  writes models/<name>.json      numbers, for machines (the documents read these)
              ->  writes reports/<name>.md       the same numbers in prose
              ->  writes reports/figures/<name>.png
```

`models/`, `data/` and `reports/figures/` are git-ignored, so a fresh clone has none of them; `reports/*.md` and
the top-level documents are committed and regenerated. The documents (`MODEL_CARD.md`, `REPORT.md`,
`THREAT_MODEL.md`, `DATASHEET.md`, the README summary block, `site/index.html`) are assembled from the JSON files by
`model_card.py`, `report.py`, `threat_model.py`, `datasheet.py` and `site.py`, which compute nothing about the
model. A JSON file that is missing makes its document section say "not run" and name the `make` target that writes
it.

Three rules keep results comparable:

1. **Choose operating points on validation.** Thresholds, review bands, conformal levels and tuned parameters
   belong on `val.parquet`, and `test.parquet` is scored once. The pipeline follows this rule except where the
   audits say otherwise: two report recommendations are still picked with test labels (A01-10) and the release gate
   decides on the test split (AUD-33). The test split has 45,000 rows and 58 frauds, so one fraud is 1.7 recall
   points and the PR-AUC 95% interval is about 0.14 wide (`reports/confidence.md`). It has already been used to
   compare many design choices (AUD-23), so tuning a new idea against it overfits it; confirm on fresh generator
   seeds (section 4).
2. **Say which decision rule a number describes.** `test_metrics.json` scores the raw model against one cost-tuned
   threshold. The deployed decision (`predict.score`: calibrated probability, cost threshold, review band, and the
   OOD detector forcing review) is a different rule: on the shipped split it blocks 12 of 58 frauds automatically,
   reviews 43 and allows 3 (audit AUD-09). Report the one you mean.
3. **One run is one draw.** HistGradientBoosting's early stopping holds out about 27 training frauds, so the model
   seed alone moves test PR-AUC by several points (A01-15 in `docs/deep_methodology_audit.md`). Compare variants
   with the same seeds (paired), on several seeds, before you call a difference real.

## 2. Running a step

From the repository root, after `make setup` (or in any Python 3.11 environment with the package installed):

```bash
make synth && make splits INPUT=data/raw/synthetic.csv   # data/processed/*.parquet (synthetic)
make tune && make train && make evaluate                 # models/best.joblib, models/test_metrics.json
fraud-attack --harden                                    # one trust module: models/robustness.json + reports/robustness.md
fraud-confidence --boot 1000                             # most modules take options; every one has --help
```

The order matters in two places. `fraud-train` applies `models/tuned_params.json` only if it exists when it runs,
so tune before you train (audit ARC-04). And the documents read every JSON file, so regenerate them after the
modules they quote: `make datasheet lineage model-card threat-model report site`, then `make lineage STRICT=1`,
which fails if a document predates an artifact. The full order is in the README quick start.

Some modules retrain models many times: `fraud-tune`, `fraud-ablation`, `fraud-uncertainty`, `fraud-feedback` and
`fraud-poison` took 75 to 203 seconds each in the sprint baseline run on a shared 8-core machine
(`experiments/baseline/2026-11-28-4e2fb2f/README.md`). On a more heavily loaded machine (load average 10 to 21) the
same modules took 1.5 to 2.5 times as long, for example `fraud-tune` 235 s and `fraud-poison` 340 s, and
`fraud-privacy` five times as long (`docs/project_positioning.md`, section 3).

## 3. Recording an experiment

`fraud_detection.tracking` stores one JSON record per experiment under `experiments/registry/<study>/` and stamps
it with what you would otherwise forget: the git commit and whether the working tree was dirty, the time, the Python
and library versions, and a SHA-256 fingerprint of the data files you name. A record is never overwritten: its file
name contains a hash of its content, and the file is opened in exclusive mode, so writing the same id twice raises
`FileExistsError`.

```python
from fraud_detection import tracking

with tracking.Timer() as t:
    metrics = run_my_experiment(seeds=[0, 1, 2])        # your code

tracking.record(
    "history_window_48h",                      # name: a slug, no spaces or slashes
    study="my-study",                          # folder under experiments/registry/
    dataset="synthetic_paysim",                # say what the data is
    data_paths=["data/processed/test.parquet"],  # fingerprinted (file name, size and content)
    split="random 70/15/15", seeds=[0, 1, 2],
    config={"window_hours": 48},               # anything that would change the result
    model="hist_gradient_boosting", attack=None, defense=None,
    metrics={"pr_auc": 0.89, "recall": 0.91},  # required, non-empty
    ci={"pr_auc": [0.81, 0.95]},               # interval per metric, if you have one
    runtime_s=t.seconds,
    notes="paired against the 24h window on the same seeds",
)
```

The id has the form `<study>.<name>.<UTC time>.<content hash>`. Workflow:

1. Commit the code that produces the result.
2. Run it and call `tracking.record` (from a clean tree the record says `"dirty": false`).
3. Keep larger tables next to it under `experiments/results/<study>/` and commit both.

"Clean" means that no tracked file other than the pipeline's own outputs differs from the commit. The pipeline rewrites
tracked files: the five documents and more than half of `reports/` (`make tune` rewrites `reports/tuning.md` before
`make train` starts). Those outputs (`runlog.is_regenerated`, and README.md when only its generated summary block
differs) do not make a record dirty: a registry record lists them under `git.regenerated`, the run log under
`git_regenerated`, and `dirty` is true only when some other tracked file differs (A20-11 in
`docs/project_positioning.md`, fixed). A hand edit to a generated document is listed as regenerated too, since the
check goes by path.

### Reading the registry

`fraud-registry` (or `python -m fraud_detection.tracking`) has four subcommands:

```bash
fraud-registry list [--study S]          # one line per record: id, study, name, time, dataset, model, commit,
                                         #   seeds, runtime and every scalar metric as metric.<name>
fraud-registry show <experiment_id>      # one record in full, as JSON
fraud-registry compare <metric> [--study S]   # records side by side on one metric, with ci_low / ci_high
fraud-registry validate [--study S]      # exit 1 if any record lacks the required provenance
```

`validate` requires `experiment_id`, `study`, `name`, `timestamp`, `git` (with a commit), `dataset` and `metrics`,
and rejects unknown fields. It warns, without failing, when a record was made from a dirty working tree (the commit
does not fully describe the code that ran) or has no data fingerprint. On the sprint branch at `94907c2` it prints 19
warnings (18 records without a data fingerprint, one made from a dirty tree) and then
`167/167 records have complete provenance`, before this study's records are added.

`compare` only lines up records that use the same metric name, so agree on names within a study (`pr_auc`,
`recall`, `precision`, `cost`); different studies here use different names, and
`fraud-registry compare pr_auc --study a01-methodology` prints `no record has metric 'pr_auc'`.

## 4. Comparing two variants honestly

The helpers already exist; use them rather than writing new ones:

- `fraud_detection.stats`: paired bootstrap by construction (`bootstrap_weights`, `bootstrap_weight_matrix`: one
  weight vector applied to both models' scores), fast weighted average precision (`RankedScores`), BCa, Wilson and
  Clopper-Pearson intervals, exact McNemar, Holm and Benjamini-Hochberg corrections, and power or minimum detectable
  effect for a given test size (`mde_mcnemar`, `mde_normal`).
- `fraud_detection.confidence`: the percentile bootstrap of the headline metrics and `paired_bootstrap` for two
  models on the same rows.
- Fresh data: `fraud_detection.synth.generate(rows, fraud_rate, seed, realism=...)` draws a new dataset from the same
  generator (new accounts, a new mule pool), and the non-default `realism` variants change how balances are booked.
  `fresh_draw()` in `scripts/sprint/a01-methodology/common.py` prepares a draw the way `data.main` does (leakage
  column dropped, account history computed on the full time-ordered file); split it with `data.split`.

A checklist before you write "A beats B":

- Same test rows and same seeds for both arms, compared as a paired difference with an interval.
- Every threshold, band and hyperparameter chosen on validation, for each arm separately.
- More than one training seed; for anything that retrains, more than one data seed.
- The interval covers what you claim: the row bootstrap ignores threshold noise and training randomness
  (`docs/statistical_reliability_audit.md`: the percentile recall interval covers about 87%, not 95%).
- With several comparisons, a correction (`stats.holm`) or a statement that you did not apply one.
- The data named in the text: "synthetic PaySim-shaped", "ULB (real, anonymized)", and so on.

## 5. Reading the reports

- **Every report opens with a line that says which data produced it** (`config.data_source()`, under the
  title). On the shipped artifacts it reads "synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are
  not a benchmark". It is decided by whether the PaySim file exists in `data/raw/`, not by what produced the
  artifacts (`docs/architecture_review.md`).
- **Which rule.** `reports/results.md` is the raw model at one threshold; `reports/calibration.md` describes the
  three-way decision. They answer different questions (rule 2 above).
- **Which interval.** `reports/confidence.md` gives 95% percentile intervals over test rows for one trained model
  (PR-AUC width 0.145). It is the wrong yardstick for a difference: two models scored on the same rows differ with
  a paired SD of about 0.015 (a 95% band of about +/- 0.03), so a difference well inside the interval can still be
  real (STAT-04 in `docs/statistical_reliability_audit.md`); and the interval leaves out training randomness, which
  moves PR-AUC with an SD of about 0.015 on its own (STAT-03).
- **Single-run studies.** The feedback loop, poisoning dose curve, privacy leaf sweep and scorecard ranks are one
  run each (AUD-17). Treat their rankings as descriptive.
- **Synthetic artifacts.** Fraud in the default generator is marked by bookkeeping: `oldbalanceDest > 0` and an
  unchanged `newbalanceDest` fires on 227 of 390 frauds and on none of 299,610 legitimate rows
  (`docs/data_realism_audit.md`). A conclusion that leans on balance features describes the generator until a
  realism variant or real data reproduces it.
- **Staleness.** `reports/lineage.md` lists every artifact as fresh, stale (older than the model or data) or
  missing. It compares file times; it does not know which code version wrote a file, and its fingerprints are not
  content identifiers (SEC-07 in `docs/security_audit.md`).
- **The audits.** `docs/audit_findings.json` and the sprint audits in `docs/` list what is known to be wrong, with
  reproduction commands; `tests/test_audit_regressions.py` and `tests/test_sprint_*.py` pin open issues as strict
  expected failures. Check them before you cite a number.

## 6. Adding a module

The pattern (also in [ARCHITECTURE.md](../ARCHITECTURE.md), "Adding a module"), with the files you will touch:

1. **`src/fraud_detection/<name>.py`.** A docstring that says which question it answers and what it does not
   cover; pure functions that take frames and return frames or dicts (testable without files); a `write_report()`
   that writes prose from the numbers it is given; a `main()` that does the file input and output and ends with
   `if __name__ == "__main__": main()`. Look up paths when called (`config.MODELS_DIR / "x.json"` inside the
   function, or `config.under_root(...)`), not as module-level constants: the tests point `config` at a temporary
   workspace, and a path bound at import time escapes it (`docs/architecture_review.md`).
2. **`pyproject.toml`:** a `fraud-<name> = "fraud_detection.<name>:main"` script.
3. **`Makefile`:** a target, and add it to `trust` if it is a trust check that should run with the others.
4. **`src/fraud_detection/lineage.py`:** a `MODEL_ARTIFACTS` entry `"<make target>": ("<name>.json", "<name>.md")`,
   so `fraud-lineage` tracks it and the documents name the right target when it is missing (`report.PRODUCERS` is
   derived from this table).
5. **The documents:** a section in `model_card.py` and, if it has a headline, a line in `report.executive_summary`,
   both reading the JSON through the shared loader (`report.Artifacts`), which records what was missing so the
   document says "not run" and names the target.
6. **`tests/`:** a test on the `trained_workspace` fixture (`tests/conftest.py`: a 6,000-row workspace with two
   trained models), plus at least one test of the claim the module makes, not only of the code path (AUD-40: nine of
   ten claim-breaking mutations passed the module tests).
7. **The README table:** one row, written from the JSON, with the caveat if a control experiment limits it.
8. **Check:** `make test`, `make lint`, then regenerate the documents and run `make lineage STRICT=1`.
