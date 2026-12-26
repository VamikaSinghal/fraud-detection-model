# Architecture review

Specialist A11 (software architect), branch `sprint/a11-architecture`, based on `worktree-sprint` at `2c9841a`.
Every number below comes from a command in [Reproduction](#reproduction). Numbers about model behaviour are on the
**synthetic PaySim-shaped data** (300,000 rows, 0.13% fraud, random 70/15/15 split; the test split has 45,000 rows
and 58 frauds), never real PaySim.

## Summary: what matters most

1. **The documents were not honest about what was not run.** The model card, the threat model and the README/REPORT
   summary each promise that a missing artifact is named, not hidden. Removing one artifact at a time showed the
   opposite: 15 of the 24 artifacts the model card reads, 21 of the 25 the README summary reads and 7 of the 11 the
   threat model reads disappeared without a word. After a clean `make all`, the model card named 1 of the 5 absent
   artifacts it reads (it silently lacked the release gate, the feedback loop, poisoning and the training
   experiments), and the threat model told the reader twice to run `make trust`, which produces none of them.
   **Fixed** in the files this review owns: one artifact loader remembers what was missing and names the `make`
   target that writes it. Now 0 silent in all three; with every artifact present the text is byte-identical to before.
2. **On a clean checkout, the documented pipeline evaluates a model nobody tuned.** The README quick start, read
   top to bottom, runs
   `make splits && make train && make evaluate` and only then `make tune`, and never trains again; `make real` runs
   `train tune evaluate`. `fraud-train` applies `models/tuned_params.json` only if the file exists when it runs and
   `fraud-tune` writes nothing else, so in both orders the evaluated model is the untuned default, or, on a machine
   that kept an old `tuned_params.json`, a model tuned on other data. The sprint baseline reproduced the headline
   exactly only because its script ran `tune` before `train`. Run as documented (E5), the pipeline reports test
   PR-AUC 0.8547, precision 0.74 and recall 0.83 at threshold 0.247 instead of the README's 0.8887, 0.58 and 0.91 at
   0.605 (synthetic data, seed 42, one run, 58 test frauds; the gap is inside the tuned model's own PR-AUC
   interval [0.81, 0.95], and the orchestrator's 20-seed paired comparison puts the tuning gain on the shipped test
   split at +0.033; on fresh generator data A01-05 measures +0.010 to +0.014). This needs a clean checkout
   (`models/` is not committed; a kept `tuned_params.json` changes the outcome) and a literal reading of the README
   list; `make real` is the unambiguous case. **Fixed after this review** (the README quick start was reordered in the
   merge of `sprint/a20-portfolio-fix`, `a5bfe11`, and `make real` in the merge of `sprint/orch-portfolio-fix`,
   `221c108`, both 26 December; the Makefile and README are not mine, so this review added only the strict
   expected-failure test, an ordinary test since `221c108`).
3. **The monitoring reference is not tied to a model.** `models/monitor_reference.json` holds one model's score
   histogram, alert rate and threshold but no fingerprint. `make monitor` rebuilds it on every call
   (`fraud-monitor --reference`), but none of `make trust`, `make all` or `make real` runs it; `fraud-monitor`
   without `--reference`, `fraud-replay` and `/monitor` reuse an existing file silently; `fraud-lineage` does not
   track it and promotion does not invalidate it. This is the AUD-28 bug class (state fitted to one model's scores
   used with another), outside the bundle where the AUD-28 fix cannot see it. **Downgraded to LOW** after
   independent verification: the mechanism holds by code reading, but no wrong monitoring verdict from a stale
   reference was produced or measured (impact not measured here), and the baseline `models/` has no reference
   file, so replay currently builds a fresh one in memory. **Open** (strict expected-failure test).
4. **The provenance stamp describes the file system, not the data.** `config.data_source()` says "PaySim (Kaggle
   ealaxi/paysim1)" whenever any file sits at `data/raw/PS_20174392719_1491204439457_log.csv`, whatever produced
   `data/processed`. **Open** (strict expected-failure test). Items 2 and 4 meet in `make real`, the step the
   earlier audit's AUD-20 action asks for before any finding is stated about fraud: as written at this review it
   would evaluate an untuned model (fixed in `221c108`, 26 December; item 2) and write the documents before feedback
   and poison run (both read from the Makefile; the second still holds, ARC-14). A
   further consequence, **an untested prediction** (no real PaySim was available, so `make real` was never run):
   the stamp on leftover synthetic artifacts it never re-runs (ablation, experiments, release) could read PaySim.
   Two mitigations in the code limit this: reports embedded in REPORT.md keep the stamp written when they were
   generated, and lineage lists artifacts older than the model as stale in the model card and summary.
5. **Import-time path binding is systemic, but currently contained.** AUD-39 left `monitor.REFERENCE_PATH` open; the
   code had 38 module-level path constants in 34 modules, and the tests carry 38 hand-written redirects. A full test
   run under a file-hash audit wrote no file into the repository outside tool caches (`.hypothesis/`, `__pycache__`
   and the other directories `write_audit.py` skips), so today the redirects hold; the hazard is the next test that
   forgets one. **Fixed** for the 7 modules this review owns (30 constants in 27 modules remain at the review's
   commit).
6. **Two small bugs fixed**: `scorecard.rank` raised on any axis it could not measure (NaN), losing a whole
   `fraud-scorecard` run; importing `fraud_detection.dashboard` ran the Streamlit app.
7. **What holds up**: no import cycle at module level; threshold tuning has one implementation; the two ECE
   implementations agree exactly (E8; not re-run by the independent verification); there is no bare `except` and
   only three deliberate broad ones; the name-based reference count finds almost no dead code (a lower bound: any
   matching string counts as a reference); and the second definition of the model input (`train.load_split`) gives
   the same scores as `features.matrix` (largest difference 3.3e-16 across the three saved models; this review's
   measurement only, not re-run by the independent verification).

## Method

- **Static analysis** (`scripts/sprint/a11-architecture/archgraph.py`, stdlib `ast` only, nothing imported or run):
  internal import graph with module-level and lazy (inside a function) edges; Tarjan strongly connected components;
  fan-in, fan-out and layer-to-layer edges against the layering in ARCHITECTURE.md; module sizes; McCabe complexity of
  every function (1 + if / elif / loop / except / assert / ternary / match case / comprehension clause, plus operands
  minus one per boolean operator; nested functions scored separately); references resolved through imports, attribute
  access, string constants (monkeypatch targets, registries) and pyproject/Makefile entry points; module-level
  `config` bindings and definition-time defaults; numeric literals outside plotting calls; exception handlers;
  normalised statement clones (4-statement windows, at least 6 lines); identical expressions across modules; every
  `predict_proba` and `engineer`/`to_matrix` call site; and an artifact read/write graph (literals, path constants,
  argparse defaults and other modules' constants resolved per function scope) checked against the `make trust`,
  `make all` and `make real` orders. Run on the sprint-base source (`static_baseline/`) and on this branch
  (`static_after/`).
- **Probes** (`missing_artifacts.py`, `probes.py`, `readme_order.py`, `write_audit.py`), each testing one claim by
  running the code on copies of the artifacts in a temporary directory. None writes to the repository.
- **Refactor safety**: before any change, `make_golden.py` froze an artifact set (the 28 JSON files of the baseline
  run, and the 25 reports REPORT.md embeds) and the text the unmodified code generated from it
  (`experiments/results/a11-architecture/golden/`). `tests/test_sprint_architecture.py` rebuilds MODEL_CARD.md,
  THREAT_MODEL.md, REPORT.md and the README summary from that set and requires byte equality (dates normalised).
- **Fails without the fix**: the new tests (strict-xfail tests deselected) were also run against a copy of the
  pre-change source: 11 fail there (10 regression tests plus the dashboard import test, which this review first
  counted separately), and the 4 golden tests plus 3 guards pass there and here: 11 failed, 7 passed, as
  independent verification reproduced (see Refactors). Three of the 11 fail only because a new function does not
  exist yet (default paths, config helpers, `PRODUCERS`): they show the API is new, not that behaviour was wrong.
- **Load caveat**: during the review the 8-core machine ran at load average 25-200 (about twenty agents). Timings are
  wall-clock under that load, not performance measurements.
- **Line numbers** cite the review's commit (`63a7e9b`). `worktree-sprint` has since changed some cited files
  (`monitor.py`, `replay.py`, `api.py`, `lineage.py`, `Makefile`); see [Status at this correction](#status-at-this-correction).

## Layers as the code depends on them

Edges are distinct module-to-module imports (module level and lazy), counted per layer pair from
`static_baseline/import_graph.json`. Dashed edges point up the documented layering.

```mermaid
flowchart TB
  foundation["foundation (4)<br/>config, schema, tracking, runlog"]
  data["data (3)<br/>synth, data, sequence"]
  features["features (1)<br/>engineer, to_matrix, matrix"]
  model["model (3)<br/>train, tune, evaluate"]
  attach["attachments (3)<br/>calibration, conformal, ood"]
  decision["decision (1)<br/>predict.score"]
  measure["trust measurements (21)<br/>adversarial, counterfactual, poison, drift, replay, uncertainty, fairness, ..."]
  gate["gates (2)<br/>release, lineage"]
  document["documents (6)<br/>model_card, report, site, threat_model, datasheet, research_dashboard"]
  serving["serving (2)<br/>api, dashboard"]
  benchmark["benchmark/ (11)"]
  data -->|3| foundation
  features -->|1| data
  model -->|1| features
  model -->|4| foundation
  attach -->|3| model
  attach -->|1| features
  decision -->|2| attach
  decision -->|1| features
  measure -->|19| model
  measure -->|14| features
  measure -->|6| attach
  measure -->|4| decision
  measure -->|"15 within the layer"| measure
  gate -->|3| measure
  gate -->|1| attach
  document -->|7| foundation
  document -->|1| gate
  document -->|1| data
  serving -->|6| measure
  serving -->|2| decision
  serving -->|2| gate
  benchmark -->|1| model
  benchmark -->|1| features
  attach -.->|"2: ood imports adversarial, drift"| measure
  measure -.->|"1: confidence imports release (lazy)"| gate
  measure -.->|"1: bench imports api (lazy)"| serving
```

Arrows into `foundation` are drawn only for data, model and documents; every layer imports `config` (fan-in 49).
Omitted for readability: within-layer edges other than the trust layer's, serving -> features (2), serving -> attach
(1), gate -> features (1) and benchmark -> data (1). This branch adds three edges for the shared artifact loader
(`model_card` -> `report`, `threat_model` -> `report`, `report` -> `lineage`).

What the picture says that ARCHITECTURE.md does not:

- **The trust layer depends on the training module.** `train` has fan-in 17. `train.load_split` is called by 14
  modules besides `train` (12 in the trust layer, plus `evaluate` and `tune`) and several call `train.fit`, so reading
  a split means importing the training code; "measure" depends on "model" through 19 module pairs.
- **"Each module independent" holds for artifacts, not for code.** 15 imports run between measurement modules;
  `adversarial` alone is imported by 8 modules, for `ATTACKS` and `recall_under_attack`.
- **The serving path carries the research stack.** `ood` is attached to the served bundle, and its module imports
  the attack library at module level and `drift` lazily; `api` imports `monitor`, which imports `drift` for one
  constant (`EXPECTED_SHIFT`), which imports `train`, `evaluate` and matplotlib (ARC-10).

## Measured graph facts

From `static_baseline/` (sprint-base source).

| Fact | Value |
|---|---|
| Modules / lines / functions | 58 / 9,949 / 426 |
| Internal import edges, module level / including lazy | 143 / 168 |
| Import cycles at module level | none |
| Cycles through lazy imports | 1: `confidence` <-> `release` (`release.py:75` imports `confidence.paired_bootstrap`; `confidence.py:148` imports `release.TOLERANCE`) |
| Highest fan-in | `config` 49, `features` 21, `train` 17, `adversarial` 8, `evaluate` 8, `calibration` 6, `predict` 6 |
| Highest fan-out | `dashboard` 9, `benchmark.runner` 8, `release` 7, `replay` 7, `scorecard` 7 |
| Edges up the documented layering | 4 (dashed above) |
| Most complex functions (complexity / lines) | `model_card.build` 116 / 293; `report.executive_summary` 80 / 162; `research_dashboard.line_chart` 31 / 58; `benchmark.report.datasets_report` 30 / 95; `dashboard.main` 30 / 134; `lineage.audit` 30 / 36; `schema.validate` 26 / 51 |
| Functions with complexity >= 15 / with >= 60 lines | 27 / 12 |
| Unreferenced definitions (src, tests, scripts, entry points) | 1: `config.TRAIN_FRAC` |
| Referenced only by tests | 1: `tracking.frame_fingerprint` |
| Module-level path constants derived from `config` | 38 in 34 modules (30 in 27 on this branch) |
| Test lines redirecting such a constant by hand | 38 |
| Function defaults capturing a config value at definition | 41 (26 `SEED`, 14 cost constants, 1 path: `data.load_raw(path=config.RAW_CSV)`) |
| Bare `except` / broad `except Exception` | 0 / 3 (`benchmark/runner.py:344`, `explain.py:51`, `site.py:110`; each marked `noqa` with a visible fallback) |
| Syntactic clones (4-statement windows, >= 6 lines) | 3 small groups (two chart helpers, two benchmark report sections, train/tune argument handling) |
| Identical expressions (>= 40 characters) in 3 or more modules | 25 (below) |
| `engineer`/`to_matrix` calls outside `features.py` | 26, in 6 modules |

Repeated expressions that matter (identical source text):

| Expression | Where |
|---|---|
| `pd.read_parquet(config.PROCESSED_DIR / 'test.parquet')` | 15 modules: the raw test split is loaded by hand (`train.load_split` returns matrices, not frames) |
| `p.add_argument('--model', default=str(config.MODELS_DIR / 'best.joblib'))` | 22 modules |
| `config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)` | 20 modules |
| `X.reindex(columns=bundle['columns'], fill_value=0)` and variants | 6 + 3 + 3 + 3 modules: the alignment `features.matrix` exists to own |
| OOD "catches" rule, `flag_rate >= 5 * max(legit flag rate, 1e-4)` | `ood`, `report`, `model_card`, `threat_model` |
| Derived facts (ensemble ratio, lineage stale list, replay lags, poison rows, counterfactual key, OOD floor, ...) | 7 expressions verbatim in all three of `report`, `model_card`, `threat_model`; 14 more in two of them |

## Findings

Severity is about the project's claims and the owner's decisions, not code style. "Strict xfail" means a test in
`tests/test_sprint_architecture.py` that fails today by construction and will flip when the issue is fixed.

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| ARC-01 | MEDIUM | Documents dropped sections silently when an artifact was missing, contradicting the docstrings of `model_card.py`, `report.py`, `threat_model.py` and ARCHITECTURE.md ("a section it cannot find says 'not run'"). | E2: one artifact removed at a time, silent 15 of 24 (model card), 21 of 25 (README summary), 7 of 11 (threat model); clean `make all`: absent artifacts named 1 of 5, 1 of 6, 0 of 3. After the fix: 0 silent; 5 of 5, 6 of 6, 3 of 3. | `missing_artifacts.py`; `test_every_missing_artifact_is_named_with_the_target_that_writes_it` | fixed |
| ARC-02 | LOW | The threat model's fallback "run `make trust`" is wrong for poisoning, feedback and release: `make trust` does not run them. | `Makefile:126`; old `threat_model.py:209`; 2 such hints after a clean `make all` | `test_threat_model_points_at_the_target_that_produces_the_artifact` | fixed |
| ARC-03 | LOW (was MEDIUM; partially confirmed by independent verification) | The monitor reference records no model identity and is reused silently by `fraud-replay`, `/monitor` and `fraud-monitor` without `--reference` after a retrain or promotion. `make monitor` rebuilds it on every call; none of `make trust`, `make all` or `make real` runs it. Impact not measured: no wrong monitoring verdict from a stale reference was produced. | `monitor.build_reference` returns n, threshold, alert_rate, mean_score, score_hist, features (`monitor.py:37-50`); kept if present when `--reference` is not given (`monitor.py:97`); reused by `replay.py:194` and `api.py:223`, which compare the new model's scores with the old model's histogram and threshold; absent from `lineage.MODEL_ARTIFACTS` and from `release.REFIT_AFTER_PROMOTION`; written by `make monitor` (`Makefile:41-42`, `fraud-monitor --reference`), by none of the trust / all / real chains (`static_baseline/artifact_flow.json`: "written_outside_goal_by: [monitor]") | `test_monitor_reference_records_the_model_it_describes` (strict xfail; asserts only a missing key) | open, new |
| ARC-04 | MEDIUM | The README order and `make real` evaluate an untuned model. | README lines 62-63; `Makefile:157`; `train.py:134-139`; `tune.py:114-116`; E5 | `readme_order.py`; `test_make_real_tunes_before_it_trains` (strict xfail until the fix, an ordinary test since) | fixed after this review (the README quick start in `a5bfe11`, `make real` in `221c108`, both 26 December); new |
| ARC-05 | LOW | `fraud-tune` keeps a model's previous parameters when a new search keeps the default: `tuning.md` says "Default kept" and the next `fraud-train` applies the old parameters. | `tune.py:114-116` writes `{**existing, **chosen}`; E9 | `test_tune_drops_parameters_that_a_new_search_rejects` (strict xfail) | open, new |
| ARC-06 | LOW (was MEDIUM; partially confirmed by independent verification) | Every document's provenance stamp is `RAW_CSV.exists()`, not the origin of `data/processed`; `datasheet.build` uses the same test; `tests/conftest.py` does not patch `RAW_CSV`, so stamps in tests depend on the developer's `data/raw`. Untested prediction (no real PaySim, `make real` never run): combined with ARC-04 and the known document staleness, a real-data run could stamp leftover synthetic ablation, experiments and release numbers as PaySim. Mitigations in the code: reports embedded in REPORT.md keep the stamp from when they were written, and lineage lists artifacts older than the model as stale in the card and summary. | `config.py:26-30`; `datasheet.py:55`; E6 | `probes.py provenance`; `test_provenance_stamp_describes_the_processed_data` (strict xfail) | open, new |
| ARC-07 | LOW | Import-time path binding is systemic: 38 constants in 34 modules, 38 hand-written test redirects, 41 definition-time defaults. Contained today (E1: the full suite wrote no file in the repository outside tool caches); a test that forgets a redirect would write into it, and tests still read real-repository files (`monitor.REFERENCE_PATH`, `lineage.DOCS`, `config.RAW_CSV`). AUD-39 named only `REFERENCE_PATH`. | `static_baseline/import_time.json`, `test_patch_burden.json`; E1 | `archgraph.py`; `write_audit.py`; `test_outputs_follow_config_root_when_the_module_runs` | fixed in the 7 owned modules; open elsewhere |
| ARC-08 | LOW | `scorecard.rank` raised `IntCastingNaNError` on any NaN (a model that catches no test fraud has no counterfactual distance; no segment large enough gives no disparity), after every model had been measured. The existing scorecard test tolerates NaN `mi_auc_fraud`, which would have crashed the run first. | E7 | `test_scorecard_rank_survives_an_axis_that_could_not_be_measured` | fixed |
| ARC-09 | LOW | Importing `fraud_detection.dashboard` ran the whole Streamlit app (module-level `main()`): model load, scoring, counterfactual search and every attack. | old `dashboard.py:196`; probe: 1 `set_page_config` call on import before, 0 after | `test_importing_the_dashboard_does_not_run_the_app` | fixed |
| ARC-10 | LOW | Serving imports the research stack: `import fraud_detection.api` loads matplotlib.pyplot, shap, `drift`, `train`, `evaluate`, `lineage`; the first `score()` adds `calibration`, `ood` and the attack library. | E4 (import chain confirmed by independent verification; the 12 / 15 module counts are this review's measurement only) | `probes.py serving`; `test_serving_does_not_import_the_training_or_plotting_stack` (strict xfail) | open (proposal) |
| ARC-11 | LOW | ARCHITECTURE.md says there is no second definition of the model's input. `train.load_split` (no column alignment, no float cast) feeds 15 modules; 7 more re-implement the alignment with `reindex`; `api._score` engineers every request twice (`score()`, then `matrix()`). Today the definitions agree exactly. | E3 (not re-run by independent verification, which spot-checked only the call sites) | `probes.py input_paths` | open (latent) |
| ARC-12 | LOW | Fragile configuration: `TRAIN_FRAC` is never read (`data.split` derives the train share from `VAL_FRAC + TEST_FRAC`), so editing it does nothing; the 1.25 disparity line is a constant in `fairness.py` and a literal in four generated texts (fairness table header, `thresholds.py`, `report.py`, `model_card.py`); the OOD "catches" rule is computed in four modules. | `static_baseline/dead_code.json`, `magic_numbers.json`, `repeated_expressions.json` (independent verification confirmed `TRAIN_FRAC` is unread; the disparity-literal and OOD-rule counts were not re-derived) | `archgraph.py`; guard `test_documents_quote_the_disparity_line_fairness_uses` | open (guarded) |
| ARC-13 | LOW | The most complex function in the code base, `model_card.build` (complexity 116), had no test; no test referenced `model_card` at all. | `grep -l model_card tests/` was empty at the base | golden and missing-artifact tests | fixed (covered) |
| ARC-14 | LOW | `make trust` and `make all` never run ablation, experiments, release, feedback, poison or tune, yet the documents read their artifacts; `make real` regenerates the documents before feedback and poison although its last line says they are regenerated; `replay` reads `monitor_reference.json`, which none of these three chains writes (only `make monitor` does, ARC-03). | artifact graph, `static_baseline/artifact_flow.json` | `test_make_real_writes_documents_after_the_modules_they_quote` (strict xfail) | confirmed prior (the baseline snapshot noted the release/feedback/poison staleness for the README order); extended |
| ARC-15 | LOW | Silent fallback for a bundle without attachments: `train.main` overwrites `models/best.joblib` with a bare bundle (no threshold, calibrator, band, conformal or OOD; `train.py:158`), and 16 call sites in 14 modules then use `bundle.get("threshold", 0.5)` without a warning, while `predict.score` quietly skips calibration and the OOD override. Visible only in `/health` and `/version`. This is the mechanism behind AUD-39's test pollution, on the production side. | `grep -rn 'get("threshold", 0.5)' src` | code reading | open |
| ARC-16 | NOT AN ISSUE | Hypothesis: the import-time path constants make the test suite write into the repository. Refuted for this checkout: a full run wrote, modified or deleted no file outside its temporary workspace and tool caches. The suite does create `.hypothesis/` in the repository root (49 files in the independent verification's clean run), and `write_audit.py` skips that and other cache directories; this review's two audit runs overlapped with its own edits, which were attributed by path. Independent verification re-checked in an untouched worktree: `git status` clean, only `.hypothesis/` files new. | E1, `test_writes.json`; independent verification | `write_audit.py` | refuted (outside tool caches) |
| ARC-17 | NOT AN ISSUE | Hypothesis: duplicated metric logic has diverged. Threshold tuning has one implementation (`evaluate.tune_threshold`, 9 callers); the two ECE implementations agree to 0.0 on 2,000 random cases (not re-run by independent verification). | E8; `static_baseline/repeated_expressions.json` | `probes.py ece_equivalence` | refuted (this review's probe only) |

Known findings re-confirmed, not re-reported: AUD-39 (`monitor.REFERENCE_PATH` bound at import), AUD-25 (serving
computes account history from the request), AUD-09 (raw cost-tuned threshold 0.6053 vs the deployed calibrated rule).

## Refactors and fixes in this branch

All in files this review owns (`config.py` additions only); each has a test that fails without it.

1. **One artifact loader for the documents** (`report.Artifacts`, `report.PRODUCERS`, `report.make_hint`). The three
   private `_load` copies are gone; each document asks the loader for its artifacts, and the loader remembers which
   were absent. The README/REPORT summary ends with `_Not run: <targets>._` naming every one (it used to name three:
   evaluate, ablation, attack); the model card lists them under its title with their targets; each threat-model
   section names its own. `PRODUCERS` is derived from `lineage.MODEL_ARTIFACTS`, the registry lineage already keeps,
   plus the six files lineage does not track. With every artifact present the text is byte-identical (golden tests).
   The unused `thresholds.json` load in `model_card.build` is removed.
2. **Output paths resolved when the module runs.** In `report`, `model_card`, `threat_model`, `datasheet`, `site`,
   `scorecard` and `stability` the `*_PATH` constant is now `None` ("the usual file under `config.ROOT`") and a
   resolver (`report_path()`, `card_path()`, ...) computes it at call time through the new `config.under_root()`.
   Assigning the constant still redirects the output, so every existing test keeps working; pointing `config.ROOT`
   elsewhere now moves the output too. `config.shown()` prints a path outside the root instead of raising in
   `relative_to` (the old `model_card.main()` crashed with a `ValueError` when `CARD_PATH` was patched outside the
   root). Side effect: the eight public `*_PATH` constants are now `None` until assigned, so outside code that read
   one unpatched (`report.REPORT_PATH.read_text()`) would now get an `AttributeError`; nothing in src, tests or
   scripts does (grep, confirmed by independent verification). Use the resolvers instead.
3. **`scorecard.rank`** ranks an unmeasurable value last (`na_option="bottom"`) and leaves out an axis no model could
   be measured on, instead of raising. Ranks without missing values are unchanged (test).
4. **`dashboard.main()`** runs only as `__main__`, which is how `streamlit run` and Streamlit's `AppTest` execute the
   file (checked with a probe app), so the existing headless dashboard test still drives it.

Behaviour-preservation evidence: the 4 golden tests pass on the old source (they define its output) and on this
branch; `test_default_output_paths_are_the_documented_ones` pins the unpatched paths; the full suite passes (Tests).
Against the old source, these fail: default paths, every-missing-artifact (3 documents), threat-model hints, make
hints, outputs follow `config.ROOT`, config helpers, patched attribute still wins, scorecard NaN, dashboard import
(11 tests; independent verification reproduced 11 failed, 7 passed, and reverting only `scorecard.py` or only
`dashboard.py` fails exactly its own test).

## Experiments

Deterministic probes need no interval: they reproduce or they do not. The one model-quality comparison (E5) is a
single seed on 58 test frauds and is labelled accordingly.

**E1. Does the test suite write into the repository?** `write_audit.py` hashed all 231 files of the worktree before
and after a full `pytest -q` run at the sprint base (107 passed, 6 xfailed, 59 min 38 s under load). Files created,
modified or deleted by the suite outside tool caches: **0**. Two qualifications: `write_audit.py` skips `.hypothesis`,
`__pycache__`, `.pytest_cache` and other cache directories, and the suite does create `.hypothesis/` in the
repository root; and this run overlapped with this review's own edits (79 files created by other commands during
the run), which reach 0 only after being attributed by path. Independent verification repeated the check cleanly in
an untouched worktree (mtime scan against a marker taken before the suite): only 49 files under `.hypothesis/`
were new and `git status` stayed clean. Repeated on this branch: see Tests. Strength: convincing for this checkout
(outside tool caches); a checkout with a
`models/monitor_reference.json` or a Kaggle file would still feed the tests different inputs (reads are not audited).

**E2. Missing-artifact visibility** (`missing_artifacts.py`; frozen artifact set of 28 JSON files; first one artifact
removed at a time, then exactly the set a clean `make all` leaves):

| Document | Artifacts it reads | Silent, before -> after | Clean `make all`: absent artifacts it reads that are named, before -> after |
|---|---|---|---|
| MODEL_CARD.md | 24 | 15 -> 0 | 1 of 5 -> 5 of 5 |
| README / REPORT summary | 25 | 21 -> 0 | 1 of 6 -> 6 of 6 |
| THREAT_MODEL.md | 11 | 7 -> 0 | 0 of 3 -> 3 of 3 (wrong "run `make trust`" hints 2 -> 0) |

Strength: exhaustive and deterministic over the fixture (statistically convincing in the only sense that applies).

The same thing on the real workflow state: this worktree's `models/` is the sprint baseline captured right after
`make trust` in the README order, so `release.json`, `feedback.json` and `poison.json` do not exist yet. Built from it,
the README summary now ends with "_Not run: `make poison`, `make feedback`, `make release`._", the model card opens
with the three missing files and their targets, and the threat model says "run `make poison`", "run `make feedback`"
and "Not run: `make release`"; before, the first two said nothing and the threat model said "run `make trust`" twice.

**E3. Two definitions of the model's input** (`probes.py input_paths`, served HGB bundle, 45,000 test rows):
`train.load_split("test")` and `features.matrix(bundle, test)` produce the same columns in the same order; 15 columns
differ in dtype (booleans and integers vs float); the scores differ by at most 0.0 and no decision changes at the
0.6053 threshold. For the three saved model classes the largest difference is 0.0 (logistic regression), 3.3e-16
(random forest, floating-point noise) and 0.0 (HGB). Convincing that the duplication is latent today; it diverges the
day `features.matrix` gains a step.

**E4. Serving import footprint** (`probes.py serving`, fresh interpreter): after `import fraud_detection.api`, 12
project modules are loaded, including `drift`, `train`, `evaluate`, `monitor` and `lineage`, plus matplotlib.pyplot
and shap; the first `score()` adds `calibration`, `ood` and `adversarial` (15). Import 10.6 s and first score 2.9 s
at load average about 35: not performance numbers; the module lists are deterministic.

**E5. The README order trains an untuned model.** In both documented orders the model `evaluate` scores is HGB with
the default parameters of `train.build_models` (code reading: ARC-04). The orchestrator's seed-optimism run
(`experiments/results/orchestrator/seed_optimism.csv`, same splits, same seed 42) already measured exactly that model:
validation PR-AUC 0.8126 and test PR-AUC 0.8547, against 0.8859 and 0.8887 for the tuned one. `evaluate` would still
pick HGB, since the untuned random forest (0.726) and logistic regression (0.318) score lower on validation.

`readme_order.py` then ran the README order itself in a temporary workspace (regenerated synthetic CSV, `data`,
`train` with no `tuned_params.json`, `evaluate`; HGB only, see the script) and reproduced that number independently:

| Test split (45,000 rows, 58 frauds) | README order (as documented) | Tune first (the documented headline) |
|---|---|---|
| PR-AUC | 0.8547 | 0.8887 |
| ROC-AUC | 0.9985 | 0.9846 |
| Cost-tuned threshold (raw score) | 0.2471 | 0.6053 |
| Precision / recall | 0.7385 / 0.8276 | 0.5761 / 0.9138 |
| Frauds caught / false positives / frauds missed | 48 / 17 / 10 | 53 / 39 / 5 |
| Test cost, 10 x FN + 1 x FP | 117 | 89 |

Every headline number changes, not only PR-AUC. Strength: the mechanism is certain (code reading, reproduced to four
decimals); the size of the gap on one seed and 58 frauds is inside the documented model's own PR-AUC interval
[0.81, 0.95], but the orchestrator's paired comparison over 20 other seeds puts the tuning gain on the shipped test
split at +0.033 [0.025, 0.041] (on two fresh pools of 1,170 frauds each, A01-05 measures +0.010 and +0.014 over six
paired seeds), so a reader following the README gets a systematically lower-PR-AUC model, not an unlucky draw.
Synthetic data; one run (61.6 s wall-clock; peak memory not measured here). Independent verification re-ran
`readme_order.py` and got output identical to `readme_order.json`.

**E6. Provenance stamp** (`probes.py provenance`): with `data/processed` unchanged, `config.data_source()` returns the
synthetic stamp with no file at `RAW_CSV` and "PaySim (Kaggle ealaxi/paysim1)" after a one-line file is written
there. Deterministic.

**E7. Scorecard ranking** (`probes.py scorecard_nan`): on the old source `rank()` raised `IntCastingNaNError` for a
frame with one NaN `cf_distance`; on this branch the NaN ranks last.

**E8. The two ECE implementations** (`probes.py ece_equivalence`: `calibration.expected_calibration_error` and
`benchmark.metrics.ece`, equal-width bins): maximum absolute difference 0.0 over 2,000 random cases including scores
on bin edges. Duplicated, not divergent.

**E9. `fraud-tune` keeps rejected parameters**: the strict expected-failure test stubs the search so that the default
wins; afterwards `tuning.md` says "Default kept" and the parameters file still holds the previous run's
`learning_rate`. Deterministic.

## Claims invalidated

| Claim (where) | What the code does | Strength |
|---|---|---|
| "Missing artifacts are named, not hidden" (`report.py`); "Sections whose artifact is missing say so instead of being silently dropped" (`model_card.py`); "Where an artifact is missing the section says so" (`threat_model.py`); "a section it cannot find says 'not run' instead of quietly disappearing" (ARCHITECTURE.md) | 15 of 24, 21 of 25 and 7 of 11 artifacts vanished silently (now fixed) | convincing (exhaustive, deterministic) |
| "There is no second definition of the model's input anywhere in the codebase" (ARCHITECTURE.md) | `train.load_split` plus 7 hand-written `reindex` alignments; identical scores today | convincing for the code; harmless in effect today |
| "each module independent" for the trust layer (ARCHITECTURE.md) | independent as artifacts; as code, 15 imports between measurement modules and one lazy cycle | convincing |
| Reports are stamped with the data source "so synthetic numbers cannot be mistaken for PaySim numbers" (ARCHITECTURE.md rule 3) | the stamp is a file-existence test on `data/raw` | convincing |
| The documented order: README quick start (`make splits && make train && make evaluate`, then `make tune`, with no retrain) and `make real` (`train tune evaluate ...`), presented as producing the tuned model; `make real`: "REPORT.md, MODEL_CARD.md and THREAT_MODEL.md are regenerated" | neither order applies the tuned parameters to the model it evaluates; `make real` writes the documents before feedback and poison. The README comment "fraud-train applies the winner" is itself true (train applies the file on its next run); what fails is that the documented order never trains again | convincing (code and Makefile) on a clean checkout; size: E5 (one seed, 58 test frauds) |
| Model card text: "Re-run `make trust` (every trust module, then this card and REPORT.md)" | `make trust` omits ablation, experiments, release, feedback and poison | convincing |
| AUD-39: "Still open: monitor.REFERENCE_PATH binding" | understated: 38 such constants in 34 modules (contained today, E1) | convincing |

## Claims that survived

- **The documents compute nothing about the model**: `model_card`, `report` and `threat_model` read JSON only and
  import no scikit-learn (on this branch also `report`/`lineage` for the artifact registry).
- **One threshold-tuning implementation**: `evaluate.tune_threshold`, 9 callers, no copies.
- **No import cycle at module level**; `config` is a pure sink (fan-in 49, fan-out 0).
- **The two ECE functions agree exactly** (E8).
- **Error handling is deliberate**: no bare `except`; the three broad handlers fall back visibly (the explanation
  method is recorded, a failed transfer experiment is marked "not run", the site omits only the fingerprint).
- **Dead code is negligible** as far as a name-based count can tell: one unused constant, one test-only helper, one
  unused load (removed). The count treats any matching string constant as a reference, so it can only under-count
  dead code.
- **The test suite does not write into the repository outside tool caches** (E1; it does create `.hypothesis/`).

## Recommendations, ranked

Impact = what it protects; risk = chance the change breaks something; effort in hours for this code base.

| Rank | What | Why | Risk | Effort |
|---|---|---|---|---|
| 1 | Put `tune` before `train` in `make real` and in the README quick start (or have `fraud-tune` retrain the winner), and make `fraud-tune` write exactly what this search chose instead of `{**existing, **chosen}`. The reorder was made after this review (the README quick start in `a5bfe11`, `make real` in `221c108`, both 26 December); the `fraud-tune` change is still open (ARC-05). | The documented pipeline otherwise evaluates a model nobody tuned (ARC-04, ARC-05; E5); every headline depends on it. | low | 0.5 |
| 2 | Run the documents last and run everything they quote: add ablation, experiments, release, feedback and poison to `make trust` before `lineage` and the documents, and end it with `lineage --strict`. | The documented orders quote stale or absent artifacts (ARC-14); with ARC-01 fixed they are at least named. | low | 0.5 |
| 3 | Store the model fingerprint in `monitor_reference.json`; have `monitor`, `replay` and `/monitor` rebuild or refuse a reference whose fingerprint differs; add it to `lineage.MODEL_ARTIFACTS` and to `release.REFIT_AFTER_PROMOTION`. | Monitoring after a retrain compares the new model with the old one's scores and threshold (ARC-03). | low | 1 |
| 4 | Write `data/processed/manifest.json` in `data.py` (input path, sha256, rows, fraud rate) and derive `config.data_source()` and the datasheet from it; patch `RAW_CSV` in `tests/conftest.py`. | The stamp that keeps synthetic numbers from passing as PaySim is a file-existence test (ARC-06). | low | 1 |
| 5 | Replace the remaining 30 import-time path constants with call-time resolution (`config.under_root`), delete the 38 hand-written test redirects, and add a CI job that runs the suite in random order under `write_audit.py`. | Removes a class of test-pollution bugs instead of patching instances (ARC-07, AUD-39). | medium (27 modules, mechanical) | 3 |
| 6 | Move the constants the serving path needs (`EXPECTED_SHIFT`, `MONEY`, the attack names) to a dependency-free module, and split `ood.py` into the attached detector (`flag`) and its evaluation code. | `import api` stops loading matplotlib, shap and the training code (ARC-10): smaller image, faster cold start. | medium | 2 |
| 7 | One data-access function for the raw splits and one for "matrix aligned to a bundle" (`features.matrix`); route `train.load_split` users through them; break the `confidence` <-> `release` cycle by moving `TOLERANCE` to `config`. | Removes the latent second input definition (ARC-11) and the only cycle. | medium | 2 |
| 8 | Compute the documents' derived facts once (a `facts()` dict) instead of in each generator, and have fairness write its flag line into `fairness.json`. | 7 derived expressions exist in three copies and 14 in two, and the 1.25 line is a literal in four generated texts; copies drift apart (ARC-12). | low (golden tests now guard the text) | 2 |
| 9 | Delete `config.TRAIN_FRAC`, or use it and assert the three fractions sum to one. | A constant that does nothing invites a silent mistake (ARC-12). | low | 0.2 |
| 10 | Let only `evaluate` write `best.joblib` (`train` writes `<model>.joblib` only) and replace the 16 `bundle.get("threshold", 0.5)` fallbacks with one accessor that raises when the threshold is missing. | A half-built bundle is served and measured at an arbitrary threshold without a word (ARC-15). | low | 1 |

## Open uncertainties

- The artifact graph is static. It resolves literals, path constants, argparse defaults and other modules'
  constants per function scope, but not paths built at run time from data; every hazard listed above was confirmed
  by reading the code.
- Complexity follows McCabe as stated in Method; other tools count boolean operators and comprehensions slightly
  differently. The ranking of the top functions does not depend on that choice.
- E1 audits writes, not reads: tests that read real-repository files (the monitor reference, the Kaggle path, the
  documents' mtimes in `lineage.DOCS`) behave differently on a checkout that has them.
- E3 compares the two input definitions on the test split only; train and validation go through the same code.
- E5 is one seed. The size of the tuning effect across seeds was measured by the orchestrator (seed-conditioned
  tuning: paired gain +0.033 [0.025, 0.041] over 20 seeds on the shipped test split); this review measures only the
  documented seed.

## Reproduction

From the worktree root, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`:

```
$PY scripts/sprint/a11-architecture/archgraph.py --out experiments/results/a11-architecture/static_after
$PY scripts/sprint/a11-architecture/archgraph.py --src <sprint-base src/> --out .../static_baseline
$PY scripts/sprint/a11-architecture/missing_artifacts.py --out experiments/results/a11-architecture/missing_artifacts_after.json
$PY scripts/sprint/a11-architecture/probes.py input_paths      # also: serving, provenance, scorecard_nan, ece_equivalence
$PY scripts/sprint/a11-architecture/readme_order.py --out experiments/results/a11-architecture/readme_order.json
$PY scripts/sprint/a11-architecture/write_audit.py --out experiments/results/a11-architecture/test_writes.json -- $PY -m pytest -q -p no:cacheprovider
$PY -m pytest -q tests/test_sprint_architecture.py
```

Recorded with provenance (`fraud_detection.tracking`, commit `208e9d8`, clean tree; `fraud-registry validate
--study a11-architecture`: 6 of 6 complete) under `experiments/registry/a11-architecture/`: static architecture
metrics, missing-artifact visibility before and after, the two input definitions, the README-order run, and the two
test-suite write audits. Larger tables are in `experiments/results/a11-architecture/`.

`make_golden.py` refuses to overwrite `golden/`: the golden text is made once, from the pre-change code. When a
later change to the documents' wording is intended, regenerate the four texts from the same frozen artifacts with
`--text-only` and review their diff in the same commit; a golden failure without an intended change is a regression.

## Tests

- Full suite on this branch, under the write audit: **125 passed, 12 xfailed** (the base's 107 passed and 6 xfailed,
  plus this review's 18 tests and 6 strict expected failures), 26 min 20 s under load. Files the suite created,
  modified or deleted in the repository outside tool caches: 0 (`test_writes_after.json`; the run overlapped with
  this review's own edits: 20 files created and 7 modified by other commands while the suite ran, attributed to
  this review by path). Independent verification: 125 passed, 12 xfailed in a clean detached worktree.
- After the correction pass: one more test (`test_a_crashed_probe_is_not_an_assertion_failure`), so the module has
  19 tests and 6 strict expected failures; full-suite counts are in the correction commit.
- `ruff check src tests`: clean.
- `tests/test_sprint_architecture.py` (strict-xfail tests deselected) against a copy of the pre-change source:
  11 failed, 7 passed (passing: the 4 golden tests, the unchanged-ranks test, the no-missing-note test and the
  disparity-line guard; failing includes the dashboard import test, whose probe reported 1 `set_page_config` call
  on import before the change and 0 after). This review first wrote "10 failed, 7 passed", counting the dashboard
  test separately; independent verification measured 11 and 7.

## Status at this correction

Checked by reading `worktree-sprint` at `1431b4c`, after other studies merged (no rerun):

- `make real` (`Makefile:157`) and the README quick start (lines 62-63) still train before they tune, so ARC-04 and
  its two strict expected failures stand. A new `make reproduce` target, added by the reproducibility audit, runs
  `tune` before `train` and writes the documents after every study they quote. It is a separate target and does
  not change the two documented orders.
- `monitor.reference_path()` now resolves the reference path when called (sprint study A07, the AUD-39 remainder).
  The part of ARC-07 that says tests read the repository's own `monitor_reference.json` through an import-time
  constant no longer applies. The reference still carries no model fingerprint (ARC-03 open).

## Independent verification

An independent verifier re-ran the suite and lint in a clean detached worktree at the review's commit (`63a7e9b`):
125 passed, 12 xfailed; ruff clean; no files changed outside the owned files. It also re-ran the key probes against
the pre-change source on scratch copies. Its corrections are applied above.

| Finding | Verdict | What the verifier did |
|---|---|---|
| ARC-01 | confirmed | `missing_artifacts.py` output identical before and after; golden tests pass on both sources |
| ARC-02 | confirmed | 2 wrong `make trust` hints on the old source, 0 on the branch |
| ARC-03 | partially confirmed | mechanism confirmed; "no `make` goal writes it" was false (`make monitor` does); impact not measured. Downgraded to LOW |
| ARC-04 | confirmed | `readme_order.py` output identical (0.8547 vs 0.8887); seed-42 orchestrator row agrees; one seed, 58 frauds, clean checkout |
| ARC-05 | confirmed | `tune.py` `{**existing, **chosen}` read; strict xfail holds |
| ARC-06 | partially confirmed | mechanism confirmed; the `make real` mis-stamping consequence is an untested prediction with two mitigations. Downgraded to LOW |
| ARC-07 | confirmed | 38 constants in 34 modules before, 30 in 27 after (independent regex count) |
| ARC-08 | confirmed | reverting only `scorecard.py` fails the NaN test with `IntCastingNaNError` |
| ARC-09 | confirmed | reverting only `dashboard.py`: 1 `set_page_config` call on import; AppTest still drives the app |
| ARC-10 | partially confirmed | import chain confirmed by reading; module counts not re-run |
| ARC-11 | not checked | call sites spot-checked; the 3.3e-16 probe not re-run |
| ARC-12 | partially confirmed | `TRAIN_FRAC` unread (grep); duplication counts not re-derived |
| ARC-13 | confirmed | no test referenced `model_card` at the base |
| ARC-14 | partially confirmed | Makefile orders confirmed; the `monitor_reference.json` clause was corrected (see ARC-03) |
| ARC-15 | confirmed | 16 `get("threshold", 0.5)` sites in 14 files |
| ARC-16 | confirmed (outside tool caches) | clean re-run: only `.hypothesis/` (49 files) created; `git status` clean |
| ARC-17 | not checked | ECE probe not re-run |

Also corrected: "10 failed, 7 passed" became 11 and 7. The README row in Claims invalidated now names the order, not
the true sentence "fraud-train applies the winner". The untraceable "peak RSS 410 MB" was removed, and
`datasheet.py:51` became `:55`. A test weakness was fixed: the two subprocess tests asserted `returncode == 0`, so
an import crash would also have satisfied the strict xfail on serving imports. They now raise `RuntimeError`, and
`test_a_crashed_probe_is_not_an_assertion_failure` pins this. Not completed by the verifier: a `--runxfail` run of
the six strict expected failures, and an in-memory document build from the baseline `models/`.

The verifier's overall recommendation: **merge with fixes**. The code changes are correct. The fixes needed were
wording in this document and the one test hardening above.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this review. The dated section
[Status at this correction](#status-at-this-correction) is left as written: it describes `worktree-sprint` at
`1431b4c`, before both merges named below.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| EVALUATION-04, ENGINEERING-08 | Summary, item 2 | The orchestrator's +0.033 is labelled as the tuning gain on the shipped test split, and A01-05's fresh-data gain (+0.010 to +0.014) is added | `experiments/results/orchestrator/seed_optimism.log` (test PR-AUC, seeds 0-19: mean gain 0.0328 [0.0250, 0.0411]); `docs/deep_methodology_audit.md`, A01-05 (six paired seeds, models trained on the shipped split, two fresh pools of 1,170 frauds: +0.010 [-0.001, +0.020] and +0.014 [0.011, 0.018]) |
| EVALUATION-04, ENGINEERING-08 | Experiments, E5 | The same label, and A01-05's two fresh-pool gains in parentheses | as above |
| EVALUATION-04 | Open uncertainties, the E5 bullet | "on the shipped test split" added to the orchestrator's 20-seed gain | `seed_optimism.log` |
| ENGINEERING-02 | Summary, item 2 | "**Open**" became "**Fixed after this review**", naming the two merges | `Makefile:163` (`real: data splits tune train evaluate ...`); the merge `221c108` (`git diff 221c108^1 221c108 -- Makefile tests/test_sprint_architecture.py`: `tune` moved before `train`, ARC-04's strict xfail removed); README.md's quick start before and after the merge `a5bfe11` (`make train` before `make tune` at lines 62-63, `make tune` first at lines 118-119) |
| ENGINEERING-02 | Findings, ARC-04 | Status "open, new" became "fixed after this review (...); new"; the reproduction cell says the strict xfail is an ordinary test since the fix | as above; `tests/test_sprint_architecture.py:257` carries no marker |
| ENGINEERING-02 | Summary, item 4 | "as written it would evaluate an untuned model and write the documents before feedback and poison run" became "as written at this review it would evaluate an untuned model (fixed in `221c108`, 26 December; item 2) and write the documents before feedback and poison run (...; the second still holds, ARC-14)" | `Makefile:163` (`real: data splits tune train evaluate trust replay feedback poison`: `tune` before `train`, and `trust` writes the model card, threat model and report before `feedback` and `poison`); `tests/test_sprint_architecture.py:262` (ARC-14's strict xfail, still marked) |
| ENGINEERING-02 | Recommendations, rank 1 | A sentence added: the reorder was made after this review (the README quick start in `a5bfe11`, `make real` in `221c108`); the `fraud-tune` change is still open (ARC-05) | as for the summary, item 2; `src/fraud_detection/tune.py:116` still writes `{**existing, **chosen}`, and ARC-05's strict xfail (`tests/test_sprint_architecture.py:223`) is still marked |
