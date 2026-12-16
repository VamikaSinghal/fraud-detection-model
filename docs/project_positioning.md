# Project positioning: what this repository shows, to whom, and what to change

_Sprint specialist A20 (portfolio and product engineer). Started on `sprint/a20-portfolio` from the sprint branch at
`31ce390`, interrupted three times, and finished on `sprint/a20-portfolio-r4`, which contains the sprint branch at
`94907c2`. The clean-copy runs of section 3 are of this branch at `c598b08`, whose `src/` is the sprint branch's at
`1431b4c`; the sprint commits merged since change two docstrings, the threat model's wording and a bootstrap the
scorecard did not use, none of which changes a number measured here.
Every model number here is on the project's **synthetic PaySim-shaped data** (`fraud_detection.synth`, 300,000 rows,
0.13% fraud; test split 45,000 rows with 58 frauds, so one fraud is 1.7 recall points) unless a line names another
dataset. Nothing was downloaded, no real PaySim exists here, and no language model was called. Every number comes from
a command in [section 14](#14-reproduction) or from the file named next to it. The machine was shared with other
agents throughout (load average 10 to 21 on 8 cores), so every timing below is an upper bound for an idle laptop._

## 1. Summary: what matters most

1. **The old README quick start did not reproduce the README; the corrected one reproduces the model and the strict
   lineage check, but not the whole summary block.** In the old order (train, evaluate, then tune) the evaluated model
   is the untuned default: test PR-AUC 0.8547, precision 0.7385, recall 0.8276 at threshold 0.2471, against the
   published 0.8887, 0.5761 and 0.9138 at 0.6053 (ARC-04 and REP-02, reproduced here from a clean copy of the merged
   head). The rewritten quick start (tune, train and evaluate, the trust modules, release, feedback,
   poison and bench, then the documents) gives the published model numbers exactly on a clean copy of this branch:
   0.8887, 0.5761 and 0.9138 at 0.6053, with 53 frauds caught and 39 false positives, and the same data and model
   fingerprints as the reproducibility audit's independent run; `make lineage STRICT=1` exits 0. All 41 pipeline
   commands exit 0. Of the six "use what it built" commands four exit 0 at once, `make demo` does once this branch's
   own check script is fixed, and `make monitor` exits 2, which is how it reports an alert. What the run does not
   reproduce is the committed summary block: 8 of its 24 bullets come out different, because sprint commits changed
   the code that writes them after the block was last regenerated (A20-10).
2. **CI was red at `31ce390` (A20-01; fixed by the orchestrator in `ea1d1f0`).** On a clean copy of `31ce390` the CI
   test step gave 2 failed, 264 passed, 32 xfailed: two strict expected-failure markers in
   `tests/test_sprint_defenses.py` passed because commit `9e70ce6` had fixed what they pinned. On a clean copy of
   this branch at `4ed7b3d` the whole workflow is green: lint, 718 passed, 4 skipped, 44 xfailed, and every smoke
   step exits 0.
3. **Running the features notebook silently changes every downstream number (A20-02, new).**
   `notebooks/02_features.ipynb` ends by rewriting `data/processed/{train,val,test}.parquet` with `data.split` alone:
   the same rows, but none of the six account-history columns `make splits` adds. Nothing fails afterwards, because
   `features.engineer` recomputes history inside each split, so a test transaction stops seeing its accounts' earlier
   train and validation rows. Destination history differs on 43.4% of test rows and 56.9% of test frauds; the
   shipped model's test PR-AUC falls from 0.8887 to 0.8512 (paired bootstrap interval of the difference [-0.071,
   -0.012]) and the deployed rule blocks 8 frauds instead of 12; models retrained on the notebook's splits lose 0.044
   to 0.057 PR-AUC on each of three seeds. Executed in a finished clean copy, the notebook did rewrite all three
   files, and the only check that noticed was `make lineage STRICT=1`, which then reported 23 stale artifacts.
4. **The Docker image serves less than the README promised (A20-03, new).** The Dockerfile copies only
   `models/best.joblib`. In that layout `GET /monitor` answers 503 for good: its message says to run
   `fraud-monitor --reference`, which fails inside the image with `FileNotFoundError` because the image has no
   `data/`; and `evasion_risk` is always null (`/health` reports `"ensemble": false`). Shown in-process with the real
   app on the merged head's artifacts (`image_smoke.py`), and pinned by a strict expected-failure test.
5. **The hand-written README repeated eight claims the project's own audits had already invalidated**, among them a
   "privacy-safe" request log (AUD-21), disagreement that "doubles as an evasion detector" (AUD-11), a stack that
   "moves the boundary ten times further away" (AUD-13), a gate that "rejects any note that cites a number not in the
   evidence" and "106 tests". All are fixed and each is guarded by a test that fails on the old README (A20-04,
   A20-05). One correction of this branch's own earlier wording: the gate's independent-corpus figure (28% of bad
   notes caught) is now given next to the sprint verifier's 71% for the kinds of error the gate claims to check.
6. **For a reader, the strongest asset is the self-audit, not the model.** The five most convincing results a
   reviewer can check in minutes ([section 7](#7-the-five-most-impressive-verifiable-results)) are about how the
   project tested itself: a zero-false-positive bookkeeping signature in the data (227 of 390 frauds, 0 of 299,610
   legitimate rows), a deployed decision that blocks 12 of 58 frauds where the headline says 91% recall,
   reproducibility from a clean copy, causality checks for the history features, and a hardened API. The biggest
   liability is breadth without depth: about twenty trust modules on one synthetic dataset, several of which do not
   pay for themselves at the deployed decision unless an analyst review is nearly free
   (`docs/defense_effectiveness_audit.md`).

## 2. Method

- **Literal runs.** `scripts/sprint/a20-portfolio/clean_copy.sh` exports a commit with `git archive` (tracked files
  only: no `data/`, `models/`, figures or logs, as after `git clone`) into a throwaway git repository.
  `run_steps.sh` then runs a step list there, one process at a time, recording exit code, wall seconds and peak
  resident memory (`/usr/bin/time -l`), and keeps going after a failure so one broken command does not hide the
  others. `make X` was replaced by the command the Makefile runs for X and `uv run` by the sprint wrapper; `make` and
  `uv` themselves were not run (the virtualenv is shared). `test_step_lists_run_what_the_makefile_and_ci_run` checks
  that translation mechanically against the Makefile and `pyproject.toml`. Step lists: `tune_first.steps` (this
  branch's README quick start, including the "Then use what it built" commands), `quickstart.steps`
  (`docs/QUICKSTART.md`), `literal_core.steps` (the first four commands of the old README, in its order) and
  `ci_replica.steps` (`.github/workflows/ci.yml`).
- **Start-up checks.** `serve_smoke.py` starts `uvicorn fraud_detection.api:app --reload` exactly as `make serve`
  does (on a free port), calls `/health`, `/version`, `/docs`, `/predict` (with and without SHAP reasons),
  `/predict/batch` and `/monitor`, and stops it. `demo_smoke.py` runs the Streamlit dashboard once through
  Streamlit's headless test runner and starts `streamlit run` headless (usage statistics off) until its health
  endpoint answers. `notebooks_smoke.py` executes the five notebooks with nbclient in the finished clean copy and
  hashes the processed splits around each one.
- **Product checks.** `image_smoke.py` rebuilds the Docker image's file layout (what the Dockerfile copies, what
  `.dockerignore` excludes) and calls the real FastAPI app in-process against it and against the full repository
  layout. Docker itself is not installed here, so no image was built.
- **Numbers.** `facts.py` measures the deployed decision on the test split (`predict.score` with the bundle the
  corrected quick start built), the generator's bookkeeping signature and the size of the project at the sprint
  head. `notebook_split_skew.py` measures the notebook's effect in memory, with a paired, class-stratified bootstrap
  (1,000 resamples) over the same 45,000 test rows, and paired retrains on three seeds.
- **Claims.** Every hand-written number in the README was checked against the artifact, report or registry record
  it comes from; `tests/test_sprint_portfolio.py` turns those checks into tests that read tracked files only.
- **Perspectives.** Sections 5 to 9 are judgement. Each point cites the measurement or audit finding it rests on.
- **What was lost.** The first agent also ran the old README's whole quick start in its own order on a clean copy of
  `31ce390`. Its result folder was git-ignored and did not survive the restarts, so nothing here cites it; the same
  facts are cited from `literal_core` (re-run at the merged head) and from REP-02 and the sprint baseline.

## 3. The README quick start, run literally

Six clean-copy runs, each from `git archive` of the commit named, with the sprint wrapper in place of `make` and
`uv` (section 2). Every step's exit code, wall time, CPU time and peak memory is in
`experiments/results/a20-portfolio/runs.md` (and `runs.json`); the logs stay in the git-ignored `runs/` folder.

| Run | Commit | What it ran | Steps | Non-zero exits | Wall time | Largest peak memory | HGB on the test split |
|---|---|---|---|---|---|---|---|
| `tune_first` | `c598b08` | this branch's README quick start, both blocks | 47 | `monitor` 2 (an alert verdict, by design); `demo` 1 (the check script's bug; 0 when re-run) | 1,899 s | 499 MB | 0.8887 / 0.5761 / 0.9138 at 0.6053 (TP 53, FP 39) |
| `quickstart` | `0057372` | `docs/QUICKSTART.md` | 8 | none | 150 s | 445 MB | 0.8887 / 0.5761 / 0.9138 at 0.6053 |
| `literal_core` | `0057372` | the old README's first four commands, in its order (train before tune) | 4 | none | 30 s | 464 MB | 0.8547 / 0.7385 / 0.8276 at 0.2471 (TP 48, FP 17) |
| `ci_31ce390` | `31ce390` | `.github/workflows/ci.yml`: lint, tests, benchmark smoke, 60,000-row smoke pipeline | 20 | `pytest` 1: 2 failed, 264 passed, 32 xfailed | 302 s | 340 MB | smoke data only |
| `ci_wip_373d705` | `373d705` | the same workflow on this branch mid-way | 20 | `pytest` 1: 3 failed, 712 passed, 4 skipped, 43 xfailed | 537 s | 830 MB | smoke data only |
| `ci_4ed7b3d` | `4ed7b3d` | the same workflow on this branch, finished | 20 | none: 718 passed, 4 skipped, 44 xfailed | 373 s | 876 MB | smoke data only |

The three failures at `373d705` were this branch's own checks failing on its unfinished state: two caught the
placeholders and a reference to a folder that does not exist in this document, and one was a test of the
quick-start order not yet updated for the "use what it built" block. Nothing else failed on a clean copy, and the
rest of the workflow (the benchmark smoke run and the 17-step smoke pipeline) exited 0. At `4ed7b3d`, which
differs from this branch's last commit only in this document and the run summaries, every step passes.

**The corrected quick start, command by command** (`tune_first`; the machine's load average was 10 to 21):

| README command | Exit | Wall s | What happened |
|---|---|---|---|
| `make synth` | 0 | 4 | 300,000 rows, 0.1300% fraud; the CSV is byte-identical to the sprint baseline's (SHA-256 `ccd154d720c0…` in `experiments/baseline/2026-11-28-4e2fb2f/snapshot.json`) |
| `make splits INPUT=data/raw/synthetic.csv` | 0 | 4 | 210,000 / 45,000 / 45,000 rows |
| `make tune` | 0 | 235 | validation PR-AUC 0.8859 for the best of 13 trials (trial 0, the default, 0.8126) |
| `make train && make evaluate` | 0, 0 | 37, 19 | the published numbers, to the fourth decimal |
| `make ablation && make experiments` | 0, 0 | 181, 87 | |
| `make trust` | 0 (23 steps) | 614 | 17 modules, then the six documents |
| `make release CHALLENGER=models/hardened.joblib` | 0 | 10 | verdict hold |
| `make feedback && make poison` | 0, 0 | 272, 340 | the two slowest steps |
| `make bench` | 0 | 49 | median 93 ms per single decision on the loaded machine |
| `make datasheet lineage model-card threat-model report site` | 0 (6 steps) | 20 | |
| `make lineage STRICT=1` | **0** | 2 | 0 stale, 0 missing; model fingerprint `311e9a1710b77be5`, data `f898d7356c993eb5`, the same as the reproducibility audit's independent run |
| `fraud-predict new.csv scored.csv` | 0 | 5 | 1,020 rows with 20 frauds (`make_sample_csv.py`: the README leaves `new.csv` to the reader); 18 flagged at the raw threshold; decisions 990 legit, 29 review, 1 fraud; 12 routed to review as out of distribution |
| `make narrate INPUT=new.csv` | 0 | 6 | 30 template case notes (written to the git-ignored case-notes file under `reports`) |
| `make monitor BATCH=new.csv` | 2 | 5 | verdict alert (below) |
| `make serve` | 0 | 8 | all five routes of `api.py` answered 200, plus the generated `/docs`: `/health`, `/version`, `/predict` with and without reasons, `/predict/batch`, and `/monitor` (because `make monitor` had written the reference) |
| `make demo` | 1, then 0 | 1, then 182 | below |
| `make runs` | 0 | 0 | one training run, its commit marked `*` (modified tree): A20-11 |

What failed, and why:

- **`make monitor` exits 2 by design**: `fraud-monitor` exits 2 on an alert verdict (`monitor.py`), so `make`
  reports an error. The verdict had two separate causes. The sample has 15 times the base fraud rate, so the alert
  rate was 1.76% against the reference's 0.20% (z = +10.1), which a monitor should flag. And history is computed
  within the 1,020-row batch, so `dest_prior_txns_24h` (PSI 3.66) and `destIsNew` (PSI 0.77) alone exceed the 0.25
  alert line, whatever the traffic did: the known AUD-32 (A07 measured a median PSI of 10.5 on 1,000-row windows).
  The served API shows the same: `/monitor` after 20 test rows gives an alert with `dest_prior_txns_24h` PSI 3.66.
- **`make demo` exit 1 was this branch's fault**: Streamlit's test runner resolves a relative script path against
  the calling file, so `demo_smoke.py` looked for the dashboard under `scripts/`. Fixed and re-run in the same
  finished copy: the dashboard ran without an exception (raw score 0.9982, calibrated 86.67%, decision review,
  conformal set {fraud}, all 15 sections), and `streamlit run` answered its health check after 1.1 s. The first
  exit code stays in the step table and the re-run is listed next to it (`runs/tune_first/reruns.tsv`); the 182 s
  include about 170 s of waiting for a compute slot.
- **Not run**: `make setup` (`uv`), `make docker` (no Docker here: A20-03 replays the image's layout instead), the
  Kaggle path, and `make test` as such (the suite ran in the CI replica above).

What the run does not reproduce is the committed README summary block. Regenerated last, its data line and 16 of its
24 bullets are identical to the committed text and 8 differ, all written by code that sprint commits changed after
the block was last regenerated (A20-10).

Afterwards the five notebooks were executed in the same finished copy (`post_runs.sh`): all five ran without error
(01 4.6 s, 02 8.0 s, 03 50.9 s, 04 11.5 s, 05 2.5 s). Notebook 02 rewrote all three processed splits (A20-02), and
`fraud-lineage --strict` then exited 1 with 23 artifacts stale (`lineage_after_notebooks.log`), the only check that
noticed (A20-09).

Timings. On this machine the slow modules took 1.5 to 2.5 times as long as in the sprint baseline (tune 235 s
against 111, ablation 181 against 81, feedback 272 against 176, poison 340 against 203), and privacy five times (90
against 17). The 41 pipeline steps took 1,874 s here and 893 s in the baseline; no step needed more than 0.5 GB.
`docs/QUICKSTART.md`'s path took 150 s.

## 4. Findings

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| A20-01 | MEDIUM (at `31ce390`) | The CI test step was red at `31ce390`: strict expected-failure markers passed | Clean copy of `31ce390`: `2 failed, 264 passed, 32 xfailed`; the failures were `[XPASS(strict)]` for `test_report_summary_does_not_say_ood_catches_combined_attack` and `test_model_card_does_not_say_ood_catches_combined_attack` in `tests/test_sprint_defenses.py`, whose bug commit `9e70ce6` fixed. CI runs `pytest` before anything else (`.github/workflows/ci.yml`), so it failed there | `COMMIT=31ce390 bash scripts/sprint/a20-portfolio/run_all.sh DIR ci`; `runs.json` (`ci_31ce390`) | fixed by the orchestrator in `ea1d1f0`; the replica of this branch at `4ed7b3d` is green (section 3) |
| A20-02 | MEDIUM | `notebooks/02_features.ipynb` rewrites `data/processed/` without account history; every later step silently uses different features | Same rows, none of the six history columns. Destination history differs on 43.4% of test rows and 56.9% of test frauds. Shipped model: PR-AUC 0.8887 to 0.8512, paired 95% interval of the difference [-0.0706, -0.0117]; recall 0.9138 to 0.8793 ([-0.0862, 0.0000]); the deployed rule blocks 8 frauds instead of 12 and reviews 428 legitimate rows instead of 483. Retrained on each version's splits (seeds 0 to 2): -0.049, -0.057, -0.044. Executed in a finished clean copy, the notebook rewrote all three files | `$PY scripts/sprint/a20-portfolio/notebook_split_skew.py --boot 1000 --retrain-seeds 0 1 2`; `test_notebook_02_writes_the_same_split_files_as_make_splits` (strict xfail) | open, new (notebooks not owned; no audit examined them: `docs/reproducibility_audit.md` says so) |
| A20-03 | MEDIUM | The Docker image cannot serve `/monitor` and never returns `evasion_risk` | `Dockerfile` copies `models/best.joblib` only and `.dockerignore` drops `data` and the rest of `models/`. Replayed in-process with the real app and the merged head's artifacts: in the image layout `GET /monitor` answers 503 ("no monitoring reference; run fraud-monitor --reference") and that command fails there with `FileNotFoundError` (no `data/processed/val.parquet`); `/health` reports `ensemble: false` and `/predict` returns `evasion_risk: null`. In the repository layout: 200, and `evasion_risk` "low" | `$PY scripts/sprint/a20-portfolio/image_smoke.py`; `test_monitor_endpoint_works_in_the_docker_image_layout` (strict xfail) | open, new (Dockerfile not owned; ARC-03 covers the reference's missing model identity, not its absence from the image); README says so |
| A20-04 | LOW | The README's hand-written text repeated eight claims the audits had invalidated | "privacy-safe request log" (AUD-21), "doubles as an evasion detector" (AUD-11), "moves the boundary ten times further away" (AUD-13), "rejects any note that cites a number or a signal not in the evidence" (AUD-24; 27.7% of 1,074 bad notes caught on A10's independent corpus, 71% of the kinds the gate claims to check), "fraud-train applies the winner" (ARC-04), "a strict mode for CI" (CI runs `fraud-lineage` without `--strict`), "Fraud detection on the PaySim mobile-money dataset" as the opening line (every artifact is synthetic), "106 tests" | `test_readme_hand_written_text_drops_claims_the_audits_contradict` (8 cases; fail on the old README) | fixed |
| A20-05 | LOW | Smaller README inaccuracies | Layout omitted `adaptive_attack.py`, `research_dashboard.py`, `stats.py`, `tracking.py`; the benchmark said every dataset gets an entity-grouped split (only the two simulators have entities), "warm-start fine-tuning mostly hurts" (8 of 18 settings hurt, 2 help, 8 no clear gain), and filed "cost-tuned threshold beats 0.5" and "no decay" under "inconclusive" although both hold on 2 of 4 datasets | `reports/benchmark_datasets.md`, `reports/benchmark_transfer.md`; `test_readme_layout_*`, `test_readme_transfer_counts_match_the_committed_report` | fixed |
| A20-06 | MEDIUM (confirmed) | The old README order evaluates an untuned model | Train before tune, merged head: HGB test PR-AUC 0.8547, P 0.7385, R 0.8276 at 0.2471 (48 of 58 frauds, 17 false positives); tune first: 0.8887, 0.5761, 0.9138 at 0.6053 | `run_all.sh DIR literal_core quickstart`; `runs.json` | confirmed prior (ARC-04, REP-02); README fixed; `make real` still trains before it tunes and `make all` never tunes (ARC-14) |
| A20-07 | LOW (confirmed) | The old README order writes the documents before the modules they quote, so `make lineage STRICT=1` exits 1 | Sprint baseline (`.claude/sprint/baseline/steps.tsv` in the orchestrator's worktree): `lineage_strict` exit 1 after release, feedback, poison and bench ran past the documents; REP-02: stale model card, report and README summary. Corrected order at the merged head: `make lineage STRICT=1` exits 0 (0 stale, 0 missing) | `run_all.sh DIR tune_first`; `runs.json` | confirmed prior (baseline snapshot, ARC-14, REP-02); README fixed |
| A20-08 | LOW | `pyproject.toml` describes the project as "Logistic Regression, Random Forest and XGBoost" | XGBoost cannot load here (`XGBoostError`: libomp missing) and HistGradientBoosting is the selected model in every run; where xgboost does load it changes the selected model (REP-01) | `pyproject.toml:4`; `train.py` prints "xgboost unavailable" | open, new (file not owned) |
| A20-09 | LOW | The notebooks are outside every check | No test, CI step or Makefile target executes a notebook, and no audit examined them (`docs/reproducibility_audit.md`). Executed here in the finished clean copy, all five run without error (4.6, 8.0, 50.9, 11.5 and 2.5 s); 02 rewrote the three processed splits (A20-02), after which `fraud-lineage --strict` exits 1 with 23 stale artifacts, the only check that noticed | `notebooks_smoke.py` (run by `post_runs.sh`); section 3 | open, new (notebooks and CI not owned); they run today, so the risk is silent drift such as A20-02, not breakage |
| A20-10 | LOW (confirmed) | The README said its quick start "reproduces the summary below"; at the merged head it reproduces the model, not the block | Clean copy of `c598b08`, documents regenerated last: the data line and 16 of 24 bullets are identical to the committed block; 8 differ (Explanations, Fragility, Lineage, Novelty, Privacy, Release gate, Safety mechanisms, Time). The block has not changed since `8eb1d49` (27 November), and each of the eight is written by code a later commit changed: the wording (`7dc185f`, `9e70ce6`), the attacks the hardened model trains on (`879b5e7`), PSI for binary features (`2cb81ec`), membership inference over all 273 training frauds instead of 58 (A08) and content-based fingerprints (`6aad858`). REP-02 counted 7 of 24 at its head | `run_all.sh DIR tune_first`; `summarize.py` (`runs.json`, `readme_summary_vs_committed`) | confirmed prior (REP-02); README wording fixed; the block itself is regenerated output and was not touched |
| A20-11 | LOW | The run log marks every documented run from a fresh clone as run from a modified tree | `runlog.git_dirty` (and `tracking.git_state`) call the tree dirty when any tracked file differs, and `make tune` rewrites the tracked `reports/tuning.md`, whose Seconds column changes every run, before `make train` writes its entry. In `tune_first`, `make runs` lists the clone's only training run with its commit marked `*`; inspected after the run and the notebooks, the copy had 20 tracked files that differed from the commit (the five documents and 15 reports). So the flag REP-08 added cannot tell a run of committed code from a run of edited code, and a registry record made in a tree where the pipeline ran draws a dirty-tree warning from `fraud-registry validate` | `test_run_log_does_not_call_a_fresh_clone_dirty_because_the_pipeline_rewrote_a_report` (strict xfail); `make runs` in the finished copy | open, new (`runlog.py`, `tracking.py` not owned); `docs/EXPERIMENT_GUIDE.md` says how to work around it |

Severity is about what a reader of the repository would conclude: A20-02 and A20-03 change numbers or features a
user relies on without any error; A20-01 turned CI red and blocked the sprint's own commit rule; A20-09 leaves a path
users follow outside every check, and A20-11 empties a provenance flag of meaning; A20-04, A20-05 and A20-10 are
documentation that contradicted evidence already in the repository.

## 5. Resume framing

**One bullet** (it states the data and puts the self-audit, the most defensible part, first):

> Built a fraud-detection pipeline in Python (scikit-learn, FastAPI) on synthetic PaySim-style data and audited its
> own claims with reproducible control experiments, finding that about half the headline PR-AUC disappeared once
> the data generator booked balances the same way for fraud and legitimate rows, and that the deployed decision
> blocked 12 of 58 test frauds automatically; turned each finding into a fix or a pinned regression test.

Each number in it is checkable: "about half" is 0.829 to 0.368 mean test PR-AUC when the generator books balances
the same way for both classes (DR-03 in `docs/data_realism_audit.md`, three seeds, paired differences -0.42 to
-0.50 with intervals excluding zero); 12 of 58 is `facts.py`. "Turned each finding into a fix or a pinned test" is
true of the findings the audits marked fixed or pinned; many proposals remain open (`docs/critical_issues.md`), so
do not write "fixed every issue".

**Short project description** (for a portfolio page or a cover letter):

> A fraud classifier for PaySim-style mobile-money transfers with a trust layer: evasion attacks and adversarial
> training, calibration with an analyst-review band, drift and label-free monitoring, explanations, privacy and
> fairness audits, and a champion/challenger release gate, served through FastAPI with a Streamlit demo, plus a
> four-dataset benchmark that includes one real, anonymized card dataset. The headline results are on a
> 300,000-row synthetic dataset, and the project's audits document, with reproducible control experiments, where
> they hold and where they do not.

What not to write: any recall or PR-AUC without "synthetic"; "detects evasion"; "production-ready"; "6M
transactions"; a list of every module. Interviewers will ask who did the audits, and the sprint audit documents
name the AI agents that wrote them ("Sprint specialist A17", "Sprint agent a13-security"). Saying so up front, and
explaining which findings you checked, accepted or rejected and why, turns that into evidence of judgement; letting
someone discover it does the opposite.

## 6. Five perspectives

Each perspective lists what is genuinely impressive, what is complexity without payoff, what raises red flags, and
the three changes that would most improve the impression.

### 6a. Senior ML engineer

- **Impressive.** One definition of the model input (`features.matrix`) shared by training, serving and every module:
  the second definition (`train.load_split`) gives identical scores to 3.3e-16 (`docs/architecture_review.md`).
  History features with causality oracles (truncation, future rewrite, label permutation) and a bit-exact
  truncation test (`docs/deep_methodology_audit.md`, `tests/test_sprint_methodology.py`). Deterministic data, an
  artifact contract (JSON for machines, Markdown for people), operating points chosen on validation after the
  audit fixed three that used test labels (AUD-01, AUD-03, AUD-29), frozen benchmark test sets, a no-overwrite
  provenance registry, and open issues pinned as strict expected failures.
- **Complexity without payoff.** Added to the plain threshold on the test split, the OOD override sends 19 frauds
  the model already blocked and 379 legitimate rows to review and rescues no missed fraud (A05-02, reproduced by
  the sprint verifier). At an assumed review cost of a quarter of a false block, the deployed decision costs +104
  [+72, +132] more than a plain validation threshold over five seeds (A05-01); the repository defines no review
  cost, and with free reviews the sign reverses (-27 [-57, -1], `experiments/results/a05-defenses/sensitivity.csv`),
  so that result is conditional on the assumption (`docs/defense_effectiveness_audit.md`). Valid conformal sets cost
  618 against the isotonic band's 30 (`docs/critical_issues.md`). The ensemble's `evasion_risk` is a proxy for the
  score (AUD-11) and is not in the decision path. The release gate promoted equivalent retrains 0 times in 120
  (STAT-01). Four generated documents plus a site and a research dashboard restate the same numbers.
- **Red flags.** The headline recall (0.91) is a raw threshold that is not deployed; the deployed rule blocks 12 of
  58 (AUD-09). Serving computes history from the request alone, so API recall is 0.845 (AUD-25). Early stopping on
  about 27 held-out frauds makes the model seed matter: PR-AUC on fresh data 0.873 to 0.912 by seed on the shipped
  split, and 0.79 to 0.92 on another random split (A01-15, as corrected by the sprint verifier). The test split has
  steered many decisions (AUD-23).
- **Three changes.** (1) Make the deployed three-way decision the headline, with one review budget shared by the
  band and the OOD detector, chosen on validation (AUD-09, AUD-26). (2) Remove the train/serve skew (a history store
  or no history features, AUD-25) and the early-stopping seed sensitivity (patience 200 or fixed rounds, A01-15).
  (3) Freeze everything and evaluate once on real data (PaySim or IEEE-CIS).

### 6b. Research-internship interviewer

- **Impressive.** A control experiment for almost every claim: score-matched disagreement (AUD-11), a null replay
  that raises the same alarms (AUD-12), bookkeeping-consistent variants of the generator that halve the PR-AUC
  (`docs/data_realism_audit.md`), leave-family-out hardening (`docs/defense_effectiveness_audit.md`), interval
  coverage checked against 18 million fresh rows (`docs/statistical_reliability_audit.md`). Verdicts are reported
  as holds, contradicted or inconclusive, and the negative results are kept.
- **Complexity without payoff.** Breadth over depth: about twenty trust modules, none pushed to a result that
  stands on its own. The novelty audit found every component established and the contribution to be the
  combination, a case study rather than a method (`docs/research_novelty_audit.md`).
- **Red flags.** A self-written simulator is the main dataset, and its artifacts drive several findings (AUD-20).
  Many comparisons are single runs on 58 frauds (AUD-17). The volume of audit text (13,569 lines of
  Markdown in `docs/` at the sprint head) invites the question of authorship and of whether the candidate can defend
  each number.
- **Three changes.** (1) Pick one question and go deep, for example "how much of a fraud model's measured quality
  is simulator artifact", with the realism variants, the benchmark's real dataset and paired intervals. (2) Write it
  up in four pages with the strongest controls and their intervals. (3) Be ready to walk through how the audit was
  run, what you decided, and one finding you rejected.

### 6c. Startup technical founder

- **Impressive.** Shipping instincts: a FastAPI service with fail-closed auth in the image, a request-size limit,
  model pinning, request ids, a latency benchmark and a Dockerfile (`docs/security_audit.md`); thresholds set by a
  cost ratio and an analyst break-even (`reports/policy.md`).
- **Complexity without payoff.** No real data and no user; 39 console scripts and 52 Makefile targets for one model; a case-note
  LLM behind a gate that catches 28% of unfaithful candidate notes on an independent corpus (71% of the kinds of
  error it claims to check) and has never seen a real model's output (A10, AUD-24).
- **Red flags.** A one-line rule from the generator's constants catches 47 of 58 test frauds with 94 alerts against
  the model's 53 with 92; on the 58 test frauds the two cannot be told apart (McNemar p = 0.11,
  `docs/data_realism_audit.md`). On 1,170 fresh frauds the model does beat the rule (recall 0.930 against 0.794,
  sprint verifier, `docs/autonomous_sprint_status.md`), but a founder will ask why a model is needed for a pattern a
  rule finds. Simulated as an operation (finite review queue, analysts right nine times in ten, missed fraud priced
  at its amount), the deployed rule costs about three times the plain threshold on known fraud types (3.08, day-block
  interval [1.83, 5.94]; 1.16 [1.11, 1.22] under the project's count costs), while the novelty review it carries was
  the only part that reached the one unseen pattern that audit built (`docs/operational_realism_audit.md`). The
  served system differs from the evaluated one (AUD-25), and the image has no working monitoring (A20-03).
- **Three changes.** (1) One deployable path whose online numbers match the offline ones: a feature store or no
  history features, and a model that ships with its monitoring reference. (2) A five-minute demo on realistic data
  (`docs/QUICKSTART.md` is the synthetic version). (3) Report value against the simplest baseline (a rule, a plain
  threshold) in cost per 1,000 transactions.

### 6d. Open-source contributor

- **Impressive.** 766 tests (collected at this branch's head) built on a tiny self-contained workspace, so the suite runs on a fresh
  clone (section 3); ruff clean; CI; ten ADRs; an ARCHITECTURE.md with module contracts and a recipe for adding a
  module; a provenance registry with `fraud-registry validate`; a `make reproduce` target that writes the documents
  after the studies they quote.
- **Complexity without payoff.** 30 module-level path constants that tests must redirect by hand
  (`docs/architecture_review.md`); 52 Makefile targets with ordering traps (`make all` never
  tunes, `make real` trains before it tunes); committed generated files that every run rewrites (README block,
  REPORT.md, MODEL_CARD.md, `reports/*.md`), which make merges conflict and go stale when the code changes (A20-10).
- **Red flags.** CI was red at a sprint head (A20-01). A notebook that silently corrupts the pipeline's inputs
  (A20-02). No CONTRIBUTING file. CI installs from version floors rather than the lock file (SEC-11).
- **Three changes.** (1) CI that runs the corrected quick start on a small dataset and executes the notebooks, so
  the documented path stays green. (2) One command-line entry point (`fraud <step>`) and one correct `make all`
  (today `make reproduce` is the correct one). (3) A CONTRIBUTING.md, and generated documents regenerated in CI
  rather than committed by hand.

### 6e. Hiring manager

- **Impressive.** End-to-end ownership from data to API to documentation; clear writing; limitations stated next to
  results; tests, CI and security hygiene.
- **Complexity without payoff.** In five minutes it is hard to see what the candidate built and what matters most.
  The README is long, and the old resume paragraph listed about twenty capabilities in one sentence.
- **Red flags.** Headline numbers that the repository's own audits contradict, if a reviewer finds them before the
  candidate says so; synthetic data presented first as "the PaySim dataset"; a volume of generated text that reads
  as AI-written.
- **Three changes.** (1) A README top that fits on one screen: problem, data honesty, a diagram, the three
  strongest verifiable results with commands (done in this branch, except the result list). (2) Remove the resume
  section from the README; keep the bullet in your own materials. (3) A short "what I learned" with the honest
  negative results, for example that the deployed decision beats a plain threshold only if an analyst review
  costs less than about 5% of a false block (break-even 0.049 [0.002, 0.105], A05-01).

## 7. The five most impressive verifiable results

Chosen because each can be checked in minutes by someone who does not trust the author, and each survives the
audits. Synthetic data unless stated. "Re-run here" is what this branch got at the merged head.

| # | Result | Why it impresses | Check it | Re-run here |
|---|---|---|---|---|
| 1 | The generator writes a fraud signature: `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest` fires on 227 of 390 frauds and on 0 of 299,610 legitimate rows; about half the headline PR-AUC disappears when balances are booked the same way for both classes | The project found its own data artifact and measured its size | one pandas expression on `data/raw/synthetic.csv` (`facts.py`); `docs/data_realism_audit.md` | 227 of 390 and 0 of 299,610 (`facts.json`) |
| 2 | The deployed decision is measured, not only the model: 12 of 58 test frauds blocked automatically, 43 reviewed, 3 allowed; 483 legitimate rows reviewed; 1.17% of traffic to review | Separates the model's ranking quality from the system's behaviour | `facts.py` (`predict.score` on the test split) | 12 / 43 / 3; 483; 1.17% (`facts.json`) |
| 3 | The pipeline is reproducible from a clean copy: byte-identical synthetic data, and the documented order gives the published test metrics exactly | Anyone can regenerate every model number | `run_all.sh DIR quickstart tune_first` | Twice: `quickstart` (`0057372`) and `tune_first` (`c598b08`) both give 0.8887 / 0.5761 / 0.9138 at 0.6053; the CSV matches the sprint baseline's SHA-256, and the data and model fingerprints match A15's independent run |
| 4 | History features are causal: truncating the file after a step leaves every earlier row's features bit-identical; labels and same-step rows do not move them | The classic leakage bug in transaction features is tested, not assumed | `$PY -m pytest -q tests/test_sequence.py tests/test_sprint_methodology.py -k "history or truncat or prior_amount"` | 5 passed (`section7_checks.json`) |
| 5 | The API refuses an oversized body before reading or authenticating it (a 78 MB body cost 2.3 MB of heap after the fix, 387 MB before), fails closed without a key in the image, and refuses a tampered model file | Security work with before/after measurements and regression tests | `$PY -m pytest -q tests/test_sprint_security.py -k "body or fails_closed or pin"`; `docs/security_audit.md` | 7 passed (`section7_checks.json`) |

Honourable mention, with a caveat: the multi-dataset benchmark with frozen, hashed test sets and per-claim verdicts,
including real (ULB, PCA-anonymized) card data. Its strongest verdict, that calibration helps everywhere, is mostly a
consequence of class weighting (A17-01), so it is impressive as infrastructure rather than as a finding.

## 8. What to cut or demote

Recommendations only; nothing was moved.

- **Demote the generated "What the current run shows" block** below a short, hand-written result list that leads
  with the deployed decision and the bookkeeping signature. Its 24 bullets are single-run, model-level numbers,
  several fail a control (STAT-13: 11 of 29 comparative claims survive Holm adjustment), and at the merged head
  8 of them no longer match what the code writes (A20-10).
- **Cut the resume section from the README** (replaced in this branch by a neutral summary that links here).
- **Demote to "experiments" rather than "features":** the OOD override (rescues no missed fraud on the test
  split), the ensemble `evasion_risk` flag (a score proxy, and absent from the image), conformal sets (618 against
  30), the scorecard ranks (single runs), the release gate's promote path (STAT-01), and the LLM case notes (no real
  model output evaluated; 28% caught on an independent corpus).
- **Merge the generated documents.** REPORT.md, MODEL_CARD.md, THREAT_MODEL.md, the README block, `site/` and the
  research dashboard restate the same JSON. Keep the model card and one report; generate the rest only in CI.
- **Cut duplicate entry points.** 39 console scripts and 52 Makefile targets for one model; one `fraud <step>` CLI and a correct
  `make all` would cover them.

## 9. Repository organisation

Recommendations only; nothing was moved in this branch.

1. **Split the 49 top-level modules into layers** that already exist in ARCHITECTURE.md:
   `core/` (config, synth, schema, data, sequence, features, train, tune, evaluate, calibration, conformal, ood,
   predict), `trust/` (the checks), `serving/` (api, monitor, narrate, explain, dashboard, bench), `docs_gen/` (report,
   model_card, threat_model, datasheet, site, research_dashboard), `tracking/` (runlog, tracking, lineage). The README
   Layout in this branch is already grouped that way.
2. **Move the audit documents into an `audits` folder under `docs`**, keep `docs` itself for user documentation (QUICKSTART,
   EXPERIMENT_GUIDE, dataset provenance, ADRs), and give the audits one index (the README's new Audits table).
3. **Bind every path at call time** (`config.under_root`), removing the 30 remaining module-level path constants,
   so tests stop needing hand-written redirects (`docs/architecture_review.md`).
4. **Stop committing regenerated files** or regenerate them only in CI, so parallel branches stop conflicting on
   README.md, REPORT.md and `reports/*.md` and the committed block cannot drift from the code (A20-10).
5. **Give notebooks a read-only contract:** they read `data/processed` and `models/`, never write them (A20-02),
   and CI executes them.

## 10. Experiments and their uncertainty

All on the synthetic data; the test split has 58 frauds. Strength labels: statistically convincing / directionally
suggestive / highly uncertain / unsupported.

| # | Question | Command | Result | Strength |
|---|---|---|---|---|
| E1 | Does running notebook 02 change the pipeline's results? (A20-02) | `notebook_split_skew.py --boot 1000 --retrain-seeds 0 1 2` | Same rows, no history columns; destination history differs on 43.4% of test rows and 56.9% of test frauds. Shipped model: PR-AUC 0.8887 to 0.8512 (paired, class-stratified bootstrap of the difference, 1,000 resamples: [-0.0706, -0.0117]); recall 0.9138 to 0.8793 ([-0.0862, 0.0000]); the deployed rule blocks 8 frauds instead of 12 and reviews 428 legitimate rows instead of 483. Retrained on each version's splits: -0.049, -0.057 and -0.044 on seeds 0 to 2 | The feature change is deterministic. The shipped model's PR-AUC drop on this test split: statistically convincing (the paired interval excludes zero). The drop for a retrained model: directionally suggestive (3 of 3 seeds, no interval). The recall drop: highly uncertain (the interval reaches zero) |
| E2 | Does the old README order evaluate a different model? (A20-06) | `run_all.sh DIR literal_core quickstart` | Untuned 0.8547 / 0.7385 / 0.8276 at 0.2471 against tuned 0.8887 / 0.5761 / 0.9138 at 0.6053 | That the order changes the evaluated model: deterministic, reproduced on two clean copies and by REP-02. That tuning helps in general: directionally suggestive at most; on fresh data A01 measured +0.010 [-0.001, +0.020] and +0.014 [0.011, 0.018] over six paired model seeds on two pools |
| E3 | Does the corrected quick start reproduce the published results? (A20-07, A20-10) | `run_all.sh DIR tune_first`; `summarize.py` | Test metrics identical to the fourth decimal; data and model fingerprints identical to A15's independent run; `lineage --strict` exit 0; summary block: data line and 16 of 24 bullets identical, 8 written by code changed since | Deterministic on this machine and these library versions; other versions or a loadable xgboost change the numbers (REP-01) |
| E4 | What does the Docker image serve? (A20-03) | `image_smoke.py` | Image layout: `/monitor` 503, `fraud-monitor --reference` raises `FileNotFoundError`, `evasion_risk` null, `/health` ensemble false. Repository layout: 200, "low", true | Deterministic for the layout; no image was built (no Docker here), so a Docker-specific difference would not show |
| E5 | Do the notebooks run, and does any check notice what 02 does? (A20-09) | `post_runs.sh` (`notebooks_smoke.py`, then `fraud-lineage --strict`) | All five run; 02 rewrites the three splits; strict lineage then exits 1 with 23 stale artifacts | Deterministic; one run |
| E6 | The deployed decision and the bookkeeping signature at the merged head | `facts.py` | 12 frauds blocked, 43 reviewed, 3 allowed; 483 legitimate rows reviewed (1.17% of traffic to review); signature on 227 of 390 frauds and 0 of 299,610 legitimate rows | Exact counts. As rates they are uncertain: auto-block recall 12/58 has a Wilson 95% interval of [0.12, 0.33], raw-threshold recall 53/58 [0.81, 0.96] |
| E7 | Does the run log describe a documented run correctly? (A20-11) | `make runs` in the `tune_first` copy; the strict expected failure in `tests/test_sprint_portfolio.py` | The only training run of a fresh clone is marked as run from a modified tree, because `make tune` had already rewritten `reports/tuning.md` | Deterministic (the report's timing column changes every run) |
| E8 | How long does the documented path take? | `runs.json` | 1,874 s for the 41 pipeline steps at a load average of 10 to 21 (893 s in the sprint baseline); 150 s for `docs/QUICKSTART.md` | Highly uncertain as a guide to an idle laptop: one run on a shared machine |

## 11. Claims invalidated and claims that survived

Invalidated (README text, fixed in this branch):

- "Fraud detection on the PaySim mobile-money dataset" as the description of what was evaluated: every artifact is
  synthetic.
- Following the old quick start reproduces the summary: it evaluates an untuned model (0.8547) and fails its own
  lineage check.
- "fraud-train applies the winner" in the old quick start's order.
- The eight phrases of A20-04 and the inaccuracies of A20-05.
- "The order that reproduces the summary below" for the corrected quick start (A20-10): true of the model and the
  lineage check, not of every bullet at the merged head.
- The API row's implication that the Docker image serves the same features as `make serve` (A20-03).
- This branch's own earlier wording that the case-note gate catches 28% of bad notes, without the 71% it catches
  of the kinds of error it claims to check (the sprint verifier's count).

Survived (checked against artifacts or committed results):

- Every count in the "What is in it" table: five attacks (`robustness.json`), seven fabrication styles
  (`safety_evals.json`), nine scorecard axes (`scorecard.json`), five labelling policies (`feedback.py`), the 1.25x
  disparity line (`fairness.py`), the 1% jitter (`stability.json`), seven adversaries (`THREAT_MODEL.md`), ten ADRs,
  a PR-AUC interval 0.14 wide (0.1446, `confidence.json`), "no model dominates; the selected one loses on precision,
  boundary distance and privacy" (`scorecard.json` ranks).
- The benchmark numbers: forward-in-time PR-AUC from 0.188 to 0.844, 75 test frauds on ULB's forward-in-time split,
  seed SDs 0.021 and 0.051, calibration and abstention holding on all four datasets (`within.json`; their
  interpretation is narrowed in the README by A17-01, STAT-05 and STAT-06).
- The XGBoost note: here `XGBoostError` names the missing OpenMP runtime, and the other three models run.
- With the order fixed, the pipeline reproduces the published model metrics from a clean copy (section 3).
- The OOD row's "costs more than it saves even when a review is free, if analysts are 95% accurate": A05's
  sensitivity table gives the OOD router +21 (interval excluding zero) at a free review and 95% accuracy.

## 12. Open uncertainties

- `make` and `uv` were not run; the check ran the command each target runs. A Makefile-only problem (a variable that
  does not expand, a missing dependency between targets) would not show here. `make setup` and the `uv`-based CI
  install were not exercised at all.
- No Docker image was built; A20-03 rests on the Dockerfile, `.dockerignore` and an in-process replay of the layout.
- Timings come from a saturated, shared machine. The sprint baseline's (893 s for the whole pipeline, at a load of
  6 to 10) are the better guide for an idle laptop.
- The notebook effect (E1) was measured with the shipped model and with three retrains; its effect on each trust
  module's report was not measured one by one.
- The five-perspective sections are judgement. They rest on the cited measurements, but which changes matter most
  to a particular reader is not something this repository can measure.
- The resume bullet's "about half the headline PR-AUC" relies on A02's three-seed comparison on a generator variant;
  on real data the share is unknown.
- Everything was run on one Mac with Python 3.11 and the shared virtualenv (scikit-learn 1.9.1, numpy 2.4, pandas
  3.1). The reproducibility audit shows that other library versions or a loadable xgboost change the numbers
  (REP-01); "to the fourth decimal" holds on this machine.

## 13. Recommended next steps

1. Make `notebooks/02_features.ipynb` read the splits instead of writing them, or write them through `data.main`'s
   steps, and execute the notebooks in CI (A20-02, A20-09).
2. Ship the monitoring reference with the model (inside the bundle, which also ties it to the model as ARC-03 asks),
   or stop documenting `/monitor` for the image; say in the API docs that `evasion_risk` needs `ensemble.joblib`
   (A20-03).
3. Fix the order in `make real` and `make all` (ARC-04, ARC-14), or point both at `make reproduce`, so the README
   needs one command.
4. Add a CI job that runs `docs/QUICKSTART.md` on a small dataset and `make lineage STRICT=1` at the end, and either
   regenerate the committed documents whenever the code they describe changes or stop committing them (A20-10). Until
   then, let the run log's and the registry's dirty check ignore the files the pipeline writes (A20-11).
5. Lead the README with the deployed decision's numbers and the verifiable results of section 7; demote the
   generated summary block (section 8).
6. Correct `pyproject.toml`'s description (A20-08).

## 14. Reproduction

From the root of this worktree, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`,
`D=scripts/sprint/a20-portfolio` and `B` a scratch folder (each run writes a few hundred MB there):

```bash
bash $D/run_all.sh $B tune_first ci quickstart literal_core   # clean copies of HEAD; tables in runs/<name>/
COMMIT=31ce390 bash $D/run_all.sh $B/old ci                   # the CI replica at 31ce390 (A20-01): rename runs/ci
                                                             # to runs/ci_31ce390 (later ones to ci_<sha>)
$PY $D/summarize.py                                          # -> experiments/results/a20-portfolio/runs.{json,md}
bash $D/measure.sh $B                                        # in the finished tune_first copy: facts.py (deployed
                                                             # decision, signature, size at the sprint head),
                                                             # image_smoke.py, notebook_split_skew.py, then the
                                                             # notebooks and lineage --strict (post_runs.sh), last
                                                             # because notebook 02 rewrites data/processed
$PY -m pytest -q tests/test_sprint_portfolio.py
$PY $D/record_results.py --ci-data $B/ci/data/raw/synthetic.csv   # registry records, after committing the code
```

Results: `experiments/results/a20-portfolio/`; registry: `experiments/registry/a20-portfolio/`
(`fraud-registry list --study a20-portfolio`).
