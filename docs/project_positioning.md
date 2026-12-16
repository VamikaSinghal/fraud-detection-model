# Project positioning: what this repository shows, to whom, and what to change

_Sprint specialist A20 (portfolio and product engineer). Started on branch `sprint/a20-portfolio` from the sprint
branch at `31ce390`; finished on `sprint/a20-portfolio-r3` after merging the sprint branch at `1431b4c` (the
clean-copy runs of section 3 are of this branch after that merge). Every model number here is on the project's
**synthetic PaySim-shaped data** (`fraud_detection.synth`, 300,000 rows, 0.13% fraud; test split 45,000 rows with 58
frauds, so one fraud is 1.7 recall points) unless a line names another dataset. Nothing was downloaded, no real
PaySim exists here, and no language model was called. Every number comes from a command in
[section 14](#14-reproduction) or from the file named next to it. The machine was shared with other agents during
this work, so every timing below is an upper bound for an idle laptop._

## 1. Summary: what matters most

1. **The README did not reproduce itself, and now does.** Followed literally on a clean copy of `31ce390`, the quick
   start trains before it tunes, so the evaluated model is the untuned default: test PR-AUC 0.8547, precision 0.7385,
   recall 0.8276 at threshold 0.2471, against the published 0.8887, 0.5761 and 0.9138 at 0.6053 (confirms ARC-04 at
   the current head, to the fourth decimal). It also leaves the documents older than the artifacts they quote, so
   its own `make lineage STRICT=1` exits 1 (confirms the baseline snapshot's note). The README quick start is
   rewritten in the order that works, and that order was run command for command from a clean copy
   ([section 3](#3-the-readme-quick-start-run-literally)).
2. **CI was red at `31ce390` (A20-01; fixed since by the orchestrator in `ea1d1f0`).** On a clean copy of
   `31ce390`, `pytest` gave 2 failed, 264 passed, 32 xfailed: strict expected-failure markers in
   `tests/test_sprint_defenses.py` passed because commit `9e70ce6` had fixed what they pinned. The markers were
   removed in `ea1d1f0`; the CI replica at the merged head is in [section 3](#3-the-readme-quick-start-run-literally).
   The lesson for the repository is structural: strict expected failures turn a fix into a red build until someone
   removes the marker, which is the intended behaviour, but nothing tells the person who fixed the bug.
3. **Running the features notebook silently changes every downstream number (A20-02, new).**
   `notebooks/02_features.ipynb` ends by rewriting `data/processed/{train,val,test}.parquet` with `data.split` alone:
   the same rows, but none of the six account-history columns `make splits` adds. Nothing fails afterwards, because
   `features.engineer` recomputes history inside each split, so a test transaction stops seeing its accounts'
   earlier train and validation rows: 43% of test rows and 57% of test frauds get different destination history.
   The shipped model then scores PR-AUC 0.851 instead of 0.889 (paired 95% interval of the difference
   [-0.071, -0.012]) and blocks 8 frauds automatically instead of 12; retrained on the notebook's files it loses
   0.044 to 0.057 PR-AUC on each of three paired seeds.
4. **The Docker image serves less than the README promised (A20-03, new).** The Dockerfile copies only
   `models/best.joblib`. In that layout `GET /monitor` answers 503 for good: its message says to run
   `fraud-monitor --reference`, which fails inside the image with `FileNotFoundError` because the image has no
   `data/`. `evasion_risk` is always null (`/health` reports `"ensemble": false`). Shown in-process with the real
   app (`image_smoke.py`), and pinned by a strict expected-failure test.
5. **The hand-written README repeated eight claims the project's own audits had already invalidated**, among them
   a "privacy-safe" request log (AUD-21), disagreement that "doubles as an evasion detector" (AUD-11), a stack that
   "moves the boundary ten times further away" (AUD-13), a gate that "rejects any note that cites a number not in
   the evidence" (28% on an independent corpus, A10) and "106 tests" (298 at `31ce390`). All are fixed and each is
   guarded by a test that fails on the old README (A20-04, A20-05).
6. **For a reader, the strongest asset is the self-audit, not the model.** The five most convincing results a
   reviewer can check in minutes ([section 7](#7-the-five-most-impressive-verifiable-results)) are about how the
   project tested itself: a zero-false-positive bookkeeping signature in the data (227 of 390 frauds, 0 of 299,610
   legitimate rows), a deployed decision that blocks 12 of 58 frauds where the headline says 91% recall,
   reproducibility from a clean clone, causality checks for the history features, and a hardened API. The biggest
   liability is breadth without depth: about twenty trust modules on one synthetic dataset, several of which do
   not pay for themselves at the deployed decision unless an analyst review is nearly free
   (`docs/defense_effectiveness_audit.md`).

## 2. Method

- **Literal runs.** `scripts/sprint/a20-portfolio/clean_copy.sh` exports a commit with `git archive` (tracked files
  only: no `data/`, `models/`, figures or logs, as after `git clone`) into a throwaway git repository.
  `run_steps.sh` then runs a step list there, one process at a time, recording exit code, wall seconds and peak
  resident memory (`/usr/bin/time -l`), and keeps going after a failure so one broken command does not hide the
  others. `make X` was replaced by the command the Makefile runs for X and `uv run` by the sprint wrapper; `make`
  and `uv` themselves were not run (the virtualenv is shared). Step lists: `ci_replica.steps` (the GitHub Actions
  workflow), `readme_literal.steps` (the old quick start in its own order), `tune_first.steps` (the new quick start)
  and `quickstart.steps` (`docs/QUICKSTART.md`).
- **Start-up checks.** `serve_smoke.py` starts `uvicorn fraud_detection.api:app --reload` exactly as `make serve`
  does (on a free port), calls `/health`, `/version`, `/docs`, `/predict` (with and without SHAP reasons),
  `/predict/batch` and `/monitor`, and stops it. `demo_smoke.py` runs the Streamlit dashboard once through
  Streamlit's headless test runner and starts `streamlit run` headless (usage statistics off) until its health
  endpoint answers. `notebooks_smoke.py` executes the five notebooks with nbclient and hashes the processed splits
  around each one.
- **Product checks.** `image_smoke.py` rebuilds the Docker image's file layout (what the Dockerfile copies, what
  `.dockerignore` excludes) and calls the real FastAPI app in-process against it and against the full repository
  layout. Docker itself is not installed here, so no image was built.
- **Numbers.** `facts.py` re-measures, at the current code, the deployed decision on the test split
  (`predict.score` with `models/best.joblib`), the generator's bookkeeping signature and the size of the project.
  `notebook_split_skew.py` measures the notebook's effect in memory, with a paired, class-stratified bootstrap
  (1,000 resamples) over the same 45,000 test rows, and paired retrains on three seeds.
- **Claims.** Every hand-written number in the README was checked against the artifact or committed result it
  comes from; `tests/test_sprint_portfolio.py` turns those checks into tests that read tracked files only.
- **Perspectives.** Sections 5 to 9 are judgement. Each point cites the measurement or audit finding it rests on.

## 3. The README quick start, run literally

_To be completed from the run tables (experiments/results/a20-portfolio/runs/)._

## 4. Findings

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| A20-01 | MEDIUM (at `31ce390`) | The test suite was red at `31ce390`: strict expected-failure markers passed | Clean copy of `31ce390`: `2 failed, 264 passed, 32 xfailed`; the failures were `[XPASS(strict)]` for `test_report_summary_does_not_say_ood_catches_combined_attack` and `test_model_card_does_not_say_ood_catches_combined_attack` in `tests/test_sprint_defenses.py`, whose bug commit `9e70ce6` fixed. CI runs `pytest` before anything else (`.github/workflows/ci.yml`), so it failed there | `COMMIT=31ce390 bash scripts/sprint/a20-portfolio/run_all.sh DIR ci`; `runs/ci_31ce390/steps.tsv` | fixed by the orchestrator in `ea1d1f0` (markers removed); not new to the orchestrator |
| A20-02 | MEDIUM | `notebooks/02_features.ipynb` rewrites `data/processed/` without account history; every later step silently uses different features | Same rows in all three splits, 0 of 6 history columns; destination history differs for 43.4% of test rows and 56.9% of test frauds; shipped model PR-AUC 0.889 -> 0.851, paired 95% CI of the difference [-0.071, -0.012], recall 0.914 -> 0.879 ([-0.086, 0.000]); auto-blocked frauds 12 -> 8; retrained, -0.049, -0.057, -0.044 PR-AUC on seeds 0, 1, 2 (paired) | `$PY scripts/sprint/a20-portfolio/notebook_split_skew.py --boot 1000 --retrain-seeds 0 1 2`; `test_notebook_02_writes_the_same_split_files_as_make_splits` (strict xfail) | open, new (notebooks not owned) |
| A20-03 | MEDIUM | The Docker image cannot serve `/monitor` and never returns `evasion_risk` | `Dockerfile` copies `models/best.joblib` only and `.dockerignore` drops `data` and the rest of `models/`. In that layout: `/health` `ensemble: false`, `/predict` `evasion_risk: null`, `/monitor` 503 "no monitoring reference; run fraud-monitor --reference", and that command raises `FileNotFoundError: .../data/processed/val.parquet`. Same model in the repository layout: `evasion_risk` "low", `/monitor` 200. SHAP reasons work in both | `$PY scripts/sprint/a20-portfolio/image_smoke.py`; `test_monitor_endpoint_works_in_the_docker_image_layout` (strict xfail) | open, new (Dockerfile not owned); README now says so |
| A20-04 | LOW | The README's hand-written text repeated eight claims the audits had invalidated | "privacy-safe request log" (AUD-21), "doubles as an evasion detector" (AUD-11), "moves the boundary ten times further away" (AUD-13), "rejects any note that cites a number or a signal not in the evidence" (AUD-24; 27.7% caught and 17.6% wrongly rejected on A10's independent corpus), "fraud-train applies the winner" (ARC-04), "a strict mode for CI" (CI runs `fraud-lineage` without `--strict`), "Fraud detection on the PaySim mobile-money dataset" as the opening line (every artifact is synthetic), "106 tests" | `test_readme_hand_written_text_drops_claims_the_audits_contradict` (8 cases; fail on the old README) | fixed |
| A20-05 | LOW | Smaller README inaccuracies | Layout omitted `adaptive_attack.py`, `research_dashboard.py`, `stats.py`, `tracking.py`; the benchmark said every dataset gets an entity-grouped split (only the two simulators have entities), "warm-start fine-tuning mostly hurts" (8 of 18 settings hurt, 2 help, 8 no clear gain), and filed "cost-tuned threshold beats 0.5" and "no decay" under "inconclusive" although both hold on 2 of 4 datasets | `reports/benchmark_datasets.md`, `reports/benchmark_transfer.md`; `test_readme_layout_*`, `test_readme_transfer_counts_match_the_committed_report` | fixed |
| A20-06 | MEDIUM (confirmed) | The README order evaluates an untuned model (ARC-04) | README order at `31ce390`: HGB test PR-AUC 0.8547, P 0.7385, R 0.8276 at 0.2471 (48 of 58 frauds, 17 false positives); tune-first: 0.8887, 0.5761, 0.9138 at 0.6053 | `runs/literal/models_test_metrics.json`; `runs/tune_first/models_test_metrics.json` | confirmed prior (A11); README fixed; `make real` still open |
| A20-07 | LOW (confirmed) | The README order leaves the documents stale, so `make lineage STRICT=1` exits 1 | Literal run: `lineage --strict` exit 1 with the report and README summary stale | `runs/literal/steps.tsv`, `runs/literal/logs/lineage-strict.out` | confirmed prior (baseline snapshot); README fixed |
| A20-08 | LOW | `pyproject.toml` describes the project as "Logistic Regression, Random Forest and XGBoost" | XGBoost cannot load here (`XGBoostError`: libomp missing) and HistGradientBoosting is the selected model in every run | `pyproject.toml:4`; `train.py` prints "xgboost unavailable" | open, new (file not owned) |
| A20-09 | INFO | The notebooks are outside every check | No audit mentions them; CI does not execute them; none has committed outputs (so nothing stale is shown) | `notebooks_smoke.py`; section 3 | see section 3 |

Severity is about what a reader of the repository would conclude: A20-02 and A20-03 change numbers or features a
user relies on without any error; A20-01 blocks the sprint's own commit rule and turns CI red; A20-04 and A20-05 are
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
  so that result is conditional on the assumption (`docs/defense_effectiveness_audit.md`). Valid conformal sets cost 618 against the isotonic band's 30
  (`docs/critical_issues.md`). The ensemble's `evasion_risk` is a proxy for the score (AUD-11) and is not in the
  decision path. The release gate promoted equivalent retrains 0 times in 120 (STAT-01). Four generated documents
  plus a site and a research dashboard restate the same numbers.
- **Red flags.** The headline recall (0.91) is a raw threshold that is not deployed; the deployed rule blocks 12 of
  58 (AUD-09). Serving computes history from the request alone, so API recall is 0.845 (AUD-25). Early stopping on about 27
  held-out frauds makes the model seed matter: PR-AUC 0.873 to 0.912 by seed on the shipped split, and 0.79 to 0.92
  on one of three other splits (A01-15, as corrected by the sprint verifier). The test split has steered many decisions (AUD-23).
- **Three changes.** (1) Make the deployed three-way decision the headline, with one review budget shared by the
  band and the OOD detector, chosen on validation (AUD-09, AUD-26). (2) Remove the train/serve skew (a history store
  or no history features, AUD-25) and the early-stopping seed sensitivity (patience 200 or fixed rounds, A01-15). (3) Freeze
  everything and evaluate once on real data (PaySim or IEEE-CIS).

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
  Many comparisons are single runs on 58 frauds (AUD-17). The volume of audit text (6,335 lines in `docs/`) invites
  the question of authorship and of whether the candidate can defend each number.
- **Three changes.** (1) Pick one question and go deep, for example "how much of a fraud model's measured quality
  is simulator artifact", with the realism variants, the benchmark's real dataset and paired intervals. (2) Write it
  up in four pages with the strongest controls and their intervals. (3) Be ready to walk through how the audit was
  run, what you decided, and one finding you rejected.

### 6c. Startup technical founder

- **Impressive.** Shipping instincts: a FastAPI service with fail-closed auth in the image, a request-size limit,
  model pinning, request ids, a latency benchmark and a Dockerfile (`docs/security_audit.md`); thresholds set by a
  cost ratio and an analyst break-even (`reports/policy.md`).
- **Complexity without payoff.** No real data and no user; 39 console scripts and 51 Makefile targets for one model;
  a case-note LLM behind a gate that catches 28% of unfaithful candidate notes (A10).
- **Red flags.** A one-line rule from the generator's constants catches 47 of 58 test frauds with 94 alerts against
  the model's 53 with 92; on the 58 test frauds the two cannot be told apart (McNemar p = 0.11,
  `docs/data_realism_audit.md`). On 1,170 fresh frauds the model does beat the rule (recall 0.930 against 0.794,
  sprint verifier, `docs/autonomous_sprint_status.md`), but a founder will ask why a model is needed for a pattern a
  rule finds. Simulated as an operation (finite review queue, analysts right nine times in ten, missed fraud priced at
  its amount), the deployed rule costs about three times the plain threshold on known fraud types (3.08, day-block
  interval [1.83, 5.94]; 1.16 [1.11, 1.22] under the project's count costs), while the novelty review it carries was
  the only part that reached the one unseen pattern that audit built (`docs/operational_realism_audit.md`). The served system differs from
  the evaluated one (AUD-25), and the image has no working monitoring (A20-03).
- **Three changes.** (1) One deployable path whose online numbers match the offline ones: a feature store or no
  history features, and a model that ships with its monitoring reference. (2) A five-minute demo on realistic data
  (`docs/QUICKSTART.md` is the synthetic version). (3) Report value against the simplest baseline (a rule, a plain
  threshold) in cost per 1,000 transactions.

### 6d. Open-source contributor

- **Impressive.** About 300 tests built on a tiny self-contained workspace, so the suite runs on a fresh clone
  (section 3); ruff clean; CI; ten ADRs; an ARCHITECTURE.md with module contracts and a recipe for adding a module; a
  provenance registry with `fraud-registry validate`.
- **Complexity without payoff.** 30 module-level path constants that tests must redirect by hand
  (`docs/architecture_review.md`); 51 Makefile targets with two ordering traps; committed generated files that
  every run rewrites (README block, REPORT.md, MODEL_CARD.md, `reports/*.md`), which make merges conflict.
- **Red flags.** CI red at the sprint head (A20-01). A notebook that silently corrupts the pipeline's inputs
  (A20-02). No CONTRIBUTING file. CI installs from version floors rather than the lock file (SEC-11).
- **Three changes.** (1) CI that runs the corrected quick start on a small dataset and executes the notebooks, so
  the documented path stays green. (2) One command-line entry point (`fraud <step>`) and one correct `make all`.
  (3) A CONTRIBUTING.md, and generated documents regenerated in CI rather than committed by hand.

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
audits. Synthetic data unless stated.

| # | Result | Why it impresses | Check it | Re-run here |
|---|---|---|---|---|
| 1 | The generator writes a fraud signature: `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest` fires on 227 of 390 frauds and on 0 of 299,610 legitimate rows; about half the headline PR-AUC disappears when balances are booked the same way for both classes | The project found its own data artifact and measured its size | one pandas expression on `data/raw/synthetic.csv` (`facts.py`); `docs/data_realism_audit.md` | 227 / 390 and 0 / 299,610 at `31ce390` (statistically convincing: a count) |
| 2 | The deployed decision is measured, not only the model: 12 of 58 test frauds blocked automatically, 43 reviewed, 3 allowed; 483 legitimate rows reviewed; 1.17% of traffic to review | Separates the model's ranking quality from the system's behaviour | `facts.py` (`predict.score` on the test split) | identical to AUD-09 at the current code (descriptive, one split) |
| 3 | The pipeline is reproducible from a clean clone: byte-identical synthetic data, and the documented order gives the published test metrics exactly | Anyone can regenerate every number | `run_all.sh DIR tune_first` | section 3 |
| 4 | History features are causal: truncating the file after a step leaves every earlier row's features bit-identical; labels and same-step rows do not move them | The classic leakage bug in transaction features is tested, not assumed | `$PY -m pytest -q tests/test_sequence.py tests/test_sprint_methodology.py -k "history or truncat or prior_amount"` | section 3 |
| 5 | The API refuses an oversized body before reading or authenticating it (a 78 MB body cost 2.3 MB of heap after the fix, 387 MB before), fails closed without a key in the image, and refuses a tampered model file | Security work with before/after measurements and regression tests | `$PY -m pytest -q tests/test_sprint_security.py -k "body or fails_closed or pin"`; `docs/security_audit.md` | section 3 |

Honourable mention, with a caveat: the multi-dataset benchmark with frozen, hashed test sets and per-claim verdicts,
including real (ULB, PCA-anonymized) card data. Its strongest verdict, that calibration helps everywhere, is mostly a
consequence of class weighting (A17-01), so it is impressive as infrastructure rather than as a finding.

## 8. What to cut or demote

Recommendations only; nothing was moved.

- **Demote the generated "What the current run shows" block** below a short, hand-written result list that leads
  with the deployed decision and the bookkeeping signature. Its 24 bullets are single-run, model-level numbers, and
  several fail a control (STAT-13: 11 of 29 comparative claims survive Holm adjustment).
- **Cut the resume section from the README** (replaced in this branch by a neutral summary that links here).
- **Demote to "experiments" rather than "features":** the OOD override (rescues no missed fraud on the test
  split), the ensemble `evasion_risk` flag (a score proxy, and absent from the image), conformal sets (618 against
  30), the scorecard ranks (single runs), the release gate's promote path (STAT-01), and the LLM case notes (no real
  model output evaluated; 28% caught on an independent corpus).
- **Merge the generated documents.** REPORT.md, MODEL_CARD.md, THREAT_MODEL.md, the README block, `site/` and the
  research dashboard restate the same JSON. Keep the model card and one report; generate the rest only in CI.
- **Cut duplicate entry points.** 39 console scripts and 51 Makefile targets for one model; one `fraud <step>` CLI
  and a correct `make all` would cover them.

## 9. Repository organisation

Recommendations only; nothing was moved in this branch.

1. **Split the 48 top-level modules into layers** that already exist in ARCHITECTURE.md: `core/` (config, synth,
   schema, data, sequence, features, train, tune, evaluate, calibration, conformal, ood, predict), `trust/` (the
   checks), `serving/` (api, monitor, narrate, explain, dashboard, bench), `docs_gen/` (report, model_card,
   threat_model, datasheet, site, research_dashboard), `tracking/` (runlog, tracking, lineage). The README Layout in
   this branch is already grouped that way.
2. **Move the audit documents into `docs/audits/`**, keep `docs/` for user documentation (QUICKSTART,
   EXPERIMENT_GUIDE, dataset provenance, ADRs), and give the audits one index (the README's new Audits table).
3. **Bind every path at call time** (`config.under_root`), removing the 30 remaining module-level path constants,
   so tests stop needing hand-written redirects (`docs/architecture_review.md`).
4. **Stop committing regenerated files** or regenerate them only in CI, so parallel branches stop conflicting on
   README.md, REPORT.md and `reports/*.md`.
5. **Give notebooks a read-only contract:** they read `data/processed` and `models/`, never write them (A20-02),
   and CI executes them.

## 10. Experiments and their uncertainty

All on the synthetic data; the test split has 58 frauds. Strength labels: statistically convincing / directionally
suggestive / highly uncertain / unsupported.

**E1. The features notebook rewrites the pipeline's inputs** (`notebook_split_skew.py`,
`experiments/results/a20-portfolio/notebook_split_skew.json`). The notebook's last cell, replayed in memory on the
shipped CSV, produces the same 210,000 / 45,000 / 45,000 rows as `make splits` (identical row sets) and none of the
six history columns. Scoring the same 45,000 test rows with the shipped model:

| Features from | PR-AUC | Recall at 0.6053 | Precision | Frauds blocked / reviewed / allowed (deployed rule) | Legit rows reviewed |
|---|---|---|---|---|---|
| `make splits` (data.main) | 0.8887 | 0.9138 | 0.5761 | 12 / 43 / 3 | 483 |
| the notebook's files | 0.8512 | 0.8793 | 0.5604 | 8 / 46 / 4 | 428 |
| difference, paired 95% CI (1,000 class-stratified resamples of the same rows) | -0.0375 [-0.0706, -0.0117] | -0.0345 [-0.0862, 0.0000] | | | |

Retrained with the tuned parameters on each version (same seeds, threshold tuned on each version's own validation
split), test PR-AUC moves 0.8723 -> 0.8236, 0.8785 -> 0.8213 and 0.8514 -> 0.8071 for seeds 0, 1, 2 (mean
-0.050). The mechanism is deterministic: destination history differs for 43.4% of test rows and 56.9% of test
frauds, because `features.engineer` recomputes it within the 45,000-row split. **Statistically convincing** for the
shipped model (the paired interval excludes zero) and **directionally suggestive** for the size after retraining
(3 of 3 seeds, similar sizes, no interval). Not shown: what a contributor would see after running the other trust
modules on these files, beyond the deployed-rule counts above.

**E2. The image's API** (`image_smoke.py`, `image_smoke.json`). Deterministic and checked once per layout: in the
image layout `/monitor` is 503 and the documented fix raises `FileNotFoundError`; `evasion_risk` is null; SHAP
reasons work (the tree explainer needs no training data). **Convincing** as a statement about the files the
Dockerfile copies. Not shown: an actual `docker build` (Docker is not installed here).

**E3. Facts re-measured at `31ce390`** (`facts.py`, `facts.json`). The deployed decision's counts (12 / 43 / 3, 483
legitimate reviews, 1.17%) and the bookkeeping signature (227 / 390, 0 / 299,610) are exact counts on fixed files:
**descriptive**, with the usual caveat that one test split of 58 frauds is one draw.

**E4. Clean-copy runs** (section 3). Exit codes and outputs are deterministic for a given commit (the data
generator is byte-identical and every seed is fixed). The timings are not: the machine ran other agents' jobs
throughout (load average 20-26 on 8 cores), so they are upper bounds, four to five times the sprint baseline's for
the slowest steps.

## 11. Claims invalidated and claims that survived

Invalidated (README text, fixed in this branch):

- "Fraud detection on the PaySim mobile-money dataset" as the description of what was evaluated: every artifact is
  synthetic.
- Following the quick start reproduces the summary: it evaluates an untuned model (0.8547) and fails its own lineage
  check.
- "fraud-train applies the winner" in the quick start's order.
- The eight phrases of A20-04 and the inaccuracies of A20-05.
- The API row's implication that the Docker image serves the same features as `make serve` (A20-03).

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
- With the order fixed, the pipeline reproduces the published headline from a clean copy (section 3).

## 12. Open uncertainties

- `make` and `uv` were not run; the check ran the command each target runs. A Makefile-only problem (a variable that
  does not expand, a missing dependency between targets) would not show here. `make setup` and the `uv`-based CI
  install were not exercised at all.
- No Docker image was built; A20-03 rests on the Dockerfile, `.dockerignore` and an in-process replay of the layout.
- Timings come from a saturated, shared machine. The sprint baseline's (893 s for the whole pipeline, at a load of
  6-10) are the better guide for an idle laptop.
- The notebook effect (E1) was measured with the shipped model and with three retrains; its effect on each trust
  module's report was not measured one by one.
- The five-perspective sections are judgement. They rest on the cited measurements, but which changes matter most
  to a particular reader is not something this repository can measure.
- The resume bullet's "about half the headline PR-AUC" relies on A02's three-seed comparison on a generator variant;
  on real data the share is unknown.

## 13. Recommended next steps

1. Remove the two stale `@open_issue` markers in `tests/test_sprint_defenses.py` (A20-01), so CI and the sprint's
   commit rule work again.
2. Make `notebooks/02_features.ipynb` read the splits instead of writing them, or write them through `data.main`'s
   steps, and execute the notebooks in CI (A20-02).
3. Ship the monitoring reference with the model (inside the bundle, which also ties it to the model as A11 asks), or
   stop documenting `/monitor` for the image; say in the API docs that `evasion_risk` needs `ensemble.joblib`
   (A20-03).
4. Fix the order in `make real` (ARC-04) and make `make all` the corrected quick start, so the README needs one
   command.
5. Add a CI job that runs `docs/QUICKSTART.md` on a small dataset and `make lineage STRICT=1` at the end.
6. Lead the README with the deployed decision's numbers and the verifiable results of section 7; demote the
   generated summary block (section 8).

## 14. Reproduction

From the root of this worktree, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`
and `D=scripts/sprint/a20-portfolio`:

```bash
bash $D/run_all.sh /tmp/a20-runs ci literal tune_first quickstart   # clean copies of HEAD; tables in runs/<name>/
$PY $D/summarize.py                         # -> experiments/results/a20-portfolio/runs.{json,md}
$PY $D/facts.py                             # deployed decision, bookkeeping signature, project size -> facts.json
$PY $D/image_smoke.py --out experiments/results/a20-portfolio/image_smoke.json
$PY $D/notebook_split_skew.py --boot 1000 --retrain-seeds 0 1 2 --out experiments/results/a20-portfolio/notebook_split_skew.json
(cd /tmp/a20-runs/tune_first && $PY $OLDPWD/$D/notebooks_smoke.py --out notebooks_smoke.json)  # rewrites that copy's data
$PY -m pytest -q tests/test_sprint_portfolio.py
$PY $D/record_results.py                    # registry records (after committing the code)
```

Results: `experiments/results/a20-portfolio/`; registry: `experiments/registry/a20-portfolio/`
(`fraud-registry list --study a20-portfolio`).
