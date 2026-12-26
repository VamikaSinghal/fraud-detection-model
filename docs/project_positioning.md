# Project positioning: what this repository shows, to whom, and what to change

_Sprint specialist A20 (portfolio and product engineer). Started on `sprint/a20-portfolio` from the sprint branch at
`31ce390`, interrupted three times, and finished on `sprint/a20-portfolio-r4`, which contains the sprint branch at
`94907c2`. An independent verifier then reproduced its key findings at `453ce87`; this version was corrected on
`sprint/a20-portfolio-fix` after that verification ([section 15](#15-independent-verification)), with the sprint
branch merged again at `489e6bc`. Numbers the verifier measured are attributed to "independent verification", and
checks run while correcting are marked "correction pass". The clean-copy runs of section 3 are of this branch at
`c598b08`, whose `src/` is the sprint branch's at `1431b4c`. The sprint commits merged since change docstrings, the
threat model's wording, a bootstrap the scorecard did not use, the case-note gate and its safety evaluation, the SHAP
figure's seed, the research dashboard's sprint table and the generator's command line; none of them changes a model number or a deployed-decision count
measured here, and section 12 lists what was not re-measured at the merged head. Every model number here is on the
project's **synthetic PaySim-shaped data** (`fraud_detection.synth`, 300,000 rows, 0.13% fraud; test split 45,000
rows with 58 frauds, so one fraud is 1.7 recall points) unless a line names another dataset; PaySim itself is
synthetic too. Nothing was downloaded here (the open PaySim copy that `docs/dataset_research.md` measured is not in
this worktree), and no language model was called. Every number comes from a command in
[section 14](#14-reproduction) or from the file named next to it. The machine was shared with other agents throughout
(load average 10 to 21 on 8 cores), so every timing below is an upper bound for an idle laptop._

## 1. Summary: what matters most

The independent verification confirmed A20-02, A20-03 and A20-11, reproduced the deployed decision and the bookkeeping
signature with its own scripts, traced the figures this document quotes from other audits, and refuted no finding;
every number it reproduced matched. It did not repeat the 30-minute clean-copy runs (A20-06, A20-07, A20-10). It found that this branch's README and resume framing
repeated three claims that the corrected audits contradict or narrow, and some wording that overstated; all of it is
corrected below (A20-12, A20-13, section 15).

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
   reproduce is the committed summary block: in that one run, 8 of its 24 bullets came out different, because sprint
   commits changed the code that writes them after the block was last regenerated (A20-10). The independent
   verification did not repeat these runs; it found them consistent with ARC-04, REP-02 and the sprint baseline.
2. **CI was red at `31ce390` (A20-01; fixed by the orchestrator in `ea1d1f0`).** On a clean copy of `31ce390` the CI
   test step gave 2 failed, 264 passed, 32 xfailed: two strict expected-failure markers in
   `tests/test_sprint_defenses.py` passed because commit `9e70ce6` had fixed what they pinned. The commit that removed
   the markers says three tests failed that way. Rerunning the three tests against `31ce390`'s own code (correction
   pass, `recheck_a20_01.sh`) gives two unexpected passes and one expected failure: the third test still asserted
   that the threat model's sentence never names `combined_attack`, and at `31ce390` that sentence names it as an
   attack the detector does not catch. So two is the right count. On a clean copy of this branch at `4ed7b3d` the
   whole workflow is green: lint, 718 passed, 4 skipped, 44 xfailed, and every smoke step exits 0.
3. **Running the features notebook silently changes the pipeline's inputs, and the numbers measured with them move
   (A20-02, new; confirmed by independent verification).** `notebooks/02_features.ipynb` ends by rewriting
   `data/processed/{train,val,test}.parquet` with `data.split` alone: the same rows, but none of the six
   account-history columns `make splits` adds. Nothing fails afterwards, because `features.engineer` recomputes
   history inside each split, so a test transaction stops seeing its accounts' earlier train and validation rows.
   Destination history differs on 43.4% of test rows and 56.9% of test frauds; the shipped model's test PR-AUC falls
   from 0.8887 to 0.8512 (paired bootstrap interval of the difference [-0.071, -0.012]; independent verification with
   200 resamples: [-0.069, -0.013]) and the deployed rule blocks 8 frauds instead of 12; models retrained on the
   notebook's splits lose 0.044 to 0.057 PR-AUC on each of three seeds (the verifier re-ran seed 1: -0.0572, the same
   value). Not every number falls: on seed 2 the notebook's retrain has the higher recall (0.8276 against 0.8103, one
   fraud), and the effect on each trust module's report was not measured. Executed in a finished clean copy, the
   notebook did rewrite all three files, and the only check that noticed was `make lineage STRICT=1`, which then
   reported 23 stale artifacts.
4. **The Docker image serves less than the README promised (A20-03, new; confirmed by independent verification).**
   The Dockerfile copies only `models/best.joblib`. In that layout `GET /monitor` answers 503 for good: its message
   says to run `fraud-monitor --reference`, which fails inside the image with `FileNotFoundError` because the image
   has no `data/`; and `evasion_risk` is always null (`/health` reports `"ensemble": false`). Shown in-process with
   the real app on the merged head's artifacts (`image_smoke.py`), and pinned by a strict expected-failure test. No
   image was built. Fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the image copies
   `models/best.joblib`, `models/ensemble.joblib` and `models/monitor_reference.json`, so `evasion_risk` and
   `/monitor` work in the container too (no image was built: the tests replay its layout, and the pin is an ordinary
   test now); the monitoring reference still does not record which model it describes (ARC-03).
5. **The hand-written README repeated claims the project's own audits had already invalidated.** Eight came from the
   README this branch started from, among them a "privacy-safe" request log (AUD-21), disagreement that "doubles as
   an evasion detector" (AUD-11), a stack that "moves the boundary ten times further away" (AUD-13), a gate that
   "rejects any note that cites a number not in the evidence" and "106 tests"; each is fixed and guarded by a test
   that fails on the old README (A20-04, A20-05). The independent verification found more in this branch's own
   rewrite, now also fixed and guarded (A20-12, A20-13): PaySim described as needing a Kaggle account and never run,
   although `docs/dataset_research.md` measured an open copy (and PaySim is itself synthetic); the release gate's
   "0 of 120" without the shipped champion that makes it hold (STAT-01); and the case-note gate's 28% given without
   its label as a corpus-composition figure, where the like-for-like rate is 38% of the errors its stated checks
   cover before the sprint's fixes and 71% after (`docs/llm_safety_red_team.md`).
6. **For a reader, the strongest asset is the self-audit, not the model.** The five most convincing results a
   reviewer can check in minutes ([section 7](#7-the-five-most-impressive-verifiable-results)) are about how the
   project tested itself: a zero-false-positive bookkeeping signature in the data (227 of 390 frauds, 0 of 299,610
   legitimate rows), a deployed decision that blocks 12 of 58 frauds where the headline says 91% recall, test
   metrics that reproduce from a clean copy, causality checks for the history features, and a hardened API. The
   audits were written by AI agents in a research sprint, and a reader should be told so (section 5). The biggest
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
  corrected quick start built), the generator's bookkeeping signature and the size of the project at `94907c2`, the
  sprint head this branch had merged when it ran. `notebook_split_skew.py` measures the notebook's effect in memory,
  with a paired, class-stratified bootstrap (1,000 resamples) over the same 45,000 test rows, and paired retrains on
  three seeds.
- **Claims.** Every hand-written number in the README was checked against the artifact, report or registry record
  it comes from; `tests/test_sprint_portfolio.py` turns those checks into tests that read tracked files only.
- **Perspectives.** Sections 5 to 9 are judgement. Each point cites the measurement or audit finding it rests on.
- **What was lost.** The first agent also ran the old README's whole quick start in its own order on a clean copy of
  `31ce390`. Its result folder was git-ignored and did not survive the restarts, so nothing here cites it; the same
  facts are cited from `literal_core` (re-run at the merged head) and from REP-02 and the sprint baseline.
- **Correction pass.** After the independent verification (section 15) this branch merged the sprint branch at
  `489e6bc`, re-checked every figure it quotes against the corrected documents there, rewrote the statements the
  verification found too strong, reran the three A20-01 tests against `31ce390`'s own code (`recheck_a20_01.sh`),
  reran the project's own red-team corpus in memory with the merged case-note gate (`redteam_recheck.py`), and added
  tests that read the quoted figures from the audits' committed result files.

## 3. The README quick start, run literally

Six clean-copy runs, each from `git archive` of the commit named, with the sprint wrapper in place of `make` and
`uv` (section 2). Every step's exit code, wall time, CPU time and peak memory is in
`experiments/results/a20-portfolio/runs.md` (and `runs.json`); the logs stay in the git-ignored `runs/` folder. None
of these runs was repeated by the independent verification.

| Run | Commit | What it ran | Steps | Non-zero exits | Wall time | Largest peak memory | HGB on the test split |
|---|---|---|---|---|---|---|---|
| `tune_first` | `c598b08` | this branch's README quick start, both blocks | 47 | `monitor` 2 (an alert verdict, by design); `demo` 1 (the check script's bug; 0 when re-run) | 1,899 s | 499 MB | 0.8887 / 0.5761 / 0.9138 at 0.6053 (TP 53, FP 39) |
| `quickstart` | `0057372` | `docs/QUICKSTART.md` | 8 | none | 150 s | 445 MB | 0.8887 / 0.5761 / 0.9138 at 0.6053 |
| `literal_core` | `0057372` | the old README's first four commands, in its order (train before tune) | 4 | none | 30 s | 464 MB | 0.8547 / 0.7385 / 0.8276 at 0.2471 (TP 48, FP 17) |
| `ci_31ce390` | `31ce390` | `.github/workflows/ci.yml`: lint, tests, benchmark smoke, 60,000-row smoke pipeline | 20 | `pytest` 1: 2 failed (two unexpected passes, A20-01), 264 passed, 32 xfailed | 302 s | 340 MB | smoke data only |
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
  alert line, whatever the traffic did: the known AUD-32 (A07, OBS-04b: served traffic has `destIsNew` = 1 on every
  request, a standing reason for `/monitor` to alert; A07's median PSI of 10.5 on 1,000-row windows is a different
  defect, `hourOfDay` against a whole-day reference, fixed under OBS-01). The served API shows the same: `/monitor`
  after 20 test rows gives an alert with `dest_prior_txns_24h` PSI 3.66.
- **`make demo` exit 1 was this branch's fault**: Streamlit's test runner resolves a relative script path against
  the calling file, so `demo_smoke.py` looked for the dashboard under `scripts/`. Fixed and re-run in the same
  finished copy: the dashboard ran without an exception (raw score 0.9982, calibrated 86.67%, decision review,
  conformal set {fraud}, all 15 sections), and `streamlit run` answered its health check after 1.1 s. The first
  exit code stays in the step table and the re-run is listed next to it (`runs/tune_first/reruns.tsv`); the 182 s
  include about 170 s of waiting for a compute slot.
- **Not run**: `make setup` (`uv`), `make docker` (no Docker here: A20-03 replays the image's layout instead), the
  PaySim paths (`make data` needs a Kaggle account; the open copy, `paysim_mirror`, was not downloaded here), and
  `make test` as such (the suite ran in the CI replica above).

What the run does not reproduce is the committed README summary block. Regenerated last, its data line and 16 of its
24 bullets are identical to the committed text and 8 differ, all written by code that sprint commits changed after
the block was last regenerated (A20-10). That count comes from this one run at `c598b08`, compared by `summarize.py`;
it was not regenerated independently or re-measured at the merged head.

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
| A20-01 | MEDIUM (at `31ce390`) | The CI test step was red at `31ce390`: strict expected-failure markers passed | Clean copy of `31ce390`: `2 failed, 264 passed, 32 xfailed`; the failures were `[XPASS(strict)]` for `test_report_summary_does_not_say_ood_catches_combined_attack` and `test_model_card_does_not_say_ood_catches_combined_attack` in `tests/test_sprint_defenses.py`, whose bug commit `9e70ce6` fixed. CI runs `pytest` before anything else (`.github/workflows/ci.yml`), so it failed there. The fixing commit `ea1d1f0` says three tests failed that way; the third, `test_threat_model_does_not_say_ood_catches_combined_attack`, still asserted that the threat model's sentence never names `combined_attack`, which at `31ce390` reads "attacked frauds (combined_attack) are flagged 27.6% of the time against 32.8% for the same frauds unattacked, so it does not catch that evasion", so it stayed an expected failure (`ea1d1f0` also rewrote its assertion) | `COMMIT=31ce390 bash scripts/sprint/a20-portfolio/run_all.sh DIR ci`; `runs.json` (`ci_31ce390`); correction pass: `bash scripts/sprint/a20-portfolio/recheck_a20_01.sh DIR 31ce390` (2 XPASS(strict), 1 XFAIL; `a20_01_recheck.txt`) | fixed by the orchestrator in `ea1d1f0`; the replica of this branch at `4ed7b3d` is green (section 3). Partially confirmed by independent verification (the commit ancestry supports it; the run was not repeated; two against three noted); the correction pass's rerun settles the count at two |
| A20-02 | MEDIUM | `notebooks/02_features.ipynb` rewrites `data/processed/` without account history; every later step silently reads different features | Same rows, none of the six history columns. Destination history differs on 43.4% of test rows and 56.9% of test frauds. Shipped model: PR-AUC 0.8887 to 0.8512, paired 95% interval of the difference [-0.0706, -0.0117]; recall 0.9138 to 0.8793 ([-0.0862, 0.0000]); the deployed rule blocks 8 frauds instead of 12 and reviews 428 legitimate rows instead of 483. Retrained on each version's splits (seeds 0 to 2): -0.049, -0.057, -0.044 PR-AUC; recall falls on seeds 0 and 1 and rises on seed 2 (0.8103 to 0.8276). Executed in a finished clean copy, the notebook rewrote all three files. Independent verification: 0.4338 and 0.569 (also from its own recomputation of `add_account_history` on `test.parquet`), [-0.069, -0.013] with 200 resamples, 12 to 8 blocked and 483 to 428 reviewed, seed 1 -0.0572 exactly; seeds 0 and 2 not re-run | `$PY scripts/sprint/a20-portfolio/notebook_split_skew.py --boot 1000 --retrain-seeds 0 1 2`; `test_notebook_02_writes_the_same_split_files_as_make_splits` (strict xfail) | fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the notebook reads the splits `make splits` wrote and writes none (tests in `tests/test_sprint_orch_portfolio.py`); confirmed by independent verification before the fix |
| A20-03 | MEDIUM | The Docker image cannot serve `/monitor` and never returns `evasion_risk` | `Dockerfile` copies `models/best.joblib` only and `.dockerignore` drops `data` and the rest of `models/`. Replayed in-process with the real app and the merged head's artifacts: in the image layout `GET /monitor` answers 503 ("no monitoring reference; run fraud-monitor --reference") and that command fails there with `FileNotFoundError` (no `data/processed/val.parquet`); `/health` reports `ensemble: false` and `/predict` returns `evasion_risk: null`. In the repository layout: 200, and `evasion_risk` "low". No image was built | `$PY scripts/sprint/a20-portfolio/image_smoke.py`; `test_monitor_endpoint_works_in_the_docker_image_layout` (strict xfail) | fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the image copies `models/ensemble.joblib` and `models/monitor_reference.json` (no image was built: the test replays its layout); ARC-03, the reference's missing model identity, is still open; confirmed by independent verification before the fix (re-ran `image_smoke.py`) |
| A20-04 | LOW | The README's hand-written text repeated eight claims the audits had invalidated | "privacy-safe request log" (AUD-21), "doubles as an evasion detector" (AUD-11), "moves the boundary ten times further away" (AUD-13), "rejects any note that cites a number or a signal not in the evidence" (AUD-24; on A10's independent corpus the gate caught 38% of the bad notes its stated checks cover before the sprint's fixes and 71% after, and 27.7% of all 1,074 bad notes after them, a corpus-composition figure), "fraud-train applies the winner" (ARC-04), "a strict mode for CI" (CI runs `fraud-lineage` without `--strict`), "Fraud detection on the PaySim mobile-money dataset" as the opening line (every artifact is synthetic), "106 tests" | `test_readme_hand_written_text_drops_claims_the_audits_contradict` (fail on the old README) | fixed |
| A20-05 | LOW | Smaller README inaccuracies | Layout omitted `adaptive_attack.py`, `research_dashboard.py`, `stats.py`, `tracking.py`; the benchmark said every dataset gets an entity-grouped split (only the two simulators have entities), "warm-start fine-tuning mostly hurts" (8 of 18 settings hurt, 2 help, 8 no clear gain), and filed "cost-tuned threshold beats 0.5" and "no decay" under "inconclusive" although both hold on 2 of 4 datasets | `reports/benchmark_datasets.md`, `reports/benchmark_transfer.md`; `test_readme_layout_*`, `test_readme_transfer_counts_match_the_committed_report` | fixed |
| A20-06 | MEDIUM (confirmed prior) | The old README order evaluates an untuned model | Train before tune, merged head: HGB test PR-AUC 0.8547, P 0.7385, R 0.8276 at 0.2471 (48 of 58 frauds, 17 false positives); tune first: 0.8887, 0.5761, 0.9138 at 0.6053 | `run_all.sh DIR literal_core quickstart`; `runs.json` | confirmed prior (ARC-04, REP-02); README fixed; `make real` tunes before it trains since the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December), and `make all` still never tunes (ARC-14). Not repeated by the independent verification |
| A20-07 | LOW (confirmed prior) | The old README order writes the documents before the modules they quote, so `make lineage STRICT=1` exits 1 | Sprint baseline (`.claude/sprint/baseline/steps.tsv` in the orchestrator's worktree): `lineage_strict` exit 1 after release, feedback, poison and bench ran past the documents; REP-02: stale model card, report and README summary. Corrected order at the merged head: `make lineage STRICT=1` exits 0 (0 stale, 0 missing) | `run_all.sh DIR tune_first`; `runs.json` | confirmed prior (baseline snapshot, ARC-14, REP-02); README fixed. Not repeated by the independent verification |
| A20-08 | LOW | `pyproject.toml` describes the project as "Logistic Regression, Random Forest and XGBoost" | XGBoost cannot load here (`XGBoostError`: libomp missing) and HistGradientBoosting is the selected model in every run; where xgboost does load it changes the selected model (REP-01) | `pyproject.toml:4`; `train.py` prints "xgboost unavailable" | fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the description names HistGradientBoosting, and XGBoost when it can be loaded; a test pins it |
| A20-09 | LOW | The notebooks are outside every check | No test, CI step or Makefile target executes a notebook, and no audit examined them (`docs/reproducibility_audit.md`). Executed here in the finished clean copy, all five run without error (4.6, 8.0, 50.9, 11.5 and 2.5 s); 02 rewrote the three processed splits (A20-02), after which `fraud-lineage --strict` exits 1 with 23 stale artifacts, the only check that noticed | `notebooks_smoke.py` (run by `post_runs.sh`); section 3 | open, new (notebooks and CI not owned); they run today, so the risk is silent drift such as A20-02, not breakage; no test pins it |
| A20-10 | LOW (confirmed prior; this count from one run) | The README said its quick start "reproduces the summary below"; at the merged head it reproduces the model, not the block | Clean copy of `c598b08`, documents regenerated last: the data line and 16 of 24 bullets are identical to the committed block; 8 differ (Explanations, Fragility, Lineage, Novelty, Privacy, Release gate, Safety mechanisms, Time). The block has not changed since `8eb1d49` (27 November), and each of the eight is written by code a later commit changed: the wording (`7dc185f`, `9e70ce6`), the attacks the hardened model trains on (`879b5e7`), PSI for binary features (`2cb81ec`), membership inference over all 273 training frauds instead of 58 (A08) and content-based fingerprints (`6aad858`). REP-02 counted 7 of 24 at its head | `run_all.sh DIR tune_first`; `summarize.py` (`runs.json`, `readme_summary_vs_committed`) | confirmed prior (REP-02); README wording fixed; the block itself is regenerated output and was not touched. The 8 rests on `summarize.py`'s output from one run; the independent verification did not regenerate it |
| A20-11 | LOW | The run log marks every documented run from a fresh clone as run from a modified tree | `runlog.git_dirty` (and `tracking.git_state`) call the tree dirty when any tracked file differs, and `make tune` rewrites the tracked `reports/tuning.md`, whose Seconds column changes every run, before `make train` writes its entry. In `tune_first`, `make runs` lists the clone's only training run with its commit marked `*`; inspected after the run and the notebooks, the copy had 20 tracked files that differed from the commit (the five documents and 15 reports). So the flag REP-08 added cannot tell a run of committed code from a run of edited code, and a registry record made in a tree where the pipeline ran draws a dirty-tree warning from `fraud-registry validate` | `test_run_log_does_not_call_a_fresh_clone_dirty_because_the_pipeline_rewrote_a_report` (strict xfail); `make runs` in the finished copy | fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the pipeline's own outputs no longer make the tree dirty and are listed apart (`git_regenerated` in the run log, `git.regenerated` in a record); confirmed by independent verification before the fix (`runlog.py:39-43`, `tune.py:19`) |
| A20-12 | LOW (found by the independent verification, in this branch's own text) | This branch's README said PaySim needs a Kaggle account and has never been run (the opening, the diagram's raw-data node, the Kaggle paragraph and the benchmark section), its guides and this document called PaySim real, and the README's `fraud-benchmark download` comment named only ULB and BAF. `docs/dataset_research.md` on the same branch registered an open copy that needs no account (A16-01) and measured it | PaySim is an agent-based simulator, so it is synthetic. On the open copy `paysim_mirror`, `amount == oldbalanceOrg` holds for 8,034 of 8,213 frauds and 0 of 2,762,196 legitimate transfers and cash-outs, the only types with fraud (recall 0.978, precision 1.0; `experiments/results/a16-datasets/provenance_checks.json`); a model trained on this project's generator reaches PR-AUC 0.35, 0.69 and 0.64 on three seeds (mean 0.56) against 1.00 for one trained on PaySim (`paysim_vs_generator_runs.csv`). `fraud-benchmark download` with no arguments fetches every open-download dataset, the PaySim copy and Elliptic included (`benchmark/cli.py`) | `test_readme_opening_says_the_numbers_are_synthetic_and_what_the_open_paysim_copy_shows`, `test_readme_benchmark_download_comment_names_every_dataset_it_fetches`, `test_hand_written_text_does_not_call_paysim_real`, and the phrase cases of `test_readme_hand_written_text_drops_claims_the_audits_contradict` | fixed in the correction pass (README hand-written sections, both guides, section 6a). The documented pipeline has still not been run on PaySim |
| A20-13 | LOW (found by the independent verification, in this branch's own text) | Figures quoted from other audits without the scope their corrected versions give them | Release gate: "0 of 120" holds against the shipped champion only (threshold 0.605); with a seed retrain as champion the same gate promotes the best challenger 24 to 28 times in 30 and challengers worse in population in up to 12 of 180 decisions, and it has no FPR, precision or cost check (STAT-01 as corrected; `experiments/results/a03-statistics/corrections/corrections.json`). Case-note gate: the 28% over all bad notes is a corpus-composition figure; the like-for-like rate is contract scope, 155 of 407 (38%) before the sprint's fixes and 289 of 407 (71%) after (`experiments/results/a10-llm-safety/stage2_after_fixes/summary.json`). Calibration: 87-100% is the label-free correction's share of the isotonic gain in log loss; in Brier, the metric of the README's verdict, it is 0.53 on ULB and 0.49 on the generator (A17-01, `experiments/results/a17-novelty/summary.md`) | `test_release_gate_figure_is_quoted_with_its_champion_scope` (README and this document), `test_readme_case_note_gate_leads_with_the_contract_scope_rate`, `test_readme_calibration_sentence_gives_the_brier_share_as_well_as_the_log_loss_share` | fixed in the correction pass |

Severity is about what a reader of the repository would conclude: A20-02 and A20-03 change numbers or features a
user relies on without any error; A20-01 turned CI red and blocked the sprint's own commit rule; A20-09 leaves a path
users follow outside every check, and A20-11 empties a provenance flag of meaning; A20-04, A20-05, A20-10, A20-12 and
A20-13 are documentation that contradicted evidence already in the repository, the last two written by this branch.

## 5. Resume framing

**One bullet** (it states the data, puts the self-audit, the most defensible part, first, and says who wrote the
audits):

> Built a fraud-detection pipeline in Python (scikit-learn, FastAPI) on synthetic PaySim-style data, then directed
> AI-agent audits of its claims with reproducible control experiments, which found that about half the headline
> PR-AUC disappeared once the data generator booked balances the same way for fraud and legitimate rows, and that
> the deployed decision blocked 12 of 58 test frauds automatically; turned many of the findings into fixes or pinned
> regression tests.

Each number in it is checkable: "about half" is 0.829 to 0.368 mean test PR-AUC when the generator books balances
the same way for both classes (DR-03 in `docs/data_realism_audit.md`, three seeds, paired differences -0.42 to
-0.50 with intervals excluding zero); 12 of 58 is `facts.py`, confirmed by the independent verification with its own
script. "Many of the findings" is the literal claim: many are fixed or pinned by strict expected-failure tests, but
many are open with no test (A20-08 and A20-09 here, and many proposals in `docs/critical_issues.md`), so do not write
"each finding" or "fixed every issue". "Directed" is the honest verb for audits that AI agents wrote; write "and
checked" only about findings you reviewed yourself and can defend in an interview. An independent verifier, itself
an AI agent, checked 18 of the 20 sprint audits (`docs/autonomous_sprint_status.md`), and then this one (section 15).

**Short project description** (for a portfolio page or a cover letter):

> A fraud classifier for PaySim-style mobile-money transfers with a trust layer: evasion attacks and adversarial
> training, calibration with an analyst-review band, drift and label-free monitoring, explanations, privacy and
> fairness audits, and a champion/challenger release gate, served through FastAPI with a Streamlit demo, plus a
> four-dataset benchmark that includes one real, anonymized card dataset. The headline results are on a
> 300,000-row synthetic dataset, and AI-agent audits of the project document, with reproducible control
> experiments, where they hold and where they do not.

What not to write: any recall or PR-AUC without "synthetic"; "detects evasion"; "production-ready"; "6M
transactions"; a list of every module; PaySim as real data. Interviewers will ask who did the audits, and the sprint
audit documents name the AI agents that wrote them ("Sprint specialist A17", "Sprint agent a13-security"). Saying so
up front, and explaining which findings you checked, accepted or rejected and why, turns that into evidence of
judgement; letting someone discover it does the opposite.

## 6. Five perspectives

Each perspective lists what is genuinely impressive, what is complexity without payoff, what raises red flags, and
the three changes that would most improve the impression.

### 6a. Senior ML engineer

- **Impressive, with a caveat.** The model input is built by `features.matrix` in serving, but `train.load_split`
  feeds 15 modules, and 7 others align columns by hand (ARC-11, latent); today the two definitions agree, giving the
  same scores to within 3.3e-16 (`docs/architecture_review.md`).
  History features with causality oracles (truncation, future rewrite, label permutation) and a bit-exact
  truncation test (`docs/deep_methodology_audit.md`, `tests/test_sprint_methodology.py`). Deterministic data, an
  artifact contract (JSON for machines, Markdown for people), operating points chosen on validation after the
  audit fixed three that used test labels (AUD-01, AUD-03, AUD-29), frozen benchmark test sets, a no-overwrite
  provenance registry, and open issues pinned as strict expected failures.
- **Complexity without payoff.** Added to the plain threshold on the shipped test split, the OOD override sends 19
  frauds the model already blocked and 379 legitimate rows to review and rescues no missed fraud (A05-02 as its
  independent verification reproduced it on seed 42, the deployed artifact; over five seeds
  `docs/defense_effectiveness_audit.md` gives about 18, 390 and 0.6 per seed). At an assumed review cost of a quarter
  of a false block, the deployed decision costs +104 [+72, +132] more than a plain validation threshold over five
  seeds (A05-01); the repository defines no review cost, and with free reviews the sign reverses (-27 [-57, -1],
  `experiments/results/a05-defenses/sensitivity.csv`), so that result is conditional on the assumption
  (`docs/defense_effectiveness_audit.md`). Valid conformal sets cost 618 against the isotonic band's 30
  (`docs/critical_issues.md`). The ensemble's `evasion_risk` is a proxy for the score (AUD-11) and is not in the
  decision path. The release gate held all 120 equivalent retrains against the shipped champion (0 of 120
  promoted), but that hold comes from the shipped champion's low threshold (0.605): with a seed retrain as champion
  the same gate promotes the best challenger 24 to 28 times in 30 and challengers worse in population in up to 12 of
  180 decisions, and it has no FPR, precision or cost check (STAT-01, as corrected after its verification). Four
  generated documents plus a site and a research dashboard restate the same numbers.
- **Red flags.** The headline recall (0.91) is a raw threshold that is not deployed; the deployed rule blocks 12 of
  58 (AUD-09). Serving computes history from the request alone, so API recall is 0.845 (AUD-25). Early stopping on
  about 27 held-out frauds makes the model seed matter: PR-AUC on fresh data 0.873 to 0.912 by seed on the shipped
  split, and 0.79 to 0.92 on another random split (A01-15, as corrected by the sprint verifier). The test split has
  steered many decisions (AUD-23).
- **Three changes.** (1) Make the deployed three-way decision the headline, with one review budget shared by the
  band and the OOD detector, chosen on validation (AUD-09, AUD-26). (2) Remove the train/serve skew (a history store
  or no history features, AUD-25) and the early-stopping seed sensitivity (patience 200 or fixed rounds, A01-15).
  (3) Freeze everything and evaluate once on data this generator did not produce: PaySim's reserved steps 355-743
  (proposal 4 of `docs/dataset_research.md`; PaySim is itself synthetic, so this tests transfer to a second
  simulator, not to real fraud), and, for real transactions, a dataset such as IEEE-CIS through the benchmark layer.

### 6b. Research-internship interviewer

- **Impressive.** A control experiment for almost every claim: score-matched disagreement (AUD-11), a null replay
  that raises the same alarms (AUD-12), bookkeeping-consistent variants of the generator that halve the PR-AUC
  (`docs/data_realism_audit.md`), leave-family-out hardening (`docs/defense_effectiveness_audit.md`), interval
  coverage checked against 18 million fresh rows (`docs/statistical_reliability_audit.md`). Verdicts are reported
  as holds, contradicted or inconclusive, and the negative results are kept.
- **Complexity without payoff.** Breadth over depth: about twenty trust modules, none pushed to a result that
  stands on its own. The novelty audit found no component novel relative to the verified prior work (about 75
  searches; 100 works recorded, 99 of them verified) and the candidate contribution to be the combination, a case
  study rather than a method (`docs/research_novelty_audit.md`).
- **Red flags.** A self-written simulator is the main dataset, and its artifacts drive several findings (AUD-20);
  on PaySim, a model trained on it reaches PR-AUC 0.56 (0.35 to 0.69 over three seeds) against 1.00 for one trained
  on PaySim (`docs/dataset_research.md`). Many comparisons are single runs on 58 frauds (AUD-17). The volume of audit
  text (13,569 lines of Markdown in `docs/` at `94907c2`, before this branch's documents) invites the question of
  authorship and of whether the candidate can defend each number.
- **Three changes.** (1) Pick one question and go deep, for example "how much of a fraud model's measured quality
  is simulator artifact", with the realism variants, the open PaySim copy, the benchmark's real dataset and paired
  intervals. (2) Write it up in four pages with the strongest controls and their intervals. (3) Be ready to walk
  through how the audit was run, what you decided, and one finding you rejected.

### 6c. Startup technical founder

- **Impressive.** Shipping instincts: a FastAPI service with fail-closed auth in the image, a request-size limit,
  model pinning, request ids, a latency benchmark and a Dockerfile (`docs/security_audit.md`); thresholds set by a
  cost ratio and an analyst break-even (`reports/policy.md`).
- **Complexity without payoff.** No real data and no user; 39 console scripts and 52 Makefile targets for one model;
  a case-note LLM behind a gate that, on an independent corpus, caught 38% of the unfaithful notes its stated checks
  cover before the sprint's fixes and 71% after (28% of all its unfaithful notes, a corpus-composition figure), and
  that has never seen a real model's output (A10, AUD-24).
- **Red flags.** A one-line rule from the generator's constants catches 47 of 58 test frauds with 94 alerts against
  the model's 53 with 92; on the 58 test frauds the two cannot be told apart (McNemar p = 0.11,
  `docs/data_realism_audit.md`). On 1,170 fresh frauds the model does beat the rule (recall 0.930 against 0.794,
  DR-02's independent verification in `docs/data_realism_audit.md`), but a founder will ask why a model is needed for
  a pattern a rule finds; on PaySim one equality, `amount == oldbalanceOrg`, finds 97.8% of the frauds with no
  model (`docs/dataset_research.md`). Against the best simple model in `docs/baseline_comparison.md`, a 13-flag
  points scorecard with no continuous input, no history and no tuning, the model is cheaper at the validation cost
  threshold in 10 of 12 cells (-27 [-40, -13] pooled, [-58, +4] over four datasets; fresh generator draws
  -36 [-52, -21]), but on the shipped split alone the two cannot be told apart (scorecard minus model
  -8 [-53, +31]) (A18-01; synthetic). Simulated as an operation (finite review queue, analysts right nine times in
  ten, missed fraud priced at its amount), the deployed rule costs about three times the plain threshold on known
  fraud types (3.08, day-block interval [1.83, 5.94]; 1.16 [1.11, 1.22] under the project's count costs), while the
  novelty review it carries was the only part that reached the one unseen pattern that audit built
  (`docs/operational_realism_audit.md`). The served system differs from the evaluated one (AUD-25), and the image
  has no working monitoring (A20-03; fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the
  image copies `models/monitor_reference.json`, so `/monitor` works in the container).
- **Three changes.** (1) One deployable path whose online numbers match the offline ones: a feature store or no
  history features, and a model that ships with its monitoring reference. (2) A five-minute demo on realistic data
  (`docs/QUICKSTART.md` is the synthetic version). (3) Report value against the simplest baseline (a rule, a plain
  threshold) in cost per 1,000 transactions.

### 6d. Open-source contributor

- **Impressive.** 766 tests at `453ce87` (the independent verification ran them: 718 passed, 4 skipped, 44 xfailed),
  819 after the merge and this correction pass (771 passed, 4 skipped, 44 xfailed), built on a tiny self-contained workspace, so the suite runs on a fresh
  clone (section 3); ruff clean; CI; ten ADRs; an ARCHITECTURE.md with module contracts and a recipe for adding a
  module; a provenance registry with `fraud-registry validate`; a `make reproduce` target that writes the documents
  after the studies they quote.
- **Complexity without payoff.** 30 module-level path constants that tests must redirect by hand
  (`docs/architecture_review.md`); 52 Makefile targets with ordering traps (`make all` never
  tunes; `make real` trained before it tuned until `221c108`); committed generated files that every run rewrites
  (README block, REPORT.md, MODEL_CARD.md, `reports/*.md`), which make merges conflict and go stale when the code
  changes (A20-10).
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
  as AI-written, and is (section 5).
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
| 1 | The generator writes a fraud signature: `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest` fires on 227 of 390 frauds and on 0 of 299,610 legitimate rows; about half the headline PR-AUC disappears when balances are booked the same way for both classes | The project found its own data artifact and measured its size | one pandas expression on `data/raw/synthetic.csv` (`facts.py`); `docs/data_realism_audit.md` | 227 of 390 and 0 of 299,610 (`facts.json`); the independent verification got the same counts with its own pandas count |
| 2 | The deployed decision is measured, not only the model: 12 of 58 test frauds blocked automatically, 43 reviewed, 3 allowed; 483 legitimate rows reviewed; 1.17% of traffic to review | Separates the model's ranking quality from the system's behaviour | `facts.py` (`predict.score` on the test split) | 12 / 43 / 3; 483; 1.17% (`facts.json`); the independent verification got the same with its own script (threshold 0.6053, band [0.0091, 0.9]) |
| 3 | The model numbers reproduce from a clean copy: byte-identical synthetic data, and the documented order gives the published test metrics exactly | Reproducibility shown rather than asserted, within limits: the test metrics reproduce exactly on the same library versions (REP-01); 8 of 24 summary bullets differ (A20-10) | `run_all.sh DIR quickstart tune_first` | Twice: `quickstart` (`0057372`) and `tune_first` (`c598b08`) both give 0.8887 / 0.5761 / 0.9138 at 0.6053; the CSV matches the sprint baseline's SHA-256, and the data and model fingerprints match A15's independent run. Not repeated by the independent verification |
| 4 | History features are causal: truncating the file after a step leaves every earlier row's features bit-identical; labels and same-step rows do not move them | The classic leakage bug in transaction features is tested, not assumed. The same choice has a price: pieces sent in the same hourly step do not count each other, so same-hour bursts are invisible to the velocity features and the OOD velocity envelope (RT-02, HIGH, `docs/adaptive_red_team_report.md`: denying the attacker same-hour splits cuts the white-box loss share on the deployed stack from 69% to 48%) | `$PY -m pytest -q tests/test_sequence.py tests/test_sprint_methodology.py -k "history or truncat or prior_amount"` | 5 passed (`section7_checks.json`); the independent verification also got 5 passed |
| 5 | The API refuses an oversized body before reading or authenticating it (a 78 MB body cost 2.3 MB of heap after the fix, 387 MB before), fails closed without a key in the image, and, when the operator pins the model's SHA-256 (`FRAUD_MODEL_SHA256`, opt-in), refuses a model file that does not match (without the pin a tampered file still loads and runs its payload, SEC-06) | Security work with before/after measurements and regression tests | `$PY -m pytest -q tests/test_sprint_security.py -k "body or fails_closed or pin"`; `docs/security_audit.md` | 7 passed (`section7_checks.json`); the independent verification also got 7 passed |

Honourable mention, with a caveat: the multi-dataset benchmark with frozen, hashed test sets and per-claim verdicts,
including real (ULB, PCA-anonymized) card data. Its strongest verdict, that calibration helps everywhere, is partly the
undoing of class-weighted training (A17-01, LOW after verification: a label-free correction recovers 87-100% of the
isotonic gain in log loss, and in Brier about half of it on ULB and on this project's generator and nearly all of it
on BAF and the Handbook simulator; isotonic still lowers Brier beyond that correction in 8 of 8 dataset-seed runs and
helps the pre-specified unweighted comparators), so it is impressive as infrastructure more than as a finding.

## 8. What to cut or demote

Recommendations only; nothing was moved.

- **Demote the generated "What the current run shows" block** below a short, hand-written result list that leads
  with the deployed decision and the bookkeeping signature. Its 24 bullets are single-run, model-level numbers,
  several fail a control (STAT-13: 11 of 29 comparative claims survive Holm adjustment), and in this branch's run at
  `c598b08` 8 of them no longer matched what the code writes (A20-10).
- **Cut the resume section from the README** (replaced in this branch by a neutral summary that links here).
- **Demote to "experiments" rather than "features":** the OOD override (rescues no missed fraud on the shipped test
  split), the ensemble `evasion_risk` flag (a score proxy, and absent from the image; fixed in the merge of
  `sprint/orch-portfolio-fix` (`221c108`, 26 December): the image copies `models/ensemble.joblib`), conformal sets
  (618 against 30), the scorecard ranks (single runs), the release gate (STAT-01: it held all 120 equivalent retrains
  against the shipped champion (0.605), but with a seed retrain as champion it promotes the best challenger 24 to 28
  times in 30 and sometimes worse models, up to 12 of 180 decisions, and it has no FPR, precision or cost check), and
  the LLM case notes (no real model output evaluated; on an independent corpus the gate caught 38% of the errors its
  stated checks cover before the sprint's fixes and 71% after, and 28% of all bad notes, a corpus-composition figure).
- **Merge the generated documents.** REPORT.md, MODEL_CARD.md, THREAT_MODEL.md, the README block, `site/` and the
  research dashboard restate the same JSON. Keep the model card and one report; generate the rest only in CI.
- **Cut duplicate entry points.** 39 console scripts and 52 Makefile targets for one model; one `fraud <step>` CLI and
  a correct `make all` would cover them.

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
suggestive / highly uncertain / unsupported. "Independent verification" marks what the verifier re-ran.

| # | Question | Command | Result | Strength |
|---|---|---|---|---|
| E1 | Does running notebook 02 change the pipeline's results? (A20-02) | `notebook_split_skew.py --boot 1000 --retrain-seeds 0 1 2` | Same rows, no history columns; destination history differs on 43.4% of test rows and 56.9% of test frauds. Shipped model: PR-AUC 0.8887 to 0.8512 (paired, class-stratified bootstrap of the difference, 1,000 resamples: [-0.0706, -0.0117]); recall 0.9138 to 0.8793 ([-0.0862, 0.0000]); the deployed rule blocks 8 frauds instead of 12 and reviews 428 legitimate rows instead of 483. Retrained on each version's splits: -0.049, -0.057 and -0.044 PR-AUC on seeds 0 to 2; recall lower on seeds 0 and 1, higher on seed 2 (0.8276 against 0.8103). Independent verification (200 resamples): the same shares, [-0.069, -0.013], seed 1 -0.0572 | The feature change is deterministic. The shipped model's PR-AUC drop on this test split: statistically convincing (the paired interval excludes zero; reproduced). The PR-AUC drop for a retrained model: directionally suggestive (3 of 3 seeds, no interval; seed 1 reproduced, seeds 0 and 2 not re-run). The recall change: highly uncertain (the shipped model's interval reaches zero, and the retrains disagree in sign) |
| E2 | Does the old README order evaluate a different model? (A20-06) | `run_all.sh DIR literal_core quickstart` | Untuned 0.8547 / 0.7385 / 0.8276 at 0.2471 against tuned 0.8887 / 0.5761 / 0.9138 at 0.6053 | That the order changes the evaluated model: deterministic, reproduced on two clean copies and by REP-02 (not repeated by the independent verification). That tuning helps in general: in PR-AUC the sign is statistically convincing on this generator (A18-03: +0.028 [0.016, 0.041], 11 of 12 cells; A01-05: 6 of 6 seeds on pool B), and the size depends on where it is measured: about +0.03 on test splits of about 45,000 rows, but +0.010 [-0.001, +0.020] and +0.014 [0.011, 0.018] on A01's two fresh pools (1,170 frauds each) over six paired model seeds; in cost no gain is shown (A18-03: [-24, +2] over datasets), and raising the early-stopping patience alone gains as much PR-AUC (+0.029) |
| E3 | Does the corrected quick start reproduce the published results? (A20-07, A20-10) | `run_all.sh DIR tune_first`; `summarize.py` | Test metrics identical to the fourth decimal; data and model fingerprints identical to A15's independent run; `lineage --strict` exit 0; summary block: data line and 16 of 24 bullets identical, 8 written by code changed since | Test metrics: deterministic on this machine and these library versions; other versions or a loadable xgboost change the numbers (REP-01). The 8 of 24: one run at `c598b08`, compared by `summarize.py`, not regenerated independently or at the merged head (whose merged commits change `narrate.py` and `safety_evals.py`, behind the Safety mechanisms bullet, already one of the 8). Not repeated by the independent verification |
| E4 | What does the Docker image serve? (A20-03) | `image_smoke.py` | Image layout: `/monitor` 503, `fraud-monitor --reference` raises `FileNotFoundError`, `evasion_risk` null, `/health` ensemble false. Repository layout: 200, "low", true. Fixed in the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December): the image copies `models/best.joblib`, `models/ensemble.joblib` and `models/monitor_reference.json`; in its replayed layout `tests/test_sprint_orch_portfolio.py` gets `/health` ensemble true, an `evasion_risk` for every scored row and `/monitor` 200 | Deterministic for the layout, and reproduced by the independent verification; no image was built (no Docker here), so a Docker-specific difference would not show |
| E5 | Do the notebooks run, and does any check notice what 02 does? (A20-09) | `post_runs.sh` (`notebooks_smoke.py`, then `fraud-lineage --strict`) | All five run; 02 rewrites the three splits; strict lineage then exits 1 with 23 stale artifacts | Deterministic; one run, not repeated by the independent verification (it confirmed from the code that 02 writes the splits without history) |
| E6 | The deployed decision and the bookkeeping signature at the merged head | `facts.py` | 12 frauds blocked, 43 reviewed, 3 allowed; 483 legitimate rows reviewed (1.17% of traffic to review); signature on 227 of 390 frauds and 0 of 299,610 legitimate rows | Exact counts, reproduced by the independent verification with its own script. As rates they are uncertain: auto-block recall 12/58 has a Wilson 95% interval of [0.12, 0.33], raw-threshold recall 53/58 [0.81, 0.96] |
| E7 | Does the run log describe a documented run correctly? (A20-11) | `make runs` in the `tune_first` copy; the strict expected failure in `tests/test_sprint_portfolio.py` | The only training run of a fresh clone is marked as run from a modified tree, because `make tune` had already rewritten `reports/tuning.md` | Deterministic (the report's timing column changes every run); confirmed by the independent verification from the code and the test |
| E8 | How long does the documented path take? | `runs.json` | 1,874 s for the 41 pipeline steps at a load average of 10 to 21 (893 s in the sprint baseline); 150 s for `docs/QUICKSTART.md` | Highly uncertain as a guide to an idle laptop: one run on a shared machine |
| E9 | Two or three unexpected passes at `31ce390`? (A20-01; correction pass) | `recheck_a20_01.sh SCRATCH 31ce390` | 2 XPASS(strict) (the report and model-card tests), 1 XFAIL (the threat-model test, whose old assertion fails on a sentence that names `combined_attack` as not caught) | Deterministic; run on the commit's own `src/`, `tests/` and `scripts/` (`a20_01_recheck.txt`) |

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
- This branch's own earlier wording (`a337b67`) that the case-note gate catches 28% of bad notes, without the 71% it
  catches of the kinds of error its stated checks cover.

Invalidated by the independent verification (this branch's own wording, fixed in the correction pass):

- That PaySim needs a Kaggle account and has never been run, in the README's opening, diagram, Kaggle paragraph and
  benchmark section, and the description of PaySim as real in this document and both guides (A20-12): an open copy
  needs no account, PaySim is synthetic, and `docs/dataset_research.md` reports what a model and a one-line rule do
  on it. What stays true: the documented pipeline has not been run on PaySim.
- The README's comment that `fraud-benchmark download` fetches ULB and BAF: with no arguments it fetches every open
  dataset, the PaySim copy and Elliptic included (A20-12).
- The release gate's 0 of 120 quoted without the shipped champion that makes it hold, in the README and in sections
  6a and 8 (A20-13).
- The case-note gate's 28% given without its label as a corpus-composition figure and without the 38% its stated
  checks reached before the sprint's fixes (A20-13).
- "Most of the calibration gain" with 87-100% beside a Brier verdict: 87-100% is the log-loss share; the Brier share
  is about half on ULB and on the generator (A20-13).
- The resume bullet's claim that every finding became a fix or a pinned test, and its silence on who wrote the
  audits (section 5).
- Section 7's claim that every model number can be regenerated by anyone: the test metrics reproduce on the same
  library versions (REP-01), and 8 of 24 summary bullets do not (A20-10).
- Section 1's claim that notebook 02 changes every downstream number: what was measured is the shipped model, the
  deployed decision and three retrains, and one retrain's recall went up.

Survived (checked against artifacts or committed results):

- Every count in the "What is in it" table: five attacks (`robustness.json`), seven fabrication styles
  (`safety_evals.json`), nine scorecard axes (`scorecard.json`), five labelling policies (`feedback.py`), the 1.25x
  disparity line (`fairness.py`), the 1% jitter (`stability.json`), seven adversaries (`THREAT_MODEL.md`), ten ADRs,
  a PR-AUC interval 0.14 wide (0.1446, `confidence.json`), "no model dominates; the selected one loses on precision,
  boundary distance and privacy" (`scorecard.json` ranks).
- The benchmark numbers: forward-in-time PR-AUC from 0.188 to 0.844, 75 test frauds on ULB's forward-in-time split,
  seed SDs 0.021 and 0.051, calibration and abstention holding on all four datasets (`within.json`; their
  interpretation is narrowed in the README by A17-01 and STAT-06; STAT-05's conclusion was refuted, so C1 on BAF
  stays inconclusive).
- The XGBoost note: here `XGBoostError` names the missing OpenMP runtime, and the other three models run.
- With the order fixed, the pipeline reproduces the published model metrics from a clean copy (section 3).
- The OOD row's "costs more than it saves even when a review is free, if analysts are 95% accurate": A05's
  sensitivity table gives the OOD router +21 (interval excluding zero) at a free review and 95% accuracy.
- Every number the independent verification re-ran or traced (section 15): the deployed decision and the signature,
  A20-02's shares, interval and seed-1 retrain, A20-03's layout, A20-11, and the figures quoted from other audits.

## 12. Open uncertainties

- `make` and `uv` were not run; the check ran the command each target runs. A Makefile-only problem (a variable that
  does not expand, a missing dependency between targets) would not show here. `make setup` and the `uv`-based CI
  install were not exercised at all.
- No Docker image was built; A20-03 rests on the Dockerfile, `.dockerignore` and an in-process replay of the layout.
- Timings come from a saturated, shared machine. The sprint baseline's (893 s for the whole pipeline, at a load of
  6 to 10) are the better guide for an idle laptop.
- The notebook effect (E1) was measured with the shipped model and with three retrains; its effect on each trust
  module's report was not measured one by one, and the retrains' recall does not move the same way on every seed.
- The independent verification did not repeat the clean-copy runs (A20-06, A20-07, A20-10) or the notebook execution
  (A20-09); those rest on this branch's own runs, which agree with ARC-04, REP-02 and the sprint baseline.
- A20-10's 8 of 24 was counted at `c598b08` from one run. The commits merged since (`489e6bc`) change `narrate.py` and
  `safety_evals.py`, which feed the Safety mechanisms bullet (one of the 8); the count was not re-measured there.
- The README's in-sample red-team figures (all fabrications caught, no faithful note rejected) come from
  `reports/safety_evals.md`, written before those gate changes. Rerun in memory with the merged gate
  (`redteam_recheck.py`, correction pass), they hold: 280 of 280 adversarial notes rejected and 0 of 200 faithful
  ones, on the first 40 flagged test cases. The prompt-injection and deletion parts were not rerun.
- The PaySim figures quoted in the README come from `docs/dataset_research.md` (A16, verified and corrected); this
  branch did not re-run them (the data is not in this worktree). That audit says the generator-to-PaySim level
  (0.35 to 0.69 over three seeds) is not established.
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
3. Fix `make all`, which never tunes, and the order in `make real`, which writes the documents before feedback and
   poison run (ARC-14), or point both at `make reproduce`, so the README needs one command. The rest of the original
   step is done: since `221c108` (26 December) `make real` tunes before it trains (ARC-04) and ends with "PaySim run
   complete" instead of "real-data run complete" (PaySim is synthetic, A20-12).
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
                                                             # decision, signature, size at SIZE_AT, default
                                                             # 94907c2), image_smoke.py, notebook_split_skew.py,
                                                             # then the notebooks and lineage --strict
                                                             # (post_runs.sh), last because notebook 02 rewrites
                                                             # data/processed
$PY -m pytest -q tests/test_sprint_portfolio.py
$PY $D/record_results.py --ci-data $B/ci/data/raw/synthetic.csv   # registry records, after committing the code
bash $D/recheck_a20_01.sh $B 31ce390                         # correction pass: the three A20-01 tests at 31ce390
$PY $D/redteam_recheck.py                                    # correction pass: the README's red-team figures with
                                                             # the merged gate (in memory; redteam_recheck.txt)
```

`facts.py` and `measure.sh` write the committed `facts.json`; to compare a rerun with it instead, run `facts.py` in
the finished copy with `--out` pointing at a scratch file.

Results: `experiments/results/a20-portfolio/`; registry: `experiments/registry/a20-portfolio/`
(`fraud-registry list --study a20-portfolio`).

## 15. Independent verification

An independent verifier checked this branch at `453ce87`: the full suite there gave 718 passed, 4 skipped, 44 xfailed
(766 tests, matching the CI replica), ruff was clean, `fraud-registry validate --study a20-portfolio` found complete
provenance on all 10 records, and the branch had changed only README.md's hand-written sections outside its own paths
(the generated summary block had the same checksum on both branches). Its recommendation: **merge with fixes**.
Every number it reproduced matched; the problems were wording, chiefly in the README and the resume framing. After
the merge and this correction pass the full suite gives 771 passed, 4 skipped, 44 xfailed (819 tests), and ruff is
clean.

| Verdict | What | The verifier's evidence |
|---|---|---|
| confirmed | A20-02, notebook 02 rewrites the splits without history | Read the notebook's last cell (`data.split` and the three parquet files, no `add_account_history`). Re-ran `notebook_split_skew.py --boot 200`: destination history differs on 0.4338 of test rows and 0.569 of test frauds, the same from its own recomputation; PR-AUC 0.8887 to 0.8512, [-0.069, -0.013]; blocked 12 to 8, reviewed 483 to 428; seed 1's retrain -0.0572, as committed. Seeds 0 and 2 not re-run; noted that seed 2's recall rises |
| confirmed | A20-03, the Docker layout cannot serve `/monitor` or `evasion_risk` | Re-ran `image_smoke.py`: `ensemble` false, `evasion_risk` null, `/monitor` 503, `fraud-monitor --reference` raises `FileNotFoundError`; repository layout 200, "low", true. No image built, as stated |
| confirmed | The deployed decision and the bookkeeping signature | Its own script: 12 / 43 / 3 frauds, 0 / 483 / 44,459 legitimate rows, review share 0.01169, threshold 0.6053, band [0.0091, 0.9]; a pandas count gives 227 of 390 and 0 of 299,610 |
| confirmed | A20-11, the run log calls a fresh clone dirty | `runlog.git_dirty` (`runlog.py:39-43`) and `tune.py`'s tracked `reports/tuning.md`; the strict xfail fails on its second assertion |
| confirmed | Numbers quoted from other audits | The OOD router's +21 [7.3, 30.8]; A05-01's +104 [+72, +132], 0.049 [0.002, 0.105] and -27 [-57, -1]; operations 3.08 [1.83, 5.94] and 1.16 [1.11, 1.22]; DR-02 and DR-03; A01-15; AUD-25's 0.845; STAT-13's 11 of 29; SEC-01; 3.3e-16 and 30 path constants; conformal 618 against 30; the gate's 27.7%, 17.6% and 71%; A17-01's 87-100% (the log-loss share); the size counts in `facts.json` at `94907c2` |
| confirmed | Two new findings against this branch: A20-12 (PaySim) and A20-13 (the release gate's scope) | The README's PaySim statements against `docs/dataset_research.md` (A16-01, A16-02) on the same branch, and a test that enforced one of them; "0 of 120" against STAT-01 as corrected |
| partially confirmed | A20-01, CI red at `31ce390` | `9e70ce6` is an ancestor of `31ce390` and `ea1d1f0` is not, so the unexpected passes follow from the code; `ea1d1f0`'s message says three tests, this branch two; the clean-copy run not repeated. Correction pass: `recheck_a20_01.sh` on `31ce390`'s own code gives 2 XPASS(strict) and 1 XFAIL, so two is right |
| refuted | none | |
| not checked | A20-06, A20-07, A20-10 (the 30-minute clean-copy runs) | Not repeated for lack of disk and compute; the recorded numbers agree with ARC-04, REP-02 (untuned 0.8547) and the sprint baseline. A20-10's 8 of 24 rests on `summarize.py` output only |
| not checked | A20-04, A20-05 beyond the README review; A20-08; A20-09 | The README review found most corrections accurate and well sourced, apart from A20-12 and A20-13; the verdict names A20-08 and A20-09 only as findings that are open with no test |

The verdict's code review found `notebook_split_skew.py` and `image_smoke.py` correct, `facts.py` correct but
confusing (its docstring named `31ce390` as the size commit while the committed record counts `94907c2`, and a run
overwrites the committed record), the strict expected failures well built, and one README test that enforced a false
statement.

What the correction pass changed, item by item:

| The verifier asked | Where it was corrected |
|---|---|
| Rewrite the README's PaySim statements (opening, diagram, Kaggle paragraph, benchmark line) with A16's numbers, update the test that enforced the old wording, and stop calling PaySim real data | README hand-written sections; `docs/QUICKSTART.md` and `docs/EXPERIMENT_GUIDE.md`; section 6a; A20-12; the opening test now checks the numbers against A16's result files |
| Scope STAT-01's 0 of 120 wherever it is quoted | README release-gate row; sections 6a and 8; A20-13; `test_release_gate_figure_is_quoted_with_its_champion_scope` reads A03's replay |
| Make the resume bullet literally true and say who wrote the audits | Section 5 ("directed AI-agent audits", "many of the findings"); `test_positioning_resume_bullet_is_literally_true_and_names_who_wrote_the_audits` |
| Replace section 7's claim about every model number | Section 7, row 3 |
| Label the case-note gate's 28% as a corpus-composition figure and lead with the contract scope (38% before the fixes, 71% after) | README case-note and safety rows; sections 1, 4 (A20-04), 6c and 8; `test_readme_case_note_gate_leads_with_the_contract_scope_rate` reads A10's results |
| Nit: the 87-100% is the log-loss share | README benchmark section; section 7's honourable mention; `test_readme_calibration_sentence_gives_the_brier_share_as_well_as_the_log_loss_share` |
| Nit: "every downstream number" | Section 1, item 3, and A20-02, E1 |
| Merge the sprint branch and re-check every cited figure against the corrected documents | Merged at `489e6bc` without conflicts; the defense audit gives the OOD override's 19 / 379 / none only as per-seed averages, so the README and section 6a now cite A05-02's independent verification for the seed-42 counts; the 0.930 / 0.794 fresh-data result is now cited from `docs/data_realism_audit.md`; the README's in-sample red-team result was rerun with the merged gate (`redteam_recheck.py`: 280 of 280 adversarial and 0 of 200 faithful notes rejected); the other figures match the corrected documents |
| The `facts.py` notes | `--size-at` defaults to `94907c2`, the docstring and `measure.sh` say so, and `--out` writes elsewhere; `test_facts_script_defaults_to_the_commit_its_committed_record_counts_and_can_write_elsewhere` |
| A20-01's two against three | `recheck_a20_01.sh` and `a20_01_recheck.txt`; A20-01 and E9 |

Found in the correction pass, not by the verifier: the README's `fraud-benchmark download` comment (fixed, A20-12),
and `make real`'s "real-data run complete" message for a PaySim run (Makefile, not owned; section 13; fixed in
`221c108`, which prints "PaySim run complete").

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this review or its correction pass.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| OPERATIONS-11 | Section 3, `make monitor` | The note after AUD-32 cites A07's OBS-04b for the within-batch history mechanism; the median PSI of 10.5 is attributed to the separate, fixed `hourOfDay` defect (OBS-01) | `docs/observability_gap_study.md`: OBS-01 (median `hourOfDay` PSI 10.5 on 1,000-row null windows against a whole-day reference; AUD-32's random samples span all hours, so it did not see this; fixed) and OBS-04b (`destIsNew` is 1.0 on every request; its verification reproduces `dest_prior_txns_24h` PSI 3.66); `src/fraud_detection/monitor.py` (`check_features` skips time-of-day features on sub-day windows) |
| ENGINEERING-02, POSITIONING-07 | Section 4, A20-06 status | "`make real` still trains before it tunes" became "tunes before it trains since the merge of `sprint/orch-portfolio-fix` (`221c108`, 26 December)"; `make all` still never tunes | `Makefile:147` (`all: splits train evaluate trust`) and `Makefile:163` (`real: data splits tune train evaluate ...`); the merge's diff (`git diff 221c108^1 221c108 -- Makefile`) |
| ENGINEERING-12 | Section 6a, Impressive | "One definition of the model input shared by training, serving and every module" became a caveated strength: `train.load_split` feeds 15 modules, and 7 others align columns by hand (ARC-11, latent); "identical scores to 3.3e-16" became "today the two definitions agree, giving the same scores to within 3.3e-16" | `docs/architecture_review.md`, ARC-11 and E3 (its verification marks ARC-11 not checked: the 3.3e-16 probe was not re-run) |
| POSITIONING-02 | Section 6b, complexity without payoff | "found every component established" became "found no component novel relative to the verified prior work (about 75 searches; 100 works recorded, 99 of them verified)"; "the contribution" became "the candidate contribution" | `docs/research_novelty_audit.md`, A17-06 and its verification row (the blanket verdict is bounded by the search), and its literature note (100 works recorded, 99 verified; the one it could not verify is not cited); the wording rules in `experiments/results/orchestrator/digests/a17-novelty.json` |
| POSITIONING-03 | Section 6c, red flags | A sentence added on the best simple model in A18, the 13-flag points scorecard | `docs/baseline_comparison.md`, A18-01 (summary item 1 and the findings table), in the headline wording of `experiments/results/orchestrator/digests/a18-baselines.json`; A18's "deployed operating point" written as "the validation cost threshold", as that digest asks next to the defense audit's three-way deployed decision |
| ENGINEERING-02, POSITIONING-07 | Section 6d, complexity without payoff | "`make real` trains before it tunes" became "trained before it tuned until `221c108`" | as for A20-06 |
| POSITIONING-06 | Section 7, row 4 | The price of leaving same-step rows out of the history added: same-hour bursts are invisible to the velocity features and the OOD velocity envelope (RT-02) | `docs/adaptive_red_team_report.md`: RT-02 (HIGH, confirmed by an exact match) and its lever table (loss share 69% with every realistic lever, 48% without same-hour splits; paired -9.3 points per fraud [-13.4, -5.9]) |
| ENGINEERING-10 | Section 7, row 5 | "refuses a tampered model file" made conditional on the opt-in pin `FRAUD_MODEL_SHA256` | `docs/security_audit.md`, SEC-06 ("fixed, opt-in"; without a pin the payload runs, rerun on the corrected code); `src/fraud_detection/api.py` checks the pin only when it is set; the `Dockerfile` names it in a comment only |
| EVALUATION-06, POSITIONING-01 | Section 7, honourable mention | "is largely a consequence of class weighting" became "is partly the undoing of class-weighted training"; added that A17-01 is LOW, that the Brier share is nearly all of the gain on BAF and the Handbook simulator, and that isotonic still lowers Brier beyond the correction in 8 of 8 dataset-seed runs and helps the unweighted comparators; "rather than as a finding" became "more than as a finding" | `docs/research_novelty_audit.md` (the correction note at its top; A17-01: Brier / log-loss shares ULB 0.53 / 0.97, BAF 1.00 / 0.99, Handbook 1.00 / 1.00, synthetic 0.49 / 0.87); the A17 digest's wording rules, which name this sentence |
| POSITIONING-04 | Section 10, E2 strength | "directionally suggestive at most" replaced: in PR-AUC the sign is statistically convincing on this generator and the size depends on where it is measured; no gain in cost is shown; raising the patience alone gains as much | `docs/baseline_comparison.md`, A18-03 (+0.028 [0.016, 0.041], 11 of 12 cells; cost [-24, +2] over datasets; patience 200 alone +0.029); `docs/deep_methodology_audit.md`, A01-05 (shipped test split +0.032 [0.019, 0.045]; fresh pools +0.010 and +0.014, six paired seeds; 6 of 6 positive on pool B); `experiments/results/orchestrator/seed_optimism.log` (+0.033 over 20 seeds on the shipped test split) |
| EVALUATION-05 | Section 11, survived | "narrowed in the README by A17-01, STAT-05 and STAT-06" became "by A17-01 and STAT-06; STAT-05's conclusion was refuted, so C1 on BAF stays inconclusive" | `docs/statistical_reliability_audit.md` (the correction note and the STAT-05 row: the conclusion is refuted, the interval-overlap point stands); README.md's benchmark bullets since `d9dd058` |
| POSITIONING-07 | Section 13, step 3 | The step asks only for what is still open: `make all`, which never tunes, and `make real`'s order, which writes the documents before feedback and poison run (ARC-14); the rest is recorded as done in `221c108`: `make real` tunes before it trains (ARC-04) and prints "PaySim run complete" instead of "real-data run complete" | `Makefile:147` (`all: splits train evaluate trust`) and `Makefile:163-164` (`real: data splits tune train evaluate trust replay feedback poison`, where `trust` ends with the documents); `docs/architecture_review.md`, ARC-14, still open (its strict xfail `test_make_real_writes_documents_after_the_modules_they_quote` in `tests/test_sprint_architecture.py`) |
| POSITIONING-07 | Section 15, last paragraph | The message is marked fixed in `221c108`, which prints "PaySim run complete" | `Makefile:164` |
