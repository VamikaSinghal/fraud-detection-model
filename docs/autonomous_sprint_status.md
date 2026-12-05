# Autonomous research sprint: status at pause

_Paused on 28 November 2026 at the owner's request, to save usage. This is an interim account, not the final report.
All results are on synthetic PaySim-shaped data unless a line says otherwise. Machine-readable version:
[`autonomous_sprint_results.json`](autonomous_sprint_results.json)._

## Update, 4 December 2026 (paused again)

The sprint was restarted on 4 December and paused the same evening at the owner's request, shortly after free disk
fell to 1.5 GB (swap had grown to 13 GB while the sprint and two other sessions ran together). What changed since
the account below:

- **Three more specialists finished, none verified or merged yet.** Their structured reports are in
  `experiments/results/orchestrator/agent_reports/`; their documents are on their own branches.
  - A19 calibration, `sprint/a19-calibration` (`docs/calibration_research.md`).
  - A14 performance, `sprint/a14-performance` (`docs/performance_audit.md`).
  - A15 reproducibility, `sprint/a15-reproducibility` (`docs/reproducibility_audit.md`).
- **A08 privacy is about two hours in**, with checkpoints on `sprint/a08-privacy`. Its last commit holds changes to
  `privacy.py` and a new test file that were never run against the full suite.
- **Not started in this run:** the resumes of A06, A12, A18 and A20, every verification, and every correction.
  The three verifiers that were running (A19, A14, A15) were stopped and left nothing.
- **To resume:** `.claude/sprint/workflow5.js` encodes this state (privacy resumes, the three finished specialists go
  straight to verification, at most three agents). The Python wrapper now holds new runs while free disk is under
  2.3 GB. Free disk before restarting; the largest candidate outside the project is the 15 GB uv package cache.

## Where things stand (as of 28 November)

- **Branch.** All work is on the local branch `worktree-sprint` (worktree `.claude/worktrees/sprint`), branched from
  `main` at `4e2fb2f`. Nothing is pushed and `main` is untouched. A trial merge into the current `main` (`e72611b`)
  conflicts only in `pyproject.toml`, where both sides added command entries.
- **Specialists.** 12 of 20 finished and merged; 4 are partly done on their own branches; 4 never started.
- **Verification.** 6 of the 12 merged branches were checked by an independent verifier. Every one reproduced the main
  numbers and every one found statements stronger than the evidence. Those wording corrections are **not yet applied**
  to the six documents, so where a document and the list of corrections below disagree, the correction is right.
- **Tests.** The full suite passes on the sprint branch: 344 passed, 2 skipped, 30 expected failures (each expected
  failure pins an open finding); lint clean. The baseline was 100 passed, 6 expected failures.
- **Findings so far.** 187 across the 12 finished specialists (1 critical, 22 high among the new ones); verifiers
  checked 73 of them, confirmed 72 in whole or in part and refuted 1; 43 bugs fixed with regression tests.
- **Not regenerated.** `README.md`'s summary block, `REPORT.md`, `MODEL_CARD.md`, `THREAT_MODEL.md` and `reports/*.md`
  still show the pre-sprint numbers. The generators are fixed; they have not been re-run on the merged code.

## Specialists

| # | Area | Document | State |
|---|---|---|---|
| A01 | Methodology | `deep_methodology_audit.md` | merged, verified (fix wording) |
| A02 | Data realism | `data_realism_audit.md` | merged, verified (fix wording) |
| A03 | Statistics | `statistical_reliability_audit.md` | merged, not verified |
| A04 | Red team | `adaptive_red_team_report.md` | merged, verified (fix wording) |
| A05 | Defenses | `defense_effectiveness_audit.md` | merged, verified (fix wording) |
| A06 | Operations | `operational_realism_audit.md` | near complete on `sprint/a06-operations-r2`, not merged |
| A07 | Monitoring | `observability_gap_study.md` | merged, not verified |
| A08 | Privacy | — | not started |
| A09 | Fairness | `fairness_deep_audit.md` | merged, not verified |
| A10 | LLM safety | `llm_safety_red_team.md` | merged, verified (fix wording) |
| A11 | Architecture | `architecture_review.md` | merged, verified (fix wording) |
| A12 | Testing | `test_suite_audit.md` | near complete on `sprint/a12-testing-r2`, not merged |
| A13 | Security | `security_audit.md` | merged, not verified |
| A14 | Performance | — | not started |
| A15 | Reproducibility | — | not started |
| A16 | Datasets | `dataset_research.md` | merged, not verified |
| A17 | Novelty | `research_novelty_audit.md` | merged, not verified |
| A18 | Baselines | `baseline_comparison.md` | draft on `sprint/a18-baselines-resume`, not merged |
| A19 | Calibration | — | not started |
| A20 | Portfolio | `project_positioning.md` | draft on `sprint/a20-portfolio-resume`, not merged |

## What the sprint has established so far

Verified by an independent agent:

- **About 40% of the headline score depends on a post-transaction balance.** Without `newbalanceDest`, PR-AUC on fresh
  data falls from 0.895 to 0.517. If the system decides before booking, the headline does not describe it.
- **About half the headline is generator bookkeeping.** With balances booked consistently for every transaction
  (`synth.generate(..., realism="consistent")`), test PR-AUC is about 0.42 on the shipped seed.
- **A realistic adaptive attacker defeats the deployed decision.** With ledger-consistent edits only (splitting within
  the hour, a fresh mule account), 69% of fraud money passes with white-box access and 29% to 56% with no access,
  depending on the attacker's stand-in model. Splitting is the main lever.
- **The published fragility figure was an artifact.** None of the 53 "hidden under 10%" examples is a transaction a
  sender could make; the realistic figure is about 2%.
- **The OOD override rescues no fraud.** It moves 19 already-blocked frauds and 379 legitimate transactions to review.
- **Whether the deployed stack beats the plain threshold depends on an unstated review cost.** It is cheaper if reviews
  are free (-27 [-57, -1]) and dearer if a review costs a quarter of a false block (+118 on the shipped seed).
- **Adversarial training transfers negatively to one held-out attack** (`consistent_dest`); the effect on the others is
  weak or absent.
- **The faithfulness gate was only tested on its own corpus.** On an independent corpus, counting only the error types
  the gate claims to check, it caught 38% before the sprint's fixes and 71% after. No real model output was tested.
- **The README order evaluates an untuned model** (PR-AUC 0.8547, not 0.8887): `tune` must run before `train`.

Reported by a specialist, not yet verified:

- The release gate holds retrains that are indistinguishable from the champion; its robustness check measures an
  attack that is mostly impossible transactions. The README's recall interval covers the truth 87% of the time.
  11 of 29 README comparisons survive a multiple-testing correction.
- Real PaySim is available without Kaggle credentials; on it `amount == oldbalanceOrg` alone gives precision 1.0 and
  recall 0.978, and a model trained on this project's generator reaches PR-AUC 0.559. On a real dataset with time
  structure (Elliptic), a random split overstates PR-AUC by 0.17.
- No component of the project is novel against about 100 verified sources; the contribution is the integration and
  the audit of its own claims.
- The fairness report audits a rule that is not deployed; under the deployed decision legitimate DEBIT transactions are
  held about ten times as often as other legitimate traffic.
- The shipped monitor alerted on every window shorter than a day (fixed). Adaptive fraud is visible without labels to
  a monitor an attacker does not know about, and invisible if the attacker adds decoy frauds.
- Security: an unauthenticated request could exhaust the API's memory (fixed); authentication is off when no key is
  set (opt-in fix); no credentials anywhere in the tree or history.

## Corrections the verifiers required (not yet applied to the documents)

- **Tuning gain.** On fresh data over six paired seeds it is +0.010 [-0.001, +0.020] and +0.014 [0.011, 0.018], not the
  +0.021 of the single shipped pair.
- **Seed lottery.** The 0.79 to 0.92 range was on another random split; on the shipped split it is 0.873 to 0.912, and
  the effect appeared on one of three splits.
- **Generator seed.** "The shipped draw is the best of three" is refuted: changing only the generator seed gives 0.894.
- **Model vs rules.** On 1,170 fresh frauds the model's recall is 0.930 against 0.794 for the bookkeeping rule; the
  "cannot be told apart" statement holds only for the 58 test frauds.
- **Full stack cost.** It is not the most expensive system everywhere: it is cheaper under the small-amounts attack.
- **Release gate.** Of five retrains it held, three are indistinguishable from the champion and two are worse.
- **Gate fixes.** The invisible-character fix is incomplete (some code points and whitespace variants still pass).

Each verdict, with evidence, is in `experiments/results/orchestrator/agent_reports/<slug>.verdict.json`.

## Code changes merged on the sprint branch

- New: `tracking.py` (experiment registry, `fraud-registry`), `research_dashboard.py`, `stats.py`,
  `adaptive_attack.py`, generator realism variants in `synth.py`, two dataset loaders (open PaySim copy, Elliptic).
- Fixed, each with a regression test: account-history prior amount and overflow-safe key; ledger-consistent legacy
  attacks; counterfactual amount grid; API body limit, bounded inputs, 422s, streaming `/monitor`; documents name
  missing artifacts; scorecard ranking with missing axes; dashboard import; case-note `type` injection, percentage
  forms, invisible characters; explanation reference rows; monitor false alarms and binary features; fairness
  threshold off-by-one, missing-group thresholds, bins fitted on training data; OOD "caught" wording; schema rejects
  infinite values; reports lead with the realistic fragility figure and label the gate's rates in-sample.

## How to resume

1. Work in `.claude/worktrees/sprint` on `worktree-sprint`. Tooling is in `.claude/sprint/` there (not in git):
   `py` (Python wrapper, 2 concurrent processes), `BRIEF.md`, `STATUS.md`, `setup_worktree.sh`, `setup_resume.sh`,
   `setup_verify.sh`, `make_finish_workflow.py`, `orchestrator_notes.md`.
2. Finish the four partly done specialists from their branches (`sprint/a06-operations-r2`,
   `sprint/a12-testing-r2`, `sprint/a18-baselines-resume`, `sprint/a20-portfolio-resume`); everything they had is
   committed there as work in progress. Start A08, A14, A15 and A19 fresh.
3. Verify A03, A07, A09, A13, A16, A17 and each newly finished branch.
4. Apply every verdict's `required_fixes` to its document.
5. Re-run the pipeline on the merged code and regenerate the documents; run the full suite.
6. Write `autonomous_research_synthesis.md` and `autonomous_sprint_final_report.md`; rebuild
   `autonomous_sprint_results.json` with `scripts/sprint/orchestrator/build_sprint_results.py`.

Run at most four agents at a time on this 8 GB machine: twelve at once coincided with two restarts.
