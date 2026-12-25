# Autonomous research sprint: status at pause

_Paused late on 15 December 2026, when the account's weekly usage limit stopped every agent; it resumes after the
limit resets (18 December). This is an interim account, not the final report. All results are on synthetic
PaySim-shaped data unless a line says otherwise. The machine-readable summary,
[`autonomous_sprint_results.json`](autonomous_sprint_results.json), was rebuilt at this pause and is rebuilt again at
the end._

## Where things stand

- **Branch.** All sprint work is on `worktree-sprint` (worktree `.claude/worktrees/sprint`), branched from `main` at
  `4e2fb2f`. It is on GitHub as its own branch, `origin/worktree-sprint`, and holds only finished work, each piece
  merged behind the full test suite. `main` is untouched; merging into it waits for the owner. An earlier trial
  merge into `main` conflicted only in `pyproject.toml`.
- **Specialists.** All 20 wrote their audits. Two never returned the structured report that the results file counts:
  testing (A12), whose document was verified from its branch, and portfolio (A20), whose agent was stopped after it
  committed a finished document.
- **Verification.** An independent verifier checked 18 of the 20 audits (all but baselines, A18, and portfolio, A20).
  Every verdict was "merge with fixes": the numbers reproduced, and some wording claimed more than the evidence.
- **Corrections.** 13 audits are verified, corrected and merged. Four (A07, A09, A13, A17) were merged before their
  verification; their corrections are unfinished. Testing (A12) is verified, with its correction unfinished, and not
  merged. The table below gives each audit's state.
- **Tests.** The full suite passes on the pushed head: 707 passed, 4 skipped, 41 expected failures; lint
  (`ruff check src tests`) is clean. The baseline before the sprint was 100 passed and 6 expected failures; each expected failure
  added since pins an open finding.
- **Not regenerated yet.** `README.md`'s generated summary block, `REPORT.md`, `MODEL_CARD.md`, `THREAT_MODEL.md`,
  `DATASHEET.md` and `reports/*.md` still show pre-sprint numbers. The generators were fixed during the sprint; they
  are re-run on the merged code at the end.

## Specialists

| # | Area | Document | State |
|---|---|---|---|
| A01 | Methodology | `deep_methodology_audit.md` | verified, corrected, merged |
| A02 | Data realism | `data_realism_audit.md` | verified, corrected, merged |
| A03 | Statistics | `statistical_reliability_audit.md` | verified, corrected, merged |
| A04 | Red team | `adaptive_red_team_report.md` | verified, corrected, merged |
| A05 | Defenses | `defense_effectiveness_audit.md` | verified, corrected, merged |
| A06 | Operations | `operational_realism_audit.md` | verified, corrected, merged |
| A07 | Monitoring | `observability_gap_study.md` | merged before verification; verified (5 fixes); correction unfinished on `sprint/a07-observability-fix` |
| A08 | Privacy | `privacy_deep_audit.md` | verified, corrected, merged |
| A09 | Fairness | `fairness_deep_audit.md` | merged before verification; verified (5 fixes); correction not started |
| A10 | LLM safety | `llm_safety_red_team.md` | verified, corrected, merged |
| A11 | Architecture | `architecture_review.md` | verified, corrected, merged |
| A12 | Testing | `test_suite_audit.md` | finished on `sprint/a12-testing-r3`; verified (5 fixes); correction unfinished on `sprint/a12-testing-fix`; not merged |
| A13 | Security | `security_audit.md` | merged before verification; verified (5 fixes); correction unfinished on `sprint/a13-security-fix` |
| A14 | Performance | `performance_audit.md` | verified, corrected, merged |
| A15 | Reproducibility | `reproducibility_audit.md` | verified, corrected, merged |
| A16 | Datasets | `dataset_research.md` | verified, corrected, merged |
| A17 | Novelty | `research_novelty_audit.md` | merged before verification; verified (7 fixes); correction unfinished on `sprint/a17-novelty-fix` |
| A18 | Baselines | `baseline_comparison.md` | finished on `sprint/a18-baselines-r4`; not verified; not merged |
| A19 | Calibration | `calibration_research.md` | verified, corrected, merged |
| A20 | Portfolio | `project_positioning.md` | document finished on `sprint/a20-portfolio-r4`, report not returned; not verified; not merged |

Each verifier's verdict and each correction pass's report are in `experiments/results/orchestrator/agent_reports/`
(`<slug>.verdict.json`, `<slug>.fix.json`). A structured digest of each final, corrected document is in
`experiments/results/orchestrator/digests/` (12 so far). The unfinished branches are local only and are not pushed.

## What the verified and corrected audits found

These are the headline findings as they stand after verification and correction. The documents give the evidence
and the uncertainty.

- **A post-transaction balance carries much of the score.** Without `newbalanceDest`, a balance booked after the
  transaction, PR-AUC on fresh data falls from 0.895 to 0.517 (A01). If the system decides before booking, the
  headline does not describe it.
- **Much of the rest is generator bookkeeping.** A two-column bookkeeping identity in the generator is a
  zero-false-positive fraud signature; with balances booked consistently (`realism="consistent"`) PR-AUC falls to
  0.37 on average and the model ranking changes (A02). On an open copy of PaySim, one equality of raw columns
  (`amount == oldbalanceOrg`) identifies 97.8% of the frauds with precision 1.0 and no model, and a model trained on
  this project's generator reaches PR-AUC 0.35 to 0.69 there across three seeds (A16).
- **Model quality depends on the seed.** With early stopping on about 27 hold-out frauds, PR-AUC on fresh data ranges
  over 0.873 to 0.912 across nine seeds on the shipped split (0.789 to 0.920 on another random split); a patience of
  200 beat the shipped 50 in every paired run tried, across three splits. On fresh data over six paired seeds the
  tuning gain is about +0.010 to +0.014 (A01).
- **The release gate checks less than it seems.** Against the shipped champion it holds identical and better retrains;
  with a seed retrain as champion it promotes the best challenger in 24 to 28 of 30 runs and sometimes worse ones
  (12 of 180 decisions against one seed). It has no false-positive, precision or cost check (A03). The README's recall
  interval covers the truth 87% of the time, not 95%, and 11 of 29 README comparisons survive a Holm correction (A03).
- **A realistic adaptive attacker defeats the deployed decision.** With ledger-consistent edits only, 69% of fraud
  money passes with white-box access, and 29% to 56% with no queries depending on the attacker's stand-in model;
  splitting within the hour is the main lever (A04). Adversarial training recovers recall on the attacks it trains on
  (0.78) but much less on attacks held out of training (0.43), and transfers negatively to one (A04, A05). The
  published counterfactual fragility rested on impossible transactions; the realistic figure is 1.9% [0, 5.7] (A04).
- **Whether the deployed stack pays depends on an unstated review cost.** At an assumed review cost of a quarter of a
  false block, with 95%-accurate analysts, the deployed decision (calibration, review band, novelty override) costs
  more than the plain threshold on clean data (+104 [+72, +132]); at a review cost of zero it is slightly cheaper
  (-27 [-57, -1]) (A05). The novelty
  override moves 19 already-blocked frauds and 379 legitimate transactions to review and rescues none (A05). The rule
  as deployed sends 1.27% of traffic to review; the README's 0.30% holds for the review band alone (A06).
- **The narration gate was only tested on its own corpus.** On an independent corpus it catches 38% of the bad notes
  its stated checks cover (71% after the sprint's fixes; 15% of all bad notes) and falsely rejects 18% of faithful
  notes, all from 4 of 23 generators (A10). No real model output was tested.
- **Privacy.** A randomly sampled legitimate row is not exposed to membership inference; atypical legitimate rows show
  a small signal, and adversarial training raises leakage (A08).
- **Calibration.** At the shipped 59 calibration frauds, isotonic is a little worse than Platt scaling on Brier score
  (about 2%) and on the cost of the plain 1/11 rule (about 4%); the served three-way decision was not costed (A19).
- **Reproducibility.** The README's order (train, evaluate, then tune) evaluates an untuned model (PR-AUC 0.8547, not
  0.8887); `tune` must run before `train` (A11, A15).

## What is saved but unfinished

All of it is committed on local branches (work in progress committed at the pause), so nothing is lost:

- **Corrections:** monitoring (A07), testing (A12), security (A13) and novelty (A17) on their `-fix` branches; fairness
  (A09) not started.
- **Baselines (A18):** finished on `sprint/a18-baselines-r4`; needs verification and correction.
- **Portfolio (A20):** finished document on `sprint/a20-portfolio-r4`; needs its report, verification and correction.
- **Five orchestrator code fixes**, each on its own branch and unreviewed: the generated documents' wording
  (`sprint/orch-docs-fix`), the benchmark's seed-stability verdict (`sprint/orch-c7-fix`), recording which candidate
  models were skipped (`sprint/orch-candidates-fix`), choosing the privacy leaf size on validation data
  (`sprint/orch-leaf-fix`), and early-stopping hold-outs from out-of-bag rows (`sprint/orch-oob-fix`). A sixth, the
  seeded SHAP figure, is merged.

## How to resume

1. Work in `.claude/worktrees/sprint` on `worktree-sprint`. The tooling is in `.claude/sprint/` there (not in git);
   the exact state, branch heads and worktrees are at the end of `.claude/sprint/orchestrator_notes.md`, and every
   leftover item is in `.claude/sprint/final_checklist.md`.
2. Remove the stopped agents' worktrees (all clean now) so their branches can be checked out again, keeping A20's
   until its run outputs are copied.
3. Run the remaining chains: corrections for A07, A09, A12, A13 and A17 (continuing from their branches); verify and
   correct A18; finish, verify and correct A20.
4. Finish, review and merge the five orchestrator code fixes.
5. Digest the eight remaining audits and check all twenty for contradictions between them.
6. Re-run the pipeline on the merged code, regenerate the documents and check them; run the full suite.
7. Write `autonomous_research_synthesis.md` and `autonomous_sprint_final_report.md`, rebuild
   `autonomous_sprint_results.json` with `scripts/sprint/orchestrator/build_sprint_results.py`, and push.

Run at most about six agents at a time on this 8 GB machine, and keep at least 5 GB of disk free.
