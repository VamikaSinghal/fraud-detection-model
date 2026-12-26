# Data realism audit: what makes fraud detectable here, and which conclusions survive without it

_Specialist A02 (data scientist, data realism), branch `sprint/a02-data-realism`. Every result is on **synthetic
PaySim-shaped data** from `src/fraud_detection/synth.py` unless it is labelled **ULB (real anonymized)**. No
experiment here used PaySim (itself synthetic), and nothing was downloaded; figures quoted from other sprint
documents, such as A16's PaySim measurements in `docs/dataset_research.md`, are cited where they appear. Numbers
come from `experiments/results/a02-data-realism/` (tables in `summary.md`, everything in `summary.json`), produced
by the scripts in `scripts/sprint/a02-data-realism/` in the order of `run_all.sh`, and the headline experiments are
recorded in `experiments/registry/a02-data-realism/` (written in one batch after the runs by `record_results.py` from
`summary.json`, so they carry the commit that holds the results, not a commit made before the runs).
Every test split has 58 frauds, so one fraud is 1.7 recall points. Commands below use
`PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py` and
`D=scripts/sprint/a02-data-realism`._

_Corrected after an independent verification (section 12). Numbers attributed to "independent verification" were
measured by the verifier with its own scripts, not by the commands in this document._

## 1. Summary: what matters most

1. **Fraud in the shipped data is marked by bookkeeping, not behaviour.** Two raw columns give a zero-false-positive
   rule: `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest` fires on 227 of 390 frauds (58%) and on 0 of
   299,610 legitimate rows (independent verification: also 671 alerts, all frauds, on three fresh default draws).
   A one-line rule written from the generator's constants catches 47 of 58 test frauds with 94 alerts; the shipped
   booster catches 53 with 92. The 58 test frauds have too little power to separate them (8 vs 2 discordant frauds,
   exact McNemar p = 0.11), but on 1,170 fresh frauds the booster is clearly better: recall 0.930 against 0.794
   for the rule (198 vs 39 discordant frauds; independent verification). A booster that sees only fourteen yes/no
   inputs (nine bookkeeping identities and the five type dummies) recovers about 97% of the full model's PR-AUC
   on fresh data (0.859 vs 0.886, paired -0.027 [-0.047, -0.007]; independent verification): close, but the full
   model is detectably better. On the three harness seeds it scored 0.828 / 0.903 / 0.841 against 0.889 / 0.752 /
   0.847; the "+0.147" at seed 43 reflects a poor training-seed draw of the full model, not an identity model that
   beats it (item 8).
2. **About half the headline PR-AUC is the generator's bookkeeping.** `synth.generate(..., realism="consistent")`
   records balances the same way for both classes and changes nothing about fraud behaviour or which rows exist. On
   it, the frozen pipeline's test PR-AUC is 0.368 (mean of 3 seeds) against 0.829 on the default generator. The paired
   drop is significant at every seed (independent verification at seed 42 with a separately built pipeline: 0.8887
   -> 0.4278, paired -0.457 [-0.584, -0.349]; the drop is the same size at two other training seeds, -0.48 and
   -0.42). At seed 42, an untuned booster drops as much and a random forest more, so this is not a tuning artifact;
   logistic regression, which cannot represent exact equalities, shows no drop at that seed (0.345 -> 0.373,
   unpaired intervals; one seed).
3. **Several published findings depend on the artifacts.**
   - "Balance arithmetic is the backbone" (dropping the balance-error features costs 0.41) reproduces on the default
     generator at every seed (0.28-0.41). On the bookkeeping-consistent variant, dropping them costs nothing at any
     seed, and the destination-history group becomes the backbone instead (-0.18 to -0.24, every interval below 0).
     Mules that never receive legitimate money are the generator's other artifact.
   - The `consistent_dest` and `combined` evasion attacks never lower recall once bookkeeping is consistent.
     `combined` raises it by 8 frauds at seed 42 and is unchanged within one fraud at seeds 43 and 44. For
     `partial_drain` the counts are too small to call it an artifact: on the default generator it costs 3-8 of about
     50 caught frauds, so on the 17-26 frauds caught on `consistent` the expected loss is 1-4. These are the attacks
     as written at this audit's branch base. A rerun with the attacks as since rewritten on `worktree-sprint`
     (section 5.5) leaves `consistent_dest`, `combined` and `small_amounts` unchanged, but `split_transaction` no
     longer survives `consistent` (recall rises at one seed of three).
   - The OOD detector's "flagged rows are about 50x as likely to be fraud" holds only while frauds are behaviourally
     extreme: about 5x on the `harder` variant. "Catches the combined attack" holds on no variant once attacked frauds
     are compared with the same frauds before the attack, as `ood.shift_verdicts` now requires (A05-03, STAT-09): the
     attack does not raise their flag rate at any variant or seed (default: 0.33 / 0.24 / 0.28 of them flagged
     before, 0.28 / 0.14 / 0.17 after; section 5.5). By the OOD report's old rule (attacked frauds against legitimate
     traffic) it held on the default generator and on `consistent`, and never on `harder`.
   - "Temporal split beats random split" holds at all three default seeds but flips sign across seeds on both
     variants. The per-seed row-bootstrap intervals do not overlap in opposite directions, but they omit
     training-seed variance (about 0.10 of PR-AUC on one data set, independent verification), so they show that the
     comparison is unstable, not a property of the generator.
   - `small_amounts` survives: the model really does depend on fraud amounts being large. But a zero-false-positive
     identity rule keeps 60% recall under that attack while the booster falls to 22%, so the published number says
     which redundant artifact the booster weighted.
4. **The default generator has two defects**, pinned by strict expected-failure tests (still open). Legit drains of empty accounts
   are zero-amount transfers (3,129 rows, 1.04%). Legit drains credit the destination with the pre-drain amount (0%
   of 7,223 are consistent, against 73% of other legit TRANSFER/CASH_OUT rows), which turns the intended hard
   negatives into easy ones. `Realism(consistent_drains=True)` fixes both drain defects together (the second was not
   fixed alone); it lowers test PR-AUC by 0.09 [0.04, 0.15] at one generator/split seed (42). Independent
   verification found the effect robust to the training seed (-0.07 to -0.11 over four model seeds, every interval
   below 0); other generator seeds were not run.
5. **A monitoring bug found on the way:** at this audit's branch base, `drift.psi` returned 0 for every binary feature
   and `monitor.build_reference` dropped them, so 9 of the 22 inputs meant to be monitored, including the whole
   transaction-type mix, were never checked (confirmed by independent verification). The owner of those files has
   since fixed both on `worktree-sprint`, and the two tests that pinned the bug are ordinary regression tests now.
6. **The generator has no time.** Fraud and legit are uniform over steps and hours; early and late rows are
   indistinguishable apart from history accumulation (adversarial AUC 0.555, against 0.909 on two days of real ULB
   card data). A temporal split on this generator cannot test drift.
7. **If the PaySim data card's warning is obeyed** (no balance columns), the frozen pipeline gets 0.33 (mean) on the
   default data and 0.32 on the consistent variant. The behaviour the generator writes (amounts, types, history)
   supports a PR-AUC of about 0.33 whichever way the balances are recorded.
8. **Single runs are noisier than the bootstrap says.** The harness seeds 42 / 43 / 44 change the generator, the split
   and the model's random state together, and give a default headline of 0.889 / 0.752 / 0.847. That spread is not a
   generator effect (independent verification): generator seed 43 with split and model at 42 gives 0.894, above the
   shipped 0.889, and on the seed-43 data and split changing only the model's random state moves 0.752 to 0.852. Most
   of the 0.14 is one poor training-seed draw, a noise source the row bootstrap does not cover. Separately, the
   order of the training rows moves the shipped temporal PR-AUC between 0.892 and 0.940 (one split, five
   permutations).

## 2. How `synth.py` generates the data (default generator, read line by line)

Line numbers are for `src/fraud_detection/synth.py` at commit `af9bdc1` (before this branch); on this branch the same
lines sit about 80 lines lower, unchanged. `generate(300_000, 0.0013, seed=42)` writes the shipped CSV:
`n_fraud = int(300000 * 0.0013) = 390`, `n_legit = 299,610`. Measured shares are from `e4_time_entities.json`.

**Legitimate rows** (`synth.py:39-67`)

| Field | Process | Consequence |
|---|---|---|
| type | Categorical: CASH_OUT 0.35, PAYMENT 0.34, CASH_IN 0.22, TRANSFER 0.08, DEBIT 0.01 (`:14-15, 39`) | close to the PaySim mix (section 6) |
| amount | LogNormal(6.5, 1.6), cents (`:40`); median 677 | independent of the balance |
| oldbalanceOrg | 0 with probability 0.3, else LogNormal(9, 1.5) (`_balances`, `:18-19, 41`) | 30% of legit origins are empty |
| newbalanceOrig | CASH_IN: old + amount; otherwise max(old - amount, 0) (`:42`) | a debit larger than the balance is clipped, so `errorBalanceOrig = amount - old > 0` on 37% of legit debits; frauds never have this |
| destination balances | merchants (PAYMENT, DEBIT): 0 and 0; customers: old from `_balances`, new = old + amount (`:43-45`) | consistent bookkeeping |
| destination noise | 25% of all legit rows: newbalanceDest replaced by an unrelated `_balances` draw (`:47-48`) | 17% of merchant rows go from 0 to a positive balance, while PaySim merchants carry no balances |
| drains | 8% of legit TRANSFER/CASH_OUT: newbalanceOrig = 0 and amount = oldbalanceOrg (`:49-51`) | applied after the destination was credited with the original amount, so the destination never receives the recorded amount; for empty origins the amount becomes 0 (3,129 zero-amount legit transfers) |
| nameDest | merchants: a pool of 500 ids with probability 0.9; customers: a pool of 20,000 with probability 0.3; else a fresh id (`:52-53`) | merchants median degree 188; customer destinations median degree 1, mean 1.9 |
| step | Uniform{1, ..., 743} (`:56`) | no daily cycle, no trend |
| nameOrig | a fresh random 10-digit id (`:59`) | 299,954 unique origins in 300,000 rows: no origin history |

**Fraud rows** (`synth.py:69-89`)

| Field | Process | Consequence |
|---|---|---|
| type | TRANSFER or CASH_OUT, 50/50 (`:79`) | as in PaySim |
| oldbalanceOrg | LogNormal(10, 1.6), never zero (`:69`); median 21,831 | 2.7x the legit funded median; 0% empty against 30% |
| amount | 70%: the whole balance; 30%: U(0.5, 0.95) of it (`:70-71`) | `amount == oldbalanceOrg` on 70% of frauds (8% of legit TRANSFER/CASH_OUT) |
| newbalanceOrig | max(old - amount, 0) (`:72`) | always consistent (100% within 0.005; a float residue near 1e-12 on 8%) |
| destination | old from `_balances`; 20% credited, 80% **unchanged** (`:73-75`); no recording noise | the "money vanished" identity; with a funded destination it is a perfect signature (section 5.1) |
| nameDest | a pool of 60 mule ids with probability 0.7, else fresh (`:84`) | 178 distinct fraud destinations; 69% of frauds go to one of 56 reused mules; mules never receive legitimate money |
| step | Uniform{1, ..., 743} (`:78`) | same as legit |

**Assembly** (`:91-92`): concatenate, shuffle with `random_state=seed`; `isFlaggedFraud = TRANSFER and amount >
200,000`, exactly the documented rule (`data.py` drops it as leakage).

**What makes fraud detectable, by mechanism**

1. *Bookkeeping* (how balances are recorded; no fraud semantics in a ledger that posts every movement): the unchanged
   destination (78% of frauds vs 2.2% of legit TRANSFER/CASH_OUT; 58% vs 0 when the destination is funded); the
   origin is always debited exactly for frauds, while legit debits over the balance are clipped; legit drains carry a
   destination inconsistency that only they have.
2. *Behaviour* (plausible fraud semantics): TRANSFER/CASH_OUT only; richer victims, never empty; 50-100% of the balance
   taken; 70% of frauds to a pool of 60 mule accounts.
3. *Nothing else*: time is uniform for both classes; origins never repeat; amounts and balances have no daily or
   weekly structure.

## 3. Method

**Harness, checked against the shipped run.** `$D/common.py` rebuilds the documented pipeline in memory for any
generator variant and seed: `synth.generate`, the dtypes of `data.load_raw`, drop `isFlaggedFraud`, account history on
the full file, `data.split` (stratified 70/15/15), `features.engineer` / `to_matrix`, HistGradientBoosting with
`models/tuned_params.json`, and the cost threshold (10 FN + 1 FP) tuned on validation. `$D/repro_check.py` confirms
that for the default generator and seed 42 the train, val and test frames equal `data/processed/*.parquet` value for
value, and that test PR-AUC, recall, precision and threshold equal `models/test_metrics.json` (0.8887, 0.9138, 0.5761,
0.6053). The default seed-42 trust run reproduces `models/robustness.json` and `models/ood.json` to the reported
digits, and E9 reproduces the shipped logistic regression (0.3453) and random forest (0.7451).

**Generator variants** (the one source change on this branch). `synth.generate(rows, fraud_rate, seed, *,
realism=...)` takes a preset name or a `Realism` object with one knob per mechanism (`synth.py:24-93`, applied by
`_apply_realism` and its helpers, `synth.py:182-258`). Every variant first makes exactly the default draws, then
edits the rows with a separate random stream (`SeedSequence([seed, 0xA02])`). Two consequences:
- the default output is **byte-identical**: the sha256 of the 300,000-row CSV is
  `ccd154d720c0020e31ea15027f707cb1a696ae60da4a7d6f1c07cc709c98636d` from the original code at `af9bdc1` and from
  this branch (`repro_check.py`); `tests/test_sprint_data_realism.py` pins three sizes against hashes computed from the
  original code;
- all variants of one seed share rows, labels, steps, origin ids and split membership, so differences between
  variants at one seed are **paired** (the bootstrap resamples the same test rows for both).

| Preset | What changes (on top of the default draws) |
|---|---|
| `default` | nothing |
| `consistent` | frauds credit the destination like legit rows and get the same 25% destination-recording noise; legit drains come from funded accounts and credit the drained amount. Fraud behaviour (who is targeted, how much is taken, mule reuse) is untouched. |
| `harder` | `consistent`, plus: 25% legit drains; fraud origin balances mapped onto the legit funded distribution (rank kept); frauds take the whole balance 40% of the time, otherwise U(0.1, 0.95) of it; 22% of frauds recorded with an empty origin, as 22% of legit TRANSFER/CASH_OUT origins are under these options; 30% of rows of both classes absorb one concurrent movement in each recorded new balance. Signal left: type, amount size, share of the balance taken, mule reuse. |

`harder` is a stress test free of class-specific bookkeeping, not a calibrated model of real fraud: nothing here says
real fraud is as hard as `harder`. `consistent` is the clean single intervention. The one-knob variants in
`e6_sweep.KNOBS` apply one mechanism at a time.

**Decision rules** (I wrote them in a working note at 22:30, before the first variant run finished, but that note was
never committed; the first commit, 22:33:44, contains the presets and the harness only. So the timing is **not
independently verifiable**. The presets themselves did not change after that commit):
- a trust finding *survives* a variant if on all 3 seeds its direction holds and its magnitude is within a factor of 2
  of the default's; it is *an artifact* if it reverses or falls below half on all 3 seeds; otherwise *inconclusive*;
- a PR-AUC change between variants is *statistically convincing* only if the paired bootstrap 95% interval excludes 0
  on every seed;
- the ablation ranking *survives* if the most load-bearing group is the same on all 3 seeds and matches the default's.

**Limit of the "statistically convincing" rule.** The per-seed paired intervals are row bootstraps of one fitted
model; they omit training-seed variance, which independent verification measured at about 0.10 of PR-AUC on one data
set (section 5.4). An effect that clears the rule by less than that is not convincing on the row bootstrap alone, and
a one-knob effect measured at a single seed cannot meet the rule at all. Such effects (`zero_balance_frauds` -0.044,
`mule_legit_share` on `harder` +0.135, the time-group ablation at consistent seed 44 +0.060) are labelled
directionally suggestive below.

My expectations at the time (same uncommitted note) were partly wrong: I expected `consistent` to land at 0.5-0.75
(it is 0.37), and I expected the temporal-minus-random gap to be small and noisy (it is noisy, but large).

**Statistics.** Seeds 42, 43 and 44 drive the generator, the split and the model together (`common.splits(variant,
seed)` and `common.hgb(seed)`; seed 42 is the shipped data), so a difference between seeds cannot be attributed to
the generator alone (section 5.4). Test
PR-AUC intervals are 500-resample row bootstraps; paired differences use 300 (within a run) or 1,000 (between
variants) resamples of the same rows. Operating points are always chosen on validation; test is scored once per
configuration. Paired rule-vs-model comparisons use exact McNemar tests.

**Resources.** The machine was shared with about twenty agents (load average 25-50, once 266, and later a 3-process
cap on sprint Python processes). Every step ran alone with peak RSS under 1 GB. Nothing is subsampled except the
adversarial-validation domain classifiers (at most 40,000 rows per side, section 5.7).

## 4. Findings

Severity: CRITICAL / HIGH / MEDIUM / LOW / NOT AN ISSUE. "New" means not in `docs/audit_findings.json`; "extends"
names the prior finding it sharpens. Strength: statistically convincing / directionally suggestive / highly
uncertain / unsupported.

| ID | Finding | Severity | Evidence | Reproduction | Status | Strength |
|---|---|---|---|---|---|---|
| DR-01 | A two-column bookkeeping identity is a zero-false-positive fraud signature in the shipped data | HIGH | `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest`: 227 of 390 frauds, 0 of 299,610 legit rows (whole file); on test, 35 alerts, all frauds. Cause: `synth.py:44-48, 75` at af9bdc1. Independent verification: same counts; 671 alerts, all frauds, on three fresh default draws (1,170 frauds) | `$PY $D/e4_time_entities.py` (`bookkeeping.default`); `$PY $D/e1_signatures.py` | open; new (extends AUD-20) | convincing (exact count) |
| DR-02 | Bookkeeping rules and a fourteen-input identity model come close to the shipped booster, but the booster is detectably better | HIGH | hand rule H1: 47 of 58 test frauds in 94 alerts vs the booster's 53 in 92 (discordant 8 vs 2, McNemar p = 0.11: too few frauds to separate them). Independent verification on 1,170 fresh frauds: booster recall 0.930 vs H1 0.794 (discordant 198 vs 39, McNemar p about 1e-26); nine identity bits + type reach PR-AUC 0.859 vs 0.886 (about 97%), paired -0.027 [-0.047, -0.007]. Harness seeds: 0.828 / 0.903 / 0.841 vs 0.889 / 0.752 / 0.847 (seed 43's full model is a poor training-seed draw, DR-12) | `$PY $D/e1_signatures.py`; `$PY $D/e6_sweep.py --variant default --seed 43 --part core` | open; new (extends AUD-20, whose E21 rule had precision 0.02) | statistically convincing that the booster beats H1 and the identity model (fresh data); 97% of PR-AUC from fourteen yes/no inputs |
| DR-03 | About half the headline PR-AUC is class-specific bookkeeping | HIGH | mean test PR-AUC default 0.829, consistent 0.368, harder 0.081; paired consistent - default -0.461 [-0.583, -0.332], -0.419 [-0.560, -0.268], -0.504 [-0.628, -0.386]; untuned booster 0.855 -> 0.447 and forest 0.745 -> 0.196, logistic regression 0.345 -> 0.373 (seed 42). Independent verification (own pipeline, seed 42): 0.8887 -> 0.4278, paired -0.457 [-0.584, -0.349]; -0.48 and -0.42 at two other training seeds | `$PY $D/e6_sweep.py --variant consistent --seed 42 --part core`; `$PY $D/e9_model_classes.py`; `$PY $D/summarize.py` | open; new | convincing |
| DR-04 | Two evasion attacks (`consistent_dest`, `combined`) and the OOD detector's "frauds are novel" work only against the generator's artifacts; `partial_drain` is undecided | MEDIUM | with the attacks at this audit's branch base, on consistent `consistent_dest` / `partial_drain` / `combined` never lower recall (combined +8 frauds at seed 42, unchanged within one fraud at 43 and 44); `partial_drain` is underpowered (expected loss 1-4 of 17-26 caught frauds); OOD lift 55 / 29 / 35 default vs 5.5 / 5.8 / 4.9 harder; combined attack flagged 0.02 / 0.02 / 0.00 on harder. Rerun with the rewritten attacks of `worktree-sprint`: section 5.5 | `$PY $D/e6_sweep.py --variant consistent --seed 42 --part trust` | open; new (extends AUD-14, AUD-15) | directionally suggestive (small counts; `partial_drain` highly uncertain) |
| DR-05 | `small_amounts` measures a shortcut the booster chose among redundant artifacts | MEDIUM | booster 0.914 -> 0.224, zero-FP identity 0.603 -> 0.603 under the same attack (seed 42, attacks at this audit's branch base; rerun with the rewritten attacks in section 5.1); the loss survives consistent (0.73-0.86 relative) | `$PY $D/e1_signatures.py` (`recall_under_attack`) | open; new | convincing for the mechanism; suggestive across seeds |
| DR-06 | "Temporal split beats random split" is not a stable property | MEDIUM | temporal minus random: default +0.04 / +0.20 / +0.06; consistent -0.21 / +0.29 / +0.11 (non-overlapping intervals in opposite directions at seeds 42 and 43); harder -0.06 / +0.04 / +0.02; late-window frauds carry more mule history in every run (68-77% vs 50-57%) | `$PY $D/e6_sweep.py --variant consistent --seed 43 --part trust` | open; new | convincing that it is unstable (the per-seed intervals omit training-seed variance, so they are not evidence of a generator property) |
| DR-07 | The default generator writes zero-amount legit transfers and inconsistent legit drains | MEDIUM | 3,129 zero-amount legit rows (1.04%); 7,223 funded legit drains, 0% credit the destination by the recorded amount vs 73.2% of other legit TRANSFER/CASH_OUT (`synth.py:45, 49-51` at af9bdc1); `consistent_drains` fixes both defects together and lowers test PR-AUC by 0.090 [0.041, 0.151] (one generator/split seed, 42, paired; independent verification: -0.07 to -0.11 over four training seeds) | `$PY -m pytest tests/test_sprint_data_realism.py --runxfail -k "zero_amount or recorded_amount"` | open (2 strict xfails); new | convincing (exact) |
| DR-08 | PSI ignores every binary feature: 9 of the 22 inputs meant to be monitored, including the whole transaction-type mix, are never checked | MEDIUM | `drift.psi` returns 0.0 for Bernoulli(0.1) vs Bernoulli(0.9) (two-bin PSI 3.54) and for a TRANSFER share moving 8% -> 50% (two-bin 1.05); `monitor.build_reference` drops the same features (`drift.py:29-31`, `monitor.py:43-45` at the branch base) | `$PY $D/e10_drift_blindspot.py`; `$PY -m pytest tests/test_sprint_data_realism.py -k "psi or monitor"` | fixed on `worktree-sprint` by the owner of `drift.py`/`monitor.py` after this audit (the two tests are ordinary regression tests now); new | convincing (deterministic) |
| DR-09 | The generator has no time structure, so a temporal split cannot test drift | MEDIUM | hour p = 0.57, day p = 0.44, step KS p = 0.64; early-vs-late adversarial AUC 0.555 (history artifacts) vs 0.909 on ULB (real anonymized); early vs late frauds 0.53 vs 0.86 | `$PY $D/e2_adversarial_validation.py`; `$PY $D/e4_time_entities.py` | open; extends AUD-07 | convincing |
| DR-10 | Mules are pure, so destination history is a mule lookup | MEDIUM | among rows with destination history, 100% of frauds and 0% of legit rows go to a destination with an earlier fraud; 0 of 178 fraud destinations ever receive legit money. (My `mule_legit_share` knob does not fix this: it makes mules more conspicuous, section 5.11) | `$PY $D/e4_time_entities.py` | open; extends AUD-08 | convincing (exact) |
| DR-11 | The post-transaction balance columns carry no detectable signal beyond bookkeeping | MEDIUM | decision-time model minus full model: -0.42 / -0.32 / -0.46 on default (all CIs below 0); -0.01 / +0.05 / +0.03 on consistent and -0.02 / 0.00 / +0.03 on harder (none below 0; intervals about +/-0.08 on 58 frauds). Independent verification at seed 42: -0.421 [-0.543, -0.306] default, -0.010 [-0.097, +0.063] consistent | core parts | open; new | convincing on default; on the variants, no detectable effect (not shown to be zero) |
| DR-12 | **Refuted as worded** (was: "the default headline moves 0.14 with the generator seed alone; the shipped draw is the best of three"). The harness seed changes generator, split and model together; the 0.14 spread is mostly one poor training-seed draw | LOW | default test PR-AUC 0.889 / 0.752 / 0.847 at joint seeds 42 / 43 / 44; OOD lift 55 / 29 / 35. Independent verification: generator 43 with split and model 42 gives 0.894 (above the shipped 0.889); on the seed-43 data and split, model random_state 43 / 42 / 0 gives 0.752 / 0.852 / 0.838 | core and trust parts; verifier's own runs | refuted (generator attribution); the training-seed noise it reveals extends AUD-16, AUD-17 | refuted |
| DR-13 | The shipped temporal PR-AUC depends on the row order | LOW | same rows, features and hyperparameters: 0.9381 in `drift.py`'s order (reproduced exactly), 0.928 in the generator's order, 0.892-0.940 over five permutations (HGB's positional early-stopping split); one temporal split, 53 test frauds | `$PY $D/e7_temporal_row_order.py` | open; new | convincing that row order moves this number (deterministic); not checked by the verifier |
| DR-14 | "A depth-3 tree gets most of the way" is not a marker of synthetic data | NOT AN ISSUE | depth-3 tree share of the booster: 0.24 synthetic default vs 0.93 on ULB (real anonymized, 3 seeds); the synthetic signature is an exact identity, not a shallow threshold | `$PY $D/e5_real_reference.py`; `$PY $D/e1_signatures.py` | closed (insight); new | convincing |
| DR-15 | `dataset_provenance.md`'s "only 0.15% of accounts repeat, so no history" probably holds for origins only | LOW | matches the origin-id duplication I recall for the Kaggle file; destination ids are reported to repeat far more (about 2.7M unique in 6.36M rows; recalled, unverified) | needs the PaySim file | open; new | highly uncertain |
| DR-16 | "Balance arithmetic is the backbone" holds only where the generator writes the label into the balances; without that, the backbone becomes the mule history, the generator's other artifact | MEDIUM | drop balance_errors: default -0.408 / -0.277 / -0.395 (all CIs below 0); consistent -0.016 / +0.029 / -0.017 and harder -0.018 / +0.003 / +0.025 (all CIs contain 0); drop history on consistent -0.208 / -0.239 / -0.184 (all CIs below 0; top group on test and validation at every seed) | `$PY $D/e6_sweep.py --variant consistent --seed 42 --part ablation` | open; new (extends AUD-20) | convincing |

## 5. Experiments

### 5.1 Deterministic signatures (E1; default generator, seed 42 = the shipped data and split)

`$PY $D/e1_signatures.py --variant default --seed 42` ->
`e1_signatures_default_42.json`. Everything is fitted on train, operating points are chosen on validation, test is
scored once. HGB reference: test PR-AUC 0.8887 [0.824, 0.945], 92 alerts, 53 of 58 frauds (recall 0.914, precision
0.576).

One- and two-condition rules on the test split (45,000 rows, 58 frauds); the HGB's interval here is a 500-resample
bootstrap with a different resampling seed from the sweep's, hence [0.824, 0.945] vs [0.82, 0.95]:

| Rule | Alerts | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| type in {TRANSFER, CASH_OUT} | 19,438 | 0.003 | 1.000 | 0.003 |
| amount == oldbalanceOrg | 1,580 | 0.023 | 0.621 | 0.015 |
| amount == oldbalanceOrg > 0 | 1,121 | 0.032 | 0.621 | 0.020 |
| newbalanceOrig == 0 | 14,483 | 0.002 | 0.621 | 0.002 |
| origEmptiedOut | 3,982 | 0.009 | 0.621 | 0.006 |
| errorBalanceOrig != 0 | 22,821 | **0.000** | **0.000** | 0.001 |
| errorBalanceDest != 0 | 24,199 | 0.002 | 0.810 | 0.002 |
| destination balance unchanged | 13,614 | 0.003 | 0.810 | 0.003 |
| destination unchanged and type in {T, C} | 465 | 0.101 | 0.810 | 0.082 |
| **R_dest: oldbalanceDest > 0 and newbalanceDest == oldbalanceDest** | **35** | **1.000** | **0.603** | 0.604 |
| dest_prior_txns > 0 | 19,914 | 0.002 | 0.569 | 0.001 |
| amount == 0 | 459 | 0.000 | 0.000 | 0.001 |

No single field separates; one two-column identity does, perfectly, for 60% of the test frauds. On the whole file
it fires on 227 of 390 frauds and 0 of 299,610 legit rows (`e4_time_entities.json`, `bookkeeping.default`). The
mechanism is in the code: legit customer destinations are credited (`synth.py:45`) or overwritten by an unrelated
balance (`:48`, which equals the old balance only when both are 0), merchants start at 0 (`:44`), and 80% of frauds
leave the destination untouched (`:75`). Not one legit row can produce "funded and unchanged". `errorBalanceOrig != 0`
is the mirror image: 51% of test rows, no fraud at all (frauds always debit exactly; legit debits larger than the
balance are clipped at 0, `:42`).

Hand rule H1, written from the generator's constants (TRANSFER/CASH_OUT, a funded origin, at least half the balance
taken (`:71`), an exact origin debit (`:72`), destination unchanged (`:75`)): 94 alerts, precision 0.500, recall
0.810. Against the HGB on the same 58 frauds: both catch 45, only the HGB 8, only H1 2, neither 3. Exact McNemar on
the 10 discordant frauds: p = 0.11. The HGB raises 53 true alerts in its 92; at H1's 94 alerts it still has 53. So
the tuned 28-feature booster beats a one-line rule that inverts the generator by 6 frauds, which this test set has too
little power to distinguish from chance. That is a statement about 58 frauds, not an equivalence: independent
verification scored both on three fresh default draws (seeds 1001-1003, 900,000 rows, 1,170 frauds), where the shipped
booster's recall is 0.930 against H1's 0.794 (discordant 198 vs 39, McNemar p about 1e-26) at precision 0.525 vs
0.508. The booster is clearly better than the rule. (H1 was written from the code; I had seen class-level shares of
these identities on the full file before writing it, but no threshold was tuned on any split. The docstring of
`e1_signatures.py` says "before looking at any data"; this paragraph is the accurate version.)

Shallow trees (class weighting chosen on validation): depth 1, 2, 3 reach test PR-AUC 0.046, 0.148, 0.240 (5%, 17%,
27% of the HGB's). They split on `deltaOrig` and `dest_prior_amount` first and cannot express "new == old" without
two splits on `deltaDest` plus the type split. Offered the exact identity bits as features, the same trees reach
0.046, 0.191, 0.504 (5%, 21%, 57%), and depth 4 reaches 0.713 (80%). At the HGB's validation alert rate, the depth-4
tree with identity bits flags 8 leaves and catches 0.759 (83% of the HGB's recall). No rule set I evaluated reaches
90% of the HGB's recall at its alert rate. H1 comes closest: 47 frauds in 94 alerts against the HGB's 53 in 92, which is
89% of its recall at 102% of its alerts (90% would need 48).

**Rules under attack** (the five evasion attacks of `adversarial.py` applied to the 58 test frauds; `split_transaction`
counts a fraud as caught if any piece is flagged). "Branch base" is `adversarial.py` at `af9bdc1`, as in the committed
`e1_signatures_default_42.json`; "sprint" is the same command rerun after the verification on `worktree-sprint`
(`e1_signatures_default_42_sprint_head.json`), where `partial_drain` and `small_amounts` keep the bank's destination
booking and `split_transaction` counts earlier pieces in the history and never overdraws. Not re-run by the verifier.

| Attack | HGB (branch base) | HGB (sprint) | R_dest (both) | H1 (both) |
|---|---|---|---|---|
| clean | 0.914 | 0.914 | 0.603 | 0.810 |
| partial_drain | 0.862 | 0.914 | 0.603 | 0.810 |
| consistent_dest | 0.776 | 0.776 | 0.000 | 0.000 |
| small_amounts | **0.224** | **0.224** | **0.603** | 0.224 |
| split_transaction | 0.603 | 0.741 | 0.603 | 0.603 |
| combined | 0.552 | 0.552 | 0.000 | 0.000 |

With both versions of the attacks, `small_amounts` leaves the destination balance of an unchanged-destination fraud
alone, so the zero-false-positive identity still catches 60% of the
attacked frauds, while the booster falls to 22%: it learned to lean on amount size, which is redundant with the
identity in the training data. `consistent_dest` is the mirror image. The published evasion results measure which of
several redundant generator artifacts the booster happened to weight.

### 5.2 Two defects in the default generator (pinned, not fixed)

1. **Zero-amount legit transfers.** `synth.py:49-51` drains 8% of legit TRANSFER/CASH_OUT rows by setting
   `amount = oldbalanceOrg`; 30% of those origins are empty, so the "drain" is a transfer of 0.00. The shipped file has
   3,129 such rows (1.04% of all rows, 2.4% of legit TRANSFER/CASH_OUT), all legit.
2. **Drains credit the destination with the pre-drain amount.** The destination was credited at `:45` before `:51`
   changed the amount, so a drained row's destination receives a different sum than the one recorded. Among legit
   TRANSFER/CASH_OUT drains from funded accounts, 0% credit the destination by the recorded amount, against 73% of
   other legit TRANSFER/CASH_OUT rows (the rest carry the 25% recording noise). The drains exist to be hard
   negatives that share the fraud drain identity (`amount == oldbalanceOrg`, origin emptied); this defect gives them an
   inconsistency that only they have, so they are easy negatives.

Both contradict the module docstring ("Legit rows keep balances consistent"). Fixing either changes the default CSV
and every downstream number, so they are pinned by strict expected-failure tests
(`tests/test_sprint_data_realism.py::test_default_generator_writes_no_zero_amount_transactions`,
`::test_default_legit_drains_credit_the_destination_with_the_recorded_amount`) and `Realism(consistent_drains=True)`
is the fix. Its effect alone on PR-AUC is in section 5.11.

Minor, no action: 8.2% of frauds carry a floating-point residue (about 1e-12) in `errorBalanceOrig` instead of an exact
0 (the trees do not care; an exact-equality rule would); `errorBalanceOrig` is exactly 2 x amount for every CASH_IN row
by its debit-oriented definition (`features.py:13`); 17% of merchant rows move from 0 to a positive balance because
the destination noise also hits merchants (`:47-48`), while PaySim documents no merchant balances.

### 5.3 A "simulator detector" and models that obey the data card (E6 core, 3 seeds)

`$PY $D/e6_sweep.py --variant <v> --seed <s> --part core` for v in default/consistent/harder, s in 42/43/44 ->
`sweep/<v>_<s>_core.json`. All models are the frozen booster on a restricted input; operating points on validation.

- **S1, pure bookkeeping** (six exact identities of one row: destination unchanged, destination credited exactly,
  origin debited exactly, destination empty before, destination empty after, amount zero). In a ledger that posts
  every movement these are constants or data-quality facts; they have no fraud semantics.
- **S2** adds three balance-state identities (origin empty before, origin empty after, amount equals the balance),
  which have some behavioural reading. "+ type" adds the five type dummies.
- **Decision-time**: drop what does not exist when the transaction is decided (the post-transaction balances and
  everything derived from them: `newbalanceOrig`, `newbalanceDest`, `errorBalance*`, `delta*`, `origEmptiedOut`).
- **Data-card compliant**: also drop `oldbalanceOrg`, `oldbalanceDest`, `amountToOrigBalance` (the data card says the
  four balance columns must not be used).

Test PR-AUC (seed 42 / 43 / 44) and the paired difference to the full booster on the same rows:

| Model | default | consistent | harder |
|---|---|---|---|
| full booster (28 features) | 0.889 / 0.752 / 0.847 | 0.428 / 0.333 / 0.343 | 0.147 / 0.049 / 0.046 |
| S1: six bookkeeping identities | 0.606 / 0.589 / 0.468 | 0.005 / 0.004 / 0.004 | 0.003 / 0.003 / 0.003 |
| S1 + type | 0.677 / 0.692 / 0.584 | 0.008 / 0.009 / 0.012 | 0.006 / 0.006 / 0.009 |
| S2 + type (nine identities + type) | **0.828 / 0.903 / 0.841** | 0.033 / 0.040 / 0.052 | 0.006 / 0.007 / 0.009 |
| S2 + type minus full, paired 95% CI | [-0.153, +0.004] / **[+0.046, +0.273]** / [-0.082, +0.081] | all below 0 | all below 0 |
| decision-time | 0.468 / 0.432 / 0.380 | 0.418 / 0.381 / 0.371 | 0.131 / 0.051 / 0.079 |
| decision-time minus full | -0.42 / -0.32 / -0.46 (all CIs below 0) | -0.01 / **+0.05** / +0.03 (CIs [-0.09, +0.07], [+0.006, +0.105], [-0.03, +0.08]) | -0.02 / 0.00 / +0.03 (all CIs contain 0) |
| data-card compliant | 0.390 / 0.341 / 0.271 | 0.395 / 0.300 / 0.275 | 0.042 / 0.043 / 0.033 |

Three readings, each holding on all three seeds (with the qualifications given):
1. On the default generator, the six pure-bookkeeping bits alone flag a block of frauds with **precision 1.00** (recall
   0.60 / 0.59 / 0.47 at the validation-chosen threshold): the zero-false-positive identity of section 5.1 is there at
   every seed. Fourteen yes/no inputs (nine identities, five type dummies) come within the row-bootstrap noise of the
   28-feature booster at seeds 42 and 44, and score above it at seed 43 (+0.147 [+0.046, +0.273]). The seed-43
   comparison is not evidence that the identity model is better: the full model at seed 43 is a poor training-seed
   draw (0.752; 0.852 with only the model's random state changed, independent verification), and the interval is a
   row bootstrap that ignores training-seed variance. On fresh data with more power (independent verification, 1,170
   frauds) the identity model reaches 0.859 against 0.886, about 97% of the full model's PR-AUC, paired -0.027
   [-0.047, -0.007]: what the amounts, balances, ratios, time and history features add beyond these indicators is
   small but detectable.
2. The post-transaction balances are worth 0.32-0.46 PR-AUC on the default generator and nothing detectable on either
   variant (where dropping them is neutral or slightly helpful, with intervals of about +/-0.08 on 58 frauds). No
   signal beyond the generator's bookkeeping was detected in them; a small one cannot be ruled out.
3. The decision-time model barely changes between default and consistent (0.43 vs 0.39 mean), while the full model
   halves. That is the check that the two generators differ in what the post-transaction columns record and in little
   else.

Shallow trees on the full features (class weighting chosen on validation), depth 1 / 2 / 3, mean over seeds: default
0.037 / 0.116 / 0.200 (4% / 14% / 24% of the booster); consistent 0.029 / 0.079 / 0.185; harder 0.005 / 0.008 / 0.014.

### 5.4 How much of the headline is the generator's bookkeeping (E6 core, 3 seeds)

| Variant | Test PR-AUC seed 42 [95% CI] | seed 43 | seed 44 | mean (sd) | recall at the cost threshold, mean |
|---|---|---|---|---|---|
| default | 0.889 [0.82, 0.95] | 0.752 [0.63, 0.87] | 0.847 [0.76, 0.92] | 0.829 (0.070) | 0.87 |
| consistent | 0.428 [0.31, 0.56] | 0.333 [0.20, 0.47] | 0.343 [0.20, 0.48] | 0.368 (0.052) | 0.37 |
| harder | 0.147 [0.06, 0.24] | 0.049 [0.02, 0.11] | 0.046 [0.03, 0.10] | 0.081 (0.057) | 0.09 |

Paired differences on the same test rows (1,000 bootstrap resamples; `summary.md`):

| Comparison | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| consistent minus default | -0.461 [-0.583, -0.332] | -0.419 [-0.560, -0.268] | -0.504 [-0.628, -0.386] |
| harder minus consistent | -0.281 [-0.398, -0.158] | -0.284 [-0.402, -0.166] | -0.296 [-0.408, -0.175] |

Every interval excludes 0: by the rule fixed in advance, both steps are statistically convincing. Recording the
balances the same way for both classes removes 0.42-0.50 of PR-AUC, more than half of the headline, without changing
a single fraud's behaviour.

Independent verification rebuilt the pipeline without `common.py` and got 0.8887 (default) and 0.4278 (consistent)
at seed 42, paired -0.457 [-0.584, -0.349]; with the model's random state set to 0 and 1 on the same data the drop
is -0.479 [-0.607, -0.364] and -0.420 [-0.544, -0.312]. Seeds 43/44 and `harder` were traced to the committed JSON,
not re-run.

My expectation for `consistent` (in an uncommitted note, section 3) was 0.5-0.75. The result is below that range, so
the bookkeeping matters more than I expected.

**The seed spread on the default generator is not a generator effect.** An earlier version of this report said "the
generator seed alone moves the headline by 0.14 (0.752 to 0.889)" and "the shipped draw is the best of three". That
is wrong (independent verification): the harness seed drives the generator, the split and the model together. With
the other two held at 42, generator seed 43 gives 0.894, above the shipped 0.889. On the seed-43 data and split, the
model's random state alone gives 0.752 (43), 0.852 (42) and 0.838 (0); generator 43 + split 42 + model 43 gives
0.900, generator 42 + split 43 + model 42 gives 0.818, generator 42 + split 42 + model 43 gives 0.873. Most of the
0.14 spread is one poor training-seed draw (early stopping), a noise source of about 0.10 that the row bootstrap
does not cover and that earlier audits already documented (AUD-16, AUD-17). The seed-43 column of every table in
this report therefore mixes a generator draw with that training draw.

**Is it the tuning?** E9 (`$PY $D/e9_model_classes.py`, seed 42) fits the three model classes of `train.build_models`
with their untuned settings on the same rows:

| Model | default | consistent | harder |
|---|---|---|---|
| logistic regression | 0.345 [0.23, 0.48] | **0.373** [0.26, 0.50] | 0.046 [0.02, 0.10] |
| random forest | 0.745 [0.63, 0.84] | **0.196** [0.11, 0.30] | 0.030 [0.02, 0.06] |
| HistGradientBoosting, untuned | 0.855 [0.76, 0.93] | 0.447 [0.33, 0.58] | 0.087 [0.03, 0.17] |
| HistGradientBoosting, tuned (the sweep) | 0.889 | 0.428 | 0.147 |

The default column reproduces the shipped numbers exactly (0.3453, 0.7451, and the untuned 0.855 of AUD-16). The
untuned booster drops as much as the tuned one, so the drop is not a tuning artifact. Logistic regression, the one model
class that cannot represent an exact equality, shows no drop (0.345 -> 0.373). The model ranking looks
generator-specific: the untuned booster's lead over logistic regression shrinks from +0.51 to +0.07, and the random
forest falls from second to last. These are seed-42 results with unpaired intervals (E9 was run at one seed), so the
ranking change is directionally suggestive, not established.

### 5.5 Which trust findings survive (E6 trust, 3 seeds)

`$PY $D/e6_sweep.py --variant <v> --seed <s> --part trust` -> `sweep/<v>_<s>_trust.json`. Per-seed values are seed 42
/ 43 / 44. Verdicts use the rules fixed in section 3, applied to each variant against the default.

**Evasion** (the five attacks of `adversarial.py` on the 58 test frauds, recall at the validation-tuned threshold):

| Attack | default | consistent | harder |
|---|---|---|---|
| clean | 0.91 / 0.79 / 0.90 | 0.38 / 0.45 / 0.29 | 0.10 / 0.10 / 0.07 |
| small_amounts | 0.22 / 0.31 / 0.21 | 0.05 / 0.12 / 0.05 | 0.03 / 0.14 / 0.05 |
| relative recall loss under small_amounts | 0.75 / 0.61 / 0.77 | 0.86 / 0.73 / 0.82 | 0.67 / -0.33 / 0.25 |
| partial_drain | 0.86 / 0.72 / 0.76 | 0.40 / 0.45 / 0.29 | 0.12 / 0.16 / 0.09 |
| consistent_dest | 0.78 / 0.55 / 0.78 | 0.38 / 0.47 / 0.31 | 0.14 / 0.10 / 0.07 |
| split_transaction | 0.60 / 0.50 / 0.64 | 0.17 / 0.31 / 0.22 | 0.07 / 0.12 / 0.07 |
| combined | 0.55 / 0.29 / 0.52 | **0.52 / 0.47 / 0.31** (above clean at every seed) | 0.17 / 0.16 / 0.12 |

- `small_amounts` **survives** `consistent` (relative loss 0.73-0.86 against 0.61-0.77): fraud amounts are still large
  there, and the booster still leans on them. On `harder` it is **inconclusive**: clean recall is 4-6 frauds, and at
  seed 43 the attack *raises* recall. Together with section 5.1 (a zero-false-positive identity keeps 60% recall under
  the same attack), the defensible statement is "this model's recall depends on fraud amounts being large", not
  "fraudsters evade by sending small amounts".
- `consistent_dest` and `combined` are **artifacts**: on `consistent` neither lowers recall at any seed. `combined`
  raises it by 8 frauds at seed 42 and is unchanged within one fraud at seeds 43 and 44 (+1, +1, a single fraud
  each). They work only against the default generator's bookkeeping identities.
- `partial_drain` is **undecided, not an artifact**: on `consistent` it does not lower recall (+1, 0, 0 frauds), but on
  the default generator it costs only 3-8 of 46-53 caught frauds, so on the 22 / 26 / 17 frauds caught on
  `consistent` the expected loss is 1-4 frauds. The test cannot tell "no effect" from "the same relative effect".
- `split_transaction` **survives** `consistent` with the branch-base attack (relative loss 0.55 / 0.31 / 0.24 against
  0.34 / 0.37 / 0.29), but not with the rewritten one (below).
- These verdicts describe the five attacks as written in `adversarial.py` at this audit's branch base (`af9bdc1`).
  `worktree-sprint` has since rewritten three of them (`partial_drain` and `small_amounts` keep the bank's destination
  booking; `split_transaction` counts earlier pieces in the history and never overdraws).

**Rerun with the rewritten attacks** (after the verification; `$PY $D/e6_sweep.py --variant <v> --seed <s> --part
trust --tag _sprint_head` on `worktree-sprint` -> `sweep_sprint_head/<v>_<s>_trust.json`; not re-run by the
verifier). The model, the OOD block and the temporal block are identical to the committed `sweep/` files at every
rerun seed; only the evasion counts change. Frauds caught of 58 (relative recall loss in brackets):

| Attack | default 42 / 43 / 44 | consistent 42 / 43 / 44 |
|---|---|---|
| clean | 53 / 46 / 52 | 22 / 26 / 17 |
| partial_drain | 53 (0.00) / 46 (0.00) / 46 (0.12) | 28 (-0.27) / 27 (-0.04) / 17 (0.00) |
| consistent_dest (unchanged attack) | 45 / 32 / 45 | 22 / 27 / 18 |
| small_amounts | 13 (0.75) / 18 (0.61) / 12 (0.77) | 3 (0.86) / 7 (0.73) / 3 (0.82) |
| split_transaction | 43 (0.19) / 41 (0.11) / 45 (0.13) | 20 (0.09) / 22 (0.15) / 25 (-0.47) |
| combined | 32 / 17 / 30 | 30 / 27 / 18 |

- `small_amounts`, `consistent_dest` and `combined` give the same counts as before: their verdicts stand.
- `partial_drain` with the bank booking the destination: on the default generator it costs nothing at seeds 42 and
  43 and 6 frauds at seed 44; on `consistent` it raises recall at seed 42 (+6) and changes at most one fraud
  elsewhere. Still undecided, and now weak on the default generator too.
- `split_transaction` on the default generator costs 0.11-0.19 of recall with the rewritten attack (0.29-0.37 before).
- `split_transaction` no longer survives `consistent`: it costs 2 and 4 frauds at seeds 42 and 43 and *raises* recall
  by 8 at seed 44, so by the rule of section 3 it is **inconclusive**. The "survived" entry in section 9 holds for the
  branch-base attack only.

**OOD detector** (`ood.attach`: isolation forest at a 1% validation flag rate plus the range envelope):

| Quantity | default | consistent | harder |
|---|---|---|---|
| test flag rate | 0.88% / 1.08% / 1.09% | 0.92% / 1.00% / 1.07% | 0.99% / 0.92% / 1.10% |
| share of clean frauds flagged | 0.33 / 0.24 / 0.28 | 0.33 / 0.22 / 0.26 | 0.05 / 0.05 / 0.05 |
| fraud rate flagged / unflagged | 55 / 29 / 35 | 52 / 28 / 32 | 5.5 / 5.8 / 4.9 |
| currency_x100 flagged | 0.87 / 0.88 / 0.87 | 0.87 / 0.87 / 0.87 | 0.88 / 0.88 / 0.88 |
| combined_attack flagged | 0.28 / 0.14 / 0.17 | 0.26 / 0.16 / 0.19 | **0.02 / 0.02 / 0.00** |

- "Catches currency_x100" **survives** everywhere: it is a pure input-scale shift.
- "Novel rows are about 50x as likely to be fraud" **survives** `consistent`, and so does "catches the combined
  attack", but only by the OOD report's old rule (attacked frauds against legitimate traffic). Against the same frauds
  before the attack (a comparison `ood.shift_verdicts` now also requires), the attack does not raise the flag rate at
  any seed of any variant in the table above ("combined_attack flagged" is below "share of clean frauds flagged" in
  every cell), so the detector catches `combined` on none of them (A05-03 in `docs/defense_effectiveness_audit.md`;
  STAT-09 in `docs/statistical_reliability_audit.md`). On `harder` both claims fail, the second even by the old rule,
  and both are **artifacts** (lift about 5x; the combined attack is flagged at most 1.7 times the legit rate, never
  near the 5x line the OOD report uses for "caught"). The detector's fraud signal is that the generator's frauds are
  behaviourally extreme (rich victims, whole-balance drains), not that novelty and fraud go together. The published
  50x is also the highest of the three joint seeds (29x and 35x at the other two, which change the split and the model
  as well as the generator; section 5.4).

**Temporal split against random split** (`drift.temporal_split`: train on the earliest 70% of steps, test on the last
15%; the random split as shipped; each with and without the history features):

| | default | consistent | harder |
|---|---|---|---|
| random-split PR-AUC | 0.889 / 0.752 / 0.847 | 0.428 / 0.333 / 0.343 | 0.147 / 0.049 / 0.046 |
| temporal-split PR-AUC | 0.928 / 0.947 / 0.911 | 0.218 / 0.620 / 0.457 | 0.085 / 0.085 / 0.069 |
| temporal minus random | +0.04 / +0.20 / +0.06 | **-0.21 / +0.29 / +0.11** | -0.06 / +0.04 / +0.02 |
| same, without history features | +0.07 / +0.16 / -0.06 | -0.03 / +0.19 / -0.08 | -0.02 / +0.00 / +0.01 |
| test frauds with destination history: temporal / random | 0.68 vs 0.57 / 0.77 vs 0.50 / 0.73 vs 0.50 | same rows | same rows |
| frauds in the temporal test window | 53 / 71 / 66 | | |

- On the default generator the temporal split scores higher at every seed, as published (0.938 vs 0.889). On both
  variants the sign flips between seeds, and on `consistent` the two intervals fail to overlap in *opposite*
  directions (seed 42: 0.22 [0.15, 0.31] vs 0.43 [0.31, 0.56]; seed 43: 0.62 [0.49, 0.74] vs 0.33 [0.20, 0.47]).
  Verdict: **inconclusive** on both variants. "Temporal beats random" is not a stable property of the pipeline. The
  non-overlapping intervals are row bootstraps that omit training-seed variance (about 0.10 on one data set,
  section 5.4), so they show instability, not a property of the generator. Seed 42 reproduced bit for bit under
  independent verification; seeds 43 and 44 were not re-run by the verifier.
- What moves it is which frauds land in the last 15% of steps. Late frauds carry more mule history in every run (68-77%
  vs 50-57%), the window holds 53-71 frauds, and without history the default gap loses its consistent sign. There is
  no drift to be robust to (section 5.7). The comparison measures history accumulation and test-window luck, not
  temporal robustness.

### 5.6 Does "balance arithmetic is the backbone" survive? (E6 ablation, 3 seeds)

`$PY $D/e6_sweep.py --variant <v> --seed <s> --part ablation` -> `sweep/<v>_<s>_ablation.json`. The groups of
`ablation.GROUPS`, each dropped in turn, the frozen booster refitted; test PR-AUC change against the full model with a
paired 95% interval (300 resamples). Seed 42 on the default generator reproduces the shipped `models/ablation.json` to
four digits (drop balance_errors -0.4081).

| Group dropped | default (42 / 43 / 44) | consistent (42 / 43 / 44) | harder (42 / 43 / 44) |
|---|---|---|---|
| balance_errors | **-0.408 / -0.277 / -0.395** (all CIs below 0) | -0.016 / +0.029 / -0.017 (all CIs contain 0) | -0.018 / +0.003 / +0.025 (all CIs contain 0) |
| raw_balances | -0.073 / -0.032 / -0.039 | +0.021 / +0.011 / -0.004 | -0.013 / -0.008 / +0.016 |
| history | -0.049 / -0.063 / -0.024 | **-0.208 / -0.239 / -0.184** (all CIs below 0) | -0.090 / -0.016 / -0.022 (only seed 44's CI excludes 0) |
| amount | -0.005 / +0.035 / -0.019 | +0.048 / -0.021 / +0.037 | -0.060 / -0.002 / -0.002 |
| type | -0.018 / +0.003 / -0.014 | -0.064 / -0.005 / +0.001 | -0.050 / -0.014 / -0.005 |
| time | -0.002 / +0.002 / -0.009 | -0.006 / +0.001 / +0.060 | -0.004 / +0.002 / +0.002 |
| destination | +0.000 / -0.006 / +0.010 | +0.013 / -0.016 / -0.002 | -0.014 / -0.007 / -0.003 |
| most load-bearing (test; validation) | balance_errors at every seed, on both | **history at every seed, on both** | history at every seed on test; amount / type / amount on validation |

On the default generator the shipped finding reproduces at every seed, though its size varies (0.28-0.41). It does not
survive the removal of class-specific bookkeeping. On `consistent`, where only the recording of balances changed,
dropping the balance-error group costs nothing detectable at any seed. The history group takes its place, and does so
convincingly: -0.18 to -0.24, every interval below 0, top on test and on validation at every seed. On `harder` nothing
is clearly load-bearing: the largest loss (history again) excludes 0 at one seed of three, and the validation and
test rankings disagree. By the rule fixed in advance the default's ranking does not survive on either variant.

So "balance arithmetic is the backbone" describes where the generator writes its fraud label. Once that is removed,
the model's backbone becomes the destination history, which is the generator's other artifact: mules that never
receive legitimate money (section 5.9). The ablation ranking moves from one generator artifact to the next. Whether
any of these groups would carry signal on real fraud cannot be judged from synthetic data alone; mule reuse in
particular was "unknown" for PaySim in this audit (section 7, row 12), and PaySim, itself synthetic, has since been
found to have no mule pool (`docs/dataset_research.md`, A16-04). (One more cell: dropping the time features *helps* at
consistent seed 44, +0.060 [+0.002, +0.112]. It is the only one of 63 intervals to exclude 0 in that direction, which
is about what chance gives at this many comparisons, and it is smaller than the training-seed noise; directionally
suggestive at most, though it agrees with AUD-07.)

Seed 42 on `consistent` reproduced under independent verification (own pipeline): drop balance_errors 0.428 -> 0.411
(-0.016, paired [-0.091, +0.051]); drop history 0.428 -> 0.219 (-0.208, paired [-0.323, -0.089]). Seeds 43/44 and
`harder` trace to `sweep/*_ablation.json` and were not re-run.

### 5.7 Adversarial validation (E2)

`$PY $D/e2_adversarial_validation.py` -> `e2_adversarial_validation.json`. A booster tries
to tell two row sets apart; 5-fold out-of-fold ROC-AUC, mean and fold sd; each side at most 40,000 rows (subsampled).

| Row sets | Synthetic default | Synthetic harder | ULB (real anonymized) |
|---|---|---|---|
| random split: train vs test | 0.499 +/- 0.005 | 0.501 +/- 0.006 | 0.502 +/- 0.005 |
| temporal (first 70% vs last 15%): all features | 1.000 | 1.000 | n/a |
| temporal: without the time index | 0.802 +/- 0.002 | 0.802 +/- 0.002 | n/a |
| temporal: stationary features (no time index, no cumulative counts) | 0.555 +/- 0.002 | 0.555 +/- 0.003 | 0.909 +/- 0.002 (V1-V28 + Amount) |
| temporal: only cumulative history counts | 0.785 +/- 0.002 | 0.786 +/- 0.002 | n/a |
| temporal: frauds only, stationary features | 0.53 +/- 0.06 (53 per side) | 0.48 +/- 0.03 | 0.86 +/- 0.07 (52 per side) |
| temporal: amount only | | | 0.559 +/- 0.004 |

The random split is exchangeable on both data sets, as it must be. What separates them is time. The ULB data, two
days of real card traffic, are strongly non-stationary (0.91 overall, 0.86 among frauds). The generator is
stationary: without the time index and the cumulative counts, early and late rows are nearly indistinguishable, and
the residual 0.555 is not drift either. E10 (`$PY $D/e10_drift_blindspot.py`, univariate, no model) traces it to
`destIsNew`, a function of the cumulative `dest_prior_txns` (new-destination share 0.575 early vs 0.502 late;
univariate AUC 0.463), and to `hourOfDay`, whose late window starts at hour 9 (univariate AUC 0.530); every other
stationary feature is within 0.003 of 0.5. Early and late frauds are indistinguishable (0.53). So on this generator a
temporal split tests one thing: what history accumulation does to the history features. It cannot test drift.

The same check exposed a monitoring bug (section 5.12): `destIsNew` shifts by 7 points between the periods, yet
`drift.psi` reports 0.0 for it.

### 5.8 Time (E4)

`$PY $D/e4_time_entities.py` -> `e4_time_entities.json` (full shipped file, 300,000
rows, 390 frauds).

| Test | Result |
|---|---|
| fraud rate by hour of day (24 bins), chi-square | 21.2 on 23 df, p = 0.57 |
| fraud rate by day of month (31 bins), chi-square | 30.6 on 30 df, p = 0.44 |
| step distribution, fraud vs legit, two-sample KS | D = 0.037, p = 0.64 |
| daily fraud counts | mean 12.6, variance/mean 1.04 (Poisson dispersion p = 0.41) |
| legit volume by hour, max/min | 1.06 (flat) |
| shipped ablation: time features only | test PR-AUC 0.0013 = the base rate |

The hourly fraud-rate range (0.06% to 0.20%, a 3.1x ratio) is the noise of about 16 frauds per bin. Neither `step`,
`hourOfDay` nor `dayOfMonth` carries any signal. This confirms the latent half of AUD-07 with tests: the absolute time
index costs no ranking skill here (E05), and for ranking it would matter only on data with time structure. PaySim has
some: its first two weeks are busier (documented), and its legit volume follows a daily cycle while fraud is roughly
flat (recalled, unverified). A random-split model with `step` as an input would learn the fraud rate of each calendar
position, which a deployment never revisits. The shipped model still uses `step` and `dayOfMonth`, so even here a
calendar roll alone moves its scores: with `step` + 744 hours and nothing else changed, 17% of rows and 61% of frauds
score differently, the calibrated level falls 11 points (E/O 1.085 to 0.973) and recall at the 1/11 rule 2.0 points,
and the rule's cost does not move because false alarms fall too (CAL-09 in `docs/calibration_research.md`; measured
for the shipped model only). A07's label-free alarm battery alarms on 40% of 45,000-row windows after the same roll
and attributes 36 of its 41 alarms to adversarial adaptation (OBS-07 in `docs/observability_gap_study.md`;
directionally suggestive, not independently checked).

### 5.9 Entities and what the history features encode (E4)

| Quantity | Value |
|---|---|
| origin accounts | 299,954 unique in 300,000 rows; 46 repeat (0.03% of rows) |
| destination accounts | 166,358 unique |
| legit merchant destinations | median degree 188 (pool of 500, `synth.py:52`) |
| legit customer destinations | median degree 1, mean 1.9, 72% seen once |
| fraud destinations | 178 accounts for 390 frauds; 56 receive 2 or more (69% of frauds); at most 10 |
| fraud destinations that ever receive legit money | 0 |
| rows with destination history (earlier transaction to the same destination) | fraud 54%, legit 44% |
| ... of which the destination had an earlier fraud | **fraud 100%, legit 0%** |
| PR-AUC of the label lookup "destination had an earlier fraud" | 0.544 |
| ROC-AUC of `dest_prior_amount` among rows with history | 0.523 |

Mules are pure: no legitimate transaction ever goes to a destination that has received a fraud, and every fraud with
destination history goes to one that has. Whatever lets the model recognise "this destination has received
fraud-like money before" is therefore a mule lookup. The model has to reconstruct it from amounts, counts and type
(`dest_prior_amount` alone is weak, 0.52, because merchants and pooled customer accounts also accumulate history).
That is the mechanism behind AUD-08 (69% of test frauds go to a destination that received a training fraud). Real
mule accounts are often ordinary accounts that also receive legitimate money; my attempt to model that with the
`mule_legit_share` knob failed (section 5.11).

### 5.10 A real-data reference point (E5, E8; ULB, real anonymized)

`$PY $D/e5_real_reference.py` -> `e5_real_reference.json`; `$PY $D/e8_pure_regions.py` -> `e8_pure_regions.json`.
ULB credit-card data (284,807 rows, 492 frauds, 74 test frauds per split), V1-V28 and Amount, the same frozen booster
configuration, stratified 70/15/15 split for seeds 42 / 43 / 44.

| | seed 42 | seed 43 | seed 44 | mean |
|---|---|---|---|---|
| booster test PR-AUC [95% CI] | 0.772 [0.66, 0.86] | 0.757 [0.65, 0.86] | 0.716 [0.61, 0.82] | 0.748 |
| depth-1 / 2 / 3 tree, share of the booster | 0.67 / 0.83 / 0.91 | 0.67 / 0.82 / 0.94 | 0.73 / 0.80 / 0.95 | 0.69 / 0.82 / 0.93 |
| best single feature (V14), PR-AUC | 0.621 | 0.671 | 0.628 | |

On real anonymized data a depth-3 tree gets 93% of the booster's PR-AUC, against 24% on the synthetic default. So "a
shallow model does almost as well" is not a sign of synthetic data; real fraud data are often low-dimensional in this
sense (here thanks to PCA components fitted on the whole data set, a leak of its own, documented in
`docs/dataset_provenance.md`). What separates the generator from real data is not shallowness but **exactness**: on
the synthetic default a two-column identity isolates 58% of frauds with not a single legit row, and a model of nine
yes/no identities matches the booster.

E8 measures pure regions without any model: the largest share of frauds a single one-sided threshold isolates with no
legit row at all, on the whole data set. On ULB one threshold on V18 does this for 14.4% of the frauds (V16 10.6%,
V17 10.4%), so pure regions exist in real data too. On the synthetic default no single feature isolates any fraud
this way, yet the two-column identity isolates 58%; on `harder` neither does anything. I did not search two-feature
regions on ULB, so how large ULB's best two-feature pure region is remains open. The defensible contrast is
qualitative: in ULB the pure regions sit in the tails of continuous features, while in the generator a single exact
equality covers more than half of all frauds.

### 5.11 One mechanism at a time (E6 pr, seed 42)

`$PY $D/e6_sweep.py --variant <knob> --seed 42 --part pr` (knobs in `e6_sweep.KNOBS`): the default generator with a
single mechanism changed, same rows and split, paired against the default's 0.889 (1,000 resamples). Every row is one
generator, split and model seed, so by the rule of section 3 none is statistically convincing on its own; effects
comparable to the training-seed noise (about 0.10), such as `zero_balance_frauds` (-0.044) and `fraud_dest_credit`
(-0.058), are directionally suggestive at most. Only the drain fix was checked over training seeds (below).

| Knob (alone) | What it changes | Test PR-AUC [95% CI] | minus default [paired 95% CI] |
|---|---|---|---|
| `fraud_dest_credit` | frauds credit the destination exactly | 0.831 [0.73, 0.91] | -0.058 [-0.130, +0.014] |
| `fraud_dest_noise` | frauds get the legit 25% destination-recording noise | 0.718 [0.60, 0.81] | **-0.171 [-0.261, -0.099]** |
| `consistent_drains` | both drain defects of section 5.2 fixed together | 0.799 [0.70, 0.88] | **-0.090 [-0.151, -0.041]** |
| `consistent_drains` + `legit_drain_rate=0.25` | the fix, and three times as many legit drains | 0.711 [0.59, 0.81] | **-0.178 [-0.265, -0.099]** |
| `zero_balance_frauds=0.22` | 22% of frauds recorded with an empty origin, as legit rows are | 0.845 [0.75, 0.92] | **-0.044 [-0.088, -0.009]** |
| `balance_noise=0.3` | 30% of rows of both classes absorb a concurrent movement | 0.662 [0.54, 0.77] | **-0.227 [-0.338, -0.124]** |
| `fraud_balance="legit_like"` | fraud origin balances drawn like legit ones | 0.901 [0.83, 0.96] | +0.012 [-0.021, +0.052] |
| fraud amounts varied (40% full drains, else U(0.1, 0.95)) | how much fraud takes | 0.864 [0.78, 0.93] | -0.024 [-0.088, +0.030] |
| `mule_legit_share=0.002` | some legit transfers routed to the mules | 0.885 [0.81, 0.95] | -0.003 [-0.017, +0.010] |
| `consistent` (the first three together) | | 0.428 [0.31, 0.56] | -0.461 [-0.583, -0.332] |

Three things follow.
1. **The artifacts are redundant.** Removing the "money vanished" identity alone costs 0.06, not significant: the
   booster falls back on the next artifact (fraud destinations are now always credited *exactly*, while legit ones
   carry recording noise). The three bookkeeping mechanisms together cost 0.46, more than the sum of their separate
   effects (0.32). Any single-artifact ablation therefore understates how much the headline depends on bookkeeping.
2. **The two drain defects together inflate the headline by 0.09** [0.04, 0.15] at this generator/split seed.
   `consistent_drains` fixes both at once (zero-amount drains and the pre-drain credit), so neither was measured
   alone. Independent verification found the effect stable over four training seeds (-0.073, -0.089, -0.113,
   -0.072; every interval below 0); other generator seeds were not run. Fixing them is not cosmetic.
3. **Behavioural knobs barely matter on the default generator** (fraud balances, fraud amounts: within noise), because
   the bookkeeping already identifies frauds. Behaviour starts to matter only once the bookkeeping is gone
   (sections 5.4-5.6).

**A knob that did not do what I intended.** `mule_legit_share` was meant to make mules look like ordinary accounts.
On the default generator it changes nothing; on `harder` it *raises* PR-AUC from 0.147 to 0.282 (paired +0.135
[+0.034, +0.263]; one seed, directionally suggestive; not re-run by the verifier). Routing extra legitimate transfers to the 60 mules gives them more inflows than a typical customer
destination (median degree 1), so the history features find them more easily. A realistic "imperfect mule" needs mules
drawn from ordinary, already-active legit accounts. I did not build that, and nothing in this report rests on this
knob.

### 5.12 A monitoring blind spot found on the way: PSI ignores every binary feature

`drift.psi` (`drift.py:27-36`) builds quantile bins from the reference sample and returns 0.0 when fewer than three
distinct edges remain. For a binary feature the edges are always {0, 1}, so its PSI is 0 whatever happens (E10,
`$PY $D/e10_drift_blindspot.py`): Bernoulli(0.1) against Bernoulli(0.9) gives 0.0 where the two-bin PSI is 3.54, and
a TRANSFER share moving from 8% to 50% gives 0.0 where it is 1.05. `monitor.build_reference` (`monitor.py:43-45`)
applies the same rule and silently leaves such features out of the reference. On the shipped validation split, 9 of
the 22 model inputs that are not exempt by design are never monitored: all five transaction-type dummies,
`destIsMerchant`, `destIsNew`, `origEmptiedOut` and `orig_prior_txns_24h`. A change in the transaction-type mix, a
plausible early sign of a fraud campaign or a product change, is invisible to both the drift report and the
label-free monitor (only the score PSI might catch it indirectly). The temporal adversarial validation found it:
`destIsNew` moves from 57.5% to 50.2% between the early and late periods while `drift.psi` reports 0.0 for it.

Pinned at the time by `tests/test_sprint_data_realism.py::test_psi_sees_a_shift_in_a_binary_feature` and
`::test_monitor_reference_covers_binary_features` (strict expected failures). Independent verification confirmed the
behaviour at this audit's branch base (two-bin PSI 3.46 and 0.97 on its own draws; 9 of 22 monitorable columns
collapse; `monitor.build_reference` keeps 13). Status now: the owner of `drift.py` and `monitor.py` has fixed both on
`worktree-sprint`, and the two tests are ordinary regression tests that pass. The line references above
(`drift.py:27-36`, `monitor.py:43-45`) describe the code before that fix.

### 5.13 The shipped temporal PR-AUC depends on the order of the rows (E7)

`$PY $D/e7_temporal_row_order.py` -> `e7_temporal_row_order.json`. My harness first gave 0.928 for the temporal split
where `models/drift.json` says 0.9381. The rows, features and hyperparameters were identical; only the row order
differed. `drift.main` concatenates the train, val and test parquet files before splitting by time (`drift.py:127`),
and HistGradientBoosting's internal early-stopping split (`validation_fraction=0.1`) is drawn by position.

| Row order of the same training rows | Temporal test PR-AUC |
|---|---|
| as `drift.py` builds it | **0.9381** (the shipped number, reproduced exactly) |
| the generator's order | 0.9276 |
| five random permutations | 0.932, 0.925, 0.940, 0.892, 0.928 |

On this one temporal split (53 test frauds), the order of the rows alone moves this single number between 0.892 and
0.940 over five permutations, four of which fall in 0.925-0.940. That is one more noise source that a row bootstrap
does not cover. How large it is on other splits, data sets or comparisons was not measured; five permutations of one
test set do not support a general threshold for single-run comparisons. (Not re-run by the verifier; the committed
`e7_temporal_row_order.json` traces to these numbers.)

## 6. Against what is documented about PaySim

PaySim is itself synthetic: the published file is the output of an agent-based simulator (`docs/dataset_research.md`
section 3), and "PaySim" here means that file, as opposed to this project's PaySim-shaped generator.
Nothing was downloaded. "Documented" means the Kaggle data card for `ealaxi/paysim1` or Lopez-Rojas, Elmir and
Axelsson (EMSS 2016) as summarised in `docs/dataset_provenance.md` section 2.1; "recalled" means figures widely
reported in public analyses of the Kaggle file that I remember but could not check here. Recalled figures (the type
mix, the per-type fraud counts 4,097 / 532,909 and 4,116 / 2,237,500, about 2.7M unique destinations, the hour-of-day
profile) are **not measured here** and cannot be traced to any file or command in this audit; none of my conclusions
rests on them alone. A later sprint study, `docs/dataset_research.md` (A16), measured PaySim directly and
supersedes them where it overlaps: there, `amount == oldbalanceOrg` alone gives precision 1.0 and recall 0.978 on
TRANSFER/CASH_OUT rows (A16-02).

| Property | PaySim | Status | Synthetic default (measured) | Match? |
|---|---|---|---|---|
| Size and time | 6,362,620 rows, 744 hourly steps (30 days) | documented (row count from secondary sources) | 300,000 rows, steps 1-743 | scaled down 21x; 58 test frauds |
| Fraud share | 8,213 frauds, 0.13% | secondary, unverified | 390, 0.130% | yes |
| Fraud types | TRANSFER and CASH_OUT only | documented | TRANSFER 196, CASH_OUT 194 | yes |
| Type mix | CASH_OUT 35%, PAYMENT 34%, CASH_IN 22%, TRANSFER 8%, DEBIT 0.7% | recalled | 35.0 / 34.0 / 22.0 / 8.0 / 1.0% | yes (the generator was calibrated to it) |
| Fraud rate within type | TRANSFER about 0.8%, CASH_OUT about 0.2% | recalled (4,097 / 532,909 and 4,116 / 2,237,500) | 0.81% / 0.19% | yes |
| Balance columns | the data card says not to use them: detected frauds were cancelled, so their balances were not updated | documented | the generator writes exactly this artifact (80% of frauds leave the destination unchanged) | copies a documented artifact |
| amount == oldbalanceOrg | separates fraud almost perfectly (leakage); measured later: precision 1.0, recall 0.978 (`docs/dataset_research.md`, A16-02) | provenance doc; A16 | 70% of frauds vs 3.5% of legit rows (8% of legit TRANSFER/CASH_OUT) | copies it, weaker |
| Merchant balances | no balance information for `M` accounts | documented | 17% of merchant rows move from 0 to a positive balance (destination noise applied to merchants) | no (harmless: merchants are all legit) |
| Zero-amount rows | not documented; I do not know the count | unknown | 3,129 legit (1.04%), all drains of empty accounts | generator defect (section 5.2) |
| isFlaggedFraud | a 200,000 TRANSFER rule that the file applies to only 16 rows | documented / provenance doc | exactly the rule (36 rows) | no (dropped as leakage anyway) |
| Origin reuse | about 0.15% of origin ids repeat | provenance doc | 0.015% | yes (no origin history in either) |
| Destination reuse | destination ids repeat heavily (about 2.7M unique ids in 6.36M rows) | recalled; fraud destinations measured by A16 | 166,358 unique destinations; 70% of frauds to 60 fraud-only mules | for frauds, no: PaySim's frauds go to practically unique destinations (2.1% to the 60 busiest; `docs/dataset_research.md`, A16-04); see AUD-08 |
| Time | the first two weeks are busier; legitimate volume follows a daily cycle while fraud is roughly flat, so the fraud share is highest at night | first part provenance doc, second part recalled | uniform steps for both classes; no hour or day effect (section 5.8) | no |

The provenance doc's "only about 0.15% of accounts appear more than once, so there is effectively no account
history" matches the origin-id duplication I recall for the Kaggle file (about 6.35M unique `nameOrig` in 6.36M
rows); destination ids are reported to repeat far more, so the sentence probably holds for origins only. This
matters because the project's history features are destination features. It needs the PaySim file to settle.

## 7. Realism scorecard

Verdict column: **match** (the generator reproduces it), **artifact** (the generator has a property that makes the
task easier and that real data is not known to have), **missing** (real data have structure the generator lacks),
**unknown** (cannot be checked without the PaySim file). "PaySim" entries are documented or recalled (section 6), or
measured in `docs/dataset_research.md` (rows 6 and 12).

| # | Property | PaySim | ULB (real anonymized) | Synthetic default | consistent | harder | Verdict for the default |
|---|---|---|---|---|---|---|---|
| 1 | fraud share, fraud types, type mix | 0.13%; TRANSFER/CASH_OUT only; mix 35/34/22/8/0.7% | 0.17%; no types | 0.13%; TRANSFER/CASH_OUT; 35/34/22/8/1% | same | same | match |
| 2 | random split exchangeable (adversarial AUC) | (by construction) | 0.502 | 0.499 | - | 0.501 | match |
| 3 | early vs late rows distinguishable (stationary features) | busier first two weeks; daily cycle (recalled) | **0.909** | 0.555, and that residual is a history artifact | - | 0.555 | **missing**: no drift |
| 4 | early vs late frauds distinguishable | ? | **0.86** | 0.53 | - | 0.48 | **missing** |
| 5 | fraud rate varies by hour of day | yes (recalled) | clock unknown | no (p = 0.57) | no | no | **missing** |
| 6 | a zero-false-positive two-column identity | `amount == oldbalanceOrg`: precision 1.0, recall 0.978 on TRANSFER/CASH_OUT (`docs/dataset_research.md`, A16-02) | none known | `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest`: 58% of frauds, 0 legit | none | none | **artifact** (a different identity from PaySim's, covering fewer frauds) |
| 7 | largest fraud share isolated with zero legit rows (one threshold; one identity) | ? | 14.4% (V18); identities n/a | 0% by any one threshold; **58%** by one two-column identity | 0%; 0% | 0%; 0% | **artifact**: an exact equality, not a tail |
| 8 | nine-identity + type model, share of the full model's PR-AUC (seeds 42 / 43 / 44) | ? | n/a | 0.93 / 1.20 / 0.99 (seed 43: a poor training draw of the full model); about 0.97 on fresh data (independent verification) | 0.08 / 0.12 / 0.15 | 0.04 / 0.14 / 0.20 | **artifact** |
| 9 | what the post-transaction balances add (full minus decision-time model) | must not be used (data card) | n/a | +0.42 / +0.32 / +0.46 | +0.01 / -0.05 / -0.03 | +0.02 / 0.00 / -0.03 | **artifact** |
| 10 | depth-3 tree share of the booster's PR-AUC (mean of 3 seeds) | ? | 0.93 | 0.24 | 0.51 | 0.24 (near the base rate) | not an artifact marker (real data is more shallow) |
| 11 | origin accounts repeat | about 0.15% (provenance doc) | no ids | 0.015% | same | same | match |
| 12 | mule reuse, mules receive legit money | no mule pool: 2.1% of frauds go to the 60 busiest fraud destinations and 0.6% of fraud destinations receive a second fraud (`docs/dataset_research.md`, A16-04 and section 7.1); legit inflows not measured | no ids | 69% of frauds to 56 reused accounts; mules never receive legit money | same | same | **artifact** (mule pool and purity) |
| 13 | zero-amount transactions | not documented | n/a | 3,129 legit (1.04%) | 0 | 0 | **artifact** (defect) |
| 14 | merchant balances | none (documented) | n/a | 17% of merchant rows gain a balance | same | same | mismatch, harmless |
| 15 | isFlaggedFraud | rule applied inconsistently (16 rows, recalled) | n/a | exactly the rule (36 rows) | - | - | mismatch, dropped as leakage |

What the scorecard says: the generator matches PaySim on the marginal statistics it was calibrated to (rows 1, 2,
11), has bookkeeping artifacts of the kind PaySim's documentation warns about (rows 6, 8, 9), though in a different
and weaker form than PaySim's own identity (row 6; section 6), adds a mule pool, a mule purity and a zero-amount
defect of its own (rows 12, 13), and has none of the temporal structure that real data have (rows 3-5). Every row that
makes the task easier is a bookkeeping or entity-purity property. Whether any of them would carry over to real fraud
is not something synthetic data can show. Mule reuse was unknown for PaySim in this audit (row 12); A16 has since
measured it: PaySim has no mule pool (2.1% of its frauds go to the 60 busiest fraud destinations, against 69.7% in the
generator; `docs/dataset_research.md`, A16-04), so row 12 is an artifact, and so is the mule-history backbone found
on `consistent` (section 5.6).

## 8. Claims invalidated

Each is a published claim (README "What the current run shows" or a report) that does not survive as a statement
about fraud detection. All on synthetic data.

| Claim | What the evidence says | Strength |
|---|---|---|
| Test PR-AUC 0.8887 (and recall 0.914) describes the model's skill | About half of it is the generator's bookkeeping: 0.368 mean on the bookkeeping-consistent variant (paired drop significant at every seed; reproduced independently at seed 42 and over two more training seeds); a model of nine yes/no identities plus type recovers about 97% of its PR-AUC on fresh data (0.859 vs 0.886, the full model detectably better; independent verification). The single number is also sensitive to the training seed: on the seed-43 data and split the model's random state alone moves it 0.752 to 0.852 (independent verification) | statistically convincing (the bookkeeping share) |
| "Removing balance-error features costs 0.408 PR-AUC": balance arithmetic is the backbone | The number reproduces (0.28-0.41 over three seeds), but the balance-error features are where the generator writes its fraud-only identities. On the bookkeeping-consistent variant dropping them costs nothing at any seed, and the mule-history group becomes the backbone instead (-0.18 to -0.24), which is the generator's other artifact | statistically convincing |
| `consistent_dest` and `combined` attacks cut recall | Neither lowers recall on the consistent variant at any seed (attacks as at this audit's branch base); `combined` raises it by 8 frauds at seed 42 and is unchanged within one fraud at 43 and 44. `partial_drain` is undecided: underpowered at 17-26 caught frauds (section 5.5) | directionally suggestive (small counts); `partial_drain` highly uncertain |
| OOD-flagged rows are about 50x as likely to be fraud; the detector catches the combined attack | Holds while frauds are behaviourally extreme (consistent: 28-52x; seed 42 reproduced independently, 52x); about 5x and never caught on `harder`; the 50x is the highest of three joint seeds (29x, 35x), which vary split and model as well as the generator. "Caught" here is the OOD report's old rule (attacked frauds against legitimate traffic): against the same frauds before the attack, which `ood.shift_verdicts` now also requires, the combined attack does not raise the flag rate at any variant or seed, so it is caught on none (A05-03, STAT-09; section 5.5) | directionally suggestive (3 seeds, 58 frauds) |
| Temporal split PR-AUC 0.9381 vs random 0.8887 (time-based validation is at least as good) | Positive at all three default seeds, but the sign flips across seeds on both variants with non-overlapping intervals in opposite directions; there is no drift in the generator; late-window frauds carry more mule history | convincing that the comparison is unstable (the per-seed intervals omit training-seed variance); unsupported as evidence about drift |

## 9. Claims that survived

| Claim | Evidence | Strength |
|---|---|---|
| `small_amounts` cuts recall sharply | relative loss 0.73-0.86 on consistent vs 0.61-0.77 on default (3 seeds); inconclusive on harder (4-6 frauds caught clean). Reading: the model depends on fraud amounts being large | directionally suggestive |
| `split_transaction` cuts recall | with the branch-base attack: relative loss 0.24-0.55 on consistent vs 0.29-0.37 on default. With the attack as rewritten on `worktree-sprint`: 0.09 / 0.15 / -0.47 on consistent (recall rises at seed 44), so inconclusive (section 5.5) | directionally suggestive for the branch-base attack only |
| The OOD detector catches a currency x100 shift | 0.87-0.88 flagged on every variant and seed | statistically convincing |
| The random split is exchangeable (no train/test leakage by construction) | adversarial AUC 0.499 (default), 0.501 (harder), 0.502 (ULB) | statistically convincing |
| Absolute time features cost no ranking skill on this data (AUD-07's "latent") | chi-square and KS tests in section 5.8; time-only ablation at the base rate | statistically convincing (for this generator only) |

## 10. Open uncertainties

- **PaySim** (itself synthetic). This audit's comparisons with PaySim rest on the data card, the paper as summarised
  in `docs/dataset_provenance.md`, and figures I recall from public analyses (labelled), except where they cite A16's
  measurements in `docs/dataset_research.md` (sections 5.6 and 6, scorecard rows 6 and 12, and below). The most
  important unknowns: whether PaySim's fraud destinations are reused (mules) and whether its mule accounts also
  receive legitimate money; how often a funded destination stays unchanged in its fraud rows; its hour-of-day profile.
  A16 has since measured two of them on the open copy (`docs/dataset_research.md` section 7.1; steps 1-354). Fraud
  destinations are almost never reused: 2.1% of frauds go to the 60 busiest fraud destinations (69.7% in the
  generator), and 0.6% of fraud destinations receive a second fraud. A funded destination left unchanged is almost
  absent: 49.2% of frauds leave the destination unchanged and 49.1% have both destination balances at zero, a
  difference of one fraud in 3,955 (`experiments/results/a16-datasets/paysim_vs_generator.json`), against 227 of 390
  frauds in the generator (DR-01). Legitimate inflows to fraud destinations and the hour-of-day profile remain
  unmeasured.
- **Is `harder` too hard?** It removes every class-specific bookkeeping identity at once and moves fraud amounts and
  balances towards legit ones. Real fraud could be easier (fraudsters behave more differently than this) or harder
  (no mule reuse). `harder` bounds the artifact effect; it does not estimate real performance. `consistent` is the
  cleaner single intervention.
- **58 test frauds.** At every seed one fraud is 1.7 recall points. Variant-level PR-AUC differences are large enough
  to survive this; small differences (ablation deltas of a few hundredths, evasion recalls on `harder`, where clean
  recall is 4-6 of 58) are not.
- **Frozen hyperparameters.** The tuned parameters were tuned on the default generator. E9 shows that the untuned
  settings of all three model classes drop the same way (seed 42 only); a booster re-tuned on `consistent` might still
  recover some PR-AUC (not run). The comparison measures the frozen pipeline, which is what the published numbers
  describe.
- **Attacks are generator-relative.** The five evasion attacks were designed against the default generator's
  artifacts; on other generators some of them make frauds easier to detect (section 5.5). Their numbers on the
  variants describe those attacks, not a realistic adversary.
- **Row-order sensitivity** of single runs (section 5.13) is one more noise source not covered by the bootstrap.
- **Training-seed variance.** Every interval here is a row bootstrap of one fitted model. Independent verification
  found the model's random state alone moving test PR-AUC by about 0.10 on one data set (section 5.4). Results that
  rest on one seed and clear zero by less than that are directionally suggestive only.

## 11. Recommended next steps (proposals; none of these is applied on this branch)

1. **Report every headline next to its `consistent` value.** The variant keeps the same rows, labels, split and fraud
   behaviour and changes only how balances are recorded, so `headline(default) - headline(consistent)` is a direct
   estimate of how much of a number is the generator's bookkeeping. One flag (`realism="consistent"`) reruns any module
   on it; `scripts/sprint/a02-data-realism/e6_sweep.py` shows how.
2. **Stop presenting balance-arithmetic results as findings about fraud.** At decision time the post-transaction
   balances do not exist yet (they are computed from the old balance and the amount), and the PaySim data card says
   the four balance columns must not be used. A decision-time model (no post-transaction balances) is the honest
   default; on this generator it costs 0.32-0.46 PR-AUC (mean 0.40) on the default data and nothing on the variants
   (section 5.3).
3. **Fix the two generator defects** (zero-amount drains; drains credit the pre-drain amount) when the default output
   may change, and regenerate everything once with the fix. `Realism(consistent_drains=True)` is the fix; the strict
   expected-failure tests will start passing and must then be turned into ordinary tests.
4. **Make mules imperfect.** In the default generator no legitimate transaction ever goes to a destination that has
   received a fraud, so whatever identifies such a destination acts as a label lookup, and on the consistent variant
   the history features become the backbone (section 5.6). Draw mules from ordinary, already-active legit accounts
   (my `mule_legit_share` knob does not do this and makes mules more conspicuous, section 5.11), then measure the
   history features' value before claiming history helps.
5. **Give the generator time.** A daily cycle in legit volume with flat fraud (as reported for PaySim) and a slow
   drift in amounts or fraud tactics would make the temporal split test something; today it tests only history
   accumulation (section 5.7). Until then, do not cite "temporal vs random" as evidence about drift robustness.
6. **Bin binary features by value in `drift.psi` and `monitor.build_reference`** (section 5.12; owner of those files).
7. **Run the frozen pipeline once on PaySim** (itself synthetic; the open `paysim_mirror` copy needs no Kaggle
   account, `docs/dataset_research.md` A16-01, and proposal 4 there keeps PaySim steps 355-743 for this run) and
   check the four PaySim unknowns in section 10 (A16 has since measured two of them). This remains the single most
   valuable experiment for AUD-20.
8. **Evaluate attacks relative to the data.** An attack written against one generator's artifacts can make frauds
   easier on another (section 5.5). Define attacker capabilities on behaviour (amount, timing, splitting, choice of
   mule) and report recall changes as paired differences with intervals.

## 12. Independent verification

A verifier reproduced the key findings at `03cb46e` with its own scripts (a separately built pipeline, not this
audit's `common.py`), on the shipped data and on three fresh default draws (seeds 1001-1003, 900,000 rows, 1,170
frauds). The full suite (120 passed, 10 xfailed) and ruff passed, and the default generator output was confirmed
byte-identical to the original source on five configurations, two of the verifier's choosing. All results remain on
synthetic data. This document was corrected afterwards; the corrections are marked "independent verification" in
the text.

| Finding | Verdict | What the verifier found |
|---|---|---|
| Default output byte-identical | confirmed | sha256 equal on 5 configurations, including the shipped CSV |
| DR-01 zero-false-positive identity | confirmed | 227 of 390 frauds, 0 of 299,610 legit; 671 alerts, all frauds, on 3 fresh draws |
| DR-02 booster vs bookkeeping rules | partially confirmed | test-set numbers exact (p = 0.109), but "cannot be told apart" was a power artifact: on 1,170 fresh frauds booster recall 0.930 vs H1 0.794 (198 vs 39 discordant); identity + type model 0.859 vs 0.886, paired -0.027 [-0.047, -0.007] (about 97%) |
| DR-03 half the headline is bookkeeping | confirmed | 0.8887 -> 0.4278 at seed 42, paired -0.457 [-0.584, -0.349]; -0.48 and -0.42 at two more training seeds |
| DR-04 attacks and OOD on the variants | partially confirmed | seed-42 trust part bit-identical; `combined` at seeds 43/44 is one fraud; `partial_drain` underpowered; attacks were the branch-base version |
| DR-06 temporal vs random unstable | partially confirmed | seed 42 bit-identical; per-seed intervals omit training-seed variance |
| DR-07 two generator defects | confirmed | exact counts; drain fix -0.07 to -0.11 over four training seeds; it fixes both defects together |
| DR-08 PSI blind to binary features | confirmed | PSI 0.0 on Bernoulli(0.1) vs (0.9); 9 of 22 monitorable inputs skipped (since fixed on `worktree-sprint`) |
| DR-10 pure mules | confirmed | 178 fraud destinations, 0 legit rows to any of them; the `mule_legit_share` result was not re-run |
| DR-11 post-transaction balances | partially confirmed | seed 42 reproduced (-0.421 default, -0.010 [-0.097, +0.063] consistent); "carry only bookkeeping" was stronger than intervals of +/-0.08 support |
| DR-12 generator-seed spread | **refuted** | the seed moves generator, split and model together; generator 43 alone gives 0.894; model random state alone moves 0.752 to 0.852 |
| DR-16 backbone moves to history | confirmed | seed 42: drop balance_errors -0.016 [-0.091, +0.051], drop history -0.208 [-0.323, -0.089] |
| DR-05, DR-09, DR-13, DR-14, DR-15 | not checked | not re-run (resources); DR-13's committed JSON traces to the text; DR-15 rests on recalled figures |
| Seeds 43/44 and `harder` | not checked | traced to the committed JSON, not re-run |

After the verification, this correction reran the trust part (default and `consistent`, seeds 42-44) and E1
(default, seed 42) on `worktree-sprint`, whose rewritten attacks the verifier had not covered (section 5.5,
`sweep_sprint_head/`): the model, OOD and temporal results are identical to the committed files; the evasion verdicts
change only for `split_transaction` (now inconclusive on `consistent`) and `partial_drain` (still undecided).

Overstatements the verifier listed, and where they were corrected: DR-02 "cannot be told apart" (summary 1, findings
table, sections 5.1, 5.3, 8); "generator seed alone" and "best of three draws" (summary 8, DR-12, sections 5.4, 5.5,
8); the seed-43 "+0.147" (summary 1, section 5.3); "fixing the second defect alone" (summary 4, DR-07, section 5.11);
"strengthens" PaySim's artifacts and "would not transfer to real fraud" (sections 5.6, 7, scorecard row 6; section 6
now points to the PaySim measurement in `docs/dataset_research.md`); the row-order generalisation (section 5.13);
`partial_drain` as an artifact and `combined` +1/+1 (summary 3, DR-04, sections 5.5, 8); DR-11's title; the model
ranking from one seed (section 5.4); the uncommitted pre-registration (section 3); the "statistically convincing"
rule applied to single-seed effects (section 3, section 5.11); recalled PaySim figures (section 6, "not measured
here").

Code change from the verification: `python -m fraud_detection.synth --realism <non-default>` now refuses to run
without `--out`, so a variant cannot silently replace `data/raw/synthetic.csv`
(`tests/test_sprint_data_realism.py::test_cli_refuses_to_write_a_variant_to_the_canonical_path`). The default output
is unchanged (the byte-identity tests still pass).

**Verifier's recommendation:** merge with fixes. The core results (the zero-false-positive identity, about half the
headline being bookkeeping, the backbone moving to mule history, the generator defects, the PSI blind spot)
reproduce; two headline framings (DR-02's "cannot be told apart" and DR-12's "generator seed alone") did not survive.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this audit or its verifier. Every figure they add is on synthetic
data: this project's generator, or PaySim, which is itself synthetic.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| ADVERSARIAL-01, OPERATIONS-01 | Summary, item 3 (the OOD bullet) | "Catches the combined attack" no longer holds "while frauds are behaviourally extreme": the attack does not raise the flag rate of the same frauds at any variant or seed (the observed rate falls in all nine runs), so it holds on no variant under the rule `ood.shift_verdicts` now applies; the result of the old rule (attacked frauds against legitimate traffic) is kept and labelled as such | this audit's OOD table (section 5.5) and `sweep/<variant>_<seed>_trust.json` (`ood.flag_rates`, 58 test frauds: clean 19 / 14 / 16, 19 / 13 / 15 and 3 / 3 / 3 flagged on default, `consistent` and `harder`; under `combined` 16 / 8 / 10, 15 / 9 / 11 and 1 / 1 / 0); `src/fraud_detection/ood.py` (`shift_verdicts`); A05-03 in `docs/defense_effectiveness_audit.md`; STAT-09 in `docs/statistical_reliability_audit.md` |
| ADVERSARIAL-01, OPERATIONS-01 | Section 5.5, the OOD verdicts | "survives `consistent`" now applies to the 50x lift, and to "catches the combined attack" only by the old rule; added that by the same-frauds comparison the detector catches `combined` on none of the nine runs; "Both are artifacts on `harder`" became "On `harder` both claims fail, the second even by the old rule, and both are artifacts" | as above; on `harder` the old rule's verdict, `ood.caught_5x` in `sweep/harder_<seed>_trust.json`, lists only `currency_x100` at seeds 42, 43 and 44 |
| ADVERSARIAL-01, OPERATIONS-01 | Section 8, the OOD row | the same qualification added to the verdict | as above |
| OPERATIONS-02 | Section 5.8 | "costs nothing here (E05), and it would matter only on data with time structure" became "costs no ranking skill here (E05), and for ranking it would matter only ..."; added what a calendar roll (`step` + 744) still does to the shipped model (scores, calibrated level and recall move; the rule's cost does not) and to A07's label-free alarm battery | CAL-09 and E5c in `docs/calibration_research.md`; OBS-07 in `docs/observability_gap_study.md`; E05 under AUD-07 in `docs/audit_findings.json` (PR-AUC 0.894 without the time features against 0.889) |
| OPERATIONS-02 | Section 9, the time row | "are harmless" became "cost no ranking skill" | as above |
| OPERATIONS-M2, POSITIONING-08 | Section 7, row 12 | the PaySim cell "unknown" became the measured absence of a mule pool (legit inflows not measured); the verdict "unknown / artifact (purity)" became "artifact (mule pool and purity)" | A16-04 and section 7.1 of `docs/dataset_research.md`; `experiments/results/a16-datasets/paysim_vs_generator.json` (`signature`: `fraud_to_top60_destinations` 0.021 in PaySim against 0.697 in the generator, `fraud_destinations_receiving_2plus_frauds` 0.006 against 0.315) |
| OPERATIONS-M2 | Section 7, the closing paragraph; section 5.6 | mule reuse is no longer "unknown" for PaySim: A16 found no mule pool, so row 12 and the mule-history backbone on `consistent` are artifacts; the generator "adds a mule pool" as well as a mule purity | as above |
| OPERATIONS-M2, POSITIONING-08 | Section 6, the destination-reuse row | "unknown for frauds" became "for frauds, no", with A16's figure; the Status cell "recalled" became "recalled; fraud destinations measured by A16" | as above |
| POSITIONING-08, OPERATIONS-M2 | Section 10, the PaySim bullet | added that A16 has measured two of the four unknowns (fraud-destination reuse; a funded destination left unchanged, 1 of 3,955 frauds, against 227 of 390 in the generator) and that the other two remain unmeasured; the opening sentence, "Every comparison with PaySim rests on the data card, the paper ... and figures I recall", now says this of the audit's comparisons except where they cite A16's measurements (sections 5.6 and 6, scorecard rows 6 and 12, and the bullet itself) | DR-01 (this audit) for the generator; section 7.1 of `docs/dataset_research.md`; `paysim_vs_generator.json` (`signature.paysim`: `dest_balance_unchanged.fraud` 0.4915 and `dest_balances_both_zero.fraud` 0.4913 of 3,955 frauds on steps 1-354, both by exact equality in `scripts/sprint/a16-datasets/paysim_vs_generator.py`, and both-zero rows are a subset of unchanged ones) |
| OPERATIONS-10, POSITIONING-08 | Section 11, item 7 | "(needs Kaggle credentials)" became the open `paysim_mirror` copy, which needs no Kaggle account, with a pointer to A16's proposal 4, which keeps PaySim steps 355-743 for this run; added that two of the four unknowns are measured | A16-01 and section 12 (proposal 4) of `docs/dataset_research.md` |
| OPERATIONS-10, POSITIONING-09 | Header; section 2 (rows type and destination noise); section 4 (DR-15); sections 5.6 and 5.8; section 6 (heading, introduction, table header, closing paragraph); section 7 (verdict key, table header, closing paragraph); section 10; section 11 (item 7); section 12 | "real PaySim" became "PaySim" in all 16 places, and the other labels that called PaySim real changed with them: section 6's closing paragraph says "the PaySim file" where it said "the real file", and the unknowns in section 10 say "PaySim's" or "its" where they said "real" (four places); section 6 now opens by saying PaySim is itself the output of an agent-based simulator; the verdict key names `docs/dataset_research.md` as a source of the PaySim column | section 3 of `docs/dataset_research.md` (PaySim: an agent-based simulator, synthetic) and A16-01 (an open copy needs no credentials) |
| OPERATIONS-10, POSITIONING-08 | Header | "Real PaySim was not available" became "No experiment here used PaySim (itself synthetic)"; added that figures quoted from other sprint documents, such as A16's PaySim measurements in `docs/dataset_research.md`, are cited where they appear, since the header's "Numbers come from `experiments/results/a02-data-realism/`" does not cover them | the document's own citations: A16-01, A16-02, A16-04 and section 7.1 of `docs/dataset_research.md` (sections 5.6, 6, 7, 10 and 11); CAL-09 and OBS-07 (section 5.8); A05-03 and STAT-09 (summary item 3, sections 5.5 and 8) |
