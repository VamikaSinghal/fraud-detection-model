# Defense effectiveness at the deployed decision

_Sprint agent A05 (defense researcher), branch `sprint/a05-defenses`. Data: the synthetic PaySim-shaped dataset only
(`synth.py`; 300,000 rows, 0.13% fraud). Nothing here is evidence about real fraud. Every number comes from a script
in `scripts/sprint/a05-defenses/` and a result file in `experiments/results/a05-defenses/` (all generated tables:
`tables.md`); commands are in section 10. Corrected after independent verification (section 11): the full-stack
claim, the negative-transfer claim and the dependence of the headline on the assumed review cost were narrowed to what
the result files show._

## 1. Summary

The question was whether each defense earns its place in the decision the system actually takes for a transaction
(block, send to an analyst, allow), alone and in combination, when analysts are right 95% of the time and a review
costs something (c_r = 0.25 of a false block; a missed fraud costs 10, a false block 1). **c_r = 0.25 is my
assumption, not a repository number**: the repository defines no review cost and `policy.py` treats a review as free
(c_r = 0). Every cost comparison below is given at c_r = 0.25 unless stated, with the break-even c_r where it matters.
Results are pooled over five training seeds (three where a part needed an ensemble, a leave-one-out model, a poisoned
retrain or the forward-in-time split); the intervals resample test rows with the training seeds held fixed, so the
verdict labels do not include training-seed variance (section 2).

**If a review costs a quarter of a false block, the plain model with a validation-tuned threshold (B) is cheaper than
the deployed system on clean data, and cheaper than the full stack on clean data and under `partial_drain` and
`consistent_dest` (not under `small_amounts`, where the full stack is cheaper, nor measurably under `combined`). If
reviews are free, as the repository implicitly assumes, the deployed system is slightly cheaper than B on clean data (-27 [-57, -1]). Only two things lower cost reliably:
sending intermediate scores to analysts (the review band, and the ensemble router, which reviews the same kind of
rows), mainly under attack; and adversarial training, only against attacks it was trained on.** In order of
importance:

1. **At c_r = 0.25 the deployed decision costs more than the simplest system; at c_r = 0 it costs less.** DEPLOYED
   (`predict.score`: isotonic calibration + review band + OOD override) costs +104 [+72, +132] more than B on clean
   test data at c_r = 0.25, every one of five seeds +97 to +118 (convincing at that c_r; independent verification
   reproduced +118.15 on seed 42 and +110.85 on a seed-0 refit). Re-choosing every operating point on resampled
   validation data gives the same answer (+115 [+90, +146], 3 seeds x 200 replicates). It beats B only if a review
   costs less than 0.05 [0.002, 0.10] of a false block; at the repository's implicit c_r = 0 (and a = 0.95) it is
   cheaper than B, -27 [-57, -1]. At c_r = 0.25 no analyst accuracy up to 100% makes it cheaper on any seed. On the
   forward-in-time split it costs more even when reviews are free (+23 [+4, +37] at c_r = 0).
2. **The OOD override is the main reason, and at c_r = 0.25 it paid in no condition tested.** It sends ~390
   legitimate transactions per test split (0.9% of traffic) to analysts, rescues 0.6 frauds per seed that the threshold
   would have allowed, and pulls 18 frauds per seed that the model had already blocked into review. Against B it costs
   +124 [+107, +140] on clean data; a score-only placebo that reviews the same number of validation rows nearest the
   threshold is cheaper by 55 [20, 93] on clean data and by 214 [143, 293] under the `combined` attack it is
   credited with catching. On clean data it costs more even if reviews are free (break-even review cost -0.05
   [-0.07, -0.02]); under attack it pays only with free reviews and near-perfect analysts (a = 0.99, c_r = 0:
   -24 [-46, -6] under `combined`).
3. **"OOD catches combined_attack" is false** (README, REPORT, MODEL_CARD, THREAT_MODEL, `reports/ood.md`). The
   detector flags attacked frauds *less* often than the same frauds before the attack (17 vs 19 of 58 on seed 42; 0
   gained, 2-3 lost on every seed; `reports/ood.md`'s own draw of the attack gives 16 vs 19, 27.6% vs 32.8%); under
   `small_amounts` its flags fall from 18-19 to 3-4 frauds. The report compared attacked frauds with legitimate
   traffic. **Fixed in `ood.py`** (`shift_verdicts`, regression test); the same rule in `report.py`, `model_card.py`
   and `threat_model.py` is pinned by strict expected-failure tests (orchestrator's note, 26 December: fixed since,
   section 5).
4. **Adversarial training does not transfer to the held-out attack family; for one member of it, `consistent_dest`,
   it makes detection worse.** With `combined` and its two components held out (3 seeds, no same-size retrain
   control), the hardened model blocks fewer `consistent_dest` frauds than the undefended one (-9.0 [-15.7, -3.0];
   3/3 seeds) and ranks them lower threshold-free (average precision -0.15 to -0.18 per seed, every interval below
   zero). `combined` shows a weaker effect: -5.0 [-9.7, -0.3] blocked frauds (seeds -6 / -9 / 0, Holm p 0.048), only
   one of three threshold-free intervals excludes 0, and on seed 42 most of the at-threshold loss is the hardened
   model's higher threshold (0.869 against 0.605): at the base model's threshold it blocks 31 of 58 against 32
   (independent verification). `partial_drain`, also held out, is unaffected (+1.7 blocked, interval spans 0). The
   published "recovery" on `combined` comes from training on its components. The prior audit held out
   `small_amounts` and `split_transaction` only (E15); this extends AUD-14. `consistent_dest` itself asks the
   attacker to set the recipient's booked balance, which a sender cannot do (AUD-15; as published 81% of its rows are
   impossible and it changes nothing once the bank books the destination: `docs/adaptive_red_team_report.md`, E1), so
   this negative transfer is measured on an upper-bound attack. The red team finds the same direction with a lever a
   sender has, a fresh mule (RT-04 there, for the published `hardened.joblib`; it rests on the generator's mule pool).
5. **The review band's benefit is real under attack and narrower than it looks.** It saves 96
   [57, 143] under `combined` (convincing) but only 21 [-2, +49] on clean data (suggestive) and costs +40 [+21, +54]
   on the forward-in-time split. It moves 22 of the ~50 frauds the model would have auto-blocked into review. Its
   configuration is one draw: over 200 validation resamples per seed, 17-23 different bands are chosen and the
   deployed band [0.0091, 0.9) in only 10-22% of them. On seed 42 the deployed band means "review raw scores in
   [0.163, 0.999), auto-block only above 0.999", because the isotonic map has 12 levels and jumps from 0.867 to 1.0
   there.
6. **Redundant, inert or self-defeating defenses.** D2's two-way decision is D1's (the isotonic Bayes cut lands on
   D1's validation score, 0.6053 on seed 42); D1 is a no-op once D2 is present; segment caps (D9) change nothing inside
   the band system (every cap is below the 0.999 auto-block score) and, as a two-way policy, cost +35 [+4, +72] while
   making the type disparity *worse* on three of five seeds (2.3-2.5 to 2.84; 2.84 is exactly the ratio obtained when
   every false block falls on CASH_OUT); the conformal router reviews ~417 legitimate transactions per split and
   catches 0.6 frauds; the sanitiser (D8) buys back nothing measurable under 1% poisoning (+0.3 [-33, +36]) and costs
   +26 [+8, +49] inside the deployed rule when there is no poison.
7. **Ensemble disagreement (AUD-11) adds no information beyond the score** on any statistical control (stacking,
   score-matched AUC 0.47-0.62 with intervals across 0.5), but as a review router it is a reasonable one: it beats a
   same-volume placebo on clean data by 10 [3, 18] and lowers cost under `combined` by 87 [43, 140]. Its value is
   where it puts reviews (intermediate scores), not what it knows.

Is the simplest system as good? **On clean data at c_r = 0.25, B is better than everything deployed or stacked, and
within noise of the band (at c_r = 0 the deployed rule and the band are cheaper than B); a band chosen for the cost of
the whole decision (a proposal, section 4.10) is the only variant whose pooled cost is at or below B's in every condition (-20 [-33, -10] clean, 5/5 seeds; -60 [-91, -35] under `combined`).**
Under attack the band and hardening help; the deployed stack does not. What this evidence supports reliably, at
c_r = 0.25, is the sign of the large effects (the OOD override and the conformal router cost more in every condition;
the full stack costs more on clean data, under `partial_drain` and `consistent_dest` and on the clean forward-in-time
split, but less under `small_amounts`; hardening only helps in distribution), not the size of the small ones: there are 58
test frauds and one fraud is 10 cost units.

## 2. Method

**Question.** For every defense, alone and in combination: what does it do to the decision the system takes for each
transaction, and is the change worth what it costs?

**Data.** Synthetic PaySim-shaped data only. Random split: train 210,000 (273 frauds), validation 45,000 (59), test
45,000 (58; 32 CASH_OUT, 26 TRANSFER). Forward-in-time split (`drift.temporal_split`: train on steps <= 520,
validate on 521-632, test on 633-743): 210,276 (285) / 45,014 (52) / 44,710 (53). No real data was used.

**Models and seeds.** The deployed HistGradientBoosting configuration (`models/tuned_params.json`) refitted with
`random_state` in {42, 0, 1, 2, 3}. Seed 42 *is* the deployed artifact: `models/best.joblib`, `ensemble.joblib`,
`hardened.joblib`, `temporal.joblib` and the bundle's OOD detector are loaded, not refitted (a refit of seed 42
reproduces `best.joblib` with max |dp| = 0 on test, recorded as `s42_refit_check` in `sanitiser_counts.json`, and the seed-42 deployed decision reproduces the prior audit's
E01 exactly: 12 blocked / 43 reviewed / 3 allowed frauds, 526 reviews). Seeds 0-3 were fixed by rule before any result;
the orchestrator's seed study puts their test PR-AUC at 0.872 / 0.878 / 0.851 / 0.861 against a 20-seed mean of 0.862.
Five seeds have the base model, OOD forest, hardened model and gate; three (42, 0, 1) have the 5-member ensemble
(so D5), the leave-one-out hardened models, the forward-in-time models and the poisoning runs. Each table says how many
seeds it pools.

**Defenses as implemented** (every operating point chosen on validation, never on test):

| ID | Defense | Implementation |
|---|---|---|
| D1 | cost-tuned threshold | `evaluate.tune_threshold` on validation, vs the 0.5 default |
| D2 | isotonic calibration + Bayes threshold | `calibration.fit_calibrator` on validation; block at calibrated p >= 1/11 |
| D3 | review band | `calibration.choose_band(selective_table(...), 0.005)` on calibrated validation scores, as `calibration.main` |
| D4 | conformal abstention | `conformal.fit_quantiles` at the alpha `conformal.main` chooses; ambiguous sets go to review |
| D5 | ensemble disagreement | 5-member bootstrap ensemble (`uncertainty.train_ensemble`); std >= 0.10 (`api.STD_HIGH`) goes to review |
| D6 | OOD detector | `ood.attach` (isolation forest at a 1% validation flag rate + range envelope); flagged rows go to review, overriding block and allow, as `predict.score` does |
| D7 | adversarial training | `adversarial.harden` (all five attacks) plus leave-one-out variants, each with its own threshold, calibrator and band |
| D8 | poisoning sanitiser | `poison.sanitise` (3-fold cross-fit; drop rows whose label gets <= 10% probability), then refit |
| D9 | segment-capped thresholds | `thresholds.policies(val, p_val, "type")["capped_fpr"]`; a block below its segment's cap is demoted |
| D10 | release gate | `release.measure` / `checks` / `decide`, champion = base, challenger = hardened |

**Systems.** S0 = raw score at 0.5. **B** = raw score at the D1 threshold, two-way (the baseline). **B + Dk** = one
defense added. D3 needs a score scale, so on its own it is D2 + D3 (the deployed band); "D3 on raw score" runs the same
band procedure on the uncalibrated score. **DEPLOYED** = D2 + D3 + D6, what `predict.score` serves (verified decision
for decision against `predict.score` in `tests/test_sprint_defenses.py`). **FULL** = D2 + D3 + D4 + D5 + D6 + D7 + D9
on the hardened model, and **FULL - Dk** removes one. Routers (D4, D5, D6) are also compared with a **placebo**: a
score-only router that reviews the rows whose logit is closest to the threshold, cut on validation to review as many
validation rows as the router does. A router that does not beat its placebo adds nothing a score-only router of the
same size could not do (beating it does not prove the converse: the placebo is one simple score-only router).

**Outcome accounting** (`decisions.py`). An analyst decides a reviewed case correctly with probability a (default 0.95,
swept 0.80-0.99). In expectation: missed = allowed frauds + (1 - a) x reviewed frauds; legitimate blocked = false
blocks + (1 - a) x reviewed legitimate; cost = 10 x missed + 1 x legitimate blocked + c_r x reviews, with c_r swept
0-1. Expected values add no Monte-Carlo noise. Cost is linear in c_r and in a, so each comparison has a **break-even
review cost** and a **break-even analyst accuracy**.

**Conditions.** Clean test; the 58 test frauds replaced by attacked copies (`adversarial.small_amounts`, `combined`,
`partial_drain`, `consistent_dest`, drawn with `np.random.default_rng(seed)` in `ATTACKS` order so seed 42 reproduces
`models/robustness.json` as published before the red team rewrote `partial_drain`, `small_amounts` and
`split_transaction`), legitimate rows and every operating point unchanged (the defender does not know the
attack); the forward-in-time split, clean and attacked; and, for D8, training data with 2,100 (1%) label-flipped
CASH_OUT copies from `poison.craft_poison`. Every attacked copy and every hardened model here, the loaded seed-42
`hardened.joblib` included, uses the attacks as published: the rewrite (879b5e7) is on the red team's branch, which
this audit's branch (cut at 2c9841a) does not contain. Regenerated with the rewritten attacks on `worktree-sprint`
(1cfc926), `models/robustness.json` gives champion `partial_drain` recall 0.914 instead of 0.862, and the retrained
`hardened.joblib` has test PR-AUC 0.8501 instead of 0.8345 (`reports/robustness.md`); the champion's
`small_amounts`, `consistent_dest` and `combined` recalls are unchanged (0.224, 0.776, 0.552). Against the rewritten
`small_amounts` the seed-42 `hardened.joblib` loaded here catches 0.707 instead of 0.776
(`docs/adaptive_red_team_report.md`, section 4.1, independent verification; reproduced for this correction, which
finds its `partial_drain`, `consistent_dest` and `combined` recalls unchanged); the retrained file catches 0.776 of
it, as published, but 0.793 of `consistent_dest` and 0.724 of `combined` instead of 0.759 and 0.655.

**Statistics.** Paired Poisson bootstrap over test rows, 2,000 replicates, with the same row weights for every system,
seed and condition that share a test set. "Pooled" is the seed-average of the paired difference with the percentile
interval of that average; it describes these seeds' average, so per-seed points are always shown too. Two-sided
bootstrap p-values, Holm-adjusted within each family (single defenses, placebos, deployed comparisons, full-minus-one,
proposal) and condition. Verdicts: **convincing** = Holm p < 0.05, interval excludes 0 and every seed agrees in sign;
**suggestive** = every seed agrees but the interval or Holm p does not exclude chance; **uncertain** = seeds disagree.
These labels rest on a test-row bootstrap with the training seeds held fixed (one set of row weights shared by every
system and seed), so they do not carry training-seed variance (fresh-data PR-AUC 0.873-0.912 across model seeds on the
shipped split and 0.79-0.92 on another random split, A01-15 in `docs/deep_methodology_audit.md`; test PR-AUC mean
0.862, SD 0.016, over twenty seeds in the orchestrator's seed study). With 3-5 seeds, "convincing" means "convincing
for these seeds' average at the stated (a, c_r)", not "convincing for any retrain".
The test-row bootstrap holds operating points fixed; `pipeline_bootstrap.py` adds the uncertainty of *choosing* them by
resampling validation rows and re-choosing everything in each replicate (section 4.9).

## 3. Findings

Severity is about the deployment decision and the published claims. "New" = not in `docs/audit_findings.json`.

| ID | Finding | Severity | Evidence (synthetic data) | Reproduction | Status |
|---|---|---|---|---|---|
| A05-01 | The deployed decision (D2 + D3 + D6) costs more than the plain threshold B unless a review costs < ~5% of a false block. c_r = 0.25 is the author's assumption; at the repository's implicit c_r = 0 the deployed decision is cheaper than B on clean data | HIGH if a review costs >= ~5% of a false block; reverses at c_r = 0 | +104 [+72, +132] clean at c_r = 0.25, 5/5 seeds; pipeline bootstrap +115 [+90, +146]; break-even c_r 0.049 [0.002, 0.105]; never cheaper at c_r = 0.25 for any a <= 1; at c_r = 0, a = 0.95: -27 [-57, -1] clean; temporal +187 [+165, +206] | `ablation.py`, `pipeline_bootstrap.py` | open, new; confirmed by independent verification |
| A05-02 | At the default costs the OOD override (D6) never pays; a same-volume score placebo beats it on clean data and under the `combined` attack it is credited with catching (every seed), and ties it under `small_amounts` and on the forward-in-time split; inside the deployed rule it steals ~13 auto-blocks per seed | HIGH | vs B +124 [+107, +140] clean, +99 [+79, +119] combined, +148 [+134, +163] temporal; vs placebo +55 [+20, +93] clean, +214 [+143, +293] combined; allow-only variant -10.1 [-15.4, -5.4] vs DEPLOYED | `ablation.py` | open, new |
| A05-03 | "OOD catches combined_attack" is false: attacked frauds are flagged less often than the same frauds unattacked (the report compared them with legitimate traffic) | MEDIUM | 17 vs 19, 16 vs 18, 15 vs 18 of 58 (seeds 42/0/1), 0 gained; small_amounts 3-4 vs 18-19 (McNemar p < 0.001); attacked-vs-legit OOD AUC 0.82-0.84 vs clean-fraud-vs-legit 0.88 | `signals_given_score.py`; `tests/test_sprint_defenses.py` | fixed in `ood.py`; open in report.py:90, model_card.py:173, threat_model.py:150 (strict xfail). Orchestrator's note, 26 December: those three fixed in 9e70ce6 (section 5) |
| A05-04 | Adversarial training does not transfer to the held-out attack family; negative transfer to `consistent_dest` (at the threshold and threshold-free, 3/3 seeds); a weaker effect on `combined` that is mostly a threshold shift at the operating point; `partial_drain` unaffected | MEDIUM (3 seeds, no same-size retrain control) | without the combined family: consistent_dest -9.0 [-15.7, -3.0] blocked frauds, cost +95 [+34, +162], AP delta -0.17 / -0.18 / -0.15 (all CIs < 0); combined -5.0 [-9.7, -0.3] (seeds -6 / -9 / 0, Holm p 0.048), AP CI below 0 on 1 of 3 seeds, 31 vs 32 blocked at a common threshold on seed 42; partial_drain +1.7 (CI spans 0) | `ablation.py`, `loao_ranking.py` | open, new (extends AUD-14); partially confirmed by independent verification |
| A05-05 | Inside the deployed three-way rule the hardened model costs more on clean data and does not help under `combined`; it helps a lot under `small_amounts` | MEDIUM | DEPLOYED+D7 vs DEPLOYED: +32 [-6, +73] clean (5/5 seeds positive), -23 [-63, +15] combined (seeds disagree), -286 [-396, -184] small_amounts | `ablation.py` | open, new |
| A05-06 | The deployed band is one draw of an unstable choice, and auto-blocks only raw scores >= 0.999 | MEDIUM | 17-23 distinct bands per 200 validation resamples, deployed band in 10-22%; 12 isotonic levels, 0.867 -> 1.0 at raw 0.99903 (seed 42) | `pipeline_bootstrap.py`, `operating_points.json` | open, new (extends AUD-36) |
| A05-07 | The band saves money only while a review is cheap, mostly by turning false blocks into reviews and moving ~22 blocked frauds per seed into review; it costs more on the forward-in-time split | MEDIUM | clean -21 [-49, +2], break-even c_r 0.45 [0.26, 0.69]; combined -96 [-143, -57]; temporal +40 [+21, +54] | `ablation.py` | open, new (quantifies AUD-36) |
| A05-08 | The cost-tuned threshold itself is unstable: different seeds pick 0.605 / 0.631 / 0.939, and re-chosen on resampled validation it spans 0.60-0.97 (5th-95th percentile); under `combined` the 0.5 default beats it | MEDIUM | pipeline bootstrap: 0.5 minus B -57 [-117, +2] under combined (cheaper in 96% of replicates); test rows: -80 [-132, -32], 4 of 5 seeds | `pipeline_bootstrap.py`, `ablation.py` | open, new |
| A05-09 | The conformal router (D4) is pure cost at the chosen alpha | LOW | +120 [+107, +130] clean vs B; +51 [+17, +90] vs its placebo; 0.6 frauds in ~417 reviews | `ablation.py` | open, new (AUD-38 covers the conformal decision rule, not the router) |
| A05-10 | Ensemble disagreement adds no information beyond the score, yet is a reasonable review router | MEDIUM | stacking d log-loss -1e-5 to -1e-4 (CIs span 0); matched AUC combined 0.47 / 0.62 / 0.50 (CIs span 0.5); vs placebo -9.6 [-17.7, -3.0] clean, +10.6 [-12, +40] combined | `signals_given_score.py`, `ablation.py` | confirmed_prior (AUD-11), new evidence |
| A05-11 | D2 is decision-identical to D1 (two-way); D1 is a no-op inside the stack; D9 is a no-op inside the band system | LOW | B+D2 vs B -1.4 [-5.8, +1.4], identical decisions on the temporal split; FULL-D1 identical on every seed; FULL-D9 = FULL except 3-4 rows on one seed | `ablation.py` | NOT AN ISSUE (redundancy), new |
| A05-12 | Segment caps (D9) cost +35 [+4, +72] and reduce type disparity only on the seeds where it starts high; on three of five seeds they raise it to 2.84, the ratio reached when every false block is on CASH_OUT | MEDIUM | per seed disparity B -> D9: 4.19 -> 2.84, 4.45 -> 2.69, 2.51 -> 2.84, 2.37 -> 2.84, 2.34 -> 2.84; 44,942 / 15,802 = 2.844 | `ablation.py` (`outcomes.csv` type_disparity) | open, new (the README's 4.19 -> 2.84 is seed 42) |
| A05-13 | Every defense added to the stack adds review volume; the full stack costs more than B on clean data, under `partial_drain` and `consistent_dest` and on the forward-in-time split, but is cheaper than B under `small_amounts` and indistinguishable from B under `combined`; removing D4 or D6 from it saves the most | MEDIUM | FULL vs B +252 [+205, +298] clean, +210 partial_drain, +216 consistent_dest, +396 temporal, +132 temporal + combined, +45 [-67, +153] temporal + small_amounts; -125.5 [-246.7, -17.9] small_amounts (5/5 seeds cheaper); +60.7 [-13.8, +125.2] combined (1/5 seeds cheaper); FULL-D6 -126 [-139, -115]; FULL-D4 -117 [-132, -101] | `ablation.py` (`deltas.csv`) | open, new; partially confirmed by independent verification (the earlier "most expensive system" wording was false) |
| A05-14 | The sanitiser (D8) buys back nothing measurable under 1% poisoning and costs money when there is no poison | MEDIUM | poisoning raises B's cost +41 [+4, +85]; sanitiser +0.3 [-33, +36] (seeds -12 / +29 / -16); without poison DEPLOYED+D8 +26 [+8, +49] (3/3 seeds) | `ablation.py` (poisoned) | open, new (one dose, feature-space poison, AUD-34) |
| A05-15 | The release gate (D10) holds the hardened model on all 5 seeds on test and on validation; the disparity check fails all 10 times | INFO | gate table (4.8); on validation the PR-AUC gap is outside noise on 3 seeds | `train_components.py --part gate` | confirmed_prior (release.json), new seeds |
| A05-16 | Proposal: choose the band for the cost of the whole decision | proposal | vs B: -20 [-33, -10] clean (5/5 seeds), -60 [-91, -35] combined, -15 [-23, -9] small_amounts; pooled at or below B in every condition | `decisions.band_total_cost` | proposal |

## 4. Experiments

### 4.1 Clean test data

Means over seeds (count of seeds in the second column); cost at a = 0.95, c_r = 0.25; delta = system minus B.

| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost | cost at c_r 0 | delta cost vs B [95% CI] | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| S0: threshold 0.5 | 5 | 53.2 / 0.0 / 4.8 | 74.6 / 0.0 | 122.6 | 122.6 | (B vs S0: -9.8) | | see text |
| B: tuned threshold (D1) | 5 | 50.0 / 0.0 / 8.0 | 32.8 / 0.0 | 112.8 | 112.8 | reference | | |
| B+D2: calibrated Bayes threshold | 5 | 50.2 / 0.0 / 7.8 | 33.4 / 0.0 | 111.4 | 111.4 | -1.4 [-5.8, +1.4] | 1.000 | uncertain |
| B+D2+D3: review band | 5 | 27.6 / 26.0 / 4.4 | 0.2 / 95.0 | 92.2 | 62.0 | -20.6 [-48.6, +1.7] | 0.729 | suggestive: saves |
| B+D3 on raw score (no D2) | 5 | 0.0 / 54.4 / 3.6 | 0.0 / 112.2 | 110.5 | 68.8 | -2.3 [-36.1, +26.5] | 1.000 | uncertain |
| B+D4: conformal router | 5 | 50.0 / 0.6 / 7.4 | 32.8 / 417.0 | 232.3 | 128.0 | +119.6 [+106.9, +130.2] | <0.001 | convincing: costs more |
| B+D5: ensemble router | 3 | 46.7 / 8.3 / 3.0 | 8.3 / 149.3 | 89.4 | 50.0 | -14.6 [-48.4, +11.2] | 1.000 | suggestive: saves |
| B+D6: OOD router | 5 | 31.6 / 19.0 / 7.4 | 30.8 / 391.8 | 236.6 | 133.9 | +123.8 [+106.6, +139.7] | <0.001 | convincing: costs more |
| B+D7: hardened model | 5 | 49.8 / 0.0 / 8.2 | 53.2 / 0.0 | 135.2 | 135.2 | +22.4 [-20.2, +67.8] | 1.000 | suggestive: costs more |
| B+D8: sanitised training (no poison) | 3 | 48.7 / 0.0 / 9.3 | 28.3 / 0.0 | 121.7 | 121.7 | +17.7 [-3.3, +42.7] | 0.912 | uncertain |
| B+D9: segment caps | 5 | 44.6 / 0.0 / 13.4 | 13.8 / 0.0 | 147.8 | 147.8 | +35.0 [+4.0, +72.0] | 0.290 | suggestive: costs more |
| DEPLOYED: D2+D3+D6 | 5 | 14.2 / 39.6 / 4.2 | 0.2 / 484.4 | 217.2 | 86.2 | +104.4 [+72.1, +131.8] | <0.001 | convincing: costs more |
| DEPLOYED, OOD escalates allows only | 5 | 27.6 / 26.2 / 4.2 | 0.2 / 484.4 | 207.2 | 79.5 | | | |
| DEPLOYED+D7 (hardened, own calibration) | 5 | 16.2 / 34.6 / 7.2 | 1.2 / 501.2 | 249.5 | 115.6 | | | |
| FULL | 5 | 15.2 / 39.2 / 3.6 | 1.2 / 994.6 | 365.0 | 106.5 | +252.2 [+205.1, +297.9] | <0.001 | convincing: costs more |
| PROPOSAL: band chosen for total cost (4.10) | 5 | 46.0 / 5.4 / 6.6 | 13.2 / 31.0 | 92.5 | 83.5 | -20.2 [-33.4, -10.4] | <0.001 | convincing: saves |

Where each defense moves transactions relative to B (mean per seed, `transitions.csv`):

| System | frauds: blocked -> reviewed | frauds: allowed -> reviewed | legit: allowed -> reviewed | legit: blocked -> reviewed |
|---|---|---|---|---|
| B+D2+D3: review band | 22.4 | 3.6 | 62.4 | 32.6 |
| B+D6: OOD router | 18.4 | 0.6 | 389.8 | 2.0 |
| DEPLOYED: D2+D3+D6 | 35.8 | 3.8 | 451.8 | 32.6 |
| PROPOSAL: band chosen for total cost | 4.0 | 1.4 | 11.0 | 20.0 |

At (a, c_r) = (0.95, 0.25) a fraud moved from block to review costs +0.75, a fraud rescued from allow saves 9.25, a
legitimate transaction moved from allow to review costs +0.30 and one moved from block to review saves 0.70. The
deployed rule's extra cost is therefore almost entirely the ~452 legitimate transactions per split it sends to
analysts (~390 of them from the OOD override) plus the 36 frauds it takes away from the automatic block.

Reading:

- **D1 vs 0.5.** The tuned threshold saves 9.8 [-17.4, +33.4] on clean data (fewer false blocks; 5/5 seeds,
  suggestive) and 21.8 [3.0, 38.0] under `small_amounts`, but costs 80 [32, 132] under `combined` on 4 of 5 seeds (it is
  higher, so attacked frauds fall below it). Its location is itself unstable (A05-08).
- **D2 = D1 for decisions.** Isotonic calibration is monotone, so "calibrated p >= 1/11" is a raw-score cut; on seed
  42 it is the D1 threshold itself (the map jumps from 0.0128 to 0.111 at raw 0.6053). The pooled -1.4 is one or two
  rows on three seeds (seeds 42 and 0 identical; seed 1 one more fraud blocked; seeds 2 and 3 one or two more false
  blocks). On the forward-in-time split the decisions are identical on every seed.
- **D3** saves on clean data only suggestively, with a break-even review cost of 0.45 [0.26, 0.69]; the ensemble
  router (4.4) and the proposal band (4.10) are the other clean-data savers.
- **D4 and D6** cost more on every seed; the conformal set is ambiguous only in a narrow low-score region that holds
  almost no fraud. **D5** is discussed in 4.4. **D7** costs on clean data (more false blocks). **D9**: 4.10.
- **DEPLOYED** costs +104; **FULL** +252: each router adds review volume at a 5% analyst error rate and a review cost.

Analyst accuracy at which a review system breaks even with B on clean data, per seed (`tables.md`):

| System | c_r | seed 42 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| B+D2+D3: review band | 0 | 0.852 | 0.821 | 0.777 | 0.772 | 0.820 |
| B+D2+D3: review band | 0.25 | 0.938 | 0.886 | 0.859 | 0.889 | 0.877 |
| DEPLOYED: D2+D3+D6 | 0 | 0.935 | 0.941 | 0.913 | 0.892 | 0.922 |
| DEPLOYED: D2+D3+D6 | 0.25 | never | never | never | never | never |
| FULL | 0.25 | never | never | never | never | never |

The project's "the review band pays only if analysts beat 85%" is the first row, seed 42: the band alone with free
review. The deployed rule needs 0.89-0.94 with free review, and with a review costing a quarter of a false block no
accuracy is enough.

Sensitivity (pooled delta vs B on clean data; `*` = interval excludes 0):

| System | a | c_r = 0 | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | break-even c_r |
|---|---|---|---|---|---|---|---|---|
| review band | 0.95 | -51* | -45* | -39* | -21 | +10 | +70* | 0.45 [0.26, 0.69] |
| review band | 0.80 | +2 | +8 | +14 | +33* | +63* | +123* | |
| ensemble router | 0.95 | -54* | -46* | -38* | -15 | +25 | +104* | 0.34 [0.18, 0.55] |
| OOD router | 0.95 | +21* | +42* | +62* | +124* | +226* | +432* | -0.05 [-0.07, -0.02] |
| OOD router | 0.99 | -2 | +18* | +39* | +101* | +203* | +409* | |
| DEPLOYED | 0.95 | -27* | -0 | +26 | +104* | +235* | +497* | 0.049 [0.002, 0.105] |
| DEPLOYED | 0.99 | -62* | -36* | -9 | +69* | +200* | +462* | |
| FULL | 0.95 | -6 | +45 | +97* | +252* | +511* | +1028* | 0.006 [-0.04, 0.05] |

### 4.2 Under attack

Every test fraud replaced by its attacked copy; legitimate rows and every operating point unchanged.

| System (delta vs B, pooled) | small_amounts | combined | partial_drain | consistent_dest |
|---|---|---|---|---|
| B cost (reference) | 494.8 | 356.8 | 154.8 | 194.8 |
| S0: threshold 0.5 | +21.8 | -80.2 | +3.8 | +9.8 |
| review band (D2+D3) | -20.6 [-37.9, -5.7] | **-96.1 [-142.7, -56.5]** | -28.8 [-56.0, -4.4] | -17.9 [-45.7, +5.3] |
| conformal router | +106.6* | +101.1* | +123.2* | +112.2* |
| ensemble router (3 seeds) | -8.5 [-40.1, +15.7] | **-87.3 [-140.0, -43.0]** | -31.9 [-71.1, +0.8] | -18.0 [-52.7, +9.1] |
| OOD router | +84.1* | +99.4* | +101.4* | +118.4* |
| hardened (all five attacks) | **-313.6 [-432.0, -205.2]** | **-121.6 [-182.6, -68.4]** | -17.6 [-71, +35] | -1.6 [-63, +59] |
| hardened without small_amounts (3) | **-129.0 [-201.0, -57.7]** (held out) | -105.7* | -15.7 | -2.3 |
| hardened without combined family (3) | -368.7* | **+54.7 [+6.7, +103.3]** (held out) | -12.0 (held out) | **+94.7 [+33.6, +162.3]** (held out) |
| segment caps | +25.0 | +119.0* | +41.0* | +81.0* |
| DEPLOYED | **+64.8 [+22.6, +99.1]** | -1.3 [-49.1, +42.5] | +87.4* | +92.6* |
| FULL | -125.5 [-246.7, -17.9] | +60.7 [-13.8, +125.2] | +209.9* | +215.8* |

`*`: 95% interval excludes 0. Bold: the comparisons the text relies on. Full per-system outcome tables with Holm p and
verdicts are in `tables.md`.

Reading: under the attacks, the band and the ensemble router lower cost because they send intermediate-score frauds
to analysts; that is what an attack that pushes frauds just under the threshold rewards. The OOD router and the
conformal router cost more under every attack, the segment caps under every attack (significantly under three).
Hardening helps on the attacks it was trained on and hurts
on the family it was not (4.6). DEPLOYED is not cheaper than B under any attack (-1.3 [-49.1, +42.5] under
`combined`, costlier under the other three): its band helps and its OOD override gives the gain back (+95 [+74, +114]
vs the band alone under `combined`, every seed). FULL does not cost more than B under every attack: it is cheaper
than B under `small_amounts` on 5 of 5 seeds (-125.5 [-246.7, -17.9], Holm p 0.087), where its hardened model recovers
the attacked frauds, and under `combined` it is not distinguishable from B (+60.7 [-13.8, +125.2], cheaper on 1 of 5
seeds), with the segment caps, the OOD router and DEPLOYED+D8 costing more than it on the three seeds they share
(independent verification, from `outcomes.csv`). It is never the single most expensive system on any seed in any
condition, because one of the FULL-minus-one variants (FULL-D3, FULL-D7 or FULL-D2) always costs more.

### 4.3 Forward-in-time split

Train on steps 1-520, choose operating points on 521-632, test on 633-743 (53 frauds); three seeds; no ensemble.

| System (delta vs B) | temporal | temporal + small_amounts | temporal + combined |
|---|---|---|---|
| B cost (reference) | 47.7 | 414.3 | 317.7 |
| review band | **+39.7 [+21.1, +53.7]** | +32.9 [+22.8, +42.4] | **-126.2 [-196.9, -62.4]** |
| conformal router | +86.0* | +86.0* | +70.6* |
| OOD router | +148.2* | +92.0* | +127.5* |
| hardened (all five) | +61.7 [+17.7, +117.3] | -261.7* | -95.0* |
| segment caps | +41.3* | +4.7 | +68.0* |
| DEPLOYED | **+186.9 [+164.8, +206.1]** | +124.8* | +8.6 [-64.0, +74.8] |
| FULL | +396.1* | +45.0 | +131.8* |
| PROPOSAL band | -4.6 [-12.7, +1.6] | -2.7 | -50.4* |

Later traffic is easier for the threshold here (B costs 47.7 against 112.8 on the random split), so every review
mechanism has less to win and the same review cost to pay: the band costs more than it saves on clean data, and the
deployed rule costs more than B even with free reviews (+23 [+4, +37] at c_r = 0). The OOD detector, fitted on
earlier traffic, flags 1.0% of later legitimate traffic and rescues 0.3 of the 3.0 frauds per seed the threshold
misses, while taking 18 of its 50 auto-blocks into review.

### 4.4 Do the routers see anything the score does not? (AUD-11, and the same control for OOD)

`signals_given_score.py`, seeds 42 / 0 / 1. (1) A logistic stacker fitted on validation on the score's logit (and its
square) with and without the signal, scored on test; (2) the signal's AUC for attacked frauds vs legitimate rows
*within quintile strata of the score* (0.5 = nothing beyond the score), with unattacked frauds as the control; (3) the
flag on the same 58 frauds before and after the attack.

| Signal | test log-loss delta from adding it (per seed) | score-matched AUC, clean frauds | combined | small_amounts | flagged frauds clean -> combined | clean -> small_amounts |
|---|---|---|---|---|---|---|
| OOD score | +2e-5 / -2e-5 / -4e-5 (all CIs span 0) | 0.57 / 0.66 / 0.69 | 0.74 [0.62, 0.83] / 0.79 [0.66, 0.87] / 0.73 [0.62, 0.83] | 0.64 / 0.63 / 0.64 | 19 -> 17 / 18 -> 16 / 18 -> 15 (0 gained) | 19 -> 3 / 18 -> 4 / 18 -> 4 |
| log ensemble std | -9e-5 / -1.1e-4 / -1e-5 (all CIs span 0) | 0.55 / 0.55 / 0.54 | 0.47 [0.40, 0.59] / 0.62 [0.49, 0.73] / 0.50 [0.39, 0.60] | 0.45 / 0.47 / 0.39 | 8 -> 19 / 7 -> 27 / 10 -> 35 (McNemar p 0.03 / 5e-4 / 1e-4) | 8 -> 7 / 7 -> 10 / 10 -> 6 |

Reading: on clean data neither signal adds anything to the score. Ensemble disagreement fires more on attacked
frauds only because attacked frauds get intermediate scores, where the spread of a probability is mechanically larger:
within score strata its AUC is 0.47-0.62 with intervals across 0.5 (AUD-11, now with intervals and three seeds). The
OOD *score* does carry some attack information beyond the classifier score (score-matched AUC 0.73-0.79 under
`combined`, intervals above 0.5), but at the deployed 1% cutoff it flags fewer attacked frauds than clean ones, and
`small_amounts` almost empties its flags. As in `reports/ood.md`'s own "attack-detection ROC-AUC", the OOD score
separates attacked frauds from legitimate traffic (0.82-0.84) *worse* than it separates clean frauds (0.88): what that
number measures is fraud, not attack.

At the decision level (placebo of the same validation volume): the ensemble router beats its placebo on clean data
(-9.6 [-17.7, -3.0], 3/3 seeds) and not under attack (`combined` +10.6 [-12.1, +40.2], seeds disagree); the OOD router
loses to its placebo on clean data (+55 [+20, +93]) and under `combined` (+214 [+143, +293]), every seed.

### 4.5 The band and the OOD detector competing for one review budget (AUD-26)

| Comparison (pooled, a = 0.95, c_r = 0.25) | clean | small_amounts | combined | temporal |
|---|---|---|---|---|
| DEPLOYED minus the band alone (B+D2+D3) | +125.0 [+112.6, +138.5] | +85.4 [+46.7, +114.5] | +94.8 [+74.0, +113.7] | +147.2 [+134.1, +160.5] |
| DEPLOYED minus the band given DEPLOYED's whole validation review volume | +81.8 [+65.0, +101.2] | +40.2 [+0.7, +73.6] | +121.8 [+86.9, +160.6] | +132.6 [+119.0, +146.1] |
| OOD escalating only would-be allows, minus DEPLOYED | -10.1 [-15.4, -5.4] | 0.0 | -0.2 | -9.2 [-14.2, -4.8] |

Giving the OOD detector's share of the review budget to the band instead is cheaper on every seed and condition
except one tie (`small_amounts`, one seed); the band procedure on this grid rarely widens with a bigger budget, so most
of the saving is the OOD reviews not made. Letting the OOD flag escalate only would-be allows is never worse than the
deployed rule and saves ~10 on clean data: the deployed override pulls ~13 already-blocked frauds per seed into review
(27.6 auto-blocked frauds with the band alone, 14.2 with the override).

### 4.6 Does adversarial training survive an attack it was not trained on? (AUD-14)

Three hardened models per seed: all five attacks (as `adversarial.harden`), all but `small_amounts`, and all but the
`combined` family. `combined` is `partial_drain` followed by `consistent_dest`, so holding out `combined` alone would
leave both components in training; the honest hold-out removes all three (the model sees `small_amounts` and
`split_transaction` only). Each model gets its own validation threshold.

Auto-block recall at each model's own threshold (mean; per seed in `tables.md`) and the paired difference in frauds
blocked vs the undefended model. The first two columns average 5 seeds and the leave-out columns 3 (42, 0, 1), so
compare them through the delta column, which pairs each model with the undefended model on the same seeds (on seeds
42 / 0 / 1 the undefended `combined` recall is 0.55 / 0.60 / 0.38, the family-held-out one 0.45 / 0.45 / 0.38):

| Attack | undefended | hardened on all 5 | without small_amounts | without combined family | delta frauds blocked: all / no small / no family |
|---|---|---|---|---|---|
| none | 0.862 (5) | 0.859 (5) | 0.851 (3) | 0.868 (3) | -0.2 / -2.0 / -1.0 (all CIs span 0) |
| small_amounts | 0.203 | 0.779 | **0.454** | 0.862 | +33.4 [+22.6, +45.4] / **+13.7 [+6.3, +20.7]** / +37.3 |
| combined | 0.441 | 0.686 | 0.707 | **0.425** | +14.2 [+9.0, +20.2] / +11.3 / **-5.0 [-9.7, -0.3]** |
| partial_drain | 0.790 | 0.855 | 0.856 | 0.845 | +3.8 / +2.3 / +1.7 (CIs span 0) |
| consistent_dest | 0.721 | 0.759 | 0.776 | **0.603** | +2.2 / +1.0 / **-9.0 [-15.7, -3.0]** |

Threshold-free (`loao_ranking.py`: average precision of the 58 attacked frauds against the 44,942 legitimate test
rows, per seed 42 / 0 / 1, paired bootstrap of the difference to the undefended model):

| Attack | undefended AP | without small_amounts: delta AP | without combined family: delta AP |
|---|---|---|---|
| small_amounts | 0.171 / 0.194 / 0.171 | **+0.249 [+0.131, +0.373] / +0.311 [+0.183, +0.441] / +0.250 [+0.130, +0.385]** | +0.66 / +0.60 / +0.67 (trained on it) |
| combined | 0.489 / 0.434 / 0.395 | +0.21 / +0.25 / +0.31 (trained on the family) | **-0.111 [-0.196, -0.019] / -0.061 [-0.154, +0.031] / -0.029 [-0.136, +0.072]** |
| consistent_dest | 0.758 / 0.735 / 0.735 | +0.03 / +0.04 / +0.04 (CIs span 0) | **-0.166 [-0.247, -0.082] / -0.184 [-0.273, -0.095] / -0.152 [-0.236, -0.074]** |

Reading: hardening against attacks it has seen works (`small_amounts` 0.20 -> 0.78). Holding `small_amounts` out
leaves part of it (0.45, as E15 found for seed 42). Holding the `combined` family out leaves no benefit on any of its
three members, and for one of them opens a hole: the model trained on capped and split frauds ranks
destination-consistent frauds *lower* than the undefended model does, at its threshold and in average precision, on
every seed. The other two members are weaker or null. On `combined` the at-threshold loss is -5.0 (seeds -6 / -9 / 0)
and only seed 42's AP interval excludes 0; independent verification found that on seed 42 the family-held-out model
blocks 31 of 58 `combined` frauds at the base model's threshold against the base model's 32, so most of the reported
-6 there is the hardened model's higher validation threshold (0.869 against 0.605), not worse ranking. `partial_drain`
is unchanged (+1.7 blocked, interval spans 0; seed 42 AP 0.831 -> 0.835). Three seeds and no same-size retrain control
(a model refitted on 211,259 clean rows without attack copies) separate "trained on other attacks" from "trained on
more rows". The published recovery on `combined` (0.55 -> 0.66) is learned from its components, not robustness to a
new attack, and hardening against one family can make a related attack easier (here, `consistent_dest`, an
upper-bound attack that a sender cannot perform: summary item 4).

### 4.7 Poisoning and the sanitiser (D8)

Three seeds; 2,100 label-flipped CASH_OUT copies (1% of training rows, `poison.craft_poison`), the sanitiser applied
to the poisoned training set, and (as the cost of the defence) to the clean training set. The OOD detector and the
ensemble stay trained on clean data (an approximation). On the poisoned training set the sanitiser removed 1,325 /
1,362 / 1,346 of the 2,100 planted rows (seeds 42 / 0 / 1) and 173 / 196 / 185 genuine rows, 9 / 17 / 17 of them
genuine frauds; on the clean training set it removed 81 / 96 / 125 genuine rows, 17 / 17 / 7 of them frauds (of 273).
These counts were first read from the gitignored `cache/s*_sanitised_*.json`; they are now re-derived into the
committed `sanitiser_counts.json` by `sanitiser_counts.py` (the same poison draw and `poison.sanitise` call, without
the refit).

| Comparison (pooled over 3 seeds) | delta cost [95% CI] | per seed (42 / 0 / 1) | verdict |
|---|---|---|---|
| poisoned B minus clean B | +41.0 [+3.7, +85.3] | +47 / +36 / +40 | suggestive: the poison costs money |
| sanitised minus poisoned B | +0.3 [-33.0, +36.0] | -12 / +29 / -16 | uncertain: buys back nothing measurable |
| poisoned DEPLOYED minus clean DEPLOYED | +41.0 [+17.0, +68.3] | +41 / +28 / +55 | convincing |
| sanitised minus poisoned DEPLOYED | -6.2 [-30.2, +13.3] | -7 / +27 / -39 | uncertain |
| sanitised minus plain B, no poison | +17.7 [-3.3, +42.7] | +41 / +34 / -22 | uncertain |
| sanitised minus plain DEPLOYED, no poison | +26.3 [+8.0, +48.6] | +48 / +17 / +14 | convincing: the defence costs money |

`poison.run` never measures the sanitiser at dose 0; here the defence has a measurable cost without an attack and no
measurable benefit with one, at the decision level. The poison is the repository's feature-space copy of the
defender's own frauds (AUD-34), which is the case most favourable to a cross-fitted sanitiser, so a realistic poisoner
would not make it look better. CASH_OUT (the targeted pattern) outcomes per system are in `target_pattern.csv`.

### 4.8 The release gate (D10)

`release.measure` / `checks` / `decide`, champion = base, challenger = hardened, on the test split (as coded) and on
validation (the AUD-33 proposal). Source: the "Release gate (D10)" section of the committed `tables.md`, which lists
every check value per seed and split (generated from the gitignored `cache/s*_gate.json`, which is not committed):

| seed | split | verdict | failed checks |
|---|---|---|---|
| 42 | test / val | hold / hold | PR-AUC (noise), recall (noise), disparity / PR-AUC, recall (noise), disparity |
| 0 | test / val | hold / hold | recall (noise), disparity / PR-AUC, recall (noise), disparity |
| 1 | test / val | hold / hold | PR-AUC (noise), disparity / PR-AUC, recall (noise), disparity |
| 2 | test / val | hold / hold | PR-AUC (noise), disparity / PR-AUC (noise), disparity |
| 3 | test / val | hold / hold | PR-AUC (noise), disparity / PR-AUC (noise), disparity |

The worst-FPR-disparity check fails in all ten verdicts; the hardened model passes the attack check every time
(combined-attack recall 0.29-0.57 -> 0.64-0.72). Is the hold right? For the deployed rule on clean data, yes
(DEPLOYED+D7 costs +32 [-6, +73] more, 5/5 seeds); under `small_amounts` the hold costs 286 [184, 396]; under
`combined` it is a wash. The gate does not measure any of this: its attack check uses the raw threshold on one attack,
and its verdict turns on the disparity check, computed from a few dozen false blocks without an interval.

### 4.9 How much is the luck of one validation split? (pipeline bootstrap)

`pipeline_bootstrap.py`, 200 replicates per seed (42, 0, 1): each redraws the validation rows with replacement,
re-chooses every operating point (threshold, isotonic map, band, conformal alpha, OOD cutoff, segment caps, the hardened
model's own points) and reweights the test rows independently. Delta vs B (whose threshold is re-chosen too),
a = 0.95, c_r = 0.25:

| System | clean | combined | small_amounts |
|---|---|---|---|
| S0: threshold 0.5 | +7.1 [-15.1, +22.0] | -57.1 [-117.5, +2.0] (96% cheaper) | +11.5 [-3.0, +24.4] |
| review band | -10.2 [-34.7, +20.6] (82% cheaper) | **-75.6 [-141.1, -10.4]** | -10.2 [-34.1, +18.2] |
| conformal router | +164.8 [+94.0, +322.8] | +123.6 [+58.6, +258.4] | +135.9 [+56.6, +288.3] |
| ensemble router | -17.3 [-38.9, +2.7] (94%) | **-93.6 [-149.1, -27.5]** | -10.3 [-30.9, +5.6] |
| OOD router | **+121.8 [+107.8, +135.6]** | +99.0 [+77.7, +118.9] | +81.9 [+60.6, +102.5] |
| hardened model | +16.8 [-17.0, +45.4] | -91.1 [-156.0, -27.9] | -329.5 [-420.8, -256.7] |
| segment caps | +30.1 [-0.4, +78.8] | +125.3 [+71.3, +188.4] | +16.2 [-9.7, +49.7] |
| DEPLOYED | **+114.6 [+89.5, +145.9]** | +24.9 [-41.5, +93.1] | +72.4 [+39.8, +106.9] |
| DEPLOYED + hardened | +135.1 [+104.1, +163.8] | +10.6 [-54.1, +78.6] | -225.9 [-310.2, -158.6] |

The large effects survive selection noise (the OOD and conformal routers, DEPLOYED on clean data, hardening under
seen attacks); the band's clean-data saving does not (-10 with an interval from -35 to +21). The operating points
themselves move a lot: the band takes 17-23 different values per seed (the deployed [0.0091, 0.9) in 10-22% of
replicates), and the D1 threshold spans 0.60-0.97 between the 5th and 95th percentiles (seed 1's median is 0.94).
With 59 validation frauds, any one deployed configuration is one draw.

### 4.10 Segment caps (D9) and the proposal

**D9.** Type disparity (worst type's false-block rate over the overall rate) for B -> B+D9 per seed: 42: 4.19 -> 2.84;
0: 4.45 -> 2.69; 1: 2.51 -> 2.84; 2: 2.37 -> 2.84; 3: 2.34 -> 2.84, at +20 to +46 cost per seed. 2.844 = 44,942 /
15,802, the disparity obtained when every false block is a CASH_OUT (CASH_OUT is 35% of legitimate traffic): the caps
raise the other types' thresholds (TRANSFER to 0.993 on seed 42) until their false blocks vanish, which leaves all of
them on CASH_OUT. The README's 4.19 -> 2.84 is seed 42; on three of five seeds the fairness lever raises the disparity
it is meant to lower. On the forward-in-time split it lowers it on every seed (5.9 -> 3.5, 8.6 -> 6.1, 9.6 -> 8.2),
with 4-29 false blocks per seed behind each ratio.

**Proposal: a band chosen for the cost of the whole decision** (`decisions.band_total_cost`: the same candidate grid,
minimising validation cost with the review cost and analyst accuracy included, the no-band option allowed). Not
deployed; evaluated like every other system:

| Condition | vs B | vs the deployed band |
|---|---|---|
| clean | **-20.3 [-33.4, -10.4]** (5/5 seeds) | +0.4 [-15.9, +19.5] |
| small_amounts | -15.3 [-23.4, -8.9] | +5.3 [-7.2, +20.5] |
| combined | -60.3 [-91.1, -35.0] | +35.7 [+13.3, +61.4] |
| partial_drain / consistent_dest | -23.5 / -23.9 (both CIs < 0) | +5.3 / -6.0 |
| temporal | -4.6 [-12.7, +1.6] | **-44.3 [-57.1, -26.4]** |
| poisoned training | -13.7 [-35.4, +5.0] | -11.2 [-22.1, +1.6] |

It reviews ~36 transactions per split instead of ~121, and its pooled cost is at or below B's in every condition
(per seed it is above B in 3 of 37 seed-conditions, all on the forward-in-time splits, by at most 7.6). It gives up part
of the wide band's gain under `combined` and avoids the band's loss on the forward-in-time split. It was chosen at the
same (a, c_r) it is scored at, which is the point (those are business inputs), and on the same validation rows that
fit the calibrator, which flatters it slightly (AUD-36).

## 5. Bug fixed, and the same bug in files I do not own

**`ood.py`: the report credited the detector with catching an attack it flags less often than clean frauds.**
(Independent verification: both regression tests fail with `ood.py` reverted to 2c9841a and pass with the fix.)
`ood.write_report` called a shift "caught" when its flag rate was at least 5x the legitimate rate. For
`combined_attack`, built from the test frauds, that compares attacked frauds with legitimate traffic, and frauds are
flagged at ~33% before any attack. The fix (`ood.shift_verdicts`) also requires an evasion attack to be flagged more
often than the same frauds unattacked; the report says so in a sentence. The detector, its cutoff and every number are
unchanged; only the verdict text changes. Regression test:
`tests/test_sprint_defenses.py::test_ood_report_does_not_credit_the_detector_with_an_attack_it_flags_less_than_clean_frauds`
(on the original `ood.py`, `git show 2c9841a:src/fraud_detection/ood.py`, the "catches" line still lists
`combined_attack`, so the test fails). `reports/ood.md` was not regenerated on this branch. The new rule is itself a
point comparison: for an evasion attack it compares two flag rates of the same ~58 frauds without an interval, so one
extra flagged fraud turns "missed" into "caught"; `shift_verdicts`' docstring now says so.

**The same rule is copied in three files I do not own** and still tells README, REPORT, MODEL_CARD and THREAT_MODEL
that the detector catches `combined_attack`: `report.executive_summary` (report.py:90), `model_card.build`
(model_card.py:173), `threat_model._novelty` (threat_model.py:150). Each has a strict expected-failure test in
`tests/test_sprint_defenses.py` (`SPRINT-a05-defenses: ...`). Fix: call `ood.shift_verdicts`. (Orchestrator's note,
26 December: fixed in 9e70ce6, which makes all three share `ood.describe_shifts`; the three tests have been ordinary
regression tests since ea1d1f0, and README, REPORT, MODEL_CARD and THREAT_MODEL as regenerated in 1cfc926 say that
attacked frauds are flagged 27.6% of the time against 32.8% for the same frauds unattacked, so the detector does not
catch that evasion.)

No other clear bug was found in `conformal.py`, `uncertainty.py`, `poison.py` or `ablation.py`. Two design gaps are
recorded as findings, not fixed, because fixing them changes methodology: `poison.run` never measures the sanitiser at
dose 0 (A05-14), and `uncertainty.write_report` still concludes "usable attack signal" from attacked-fraud vs legitimate
disagreement (AUD-11, open). (Orchestrator's note, 26 December: since 6b2e493, merged into `worktree-sprint` in
161913e, `uncertainty.write_report` states the disagreement ratio and then, whatever the ratio, the audit's verdict
on it, `uncertainty.SPREAD_VERDICT`: the ratio mostly reflects the score, so spread is not established as an attack
signal.)

## 6. Claims invalidated

| Claim | What the evidence says | Strength |
|---|---|---|
| "OOD ... catches combined_attack" (README, REPORT, MODEL_CARD, THREAT_MODEL, ood.md) | attacked frauds are flagged less often than unattacked ones on every seed | convincing |
| The OOD override is a safety net worth its review load | at c_r = 0.25 it costs more than it saves in every condition; it loses to a same-volume placebo on clean data and under `combined` on every seed; it pays only with free reviews and near-perfect analysts | convincing |
| "The review band pays only if analysts beat 85% accuracy" | true for the band alone with free review on seed 42 (0.77-0.85 over seeds); the deployed rule needs 0.89-0.94 with free review and no accuracy suffices at c_r = 0.25 | convincing for the deployed rule |
| Adversarial training "recovers" recall (as robustness) | on `combined` the recovery is training on its components; with the family held out there is no recovery on any member, negative transfer to `consistent_dest`, a weaker loss on `combined` that is mostly a threshold shift, and no change on `partial_drain` | convincing for `consistent_dest` (-9.0 [-15.7, -3.0] blocked, cost +95 [+34, +162], AP intervals below 0 on 3/3 seeds); suggestive for `combined` (-5.0 [-9.7, -0.3] blocked with one seed a tie, Holm p 0.048; AP interval below 0 on 1 of 3 seeds; 31 vs 32 blocked at a common threshold on seed 42); none for `partial_drain` (+1.7, interval spans 0). Three seeds, no same-size retrain control |
| "Capped thresholds move disparity 4.19 -> 2.84" (as a property of the policy) | seed 42 only; on 3 of 5 seeds the caps raise type disparity to the mechanical 2.84 | convincing that it is seed-specific (5 seeds) |
| More defenses = safer | at c_r = 0.25 the full stack costs more than B on clean data (+252 [+205, +298]), under `partial_drain` and `consistent_dest` (+210, +216) and on the forward-in-time split (clean +396, with `combined` +132; with `small_amounts` +45 [-67, +153], seeds agree but the interval spans 0); it is cheaper than B under `small_amounts` (-125.5 [-246.7, -17.9], 5/5 seeds) and not distinguishable from B under `combined` (+60.7 [-13.8, +125.2]). It is not the most expensive system in any condition (a FULL-minus-one variant always costs more) | convincing on clean data and the two single-component attacks; the claim is not invalidated under `small_amounts` or `combined` |

## 7. Claims that survived

| Claim | Evidence here | Strength |
|---|---|---|
| The release gate holds the hardened model | hold on 5/5 seeds, on test and on validation | convincing (as a verdict); the hold is also the cheaper choice for the deployed rule on clean data |
| Hardening raises recall on the attacks it was trained on | `small_amounts` 0.20 -> 0.78; -314 [-432, -205] cost | convincing, in distribution only |
| The review band lowers cost under `combined` | -96 [-143, -57]; pipeline bootstrap -76 [-141, -10] | convincing |
| Calibration does not change the two-way decision | identical or 1-2 rows different on every seed | convincing (by construction) |
| The cost-tuned threshold beats 0.5 on clean data | -9.8 [-33.4, +17.4] on the test rows, 5/5 seeds; pipeline bootstrap +7.1 [-15, +22] for 0.5 | suggestive only; reversed under `combined` |

## 8. Open uncertainties

- **Synthetic data.** The generator writes the fraud signature into balance identities (AUD-20). A real shift (a new
  product, a currency, a new ring) was not tested; that remains the argument for an OOD *monitor*, not a router.
- **58 test frauds**: one fraud is 1.7 recall points and 10 cost units; differences of a few frauds are not resolvable.
- **Seeds**: 3-5 training seeds; ensemble, forest and attack draws vary with the seed, so seed spread mixes them.
  Pooled intervals describe these seeds' average.
- **Operating points come from 59 validation frauds** and move a lot (4.9); every deployed configuration is one draw.
- **The analyst model is simple**: one accuracy for frauds and legitimate cases, no queue limit, no delay, no fraud
  completing before review. Those effects make review worse than modelled, never better, for c_r > 0.
- **c_r is a business number** the repository does not have; conclusions are given with break-evens and ranges.
  The default c_r = 0.25 is my assumption. The repository's own economics (`policy.py`) price a review at zero, and
  at c_r = 0 the sign of the main comparison reverses: DEPLOYED is cheaper than B on clean data (-27 [-57, -1]), and
  FULL is within noise of B (-6 [-52, +37]).
- **Training-seed variance** is not in any interval: the bootstrap resamples test rows with the seeds held fixed.
  Fresh-data PR-AUC varies 0.873-0.912 across model seeds on the shipped split (0.79-0.92 on another random split;
  A01-15), and test PR-AUC has SD 0.016 over twenty seeds in the orchestrator's seed study, so a "convincing" label on
  3-5 seeds is a statement about these seeds.
- **Poisoning** is one dose crafted in feature space from the defender's own frauds (AUD-34); the OOD detector and
  ensemble were not retrained on poisoned data.
- **The forward-in-time split** has no ensemble and shares the absolute-time feature issue (AUD-07).
- **The attacks** are the repository's five; the attacker may set the destination's booked balance (AUD-15). No attack
  was designed against the deployed three-way rule here. The sprint's red team designed one
  (`docs/adaptive_red_team_report.md`, section 4.4 and RT-09): against its white-box attacker the override cuts the
  money moved from 97% to 69% (money-weighted; per fraud -4.9 points [-9.7, -1.6]), and an attacker who plans for the
  band but not the detector moves 39% [22, 69] instead of 97%, mostly because of the `orig_prior_txns_24h` envelope.
  In the operations study's simulator the flag is the only component that reaches a never-seen fraud type that is
  unusual in feature space (OPS-07 in `docs/operational_realism_audit.md`; suggestive, one constructed archetype). So
  recommendation 1 holds for clean and scripted traffic only. An attack that targets the band's 0.999 auto-block
  edge, or that keeps OOD scores low as `small_amounts` does, would be the next test.
- **The placebo** is one simple score-only router; a router that beats it may still not beat the best score-only one.

## 9. Recommendations (proposals; none is implemented in the pipeline)

These are drawn from synthetic data only, at an assumed review cost (c_r = 0.25); each should be re-checked on the
deployment's own data and review cost before it is acted on. The OOD results in particular may not carry over in
either direction: the sprint's dataset work records that the "frauds are novel" OOD result exists because of generator
artifacts (STATUS.md).

1. **Remove the OOD override from the decision path.** On this data it costs more than B on clean data even with free
   reviews (break-even c_r -0.05 [-0.07, -0.02]); it pays only with free reviews and near-perfect analysts under
   `combined` (a = 0.99, c_r = 0: -24 [-46, -6]). Keep the detector as a daily monitor of the flagged share (a
   currency rescale moves it from 0.9% to 87%, which is an incident to investigate, not 87% of traffic to review).
   If an override is kept, let it escalate only would-be allows (never worse than now, -10 on clean data). This holds
   for clean and scripted traffic; against an adaptive attacker the override holds back part of the money (section
   8, "The attacks").
2. **Choose the review band for the cost of the whole decision**, with review cost and analyst accuracy stated
   (`decisions.band_total_cost` is the 15-line version), on a split that did not fit the calibrator, and report the
   band's stability over validation resamples.
3. **Make the deployed decision with costed review the headline** (extends AUD-09): blocked / reviewed / allowed by
   class, review volume, and cost at a stated (a, c_r), next to the plain threshold.
4. **Remove the conformal router and the dashboard's conformal decision** until an operating point is chosen for cost
   (on this synthetic data it costs more than B in every condition tested at c_r = 0.25, and on clean data also at
   c_r = 0: +15.1 [+5.4, +21.4], `sensitivity.csv`).
5. **Evaluate hardening only on attack families held out of training**, refit calibration and band on the hardened
   model before comparing deployed costs, and test for negative transfer to other families. Do not let the refit
   loosen the auto-allow edge: for the seed-42 `hardened.joblib` used here, the band the release process refits
   auto-allows below calibrated 0.0909 instead of 0.0091 and leaves an adaptive white-box attacker slightly better off
   than against the champion's deployed stack (+3.2 points per fraud [+1.8, +4.7]), while the same model with the
   champion's band cuts that attacker's share (-22.6 points per fraud [-31.0, -14.6]) at 45% more reviews (1.89% vs
   1.30% of validation traffic; `docs/adaptive_red_team_report.md`, sections 4.4 and 4.6, recommendation 4).
6. **Do not present segment caps as a fairness fix** without an interval: the effect reverses across seeds.
7. **Keep D1 or D2 for the threshold, not both**: they choose the same cut; D2's decision role is the band's scale.
8. **Measure the sanitiser at dose 0** in `poison.run` and report its cost next to its benefit.

## 10. Reproduction

From the worktree root, with the baseline artifacts in `data/` and `models/` (`setup_worktree.sh` copies them):

```bash
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
$PY scripts/sprint/a05-defenses/run_all.py --plan all        # every model, one process per part; caches scores
$PY scripts/sprint/a05-defenses/ablation.py --boot 2000      # outcomes, deltas, sensitivity, transitions, ...
$PY scripts/sprint/a05-defenses/signals_given_score.py       # 4.4
$PY scripts/sprint/a05-defenses/loao_ranking.py              # 4.6, threshold-free
for s in 42 0 1; do $PY scripts/sprint/a05-defenses/pipeline_bootstrap.py --seed $s --reps 200; done
$PY scripts/sprint/a05-defenses/pipeline_bootstrap.py --summarise
$PY scripts/sprint/a05-defenses/summarise.py > experiments/results/a05-defenses/tables.md
for s in 42 0 1; do $PY scripts/sprint/a05-defenses/sanitiser_counts.py --seed $s; done   # 4.7 counts, ~1 min/seed
$PY scripts/sprint/a05-defenses/sanitiser_counts.py --seed 42 --refit-check                # seed 42 = best.joblib
$PY -m pytest -q tests/test_sprint_defenses.py
```

The score cache (`experiments/results/a05-defenses/cache/`, ~25 MB, gitignored) is regenerable; seed 42 loads the
deployed artifacts instead of refitting them; `cache/run_all.log` has per-part timings (1-10 minutes per fit on the
shared machine). Headline experiments are recorded in `experiments/registry/a05-defenses/`.

## 11. Independent verification

An independent verifier reproduced the key findings with its own code (not `decisions.py`) on seed 42 and a seed-0
refit, traced the remaining numbers to the committed result files, and reran the full test suite (122 passed,
9 xfailed). Nothing was refuted. Three statements were stronger than the evidence and have been corrected above: the
full stack is not the most expensive system in every condition (A05-13, section 6); negative transfer is robust for
`consistent_dest` only (A05-04, summary item 4, 4.6, section 6); and the headline depends on the assumed review cost
c_r = 0.25 (summary, A05-01). The sanitiser counts in 4.7 now trace to a committed file, and the gate table in 4.8 to
`tables.md`.

| Verdict | Findings | What the verifier did |
|---|---|---|
| confirmed | A05-01, A05-02, A05-03 (and the strict xfails for report.py / model_card.py / threat_model.py), A05-12 | Reproduced to the cent on seed 42 and a seed-0 refit: DEPLOYED - B +118.15 / +110.85; OOD router +125.95 / +128.80; OOD flags 19 -> 17 (`combined`) and 19 -> 3 (`small_amounts`), none gained; type disparity 4.187 and 44,942 / 15,802 = 2.844. Caveat on A05-01: at c_r = 0 the sign reverses (-26.6 [-56.7, -1.1]) |
| partially confirmed | A05-04, A05-07, A05-08, A05-13 | A05-04: numbers reproduce on an own seed-42 retrain, but the generalisation to the whole family was too strong (see 4.6). A05-07, A05-08: seed points reproduced; pooled intervals and the resampled-threshold spread traced, not re-run. A05-13: FULL vs B on clean and temporal traced; "most expensive in every condition" contradicted by `outcomes.csv` |
| refuted | none | |
| not checked | A05-05, A05-06, A05-09, A05-10, A05-11, A05-14, A05-15, A05-16 | Traced to `deltas.csv` / `tables.md` only, or not re-run (ensemble cache, poisoned retrains, gate and pipeline-bootstrap reruns). A05-11's FULL-D1 identity holds by construction in `ablation.py` |

Code review: the `ood.py` change is reporting-only and correct (both regression tests fail on the reverted file);
`decisions.py`, `ablation.py` and `train_components.py` match the verifier's own implementation. Overall
recommendation: **merge with fixes** (the wording fixes above; done on `sprint/a05-defenses-fix`).

## Cross-audit corrections (26 December 2026)

A cross-audit check compared this audit with the other sprint audits, some of which ran in parallel with it. The rows
below are the changes it led to in this document, some of them dated orchestrator's notes (ADVERSARIAL-01), plus one
dated status note that did not come from it (LEFTOVER-4); everything else is the audit's own text. ADVERSARIAL-03
and POSITIONING-05 asked for no change here (this audit's section 4.1 and its definitions of B and DEPLOYED in
section 2 are the references).

| Item | Where (section) | What changed | Source that decided it |
|---|---|---|---|
| EVALUATION-02 | 2 (Statistics); 8 (Training-seed variance) | the 0.79-0.92 spread is no longer attributed to the orchestrator's seed study or called large here: it is A01-15's spread over model seeds on another random split; on the shipped split the spread is 0.873-0.912, and the orchestrator's study gives test PR-AUC mean 0.862, SD 0.016, over twenty seeds | `docs/deep_methodology_audit.md` A01-15; `experiments/results/orchestrator/seed_optimism.log`; the orchestrator's STATUS.md (Corrections); `docs/statistical_reliability_audit.md` (training-seed SD 0.0149 widens a PR-AUC interval by about 10%) |
| ADVERSARIAL-02 | 2 (Conditions) | "seed 42 reproduces `models/robustness.json`" is dated to the file as published before the red team rewrote `partial_drain`, `small_amounts` and `split_transaction`; every attacked copy and hardened model here, the loaded seed-42 `hardened.joblib` included, uses the attacks as published; the regenerated file gives champion `partial_drain` 0.914 instead of 0.862, with the champion's `small_amounts`, `consistent_dest` and `combined` recalls unchanged, and a retrained `hardened.joblib` with test PR-AUC 0.8501 instead of 0.8345 that catches 0.776 of `small_amounts` (as published), 0.793 of `consistent_dest` and 0.724 of `combined` (0.759 and 0.655 as published); against the rewritten `small_amounts` the loaded seed-42 `hardened.joblib` catches 0.707 instead of 0.776, its `partial_drain`, `consistent_dest` and `combined` recalls unchanged | git: 879b5e7 is not an ancestor of this audit's registry commit 24c74d5 (branch cut at 2c9841a), whose `adversarial.py` is byte-identical to the file at ac28766; `operating_points.json` (seed-42 hardened threshold 0.6776); `reports/robustness.md` before and after 1cfc926; `docs/adaptive_red_team_report.md` section 4.1 (independent verification: 0.707), reproduced for this correction with `adversarial.recall_under_attack` on the published seed-42 `best.joblib` and `hardened.joblib` and the `adversarial.py` of 1cfc926 |
| ADVERSARIAL-01 | 1 (item 3); 3 (A05-03 status); 5 | item 3 adds the OOD report's own draw of the attack, 16 vs 19 of 58 (27.6% vs 32.8%), next to this audit's 17 vs 19 (another draw of the same rng-based attack); dated notes say that 9e70ce6 fixed `report.py`, `model_card.py` and `threat_model.py` through `ood.describe_shifts`, that ea1d1f0 made their three strict expected-failure tests ordinary regression tests, and that README, REPORT, MODEL_CARD and THREAT_MODEL as regenerated in 1cfc926 no longer credit the detector | `reports/ood.md` and `models/ood.json` (0.2759 vs 0.3276); `docs/statistical_reliability_audit.md` STAT-09 (19 before, 16 after); commits 9e70ce6 and ea1d1f0; the four documents at 1cfc926 |
| ADVERSARIAL-07 | 8 (The attacks); 9 (recommendation 1) | the limitation now reports the red team's attack against the three-way rule (with the override the money moved falls from 97% to 69%, -4.9 points per fraud [-9.7, -1.6]; an attacker who ignores the detector moves 39% [22, 69]) and the operations study's OPS-07, and says recommendation 1 holds for clean and scripted traffic only; recommendation 1 says the same | `docs/adaptive_red_team_report.md` section 4.4 and RT-09; `docs/operational_realism_audit.md` OPS-07 |
| ADVERSARIAL-09 | 9 (recommendation 5) | recommendation 5 adds: do not let the refit loosen the auto-allow edge (for the seed-42 `hardened.joblib`, the refit band auto-allows below 0.0909 instead of 0.0091 and leaves an adaptive white-box attacker +3.2 points per fraud [+1.8, +4.7] better off; with the champion's band -22.6 [-31.0, -14.6], at 45% more reviews) | `docs/adaptive_red_team_report.md` sections 4.4 and 4.6, RT-05 and recommendation 4 |
| ADVERSARIAL-11 | 1 (item 4); 4.6 (Reading) | the `consistent_dest` negative transfer is marked as measured on an upper-bound attack that a sender cannot perform (it sets the recipient's booked balance; 81% of its rows are impossible as published, and it changes nothing once the bank books the destination); item 4 points to RT-04 as the same direction with a lever a sender has | `docs/adaptive_red_team_report.md` section 4.1 (E1) and RT-04; `docs/baseline_comparison.md` (`consistent_dest` is an upper bound); `docs/data_realism_audit.md` DR-04 |
| LEFTOVER-4 | 5 | dated note after "still concludes "usable attack signal"": since 6b2e493, merged into `worktree-sprint` in 161913e, `uncertainty.write_report` states the disagreement ratio and then the audit's verdict, `uncertainty.SPREAD_VERDICT` | `src/fraud_detection/uncertainty.py` (`SPREAD_VERDICT`, `write_report`); `reports/uncertainty.md` as regenerated in 0f5aa0a |
