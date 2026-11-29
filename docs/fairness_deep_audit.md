# Fairness deep audit: segment disparity and segment thresholds

Sprint specialist A09 (branch `sprint/a09-fairness-r2`). Scope: `src/fraud_detection/fairness.py`,
`src/fraud_detection/thresholds.py`, `reports/fairness.md`, `reports/threshold_policy.md`.

**Every number below is on synthetic PaySim-shaped data from `fraud_detection.synth`.** Nothing here says anything
about real customers. "Population" means the generator: 2.4 million fresh rows (8 files, seeds 101-108) that no model,
threshold or policy was chosen on.

## 1. What matters most

1. **The audit examines a rule that is not deployed, and misses the largest disparity in the deployed one (FAIR-08,
   new).** `fairness.py` audits `raw score >= 0.6053`. The deployed decision (`predict.score`: calibrated probability,
   review band, OOD override; AUD-09) blocks almost no legitimate transaction (18 of 2,396,880 in the population) and
   holds 1.17% for review, and 79% of those holds are forced by the OOD detector, not by the score. Legitimate
   **DEBIT** transactions (1% of traffic, never fraud in this generator) are held **12.2%** of the time
   [11.8, 12.6], 10.4 times the overall rate; on the shipped test split 50 of 423 (11.8% [9.1, 15.3]). Half of all
   held legitimate transactions (50.4%) are of types that never carry fraud. The segment report shows these groups
   with a false-positive rate of 0.00%. Statistically convincing (synthetic).
2. **"5 of 5 segments exceed 1.25x" is 4 of 5 in the population for the shipped model, and two of the four are
   arithmetic (FAIR-07, FAIR-05).** Population ratios: type 4.66, amount band 4.17, origin balance 1.67, destination
   1.54, hour band 1.16. Hour of day carries no information in the generator; the hour gap is noise the model learned
   from its `hourOfDay` feature, the worst band differs from model to model, and on fresh test-sized sets the
   published rule flags it 65% of the time. Destination (1.539 for every model and threshold) and the "empty origin"
   part of origin balance are `1 / share of rows that can be flagged` (known: STAT-10). Under the deployed decision
   the count is 3 of 5, with a different worst group (DEBIT).
3. **The remedy the earlier audit recommended is not a valid test (FAIR-06, new).** AUD-18 says "bootstrap the ratio
   including the max-selection, flag only when the lower bound exceeds 1.25". On random groupings of the test's
   legitimate rows (no disparity by construction) that rule flags 30% of 5-group segments and 100% of segments with
   10 or more groups; on 48 fresh test-sized sets its interval covers the population ratio 0% (24 hourly groups),
   8% (6 groups) and 67% (hour band) of the time. A conditional exact binomial test with Holm correction holds its
   level (at most 0.5% false flags) but has little power at this sample size: it detects a population ratio of
   1.67 in one test set of three. With 39 false positives the test split cannot support a 1.25 line.
4. **Segment thresholds do not pay out of sample (FAIR-09, FAIR-10).** Chosen on 25 validation-sized sets and scored
   on the population: the README's cheaper `per_segment_cost` policy (80 vs 89 on test) is on average **more**
   expensive than one global threshold, +4.1 [1.5, 6.8] per 45,000 transactions, and cheaper in 4 of 25 draws (the
   shipped validation split is one of the four). Even with thresholds chosen on the population itself, splitting by
   type can save at most 0.8 of 77.5 (1%). The FPR cap costs +40.3 [23.2, 57.4] and 10.5 points of recall; its target
   is mis-specified, and a cap at twice the global rate lowers the type disparity further (-1.99 vs -1.77) for under
   a third of the cost (+12.4).
5. **The cap is paid for in missed fraud, by the group it was meant to protect (FAIR-10).** It removes 21 false
   alerts per 45,000 transactions and adds 6.1 missed frauds (4.7 to 10.8); TRANSFER recall falls 15 points
   (0.946 to 0.798), CASH_OUT 6. Nobody bears "extra false declines": the cost moves to fraud victims.
6. **Four bugs in the two owned files are fixed, with tests that fail on the old code** (FAIR-01 to 04, FAIR-13): the
   FPR cap flagged one legitimate row more than its target (and every tied score); a group absent from validation
   could never be flagged; amount and balance bins were recomputed on every frame (AUD-37); calibration parity gave
   verdicts for groups with no fraud (AUD-18); the report printed "FNR 0.00%, recall 0.000" for groups with no
   fraud. None of the published headline numbers changes.

## 2. What the segments are, and what "disparity" can mean here

The five segments are functions of four raw columns (`fairness.py:63-70`). In the generator (`synth.py:114-177`)
every one of them is a simulator category, not a customer group:

| Segment | Definition | How the generator produces it | Fraud-bearing groups |
|---|---|---|---|
| type | transaction type | legit rows: i.i.d. with fixed probabilities 35 / 34 / 22 / 8 / 1% (`synth.py:21, 120`), independent of amount, balance and time; frauds: a coin flip between TRANSFER and CASH_OUT (`:161`) | TRANSFER, CASH_OUT |
| amount_band | amount quintile | legit lognormal(6.5, 1.6); a fraud takes 50-100% of a lognormal(10, 1.6) balance (`:121, 150-152`) | 89% of frauds in the top quintile |
| origin_balance | 0 / below / above the median positive balance | 30% of legit origins are empty (`:95-96`), independent of everything; frauds always have a balance | low, high |
| destination | name starts with "M" | a deterministic function of type: merchant if and only if PAYMENT or DEBIT (`:124, 133`) | customer |
| hour_band | `step % 24` in four bands | `step` is uniform and independent for both classes (`:137, 160`) | all, equally |

Consequences:

- **There are no people in these groups.** An origin account appears once (fresh ids, `:98-99`); no attribute
  persists across transactions. "Who bears the errors" can only mean "which kinds of transaction".
- **Destination is not a fifth segment.** It is the type segment with PAYMENT and DEBIT merged. Counting it separately
  counts one fact twice.
- **Three segments contain groups that can never be fraud** (CASH_IN, PAYMENT, DEBIT; merchant; empty origin). The
  model learns this and never flags them: 0 false positives in 1,366,194 CASH_IN, PAYMENT and DEBIT population rows.
- **Hour carries nothing.** Any hour effect is the model's own noise.
- **The TRANSFER / CASH_OUT difference is a base-rate difference written into the generator**: frauds split evenly
  between two types whose legitimate volumes differ 4.4 to 1, so the fraud rate is 0.84% in TRANSFER and 0.18% in
  CASH_OUT (population: 1,630 of 193,599 and 1,490 of 840,207).

**Reframing.** This is an audit of *operational disparity*: for a legitimate transaction of kind g, how much more
likely is an alert, a hold or a block than for legitimate transactions overall. It can show where friction and
reviewer load concentrate and where a rule treats a rare category badly. It cannot show that any person or protected
group is treated unfairly, cannot be read as evidence of fairness either (proxies for protected attributes do not
exist in this data), and its numbers are properties of `synth.py`. The existing report header says most of this;
the README's "Who bears the errors?" does not.

## 3. Method

All scripts are in `scripts/sprint/a09-fairness/`; tables in `experiments/results/a09-fairness/`; registry records in
`experiments/registry/a09-fairness/`. Commands are in section 9.

- **Fresh data.** The generator is deterministic per seed. Fresh 300,000-row files are processed exactly as the
  pipeline processes its own (`common.processed`); for seed 42 this reproduces `data/processed/test.parquet` with
  identical labels and identical model scores on all 45,000 rows (`reproduction_check.json`; two history sums differ
  in the last bits, largest relative gap 1.6e-8).
- **Roles, by seed, disjoint.** Pool: seeds 101-108, 2.4M rows, 3,120 frauds, used only to score. Validation draws:
  seeds 201-204, cut into 24 validation-sized sets (45,000 rows, 59 frauds, like the shipped split). Replicates
  m1-m4: seeds 1-4, each a new dataset, the pipeline's 70/15/15 split, the shipped HistGradientBoosting recipe and
  the shipped tuned parameters, its own validation threshold (0.78, 0.29, 0.89, 0.96). m0 is `models/best.joblib`.
- **Segment bins** are fitted once on the shipped training split (the AUD-37 fix) and used everywhere.
- **Operating points** are chosen on validation only. The pool chooses nothing except the oracle bound in 5.6, which
  is labelled as an upper bound. The shipped test split is used only to reproduce published numbers and to show what
  a test-sized sample can and cannot resolve.
- **Disparity statistics.** Wilson intervals for rates. For the worst-group ratio: (a) the point rule the module
  uses; (b) a stratified bootstrap of legitimate rows that re-selects the worst group in every resample (B = 4000);
  (c) a conditional exact binomial test of "group ratio <= 1.25" for every group, Holm-corrected within the segment.
  Each rule is then checked against the truth in two ways: on random partitions of the test's legitimate rows
  (1,000 per group count), and on 48 fresh test-sized sets against the population ratio.
- **Policies** are those of `thresholds.py` (global, `capped_fpr`, `per_segment_cost`) plus caps at 1.5, 2 and 3
  times the global rate. Each is chosen on a validation-sized set and scored on the whole pool; differences are
  paired (same pool, same draw) with a t interval across validation draws. Cost is 10 per missed fraud + 1 per
  false alert, reported per 45,000 transactions.

Limits of the method are in section 8.

## 4. Findings

Severity is for the repository's claims and code, on synthetic data. "New" means not in `docs/audit_findings.json`
or the merged sprint documents.

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| FAIR-01 | LOW | `threshold_for_fpr` returned a cap that flags `1 + floor(target * (n - 1))` rows, one more than the target allows for almost every n, and every row tied with the cut score | shipped validation: TRANSFER 3 flagged where 2 allowed, CASH_OUT 13 where 12, DEBIT 1 where 0, CASH_IN 42 where 7 (ties); pre-fix `thresholds.py:34-38`, now `:34-49`; `shipped/fixed_module_outputs.json` | `shipped_fixed_outputs.py`; 33 tests | fixed (new) |
| FAIR-02 | LOW | a group with no threshold in a policy got 1.0 and could never be flagged; a capped group with no legit validation rows also got 1.0 | pre-fix `thresholds.py:37, 58`, now `:46, 70-81`; not triggered on the shipped split (all five types are in validation) | 3 tests | fixed (second half of AUD-37) |
| FAIR-03 | LOW | amount and origin-balance bins were recomputed on every frame (AUD-37) | 301 of 45,000 test rows change amount band between test-fitted and train-fitted edges (234 against validation edges), 60 change origin group; ratios move 3.99 to 4.04 and 1.541 to 1.547; `fairness.py:33-56` | `segments/aud37_bins.csv`; 3 tests | fixed (AUD-37) |
| FAIR-04 | LOW | calibration parity gave "overstates / understates" verdicts for groups with no or almost no fraud (AUD-18) | committed report: 5 "overstates", 1 "understates", all in groups with 0-4 frauds; now 9 groups "too few frauds", 10 "about right"; `fairness.py:106-135` | 1 test | fixed (AUD-18, parity half) |
| FAIR-05 | MEDIUM | The disparity ratio divides by an overall rate that includes groups that can never be flagged, so the 1.25 line is unreachable for three segments and no threshold moves the ratio | floors: type 2.33, destination 1.54, origin 1.43; one global threshold swept from 0.05 to 0.997 keeps the type ratio in 3.96-5.22; clearing the type line on the test split would need 92 added false positives on fraud-free types (39 today); `fairness.py:89, 99` | `segments/floor.csv`, `policies/frontier_global_threshold.csv`; strict xfail | open, proposal (extends STAT-10) |
| FAIR-06 | MEDIUM | The bootstrap rule recommended by AUD-18 (and used for R22 in the statistics audit) is anti-conservative for segments with several groups; a valid test has little power on this test split | section 5.3 | `segments/null_rules.csv`, `chunk_rules.csv` | open, proposal (new; corrects the AUD-18 action) |
| FAIR-07 | MEDIUM | "5 of 5 segments exceed 1.25x" does not hold in the population for the shipped model; the hour disparity is learned noise | section 5.2 | `segments/disparity.csv` | open, report text not owned (new evidence for AUD-18) |
| FAIR-08 | HIGH | The audited rule is not the deployed one; in the deployed decision legitimate DEBIT rows are held 10.4x as often as legitimate traffic, through the OOD override | section 5.4; `ood.py:48-52, 90-95` | `segments/deployed_disparity.csv`; strict xfail | open, `ood.py` not owned (new) |
| FAIR-09 | MEDIUM | Per-segment cost thresholds do not lower cost out of sample; the possible gain is bounded at 1-4% | section 5.5, 5.6 | `policies/paired_vs_global.csv`, `oracle.json` | open, report text not owned (new) |
| FAIR-10 | MEDIUM | The FPR cap costs +40 and 10.5 recall points, the cost falls on TRANSFER fraud victims, and its target is mis-specified: a 2x cap dominates it | section 5.5, 5.7; `thresholds.py:60, 64` | `policies/paired_vs_global.csv`, `policy_draws.csv` | open, proposal (extends A05-12) |
| FAIR-11 | INFO | The TRANSFER vs CASH_OUT gap is produced by the type feature itself and mirrors the base rates | section 5.8 | `policies/type_flip.csv` | not an error (new) |
| FAIR-12 | LOW | Gaming: choosing the type costs 1.4-2.9 recall points; capping the amount defeats the model under every policy alike | section 5.9 | `policies/side_effects.json` | open; the amount weakness is known (small_amounts) |
| FAIR-13 | LOW | The report printed "FNR 0.00%, precision 0.000, recall 0.000" for 8 of 19 test groups that hold no fraud; only 5 groups have 20 or more frauds | section 5.1; `fairness.py:171-179` | 1 test | fixed (new) |
| FAIR-14 | LOW | Per-group calibration is within about 15% in every group that has enough frauds to tell; the test split cannot tell | section 5.10 | `policies/calibration_by_group_pool.csv` | informational (new) |
| FAIR-15 | INFO | Two strict expected-failure tests of another specialist pass unexpectedly at the commit this branch started from (31ce390) and so fail the suite | `tests/test_sprint_defenses.py::test_report_summary_does_not_say_ood_catches_combined_attack`, `::test_model_card_does_not_say_ood_catches_combined_attack`; they fail identically with the pre-fix `fairness.py` / `thresholds.py` (`gate/failures_on_head.txt`). Cause: commit 9e70ce6 (in this branch's base) fixed `report.py` and `model_card.py` but left the two `@open_issue` markers in place; the test file is unchanged on `worktree-sprint` (7dc185f), so the markers probably need removing there too | `gate_and_run.py` | not owned; for the orchestrator |

## 5. Experiments

### 5.1 Sample sizes and per-group intervals

Legitimate rows / frauds per group. Bins fitted on the training split.

| Segment | Group | Validation | Test | Pool |
|---|---|---|---|---|
| type | CASH_IN | 9,850 / 0 | 9,918 / 0 | 526,310 / 0 |
| | CASH_OUT | 15,725 / 32 | 15,802 / 32 | 838,717 / 1,490 |
| | DEBIT | 467 / 0 | 423 / 0 | 24,177 / 0 |
| | PAYMENT | 15,245 / 0 | 15,221 / 0 | 815,707 / 0 |
| | TRANSFER | 3,654 / 27 | 3,578 / 26 | 191,969 / 1,630 |
| amount_band | q1 smallest | 9,041 / 0 | 9,084 / 0 | 478,390 / 7 |
| | q2 | 8,994 / 0 | 8,945 / 0 | 477,038 / 27 |
| | q3 | 9,152 / 1 | 9,062 / 0 | 484,634 / 75 |
| | q4 | 8,778 / 6 | 9,003 / 4 | 477,211 / 236 |
| | q5 largest | 8,976 / 52 | 8,848 / 54 | 479,607 / 2,775 |
| origin_balance | empty | 13,527 / 0 | 13,504 / 0 | 718,120 / 0 |
| | low | 15,792 / 16 | 15,793 / 15 | 841,591 / 856 |
| | high | 15,622 / 43 | 15,645 / 43 | 837,169 / 2,264 |
| destination | customer | 29,229 / 59 | 29,298 / 58 | 1,556,996 / 3,120 |
| | merchant | 15,712 / 0 | 15,644 / 0 | 839,884 / 0 |
| hour_band | night 0-5 | 11,261 / 15 | 11,236 / 19 | 597,040 / 818 |
| | morning 6-11 | 11,257 / 17 | 11,272 / 8 | 599,257 / 808 |
| | afternoon 12-17 | 11,244 / 11 | 11,218 / 13 | 601,409 / 741 |
| | evening 18-23 | 11,179 / 16 | 11,216 / 18 | 599,174 / 753 |

The whole test audit rests on **39 false positives and 58 frauds**. Eight of the 19 test groups hold no fraud, so
they have no FNR, recall or precision; the report printed zeros for them (FAIR-13, fixed: it now prints "n/a").
Five groups have 20 or more frauds.

Rates at the shipped threshold with Wilson 95% intervals, fraud-bearing groups (full table, all 19 groups, validation
too: `segments/group_rates.csv`):

| Group | Test FPR | Population FPR | Test FNR | Population FNR | Test precision | Population precision |
|---|---|---|---|---|---|---|
| TRANSFER | 0.363% [0.212, 0.621] | 0.518% [0.487, 0.551] | 0.0% [0.0, 12.9] | 3.6% [2.8, 4.6] | 0.667 [0.510, 0.794] | 0.612 |
| CASH_OUT | 0.165% [0.112, 0.241] | 0.200% [0.190, 0.209] | 15.6% [6.9, 31.8] | 8.1% [6.8, 9.6] | 0.509 [0.379, 0.639] | 0.450 |
| amount q5 | 0.350% [0.247, 0.497] | 0.464% [0.445, 0.484] | 7.4% [2.9, 17.6] | 4.3% [3.6, 5.1] | 0.617 [0.508, 0.716] | 0.544 |
| amount q4 | 0.022% [0.006, 0.081] | 0.061% [0.055, 0.069] | 25.0% [4.6, 69.9] | 11.4% [8.0, 16.1] | 0.600 [0.231, 0.882] | 0.417 |
| amount q3 | 0.066% [0.030, 0.144] | 0.029% [0.024, 0.034] | n/a (0 frauds) | 12.0% [6.4, 21.3] | 0.000 [0.000, 0.390] | 0.320 |
| origin high | 0.134% [0.088, 0.205] | 0.186% [0.177, 0.195] | 4.7% [1.3, 15.5] | 4.1% [3.4, 5.0] | 0.661 [0.537, 0.767] | 0.583 |
| origin low | 0.114% [0.072, 0.180] | 0.132% [0.125, 0.140] | 20.0% [7.0, 45.2] | 10.0% [8.2, 12.2] | 0.400 [0.246, 0.577] | 0.409 |
| afternoon | 0.125% [0.074, 0.209] | 0.130% [0.121, 0.139] | 7.7% [1.4, 33.3] | 5.9% [4.5, 7.9] | 0.462 [0.288, 0.645] | 0.472 |
| evening | 0.080% [0.042, 0.152] | 0.089% [0.081, 0.096] | 5.6% [1.0, 25.8] | 9.0% [7.2, 11.3] | 0.654 [0.462, 0.806] | 0.563 |

Readings:

- **The per-group Wilson intervals are honest.** Across seven rates the test intervals contain the population value
  in 105 of 110 group-rate pairs (`segments/group_rates_coverage.csv`; an earlier run reported 4 more misses, which
  were a floating-point artifact of the Wilson bound at zero counts in my own helper, fixed in `common.wilson`).
- **They are too wide to rank groups.** Test FNR intervals span 13 to 65 points. TRANSFER's test FNR of 0% is 0 of 26.
- **The hidden disparity is on the miss side, in small amounts.** The population has 34 frauds in the two lowest
  amount quintiles; 24 are missed (0 of 7 caught in q1, 10 of 27 in q2), against 4.3% missed in the top quintile.
  The test split has no fraud below q4 and cannot show this. Directionally suggestive (34 frauds), and consistent
  with the known `small_amounts` weakness.

Deployed decision, legitimate rows held for review, same intervals:

| Group | Test held | Population held |
|---|---|---|
| DEBIT | 11.82% [9.08, 15.25] (50 of 423) | 12.18% [11.77, 12.60] |
| TRANSFER | 2.40% [1.95, 2.96] | 2.41% [2.34, 2.48] |
| CASH_OUT | 1.03% [0.88, 1.19] | 1.11% [1.09, 1.14] |
| PAYMENT | 0.81% [0.68, 0.97] | 0.89% [0.87, 0.91] |
| CASH_IN | 0.62% [0.48, 0.79] | 0.75% [0.73, 0.77] |
| amount q5 | 4.13% [3.73, 4.56] | 4.42% [4.36, 4.48] |
| amount q1-q4 | 0.21% to 0.53% | 0.26% to 0.51% |

### 5.2 Is "5 of 5 segments exceed 1.25x" robust?

Worst group's FPR over the overall FPR, raw rule at each model's own validation threshold, bins fitted on training
data. Test: the model's own test split (58 frauds). Population: the 2.4M-row pool. `segments/disparity.csv`.

| Segment | m0 test (bootstrap 95%) | m0 binomial-Holm p | m0 population | m1 | m2 | m3 | m4 |
|---|---|---|---|---|---|---|---|
| type | 4.19 [2.43, 6.15] | <0.001 | 4.66 | 4.57 | 3.27 | 4.28 | 2.98 |
| amount_band | 4.04 [3.33, 4.64] | <0.001 | 4.17 | 4.00 | 4.53 | 4.24 | 4.62 |
| origin_balance | 1.55 [1.44, 2.02] | 0.38 | 1.67 | 1.69 | 1.77 | 1.79 | 2.07 |
| destination | 1.53 [1.52, 1.54] | 0.001 | 1.54 | 1.54 | 1.54 | 1.54 | 1.54 |
| hour_band | 1.44 [1.14, 2.06] | 1.00 | **1.16** | 1.25 | **1.04** | **1.04** | 1.43 |
| false positives behind the ratios | 39 | | 2,669 | 1,276 | 2,423 | 1,371 | 1,247 |

Columns m1-m4 are population ratios. Flags of five on each model's own test split: point rule 5, 5, 5, 5, 5;
bootstrap lower bound 4, 5, 4, 4, 5; binomial-Holm 3, 2, 3, 3, 4.

On 48 fresh test-sized sets (shipped model and threshold, 36 to 72 false positives per set, median 51;
`segments/chunk_rules.csv`): the point rule flags 5 of 5 in 31 sets and 4 of 5 in 17; the missing one is always
hour_band, flagged in 65% of sets although its population ratio is 1.16.

What holds:

- **type and amount_band exceed 1.25 beyond doubt**: all five models in the population, every test rule, 48 of 48
  fresh sets. Statistically convincing.
- **destination exceeds 1.25 and means nothing.** It is 1.539 for all five models because merchants are never
  flagged and customers are 65% of legitimate rows: `1 / 0.65`. Any policy that never alerts on merchant payments,
  including a perfect one, scores 1.54. (STAT-10 said this; the floor and the cross-model constancy are added here.)
- **origin_balance exceeds 1.25 in the population (1.67), mostly for the same reason** (floor 1.43 from the 30% of
  origins that are empty). Among non-empty origins the worst-over-overall ratio is 1.17 and the direct comparison
  high vs low is 1.41 [1.30, 1.52] in the population (test: 1.18 [0.60, 2.34], uninformative). So there is a real,
  smaller gap behind the arithmetic one. STAT-10's "low vs high is 1.18x" was the test point estimate; the population
  value is 1.41.
- **hour_band does not exceed 1.25 for the shipped model** (population 1.16), but the gap is real: afternoon 0.130%
  [0.121, 0.139] against evening 0.089% [0.081, 0.096]. The generator draws the hour independently of everything, so
  this is noise the model fitted through `hourOfDay` (`features.py:19`). The worst band is afternoon for m0, morning
  for m1-m3, evening for m4, and for m4 the learned noise is large enough to cross the line in the population
  (1.43). Statistically convincing for m0 and m4 (hundreds of false positives per band); the mechanism (the
  `hourOfDay` feature) is an inference, not tested by ablation.

Restricted to fraud-bearing groups, i.e. the comparisons that are not arithmetic (`segments/pairwise.csv`, exact
conditional intervals):

| Comparison | Test | Population |
|---|---|---|
| TRANSFER vs CASH_OUT | 2.21 [1.04, 4.46], 13 vs 26 false positives | 2.60 [2.40, 2.81] |
| origin high vs low | 1.18 [0.60, 2.34] | 1.41 [1.30, 1.52] |
| amount q5 vs q4 | 15.8 [4.0, 136] | 7.59 [6.71, 8.60] |

**Different binning** (`segments/disparity.csv`, edges always from the training split; m0 test ratio, bootstrap
interval, population ratio):

| Binning | Test | Population | Note |
|---|---|---|---|
| amount tertiles / quintiles / deciles | 2.40 / 4.04 / 6.32 | 2.74 / 4.17 / 6.49 | the ratio grows with the number of bins: finer bins isolate the fraud-like tail |
| amount fixed log10 edges | 8.17 (worst 10k-100k) | 17.5 (worst >=100k) | the worst group changes with sample size: 100k+ is under 200 rows in a test split |
| origin tertiles (+ empty) | 1.76 | 1.73 | |
| origin, non-empty only | 1.08 [1.00, 1.40] | 1.17 | under the line for m0-m2, at it for m3 (1.25), over for m4 (1.46) |
| type, fraud-bearing only | 1.81 [1.05, 2.65] | 2.00 | m1-m4: 1.97, 1.41, 1.84, 1.28 |
| hour: 2 / 4 / 6 / 24 groups | 1.18 / 1.44 / 1.69 / 3.70 | 1.02 / 1.16 / 1.19 / 1.28 | the test ratio grows with the number of groups; the population ratio barely moves |
| new payee vs known payee | 1.56 [1.36, 1.74] | 1.40 | m1-m4: 1.53, 1.33, 1.36, 1.38: a real 1.3-1.5x gap not in the report |

The hour rows show the selection effect in isolation: 24 groups give a test ratio of 3.70 with a bootstrap interval
of [2.65, 6.69] for a population ratio of 1.28 (itself the largest of 24 noisy rates, so the true value is lower).

**AUD-37 (bins per split)** was a real inconsistency with a small effect on i.i.d. splits: 301 test rows (0.7%)
change amount band, the amount ratio moves from 3.99 to 4.04 and the origin ratio from 1.541 to 1.547
(`segments/aud37_bins.csv`). It matters more under shift: before the fix a row's band depended on the other rows
scored with it (`tests/test_sprint_fairness.py::test_a_rows_group_does_not_depend_on_the_other_rows_it_is_scored_with`).

### 5.3 Which flag rule can be trusted? (FAIR-06)

**Null calibration.** The test's 44,942 legitimate rows are split at random into k equal groups, 1,000 times, with
the 39 real false positives. No grouping can have a disparity, so every flag is false
(`segments/null_rules.csv`; Wilson intervals on the false-flag rate are within +/-0.03).

| Groups | Point ratio > 1.25 (the module) | Bootstrap lower bound > 1.25, worst group re-selected (AUD-18's remedy) | Conditional binomial, Holm |
|---|---|---|---|
| 2 | 10.2% | 0.1% | 0.0% |
| 3 | 37.1% | 0.7% | 0.0% |
| 4 | 59.0% | 6.8% | 0.1% |
| 5 | 88.5% | 29.6% | 0.5% |
| 10 | 100% | 100% | 0.4% |
| 24 | 100% | 100% | 0.2% |

**Against the population**, on 48 fresh test-sized sets (`segments/chunk_rules.csv`):

| Segment | Population ratio | Point rule flags | Bootstrap rule flags | Binomial-Holm flags | Bootstrap interval covers the population ratio |
|---|---|---|---|---|---|
| type | 4.66 | 100% | 100% | 100% | 94% |
| amount_band | 4.17 | 100% | 100% | 100% | 98% |
| type, fraud-bearing only | 2.00 | 96% | 54% | 50% | 96% |
| origin_balance | 1.67 | 100% | 100% | 33% | 94% |
| destination | 1.54 | 100% | 100% | 100% | 96% |
| new payee | 1.40 | 96% | 29% | 17% | 96% |
| hour, 24 groups | 1.28 (upper-biased) | 100% | 100% | 2% | **0%** |
| hour, 6 groups | 1.19 | 85% | 63% | 4% | **8%** |
| hour_band (4 groups) | 1.16 | 65% | 13% | 0% | **67%** |

Why the bootstrap fails: resampling re-centres on the observed table, whose maximum is already inflated by
selection; re-selecting the maximum in each resample adds the selection bias a second time instead of removing it.
With two or three groups the bias is small and the rule is conservative; with five it is not; with ten or more it
flags everything. The statistics audit's R22a-e intervals come from this construction (AUD-18's own E18 intervals
are Wilson intervals for the already-selected worst group at a fixed overall rate, which ignore selection
altogether). The conclusions for type and amount stand (the binomial test agrees, p < 0.001), and the statistics
audit's own verdict for hour_band ("highly uncertain") also stands; but "flag when the bootstrap lower bound exceeds
1.25", the action AUD-18 recommends and this task's brief repeats, should not be adopted as the rule.

The binomial test is valid (conditional on the segment's total false positives, a group's count is binomial with
success probability `ratio * share`; the test of `ratio <= 1.25` is exact and Holm controls the segment), but look at
its power: a true ratio of 1.67 is detected in 33% of test sets, 2.0 in 50%, 1.40 in 17%. **Statistically
convincing**: the null and fresh-set results are 1,000 and 48 replications with the truth known. What it implies is
uncomfortable: with about 40-50 false positives per evaluation, a 1.25 line can be neither enforced nor cleared;
only ratios of about 3 or more are reliably detectable.

### 5.4 The deployed decision (FAIR-08)

`fairness.main` audits `proba >= threshold` (`fairness.py:208-209`). The API and `predict.score` do something else
(AUD-09): calibrated probability, allow below 0.0091, review in [0.0091, 0.9), block at 0.9 or above, and an OOD
flag that forces review. Legitimate rows only, event "held" = reviewed or blocked
(`segments/deployed_disparity.csv`, population unless stated):

- Held: 28,120 of 2,396,880 = **1.173%**. Blocked: 18 (16 TRANSFER, 2 CASH_OUT). Held by the score alone: 5,889
  (0.246%). Flagged out-of-distribution: 22,231 = **79% of all held legitimate rows**.
- Test split: 483 held of 44,942 (379 OOD-forced, 104 by score, 0 blocked).

| Segment | Worst group, deployed (held) | Ratio, population | Ratio, test (bootstrap; binomial-Holm p) | Held by score only | OOD-forced only |
|---|---|---|---|---|---|
| type | **DEBIT** 12.18% | **10.38** | 11.0 [8.3, 13.8]; p = 4e-30 | 4.02 (TRANSFER) | 13.1 (DEBIT) |
| amount_band | q5 4.42% | 3.77 | 3.84 [3.64, 4.03]; p < 1e-100 | 4.10 | 3.68 |
| origin_balance | high 1.66% | 1.41 | 1.31 [1.18, 1.44]; p = 0.51 | 1.46 | 1.40 |
| destination | merchant 1.22% vs customer 1.15% | 1.04 | 1.03 [1.00, 1.16]; p = 1.0 | 1.54 (customer) | 1.31 (merchant) |
| hour_band | evening 1.30% | 1.11 | 1.23 [1.08, 1.39]; p = 1.0 | 1.05 | 1.12 |

Readings:

- **DEBIT.** 2,945 of 24,177 legitimate DEBIT rows are held, every one of them by the OOD flag. DEBIT is 1% of
  traffic; the isolation forest (`ood.py:48-52`) isolates a rare one-hot column in few splits, so rarity alone reads
  as novelty. The test split shows it by itself: 50 of 423, binomial-Holm p = 4e-30, and all 50 come from the
  isolation forest (the range envelope, the detector's other half, flags none of them; it flags 2 legitimate test
  rows in total). A detector refitted from scratch on a fresh 100,000-row file does the same, more strongly: 55 of
  209 legitimate DEBIT rows flagged (26%) against 0.97% of all legitimate rows (the strict expected-failure test
  `test_ood_detector_does_not_hold_a_rare_legitimate_type_many_times_more_often`). **Statistically convincing** that
  this bundle does it and that the mechanism is the isolation forest; the size (10x here, 27x in the refit) depends
  on the category's share and the flag budget.
- **Half of the held legitimate transactions cannot be fraud here**: CASH_IN 3,937 + DEBIT 2,945 + PAYMENT 7,282 =
  14,164 of 28,120 (50.4%), all OOD-forced. The defense audit already showed that the override rescues no fraud
  (A05); this adds who pays for it.
- **The destination disparity disappears** (1.04): merchants are held as often as customers, through a different
  mechanism. The published "customer 1.53x" describes the score rule only.
- Under the deployed decision 3 of 5 segments exceed 1.25 in the population (type, amount band, origin balance),
  with DEBIT, not TRANSFER, the worst type.

### 5.5 Segment thresholds out of sample (FAIR-09, FAIR-10)

Shipped model m0. Each policy is chosen on 25 validation-sized sets (the shipped validation split and 24 fresh
draws) and scored on the 2.4M-row pool. Mean level; paired difference from the global threshold chosen on the same
draw, with a 95% t interval across draws; per 45,000 transactions (`policies/policy_draws.csv`,
`paired_vs_global.csv`). The pool's own standard error on each mean difference is 0.3 to 2.6 cost units.

Segment `type`:

| Policy | Cost | Cost vs global | Recall | Recall vs global | Type disparity | Disparity vs global | TRANSFER / CASH_OUT FPR | Draws where cheaper |
|---|---|---|---|---|---|---|---|---|
| global | 82.1 | | 0.920 | | 4.76 | | 2.69 | |
| per_segment_cost | 86.2 | **+4.1 [1.5, 6.8]** | 0.906 | -0.014 [-0.022, -0.007] | 5.55 | +0.80 [-0.04, 1.64] | 4.51 | 4 of 25 |
| capped 3x | 86.7 | +4.6 [3.0, 6.3] | 0.904 | -0.016 [-0.020, -0.013] | 3.50 | -1.26 [-1.50, -1.01] | 1.73 | 3 of 25 |
| capped 2x | 94.5 | +12.4 [8.6, 16.2] | 0.886 | -0.034 [-0.041, -0.028] | 2.76 | **-1.99 [-2.20, -1.79]** | 1.13 | 0 of 25 |
| capped 1.5x | 102.6 | +20.5 [12.1, 28.9] | 0.863 | -0.057 [-0.071, -0.043] | 2.85 | -1.91 [-2.22, -1.59] | 1.15 | 1 of 25 |
| capped_fpr (1x) | 122.4 | **+40.3 [23.2, 57.4]** | 0.815 | -0.105 [-0.132, -0.078] | 2.99 | -1.77 [-2.18, -1.36] | 1.18 | 0 of 25 |

Segment `amount_band` (disparity = amount-band ratio):

| Policy | Cost | Cost vs global | Recall | Amount disparity | Disparity vs global |
|---|---|---|---|---|---|
| global | 82.1 | | 0.920 | 4.25 | |
| per_segment_cost | 85.8 | +3.8 [0.4, 7.1] | 0.909 | 4.08 | -0.18 [-0.38, 0.03] |
| capped 3x | 85.4 | +3.4 [0.6, 6.2] | 0.898 | 3.96 | -0.29 [-0.33, -0.25] |
| capped 2x | 95.8 | +13.8 [7.8, 19.7] | 0.868 | 3.54 | -0.72 [-0.80, -0.63] |
| capped 1.5x | 107.4 | +25.3 [15.6, 35.0] | 0.843 | 3.20 | -1.05 [-1.21, -0.89] |
| capped_fpr (1x) | 124.2 | +42.2 [31.1, 53.2] | 0.808 | 2.77 | -1.48 [-1.67, -1.29] |

The policies chosen on the **shipped** validation split, scored on the population, next to the published test row:

| Policy (type) | Published, test | Population cost | Population recall | Population type disparity |
|---|---|---|---|---|
| global | cost 89, recall 0.914, disparity 4.19 | 83.6 | 0.943 | 4.66 |
| capped_fpr | cost 124, recall 0.810, disparity 2.84 | 107.0 | 0.849 | 2.47 |
| per_segment_cost | cost 80, recall 0.914, disparity 5.44 | 79.8 | 0.932 | 5.82 |

Replicate models (7 validation sets each: own split and 6 fresh draws), segment `type`, difference from global:

| Model | per_segment_cost: cost | capped_fpr: cost | capped_fpr: recall | capped_fpr: type disparity (from) |
|---|---|---|---|---|
| m1 | +10.1 [0.4, 19.7] | +27.1 [17.0, 37.3] | -0.079 [-0.098, -0.059] | -1.40 [-2.28, -0.51] (4.45) |
| m2 | +3.4 [-4.8, 11.6] | +42.2 [19.9, 64.5] | -0.107 [-0.140, -0.075] | -0.09 [-1.12, 0.95] (3.09) |
| m3 | +0.9 [-3.2, 4.9] | +70.2 [43.8, 96.6] | -0.143 [-0.186, -0.101] | -1.78 [-2.25, -1.31] (4.44) |
| m4 | -2.7 [-8.7, 3.4] | +42.3 [27.7, 56.8] | -0.106 [-0.135, -0.078] | -0.14 [-0.70, 0.43] (2.93) |

Conclusions:

- **`per_segment_cost` does not help.** For the shipped model it is more expensive on average (interval excludes
  zero), and it is not cheaper for any replicate with an interval that excludes zero. The published 89 to 80 is real
  for the thresholds the shipped validation split happened to produce (population 83.6 to 79.8), but those
  thresholds are one draw: across validation draws the TRANSFER threshold it picks ranges from 0.40 to 0.99 (5th to
  95th percentile), tuned on about 27 frauds. Statistically convincing for m0 (25 draws); directionally suggestive
  across models (4 replicates, 7 draws each).
- **`capped_fpr` lowers the type disparity where it starts high and costs a great deal everywhere.** Cost rises for
  every model with an interval excluding zero (+27 to +70) and recall falls 8 to 14 points. The disparity falls by
  about 1.4 to 1.8 for m0, m1 and m3 (which start near 4.5) and not at all for m2 and m4 (which start near 3):
  every model ends between 2.7 and 3.1, a little above the floor of 2.33 that FAIR-05 puts under any policy. This
  agrees with and sharpens A05-12 (seed-specific effect; 2.84 is the value when every false alert is a CASH_OUT).
  Statistically convincing for cost and recall; for disparity, convincing that the end point is about 3 regardless
  of the start.
- **The cap is aimed at the wrong number.** `policies` caps each group at the *global* validation FPR
  (`thresholds.py:60, 64`), a rate diluted by the 57% of legitimate rows that are never flagged. The fraud-bearing
  types are held to less than half the rate the global rule gives them on average, which is why the cap overshoots:
  it pushes TRANSFER *below* CASH_OUT (for the shipped policy the TRANSFER / CASH_OUT FPR ratio goes from 2.60 to
  0.68) and then cannot go under 2.3 anyway. A cap at 2x the global rate (about `1 / 0.43`, i.e. the rate among rows
  that can be flagged) equalises the two types (ratio 1.13), lowers the type disparity more in every one of 25
  draws, and costs +12.4 instead of +40.3. The 1x and 1.5x caps are dominated: more cost, less recall, no lower
  disparity. Statistically convincing for m0.

### 5.6 The frontier, and the most that segmenting could gain

One global threshold swept over the population (`policies/frontier_global_threshold.csv`, shipped model):

| Threshold | Cost | False alerts | Missed frauds | Recall | Type disparity | Amount disparity | Origin disparity |
|---|---|---|---|---|---|---|---|
| 0.119 | 149.1 | 132.8 | 1.6 | 0.972 | 3.99 | 4.07 | 1.46 |
| 0.378 | 97.5 | 71.3 | 2.6 | 0.955 | 4.47 | 4.12 | 1.56 |
| 0.603 (close to shipped) | 83.5 | 50.1 | 3.3 | 0.943 | 4.65 | 4.17 | 1.67 |
| 0.777 (cost minimum) | 77.7 | 36.1 | 4.2 | 0.929 | 4.66 | 4.25 | 1.76 |
| 0.881 | 80.6 | 27.1 | 5.3 | 0.909 | 4.83 | 4.26 | 1.81 |
| 0.953 | 89.1 | 17.7 | 7.1 | 0.878 | 5.17 | 4.35 | 1.91 |
| 0.989 | 113.6 | 9.8 | 10.4 | 0.822 | 4.91 | 4.61 | 2.00 |

- **A global threshold cannot move disparity.** Over every threshold with recall of at least 0.68 (0.047 to
  0.9975) the type ratio stays in 3.96-5.22, the amount ratio in 3.75-4.87, the origin ratio in 1.44-2.19. The
  ratio is a property of the score and of the population mix, not of the operating point.
- **Segment caps trace a second frontier that is more expensive at equal recall.** At recall 0.886 the global
  threshold costs about 87 (interpolating between the 0.924 and 0.953 grid points) and the 2x cap 94.5; what the
  extra cost buys is the type ratio going from about 5.0 to 2.8. Whether that is worth it is a policy question; it
  should be asked with these numbers and with section 5.7.
- **Choosing one threshold on 59 frauds already loses more than segmenting could win.** Global thresholds chosen on
  validation-sized sets cost 82.1 on average (77.7 to 105.4 across the 25 draws; the chosen threshold ranges from
  0.54 to 0.99); the best global threshold for the population costs 77.5.

Oracle bound (`policies/oracle.json`): thresholds chosen on the pool itself, which favours segmenting and so bounds
its gain from above.

| Segment | Best global cost | Best per-group cost | Largest possible gain |
|---|---|---|---|
| type | 77.5 | 76.7 | 0.8 (1.0%) |
| amount_band | 77.5 | 74.6 | 3.0 (3.8%) |
| origin_balance | 77.5 | 76.8 | 0.7 (0.9%) |

With unlimited validation data, per-segment cost thresholds could save at most 1 to 4%; the noise of choosing them on
59 frauds costs about 5%. **Statistically convincing** as a bound for this model on this generator (3,120 frauds;
in-sample selection can only overstate the gain).

### 5.7 Who pays for the cap?

Shipped model, mean over 25 validation draws, per 45,000 transactions (`policies/policy_draws.csv`):

| Policy (type) | False alerts CASH_OUT | False alerts TRANSFER | Missed frauds | Recall CASH_OUT | Recall TRANSFER | Recall amount q4 |
|---|---|---|---|---|---|---|
| global | 22.0 | 13.3 | 4.7 | 0.892 | 0.946 | 0.855 |
| capped 2x | 21.9 | 5.7 | 6.7 | 0.892 | 0.880 | 0.791 |
| capped_fpr | 11.2 | 3.0 | 10.8 | 0.834 | 0.798 | 0.667 |
| per_segment_cost | 17.3 | 13.7 | 5.5 | 0.869 | 0.939 | 0.827 |

- No group gets *more* false alerts under the cap: it removes 21.1 per 45,000 (35.3 to 14.2). What it adds is
  **6.1 missed frauds** (4.7 to 10.8, of about 58): 0.29 missed frauds per false alert avoided, against a cost
  ratio of 0.10 at which the trade would break even.
- The recall loss lands on **TRANSFER** (-14.8 points) more than CASH_OUT (-5.8), and on mid-size frauds (amount
  q4: -18.8 points). The group whose legitimate users the cap protects is the group whose fraud victims pay.
- The cap's outcome is unstable: in the worst of 25 draws its population recall is 0.54 and its cost 272 (TRANSFER
  threshold 0.9993), because it is set by the two or three highest-scoring legitimate TRANSFER rows in a validation
  set.
- `per_segment_cost` raises the CASH_OUT threshold and widens the TRANSFER / CASH_OUT FPR gap (2.69 to 4.51).

### 5.8 Where the TRANSFER / CASH_OUT gap comes from (FAIR-11)

Each population TRANSFER and CASH_OUT row is scored as it is and with only its type flipped. In this generator the
two types are interchangeable in every other respect, so the flipped row is a valid transaction of the other type
(`policies/type_flip.csv`):

| Rows | Flag rate as is | Flag rate with the type flipped | Median logit shift |
|---|---|---|---|
| legit TRANSFER (191,969) | 0.518% [0.487, 0.551] | 0.212% [0.192, 0.234] | -0.06 |
| legit CASH_OUT (838,717) | 0.200% [0.190, 0.209] | 0.524% [0.509, 0.540] | +0.06 |
| fraud TRANSFER (1,630) | 96.4% [95.4, 97.2] | 93.8% [92.5, 94.9] | -0.41 |
| fraud CASH_OUT (1,490) | 91.9% [90.4, 93.2] | 95.2% [94.0, 96.2] | +0.41 |

The whole gap is the type feature: relabel a legitimate TRANSFER as CASH_OUT and its alert rate falls to
CASH_OUT's level, and conversely. The model does this because the fraud rate is 4.7 times higher in TRANSFER (0.84%
vs 0.18%), and its probabilities are roughly right inside each type (section 5.10: observed / expected 0.96 and
0.87). A score that is calibrated within two groups with different base rates gives the higher-rate group the higher
false-positive rate at any common threshold; equal FPR and within-group calibration cannot both hold. So the gap is
the base rate, used as the model was asked to use it, not a modelling error. Whether a transaction *type* may be
used this way is not a fairness question in this data; with a real customer attribute in its place it would be the
central one. **Statistically convincing** for this model; the interchangeability of the two types is a property of
the generator.

### 5.9 Gaming (FAIR-12)

Policies chosen on the shipped validation split; 3,120 population frauds; the fraud knows the thresholds
(`policies/side_effects.json`; the same measures averaged over 24 fresh validation draws are in the file and agree
in direction).

**Choosing the type.** Each fraud is scored as TRANSFER and as CASH_OUT (5.8) and takes the one that passes.

| Policy (type) | Recall, clean | All sent as TRANSFER | All sent as CASH_OUT | Fraud picks per transaction |
|---|---|---|---|---|
| global | 0.943 | 0.959 | 0.929 | 0.929 (-1.4 points) |
| capped_fpr | 0.849 | 0.824 | 0.878 | 0.820 (-2.9) |
| capped 2x | 0.908 | 0.890 | 0.929 | 0.887 (-2.2) |
| per_segment_cost | 0.932 | 0.959 | 0.904 | 0.904 (-2.8) |

Type gaming exists without any segment policy (the score itself is more lenient to CASH_OUT) and segment policies
about double it, to under 3 points. The larger effect needs no gaming: the cap makes the most fraud-dense type the
most lenient one (TRANSFER threshold 0.993), which is the 9-point clean-recall loss in the first column.
**Directionally suggestive**: one model, a full-knowledge attacker, and validity resting on the generator's
interchangeable types.

**Moving into a lower amount band.** Each fraud above a band edge caps its amount at the edge, keeps the rest of the
balance, and is booked consistently (`score_fresh.amount_capped`, destination rebooked with
`adversarial._rebook_dest`). Single transactions; splitting one theft into several is not modelled.

| Fraud caps its amount at the top of | Share of the amount kept | Recall, global | Recall, capped_fpr[amount_band] | Recall, per_segment_cost[amount_band] |
|---|---|---|---|---|
| (no change) | 100% | 0.943 | 0.850 | 0.941 |
| q4 (2,750) | 29% | 0.158 | 0.158 | 0.154 |
| q3 (1,039) | 15% | 0.053 | 0.053 | 0.053 |
| q2 (447) | 7.5% | 0.003 | 0.003 | 0.003 |
| q1 (170) | 3.2% | 0.000 | 0.000 | 0.000 |

Recall collapses from 94% to 16% when frauds drop into the fourth quintile, giving up 71% of the money per
transaction, **and it collapses identically under the global threshold**: the capped rows no longer look like a
drained account, so the score itself lets them through (the known `small_amounts` result: 91% to 22%). Amount-band
thresholds neither cause nor mitigate this. What the amount-band cap does do is make the top band, where 89% of
frauds already are, the lenient one (threshold 0.988): a 9-point recall loss with no attacker involved.
**Statistically convincing** that segment thresholds are irrelevant to the amount attack on this model (the three
columns agree to the third decimal on 3,120 frauds); the attack's realism is that of the generator's bookkeeping
signature (see the data realism audit).

### 5.10 Per-segment calibration (FAIR-14)

Observed frauds over the sum of the deployed calibrated probability, exact Poisson interval, groups with at least 50
frauds in the pool (`policies/calibration_by_group_pool.csv`):

| Group | Observed | Expected | Observed / expected |
|---|---|---|---|
| all customer-destination rows | 3,120 | 3,411.9 | 0.914 [0.883, 0.947] |
| TRANSFER | 1,630 | 1,696.8 | 0.961 [0.915, 1.008] |
| CASH_OUT | 1,490 | 1,715.2 | 0.869 [0.825, 0.914] |
| amount q5 | 2,775 | 3,061.8 | 0.906 [0.873, 0.941] |
| amount q4 | 236 | 251.7 | 0.938 [0.822, 1.065] |
| amount q3 | 75 | 90.3 | 0.830 [0.653, 1.041] |
| origin high | 2,264 | 2,450.9 | 0.924 [0.886, 0.963] |
| origin low | 856 | 961.5 | 0.890 [0.832, 0.952] |
| night / morning / afternoon / evening | 818 / 808 / 741 / 753 | | 0.92 / 0.88 / 0.86 / 1.01 |

- The calibrator (fitted on 59 validation frauds) overstates fraud by about 9% overall. No group with enough frauds
  is off by more than 17%, far inside the report's 1.5x verdict line; CASH_OUT is overstated a little more than
  TRANSFER (0.87 vs 0.96, intervals just apart). **Statistically convincing** that there is no large per-group
  miscalibration; the CASH_OUT / TRANSFER difference is directionally suggestive.
- On the test split the same ratios are 0.95 to 0.99 with intervals as wide as [0.64, 1.44]
  (`calibration_by_group_test.csv`, five groups with 20 or more frauds): the test split cannot detect a 25%
  miscalibration in any group. The committed report's verdict "amount q4 understates" rested on 4 frauds against
  1.8 expected; in the population q4 is 0.94 [0.82, 1.07].
- Inside the review band the probability is off in both types alike: where it says 0.091 to 0.5 (mean 0.25 to 0.26)
  the fraud rate is 15% for CASH_OUT and 21% for TRANSFER; where it says 0.0091 to 0.091 (mean 0.013) the fraud rate
  is 2.4% in both. The 12-level isotonic map from 59 frauds (AUD-36) is coarse here, equally for both types.

## 6. Bugs fixed (owned files only)

Each has regression tests in `tests/test_sprint_fairness.py` that fail on the pre-fix code: run against the modules
as they were at the branch's starting commit (31ce390), 37 of the 42 tests fail, 3 pass (contract checks the old code
happened to meet for those inputs) and the 2 strict expected failures fail as expected
(`experiments/results/a09-fairness/gate/old_code_tests.txt`). On the fixed code: 40 pass, 2 expected failures.

1. **FAIR-01, `thresholds.threshold_for_fpr`.** `np.quantile(p, 1 - target, method="higher")` returns the score of
   the row at rank `ceil((1 - target)(n - 1))`, and `>=` then flags that row and everything tied with it: 11 of 101
   at a 10% target. Now the smallest threshold that flags at most `floor(target * n)` rows. On the shipped data the
   capped thresholds move by one floating-point step and the published policy table is unchanged (cost 124,
   disparity 2.84).
2. **FAIR-02, `thresholds.apply` / `threshold_for_fpr`.** A group the policy has no threshold for got 1.0 (never
   flagged); now it gets the global threshold, or an error when no default is given. With no legitimate validation
   rows the cap was 1.0; now it is 0.0, so `max(global, cap)` leaves the group on the global threshold.
3. **FAIR-03 (AUD-37), `fairness.fit_edges`.** Amount quintile edges and the origin median are fitted once (on the
   training split in both `main` functions) and passed through `audit`, `calibration_parity`, `policies` and
   `evaluate`; `policies` returns the edges so `evaluate` cannot use others. Without `edges` the old per-frame
   behaviour remains (`release.py` and `scorecard.py` call `audit` that way and are not owned here).
4. **FAIR-04 (AUD-18), `fairness.calibration_parity`.** A verdict needs at least 5 observed or 5 expected frauds;
   otherwise "too few frauds". New columns `observed_frauds`, `expected_frauds`.
5. **FAIR-13, `fairness.write_report`.** Rates with a zero denominator print "n/a".

`models/fairness.json` and `models/threshold_policy.json` gain a `segment_edges` entry. Regenerated reports are not
committed; after regeneration `reports/fairness.md` will show the amount ratio as 4.04 (was 3.99), origin 1.55 (was
1.54), "n/a" cells, and no parity verdicts for fraud-free groups.

## 7. Claims

**Invalidated or corrected**

| Claim | Verdict | Strength |
|---|---|---|
| "5/5 segments exceed 1.25x FPR disparity" | 4 of 5 in the population for the shipped model (hour band 1.16); 2 of the 4 are arithmetic; 3 of 5 under the deployed decision | statistically convincing |
| The segment report shows "who bears the errors" | it audits a rule that is not deployed; in the deployed one the worst-treated legitimate group is DEBIT (12.2% held), shown in the report with FPR 0.00% | statistically convincing |
| `per_segment_cost` is cheaper than the global threshold (80 vs 89) | more expensive on average, +4.1 [1.5, 6.8]; the possible gain is at most 1% | statistically convincing (m0), suggestive across models |
| "Capped thresholds move disparity 4.19 to 2.84 at cost 89 to 124" | population for the shipped policy: 4.66 to 2.47 at cost 83.6 to 107.0; across validation draws -1.77 [-2.18, -1.36] at +40.3 [23.2, 57.4]; no reduction for models that start near 3; a 2x cap does better for a third of the cost | statistically convincing |
| "6 group(s) have their risk over- or understated by more than 1.5x" | none does: all six had 0 to 4 frauds; every group with at least 50 population frauds is within 17% | statistically convincing |
| AUD-18's action "flag only when the bootstrap lower bound exceeds 1.25" | not a valid rule beyond 3-4 groups | statistically convincing |
| STAT-10 "origin balance is mechanical; low vs high is 1.18x" | the mechanical floor is 1.43, and behind it high vs low is 1.41 [1.30, 1.52] in the population | statistically convincing |

**Survived**

| Claim | Evidence |
|---|---|
| TRANSFER has the highest raw-rule FPR; type ratio about 4 | population 4.66; 4.57, 3.27, 4.28, 2.98 for four replicates; every rule on 48 of 48 fresh sets |
| The top amount quintile carries the false positives; ratio about 4 | population 4.17; 4.0 to 4.6 for replicates |
| "Thresholds chosen on validation, scored on test" | true in the code; no test leakage found in `thresholds.py` |
| The report's header ("operational audit, not a protected-class fairness audit") | correct, and worth repeating in the README |
| The cap raises precision and lowers recall | every draw and every model |
| The statistics audit's per-claim verdicts for type, amount (convincing) and hour band (highly uncertain) | agree with the population and the valid test |
| A05-12 "segment caps are seed-specific and end at about 2.84" | every model ends between 2.7 and 3.1 in the population |

## 8. Open uncertainties

- **Synthetic data, and segments that are generator settings.** Every ratio is a consequence of `synth.py`'s type
  mix, amount distributions and fraud recipe. Real PaySim was not used. Nothing transfers to real customers.
- **"Population" is conditional on one trained model** for most results (m0). Four replicates were trained with the
  shipped tuned parameters (not re-tuned); cross-model statements rest on 5 models.
- **Validation draws are fresh i.i.d. sets, not resamples of the shipped split**, and the t intervals across 25
  (or 7) draws assume rough normality; the capped policy's cost is right-skewed (95th percentile +144), so its
  interval is approximate. The sign is not in doubt (0 of 25 draws cheaper).
- **Policies were evaluated on the raw-score rule**, as `thresholds.py` defines them. How segment thresholds would
  interact with the calibrated review band and the OOD override was not measured (the defense audit's D9 is the
  closest).
- **The binomial test treats legitimate rows as independent.** Origins are unique; destinations repeat (pooled
  ids), so a mild dependence through destination-history features is possible. The null simulation uses random
  partitions, which is the right null for "no grouping matters" but not for groupings correlated with destination.
- **The hour-noise mechanism** (the `hourOfDay` feature) was inferred from the generator and the per-model pattern,
  not shown by retraining without the feature.
- **FAIR-08's size depends on the detector's settings** (1% flag budget, 200 trees, one-hot type columns) and on a
  category that is 1% of traffic. The direction should hold for any rare category; the factor of 10 is specific.
- **Gaming** assumes an attacker who knows the thresholds and tests single transactions; type-flip validity rests on
  the generator's interchangeable types.
- **Amount-band population floor.** The lowest quintile has 0 false positives in 478,390 rows; if it is treated as
  unflaggable the amount floor is 1.25, exactly the line.
- **Not done:** per-segment *recalibration* (the mission's "only where there are enough frauds": two types have
  about 30 validation frauds each, which section 5.5's threshold instability suggests is too few; measured
  calibration is in 5.10 instead); the temporal split; the hardened model.

## 9. Recommended next steps

Proposals; none is implemented beyond the bug fixes.

1. **Audit the deployed decision.** Report the legitimate held rate (review or block) per group next to the raw-rule
   FPR, with the OOD-forced share. Owner: `fairness.py` (needs `predict.score`), report text.
2. **Fix the OOD detector's treatment of rare categories** (`ood.py`): fit the isolation forest without the one-hot
   type columns, or choose the cutoff per type. The strict xfail test becomes the regression test.
3. **Replace the flag** (FAIR-05, FAIR-06):
   - compare only groups that can be flagged (or report pairwise ratios against a reference group with exact
     conditional intervals, as in `segments/pairwise.csv`);
   - flag with the conditional binomial test and Holm, and print the false-positive count and the smallest ratio
     the split could detect; say "not assessable" instead of "no disparity" when power is low;
   - drop `destination` (a copy of `type`) and state that `hour_band` is noise in this generator;
   - give `release.py`'s disparity check the same treatment: it compares two point ratios built on about 40 false
     positives (the methodology audit, A01-06, saw it fail for 5 of 5 equivalent retrains; the defense audit,
     A05-15, in 10 of 10 verdicts).
4. **Thresholds report.** Remove `per_segment_cost` or label it "no out-of-sample gain". Define the cap against the
   FPR among flaggable rows (or as a pairwise equalisation), show the frontier (caps at several multiples), and show
   recall by group next to FPR by group so that the price is visible.
5. **README.** Replace "5/5 segments exceed 1.25x; capped thresholds move disparity 4.19 to 2.84 at cost 89 to 124"
   with the population statement in section 7 and the sentence that the segments are transaction categories.
6. **Use fitted edges in `release.py` and `scorecard.py`** (they call `fairness.audit` without `edges`).
7. **More validation frauds** before any per-group operating point is chosen: every instability in 5.5 to 5.7 traces
   to thresholds set by a handful of rows.

## 10. Reproduction

```
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
$PY scripts/sprint/a09-fairness/run_all.py                 # models (46 s), scoring (75 s), analyses (75 s)
$PY scripts/sprint/a09-fairness/gate_and_run.py --message x --no-commit --skip-experiments
                                                           # old-code check, full suite, ruff
$PY scripts/sprint/a09-fairness/record_results.py          # registry records (after committing)
$PY -m pytest -q tests/test_sprint_fairness.py
```

| Step | Script | Output |
|---|---|---|
| seed-42 reproduction check, 4 replicates | `build_models.py` | `reproduction_check.json`, cache |
| score pool, validation draws, shipped splits; type-flip and amount-capped variants | `score_fresh.py` | cache (`scripts/sprint/a09-fairness/_cache/`, not committed, 3 minutes to rebuild) |
| sections 5.1 to 5.4 | `analysis_segments.py` | `segments/*.csv` |
| sections 5.5 to 5.10 | `analysis_policies.py` | `policies/*` |
| module outputs before and after the fixes | `shipped_fixed_outputs.py` | `shipped/fixed_module_outputs.json` |
| headline numbers in one file | `record_results.py --summary-only` | `summary.json` |

Random seeds are fixed (`analysis_segments.RNG`, per-file generators), so a re-run reproduces the tables exactly;
this was checked once (the second run of `analysis_segments.py` changed only the Wilson end points fixed between the
runs). Tests: `tests/test_sprint_fairness.py` (40 pass, 2 strict expected failures).

Full suite at commit c4df1cf (`experiments/results/a09-fairness/gate/full_suite.txt`): 304 passed, 34 expected
failures, **2 failed**. The two failures are FAIR-15: strict expected-failure tests in `tests/test_sprint_defenses.py`
that pass unexpectedly; they fail in exactly the same way with the pre-fix `fairness.py` and `thresholds.py`
(`gate/failures_on_head.txt`), touch neither module, and are in a file this task may not edit. Ruff is clean on
`src`, `tests` and `scripts/sprint/a09-fairness`. The nine registry records were written at c4df1cf from a clean
tree.
