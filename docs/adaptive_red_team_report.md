# Adaptive red team: the deployed fraud decision against a realistic, informed attacker

_Sprint specialist A04 (adversarial ML red team), branch `sprint/a04-redteam`. All results are on the synthetic
PaySim-shaped data from `fraud_detection.synth` (300,000 rows, 0.13% fraud, 58 test frauds). They describe this
generator and this pipeline, not fraud in general (audit AUD-20). Corrected after an independent verification
(section 10): where the verifier measured something, its numbers are given and attributed as "independent
verification"._

## 1. Summary: what matters most

1. **The deployed system does not withstand a realistic, informed attacker.** Using only levers a fraudster has
   (amount, timing, splitting, a fresh mule, the transfer type) and transactions that obey the ledger, a
   white-box attacker gets 98% of the 58 test frauds through the deployed three-way decision with no block and no
   review, and moves **69% [46, 95] of all the fraud money (93% of each fraud's amount on average, the mean
   per-fraud share)**, against 2% with no attack. An independent re-implementation sharing no code with this
   module reproduced it on every fraud (57/58 allowed, 68.9%). Without any query at all, a surrogate trained only on
   attacker-side data moves **about half in one attempt, but how much depends on the surrogate's seed: 29% to 56% of
   the money across six surrogate seeds** (45%, 51%, 55% here; 29%, 54%, 56% on three further seeds run by the
   independent verification). The bracket [31, 78] published for the first three covers resampling the 58 frauds
   only, not the surrogate seed. A black-box attacker who only sees allowed / review / blocked moves 50% [32, 76]
   with 100 transactions per fraud, finding a first allowed plan after a median of 7, **assuming its queries are
   side-effect-free probes** that neither move money nor change the victim's account history (section 7); the
   black-box rows were not re-run by the verifier. The published evasion suite saw none of this: its strongest
   realistic attack moves 5%.
2. **On the deployed stack, splitting does most of the work; fresh mules matter against the hardened model.** The
   feature store counts an account's transactions at strictly earlier hours, so pieces sent in one hour do not see
   each other; the model's mule signal is the destination's history, which a fresh mule does not have. On the
   deployed stack, denying the attacker any splitting cuts the white-box loss share from 69% to 31% (paired -34
   points per fraud [-40, -28]), while denying fresh mules alone cuts it only to 65% (-2.3 points [-3.7, -1.2]); a
   fresh mule appears in 88% of white-box successes because the search's tie-break picks it, not because it is
   needed. Against the hardened stacks the fresh mule is decisive (-44 points against `hard_deployed`, -35 against
   `hard_deployed_cb`). Denying both cuts the deployed loss share to 22% (paired -50 points per fraud [-57, -43]),
   and both lever ablations were reproduced exactly by the independent verification. What holds back a naive
   attacker is mostly one synthetic-data artefact: no training origin ever had more than one earlier transaction
   within 24 hours, so the OOD envelope sends a third transfer from one account to review. What holds back the
   adaptive attacker is mainly the size of the two largest frauds (672k and 612k, 30% of all fraud money; 0% and 25%
   moved), which twelve pieces, the most the grid allows, do not make small enough; frauds below the top size
   quartile lose 95-98%.
3. **The published adversarial-robustness numbers mostly measure impossible attacks.** Every one of the 53 published
   counterfactual flips ("49% hidden under 10%") is a transaction that cannot exist (41 rewrite the recipient's books,
   12 send nothing); with realistic actions 1.9% [0, 5.7] are within 10% and the attacker must give up half the
   money. `split_transaction` was invalid for every fraud (stale history), `consistent_dest` / `combined` for 81%.
   `small_amounts` survives as a recall number (0.231) but moves only 5% of the money.
4. **Adversarial training trades one weakness for another and the release process gives its gains back.** The
   hardened model is better against the attack it trained on (small amounts: -46 points success) and **worse against
   a fresh-mule transfer it never saw: +31 points [+19, +45] for the published `hardened.joblib`** (the file as
   published before its retrain with the corrected attacks, section 4.1; the bracket resamples frauds for that one
   fit; across three further retrain seeds the independent verification measured +33, +38 and +3 points, so the
   direction replicates and the size depends on the retrain). Held out of training,
   `small_amounts` is caught 0.44 instead of 0.74 (means over three retrain seeds; on 58 frauds each proportion
   carries roughly +-13 points of sampling error). Against the adaptive attacker it helps only with the champion's
   review band (-22.6 points per fraud [-31, -15]), at 45% more reviews; refit to the 0.5% budget as the release
   process prescribes, it protects nothing (+3.2 points, worse), and the refit band itself changes from retrain to
   retrain (seven bands in eleven retrains). Hardening on the realistic levers instead halves full-amount evasions
   (24% vs 44%, three seeds), **but this is measured on the same levers it was trained on**, the flaw AUD-14 finds in
   the published hardening; it has not been tested on held-out levers.
5. **The surrounding defenses are bypassable or blind.** The ensemble gate is not in the decision path; as a gate it
   would catch half of a naive attacker's plans and cost a gate-aware one 2 points. An attacker can force 22 reviews
   per owned account per day for free (reproduced independently). The deployed rule already sends 1.17% of test
   traffic to review (the AUD-09 / AUD-26 figure), more than twice the band's 0.5% budget; whether that overflows
   the queue depends on a capacity the repository does not define (this study assumed 1%, which 20 of 31 test days
   exceed). At the time of this study the monitor silently dropped 9 features besides the 6 it excludes by design,
   including the transaction-type mix and short-window velocity (also reported by the data-realism audit, and fixed
   later in the sprint), and did not react to 100 flood transfers or 50 evasions in a 1,000-row window of randomly
   sampled rows (on contiguous 1,000-row windows, which is how `/monitor` sees traffic, it alerted on every clean
   window, so there, too, it could not tell a flood or an evasion from clean traffic; section 4.7).

Bugs fixed here (regression tests fail without each fix): `split_transaction` history, rounding overdraft and
destination books; `partial_drain` / `small_amounts` destination books; the counterfactual amount grid starting at
zero. The fixed `split_transaction` is still approximate for the destination's history: it increments the parent's
history instead of recomputing it from the ledger, so 2-3 of the 58 test frauds per seed still differ from what the
feature store would compute (origin history is exact; docstring and regression test now say so). The counterfactual
fix does not change the published 49.1% (section 4.2). These fixes make the published robustness numbers stale
(section 4.1). One open bug was pinned with a strict xfail: the monitor reference silently dropped binary features;
it has since been fixed in the sprint and the test is an ordinary regression test.

All of this is on synthetic data; section 7 lists what would have to hold on real data for it to transfer.


## 2. Threat model and method

### Who the attacker is

The attacker has taken over a victim's account (available balance B, the `oldbalanceOrg` of the original fraud)
and controls mule accounts. They know the model family and its hyperparameters, the feature engineering, the raw
threshold, the calibrated review band and the cost threshold, the five-member ensemble and the `evasion_risk` rule,
adversarial training, the OOD detector (isolation forest plus per-feature envelope), the review policy, the monitor
and the release gate. They do not know the training data, the private seeds or the analysts' decisions.

### What the attacker can and cannot change

The unit of attack is a **plan** (`adaptive_attack.Plan`): how much of the original amount to move in total, in how
many pieces, how far apart (same hour, 1 h, 6 h, 25 h), when to start (now or 12 h later), to which destination (the
original mule, one fresh mule, a fresh mule per piece) and as which type (the original or the other of TRANSFER /
CASH_OUT). `realize()` turns a plan into the transactions the bank would record, and `check()` verifies them. The
check is only partly independent: its ledger-identity, origin-chain and destination-book rules are separate code
from `realize()`, but its history rule calls the same `Ledger.history` that `with_history` uses, so a bug in
`Ledger.history` would not be caught by `check()` (the unit tests and the independent verification test
`Ledger.history` against `sequence.add_account_history` instead). These are the rules (REALISTIC capability):

| Field | Who sets it | Rule enforced |
|---|---|---|
| amount | attacker | 0 < amount <= available balance (no overdraft) |
| newbalanceOrig | bank | = oldbalanceOrg - amount, to the cent |
| oldbalanceOrg of piece i | bank | = newbalanceOrig of piece i-1 (the chain); piece 0 starts at B |
| step | attacker | from the original step to at most 96 h later; never earlier |
| nameDest | attacker, among controlled accounts | the original mule or an attacker-created fresh mule |
| oldbalanceDest / newbalanceDest | **bank** | the original transaction's booking rule is replayed per destination: a destination whose balance did not move ("frozen", 47 of 58 test frauds) still does not move; one booked consistently (11 of 58) is booked old + amount and accumulates over pieces; a fresh mule starts at 0 |
| type | attacker | TRANSFER or CASH_OUT |
| history features | **feature store** | recomputed from the full ledger (train + val + test, as `data.py` builds them) with the original fraud removed and the plan's own strictly earlier pieces added |

The ledger implementation (`adaptive_attack.Ledger`) reproduces the stored history columns of all 45,000 test rows
exactly (0 mismatched rows in each of the six columns: `$PY scripts/sprint/a04-redteam/check_stack_and_ledger.py`,
`check_stack_and_ledger.json`, run at the corrected head), and on modified ledgers it equals re-running `sequence.add_account_history` on the modified file
(`tests/test_sprint_redteam.py::test_ledger_history_equals_recomputing_the_modified_ledger`). Two further tiers
exist only for comparison: EXTENDED adds payments to a colluding merchant; UNRESTRICTED lets the attacker write the
destination's books (the legacy `consistent_dest`, audit AUD-15). **An invalid transaction counts as a failure,
never as a success** (`attempt_outcome` records it as blocked; `test_invalid_plans_count_as_failures_even_if_the_model_allows_them`).

The booking rule is the most consequential modelling choice. Inheriting the original transaction's rule is the
conservative reading for the defender: if a fresh mule were an ordinary account at the same bank, the bank would book
it consistently, which removes the "money disappeared" signal and is what the UNRESTRICTED tier measures.

### What the attacker attacks

Success means every transaction of the plan is **allowed**: neither blocked nor sent to review. Evading the block
means no transaction is blocked (some may go to review). Targets:

| Target | Decision rule |
|---|---|
| model | champion HGB alone, block at its tuned raw threshold 0.6053 (what the published recall measures) |
| deployed | `predict.score`: isotonic calibration, review band [0.0091, 0.9), block at >= 0.9, OOD forces review (equal to `predict.score` on all 45,000 test rows: 0 decision mismatches, raw-score difference 0.0, `check_stack_and_ledger.py`; the original claim had no committed check, the unit test uses a 4,000-row toy world) |
| deployed_noood | the same without the OOD override (to isolate it) |
| deployed_ens | deployed plus review when the 5-member ensemble std >= 0.05 (the API's `evasion_risk` "elevated"; the API itself only reports it) |
| hard_model | `models/hardened.joblib` alone at its own threshold 0.6776 |
| hard_deployed | the hardened model as the release process would deploy it after a promotion: calibrator and band refit on validation (band [0.0909, 0.9)), the champion's OOD detector carried over |
| hard_deployed_cb | the same with the champion's band [0.0091, 0.9) (like-for-like) |

### Threat levels

| Level | What the attacker has | Target queries |
|---|---|---|
| L0 scripted | one fixed playbook per run: realistic versions of the five legacy attacks and six new scripts (fresh mule, same-hour burst, small same-hour burst, slow split, type switch, partial drain to a fresh mule); 5 seeds of each script's random parameters (the fresh-mule script has none, so its five seeds are identical runs) | 1 attempt |
| L1 defense-aware | 10 random scripted variants per fraud, scored on the attacker's surrogate stack; the best one is attempted | 1 attempt |
| L2 black-box | real feedback from the target, per fraud budgets of 10 / 100 / 1,000 transactions; queries are treated as side-effect-free probes of an unchanged victim account (no money moves, no history is added); **score access** (raw score and OOD flag, as the API returns) or **decision only** (allowed / review / blocked); first-improvement local search over the plan grid from the original transaction; 3 search seeds. Also surrogate-ranked queries with decision feedback | budget |
| L3 surrogate transfer | the best plan on the surrogate stack over the whole grid, attempted once | 1 attempt |
| L4 white-box | the best plan on the real stack over the whole grid: an upper bound within the grid | unlimited |

The grid has 1,272 plans per fraud (total moved 10 / 25 / 50 / 75 / 90 / 100% of the original amount; 1, 2, 3, 5, 8
or 12 pieces; the spacings above; spans of at most 96 h), 6,888 transactions per fraud, 399,504 in all. Because the
grid is discrete, L4 is a lower bound on the true white-box optimum.

The **surrogate** (`build_surrogates.py`) is trained only on attacker-side data: a disjoint synthetic draw
(`synth.generate(seed=1001/1002/1003)`), processed like the published pipeline, with the published model class and
hyperparameters, its own threshold and isotonic calibrator fitted on its own validation split, the published review
band, its own isolation forest and envelope, and a hardened copy made with the published `adversarial.harden`.
Giving the attacker the generator itself is generous on distribution knowledge and stingy on model access; on its own
validation split the surrogate reaches PR-AUC 0.86-0.89 (the champion: 0.886 on the defender's validation).

### Metrics and uncertainty

Per (threat level, target): success (the plan used is allowed), success moving at least half and the full original
amount, evade-block, money per success (share of the original amount), the **loss share** (total money moved by
successful attacks over the total original fraud amount: the money-weighted outcome) and queries. Intervals are 95%
bootstrap intervals over the 58 frauds (2,000 resamples), with per-fraud outcomes averaged over seeds first; single
proportions use Wilson intervals. These intervals cover resampling the frauds only: they do not include the
variance from retraining a model or redrawing a surrogate with another seed, which the independent verification
found to be large for the surrogate transfer (29-56% loss share over six seeds) and for the hardened model's
fresh-mule weakness (+3 to +38 points over retrain seeds). Comparisons between targets are paired by fraud. Nothing
is selected on test: the defender's thresholds and bands are the validation-chosen ones; the attacker's choices use
only the surrogate or the query feedback.

## 3. Findings

`$PY` is the sprint wrapper; scripts are in `scripts/sprint/a04-redteam/`, results in
`experiments/results/a04-redteam/`, registry records in `experiments/registry/a04-redteam/`. All on synthetic data.

| ID | Severity | Finding | Evidence | Reproduction | Status | Independent verification |
|---|---|---|---|---|---|---|
| RT-01 | CRITICAL | A realistic adaptive attacker defeats the deployed decision | White-box: 98% [95, 100] of test frauds get an allowed plan, 69% [46, 95] of fraud money moved (mean per-fraud share 93%) vs 2% unattacked; surrogate transfer, zero queries: 45% / 51% / 55% for surrogate seeds 1001-1003 (50% [31, 78] averaged, the bracket resampling frauds only), 29% / 56% / 54% on three further seeds run by the verifier; decision-only black-box, 100 transactions: 50% [32, 76], first success after median 7, if queries are side-effect-free probes; best realistic legacy attack 5% (`e3_adaptive.json`) | `$PY e3_adaptive.py` | open | confirmed (independent implementation, 57/58 allowed, 68.9%, per-fraud agreement 100%); transfer size depends on the surrogate seed; black-box rows not re-run |
| RT-02 | HIGH | Same-hour bursts are invisible to the velocity features and the OOD velocity envelope | history counts strictly earlier steps (`sequence.add_history`, `searchsorted(side="left")`, `sequence.py:52` at the current head) with hourly steps; denying same-hour splits costs the white-box 9.3 pts per fraud [5.9, 13.4]; `burst_split` script alone moves 18% (`e6_mechanisms.json`, `test_same_hour_pieces_do_not_count_each_other`) | `$PY e6_mechanisms.py` | open (proposal 2) | confirmed (exact match) |
| RT-03 | MEDIUM on the deployed stack (was HIGH); HIGH against the hardened stacks | A fresh mule removes the model's mule signal (extends AUD-15, AUD-08); on the deployed stack it is a minor lever next to splitting | single fresh-mule transfer: raw-threshold evasion 9% -> 24%, blocks 21% -> 0% but 91% still reviewed; removing the fresh mule costs the white-box attacker only 2.3 pts per fraud [1.2, 3.7] on the deployed stack (loss 69% -> 65%), against 34 pts for removing splitting, but 44 pts against `hard_deployed` and 35 against `hard_deployed_cb`; it appears in 88% of white-box successes because the search's tie-break picks it, not because it is needed (`e6_mechanisms.json`) | `$PY e6_mechanisms.py` | open (proposal 3) | partially confirmed: numbers reproduce; "decisive" holds for the hardened stacks only |
| RT-04 | HIGH | Adversarial training trades one weakness for another (counterexample for AUD-14) | fresh-mule script success, `hardened.joblib` as published before its retrain with the corrected attacks in 1cfc926 (threshold 0.6776; not re-measured on the retrained file) vs champion at their thresholds: +31 pts [+19, +45] (paired bootstrap over frauds for this one fit; the script is deterministic, so its five seeds add nothing); verifier's retrain seeds 11-13 without / with augmentation: +33, +38, +3 pts; partial drain to a fresh mule +19 [+9, +30]; small_amounts -46 [-60, -32] (`e3_per_fraud.csv`); held out of training, small_amounts recall 0.441 (range 0.420-0.460 over 3 retrain seeds, not a confidence interval) vs 0.743 trained on (`e4_hardening_seed*.json`) | `$PY e3_adaptive.py`; `$PY e4_hardening.py --seed S` | open | confirmed on direction; size depends on the retrain seed; E4 retrains not re-run |
| RT-05 | MEDIUM | The release process gives the hardening's protection back | refit to the 0.5% budget the auto-allow edge moves 0.0091 -> 0.0909 (champion edge would put 0.9% of validation in the band): white-box +3.2 pts per fraud [+1.8, +4.7] vs champion; with the champion edge -22.6 [-31.0, -14.6] at review 1.89% vs 1.30%; the refit band varies across retrains (7 bands in 11 hardening retrains, E4); `choose_band` also breaks equal-cost ties toward the most permissive edge (`selective_table` sorts by cost then review rate and `choose_band` takes the first row, `calibration.py:71-76` at the current head), harmless here | `$PY e7_tiers.py` | open (proposal 4) | confirmed (band and paired differences exact); review shares and band count traced to JSON, not re-run |
| RT-06 | HIGH | The published counterfactual fragility rests entirely on impossible transactions (extends AUD-15, AUD-13) | 0 of 53 published flips can exist: 41 rewrite the destination's books (the `newbalanceDest` action), 12 send an amount of zero (`counterfactual.py:56` at 8eb1d49); the amount action also re-books a frozen destination as old + amount (`counterfactual.py:77` at 8eb1d49), deciding 1 full-stack flip; realistic fragile share 1.9% [0, 5.7] vs 49%, amount kept median 46% (`e2_counterfactual.json`). The grid fix does not change the published figure: after it the default search is still 49.1% fragile (42 destination-book edits, 11 non-zero amount edits; independent verification) | `$PY e1_realism.py` | zero-amount grid **fixed** (`test_counterfactual_amount_grid_never_sends_nothing`); realistic mode added; `fraud-counterfactual` now also runs and leads with the realistic search (sprint commit 7dc185f), but `reports/counterfactual.md` has not been regenerated | confirmed |
| RT-07 | MEDIUM | Legacy attack bugs flattered the attacker | `split_transaction` invalid for 100% of frauds (pieces carried the parent's history; one-cent overdrafts; destination books), `partial_drain` / `small_amounts` 19% / 14% (`adversarial.py:27-68` at 8eb1d49); with correct history the deployed stack catches 97.6% of splits, not 70.7% | `$PY e1_realism.py` | **fixed** for overdraft, destination books and origin history (`test_split_pieces_count_earlier_pieces_and_never_overdraw`, which now also checks the origin history against the ledger, `test_amount_attacks_keep_the_banks_destination_booking`); `split_transaction`'s destination history is still approximate (2-3 of 58 frauds per seed fail the exact-history check; documented in its docstring) | confirmed; the residual history mismatch is reproduced here (destination columns only) |
| RT-08 | MEDIUM | "small_amounts cuts recall to 22%" overstates harm | realistic recall 0.231 [0.19, 0.26 over seeds] but 20% of the amount per success, 5% of money moved; the same attacker splitting in one hour moves 30% | `$PY e1_realism.py` | open | confirmed (seed 42) |
| RT-09 | MEDIUM | The OOD detector stops naive attackers through one synthetic artefact, not adaptive ones | OOD-unaware attacker 97% -> 39% of money; OOD-aware 69%; of the stopped plans' pieces 64% are flagged by the `orig_prior_txns_24h` envelope (<= 1.05: no training origin had more than one earlier transaction within 24 h) and 9% by the isolation forest | `$PY e6_mechanisms.py` | open | confirmed (envelope checked directly); 64% / 9% shares not re-run |
| RT-10 | MEDIUM | Review flooding is free; whether the queue overflows depends on a capacity nobody has defined | deployed review share 1.17% test / 1.30% val (the test figure is AUD-09 / AUD-26's); an owned account sending one transfer an hour forces 22 reviews a day, none blocked; the "1% capacity" is a constant chosen in `e5_flood_monitor.py` (`CAPACITY = 0.01`), not a system parameter: against it 20/31 test and 26/31 validation days are over; the band's own budget is 0.5% (`calibration.py --review-budget`), which the deployed share exceeds on every test day (31/31 above 0.5%, verifier); `replay.py` sets capacity at 1.5x the pre-shift mean daily review volume, under which baseline traffic does not overflow by construction and about 57 extra reviews a day would (3 flooding accounts, computed from the numbers here); overflow handling undefined (`e5_flood_monitor.json`) | `$PY e5_flood_monitor.py` | open (proposal 6) | partially confirmed: flood reproduced (2 allowed, 22 reviewed, none blocked); capacity is an assumption |
| RT-11 | MEDIUM | The monitor silently dropped every binary feature and short-window origin velocity (overlaps the data-realism audit, which STATUS.md credits with the same finding; not unique to this study) | `monitor.build_reference` kept features with >= 3 distinct decile edges (`monitor.py:42-44` at 6f17a9d): 9 dropped (type one-hots, `destIsNew`, `destIsMerchant`, `origEmptiedOut`, `orig_prior_txns_24h`); flood and evasions leave verdicts at the null rate | `$PY -m pytest tests/test_sprint_redteam.py -k monitor` | **fixed later in the sprint** (A07, merged in ee10b7c; the strict xfail became an ordinary test in 3ae01ff); the window-verdict table in 4.7 describes the monitor before that fix | confirmed (code read; window verdicts not re-run) |
| RT-12 | LOW | The ensemble-disagreement flag is not a defense (refines AUD-11) | not in the decision rule (the API only reports it as `evasion_risk`, `api.py:295` at the current head); as a gate it would review 29 of 58 plans of a white-box attacker who ignores it, but a gate-aware attacker loses 1.7 pts [0.9, 2.8]; transfer success 62/52/72% -> 53/43/66%; costs +0.15 pts review | `$PY e7_tiers.py` | open. Orchestrator's note, 26 December: measured with `models/ensemble.joblib` as trained before the merge of `sprint/orch-oob-fix` (`84e6050`), which now early-stops each bootstrap member on its out-of-bag rows; `adaptive_attack.build_surrogate` (`adaptive_attack.py:627`) calls `uncertainty.train_ensemble` too, but only for a surrogate with ensemble members, and this study's surrogates have none; not re-measured (section 4.6) | not checked (traced to `e3_adaptive.json` / `e7_tiers.json`) |
| RT-13 | LOW | Lowering the review band's edge does not stop the adaptive attacker | edge 0.0091 -> 0.0025: band review share on validation 0.33% -> 1.44%, white-box loss 68.9% -> 68.2%, full-amount 55% -> 36% | `$PY e3_adaptive.py` | open | not checked (traced to `e3_adaptive.json`) |
| RT-14 | LOW | The release gate's robustness check measures an impossible attack | `release.py:68` uses `combined`, 81% of whose rows need the attacker to write the destination's books; adaptive attacks are not checked | code + E1 | open (proposal 1) | confirmed (47 of 58 frozen-book frauds) |
| RT-15 | INFO | The AUD-15 capability distorts conclusions in both directions | white-box with attacker-set books: +1.7 / +4.6 pts against the champion model / stack, +34.4 [25.3, 43.6] against the hardened stack; a colluding merchant gets 93% of frauds through in full | `$PY e7_tiers.py` | n/a | not checked (traced to `e7_tiers.json`, reduced 240-plan grid) |

Prior findings this work touches: AUD-14 (confirmed, with a counterexample and seeds), AUD-15 (confirmed, extended to
the amount action and the zero-amount grid, quantified), AUD-13 (the realistic stack adds nothing a single amount cut
does not beat), AUD-11 (refined: disagreement does carry signal against an attacker who optimised on one model, but
not against one who plans for it), AUD-09 / AUD-26 (confirmed from the attacker's side), AUD-25 (not re-run: under
request-only history the fresh-mule lever is free).

## 4. Experiments

### 4.1 E1: the five legacy attacks, checked and made realistic

`scripts/sprint/a04-redteam/e1_realism.py`; `experiments/results/a04-redteam/e1_realism.json`. Seed 42 with one
generator shared across the attacks reproduces `reports/robustness.md` exactly (0.862 / 0.776 / 0.224 / 0.603 /
0.552 baseline, 0.862 / 0.759 / 0.776 / 0.862 / 0.655 hardened); the columns below average five further seeds
(0-4) of each attack's random parameters. "Caught" is the share of the 58 test frauds not auto-allowed by the
model alone at its tuned threshold, which is what the published "recall under attack" measures. "Realistic" is the
attack after this branch's fixes, with the destination booked by the bank's rule and history recomputed exactly
from the ledger (`repair_legacy`).

| Attack | Invalid as published | Why invalid | Model caught, published | Model caught, realistic [range over 5 seeds] | Deployed, realistic: blocked / review / allowed | Money per success (deployed) | Loss share (deployed / model) |
|---|---|---|---|---|---|---|---|
| partial_drain | 19% | destination books (the 11 consistently booked frauds) | 0.834 | 0.886 [0.862, 0.914] | 0.245 / 0.697 / 0.059 | 95% | 1.0% / 3.7% |
| consistent_dest | 81% | the attacker writes the destination's books (AUD-15) | 0.776 | 0.914 (a no-op once the bank books) | 0.207 / 0.741 / 0.052 | 100% | 2.1% / 2.2% |
| small_amounts | 14% | destination books | 0.228 | **0.231 [0.190, 0.259]** | 0.062 / 0.231 / **0.707** | **20%** | 5.3% / 5.7% |
| split_transaction | **100%** | every piece carries its parent's history (47); destination books (11); one-cent overdrafts from rounding each piece up (1-2 per seed in four of the other five seeds) | 0.586 | **0.714 [0.690, 0.724]** | 0.007 / **0.969** / 0.024 | 100% | 0.2% / 33.7% |
| combined | 81% | destination books | 0.617 | 0.886 (= partial_drain) | 0.245 / 0.697 / 0.059 | 95% | 1.0% / 3.7% |
| (clean) | 0% | | 0.914 | 0.914 | 0.207 / 0.741 / 0.052 | 100% | 2.1% / 2.2% |

Hardened model (`hardened.joblib`) caught under small_amounts: 0.776 published, **0.690 [0.655, 0.707]** realistic.
The fixed `split_transaction` updates each piece's history incrementally from its parent's and so still misses other
customers' transfers to the same mule inside the split's hours: 2-3 of 58 frauds per seed fail the exact-history
check, all on the destination's columns (`dest_prior_txns`, `dest_prior_amount`, `dest_prior_txns_24h`; the
origin's are exact; measured here on seeds 0-4). It is therefore not fully ledger-consistent, and its docstring now
says so; the realistic column recomputes those histories exactly.

**The published robustness numbers are stale relative to the fixed attack code.** With this branch's
`adversarial.py` at seed 42 and the published models, the independent verification measured champion
`partial_drain` 0.914 (published 0.862) and `split_transaction` 0.741 (0.603), hardened `small_amounts` 0.707
(0.776) and `split_transaction` 0.845 (0.862). `harden()` would also train a different `hardened.joblib`, so
`reports/robustness.md`, `models/robustness.json`, the release-gate comparison and the README's "recovers 78%" and
"hardened PR-AUC 0.8345" describe the pre-fix attacks until they are regenerated (not done here: those files belong
to the orchestrator). (Orchestrator's note, 26 December: regenerated in 1cfc926 with the corrected attacks. The
champion's recalls are the ones measured above (`partial_drain` 0.914, `split_transaction` 0.741), and
`hardened.joblib` was retrained: threshold 0.8613 instead of 0.6776, test PR-AUC 0.8501 instead of 0.8345
(`reports/robustness.md`, `reports/release.md`). Every `hardened.joblib` figure in this report (E1, E3, E6, E7; E4
trains its own models) is for the file as published before that retrain and was not re-measured.)

What this shows (synthetic data):

- `small_amounts` survives realism as a recall number: the model still misses 77% of small-amount frauds. But each
  success moves only a fifth of the original amount, so the money that gets through is about 5% of the total
  either way. "Recall 91% -> 22%" is true and is not a measure of harm: the attacker has given up most of the theft.
  *Statistically convincing* (5 seeds, 58 frauds, narrow seed range).
- `split_transaction` was flattering to the attacker: with each piece's history correct, the model catches 0.714
  instead of 0.586, and the deployed stack lets only 2.4% through, because a third piece from the same account
  within 24 h leaves the OOD envelope (`orig_prior_txns_24h` <= 1.05 on this data) and goes to review. *Convincing.*
- `consistent_dest` and `combined` measure a capability the attacker does not have; 81% of their rows are impossible.
- Against the deployed three-way rule every realistic legacy attack except `small_amounts` mostly lands in review,
  not in auto-allow; the review band, not the model's block, is what stops them. This is AUD-09's point (the
  deployed rule relies on humans) seen from the attacker's side.

### 4.2 E2: the counterfactual "49% hidden under 10% change" with realistic actions only

`counterfactual.search` on the 53 test frauds the model detects, published actions versus `realistic=True`
(`e2_counterfactual.json`). For each published flip the edited transaction was put through `check()`.

| Search | Target | Flipped | Fragile (<= 10%) [95% CI] | Median distance | Published flips that could exist | Amount kept by the attacker (median) |
|---|---|---|---|---|---|---|
| published | model | 100% | 49.1% [35.8, 62.3] | 0.103 | **0 of 53** (41 rewrite the destination's books, 12 send an amount of zero) | 100% |
| published | full stack | 96.2% | 34.0% [20.8, 47.2] | 0.999 | 3 of 51 (26 destination books, 21 zero amounts, 1 overdraft) | 100% |
| realistic | model | 100% | **1.9% [0, 5.7]** | 0.542 | all | **46%** |
| realistic | full stack | 96.2% | **1.9% [0, 5.7]** | 0.542 | all | **46%** |
| published | hardened model (49 rows) | 100% | 44.9% | 0.291 | not checked | |
| realistic | hardened model (49 rows) | 57.1% | 0% | 0.917 | all | |

The amount-grid fix on this branch does not change the published headline. Re-run on the fixed default search by
the independent verification: still 49.1% fragile (26 of 53), now 42 destination-book edits and 11 non-zero amount
edits instead of 41 and 12 zero amounts; full stack 50 flips instead of 51, fragile share unchanged. The fix removes
the zero-amount edits; the destination-book action (AUD-15) still produces the 49%. Only the realistic search gives
a figure an attacker could reach. `fraud-counterfactual` now also runs the realistic search and leads with it (sprint
commit 7dc185f), but `reports/counterfactual.md` in the repository has not been regenerated and still states 49%.

- The headline fragility is entirely an artefact of impossible edits. No published flip is both within 10% and a
  transaction that could exist (`fragile_and_valid_share` 0.0). Most flips rewrite the recipient's books (the
  `newbalanceDest` action, AUD-15). The amount action is broken twice over: its grid starts at zero (12 of 53 model
  flips and 21 of 51 full-stack flips "send nothing", which is also what AUD-13's "half the full-stack flips zero a
  field" was), and it re-books a frozen customer destination as old + amount, granting the AUD-15 capability even
  when `newbalanceDest` is not the edited field
  (`test_published_counterfactual_amount_edit_rebooks_a_frozen_destination`); here that decides one flip.
- With realistic actions the model is not fragile in the sense claimed: to flip a detected fraud the attacker has to
  cut the amount to a median 46% of the original (distance 0.54). One of 53 flips within 10%. *Convincing* on the
  direction; the point estimate rests on 53 rows.
- The realistic full stack and the realistic model give the same picture, so AUD-13's "ten times further" does not
  survive either: once the attacker is realistic, the stack adds nothing a single amount cut does not already beat.
- Adversarial training helps here: the realistic search flips only 57% of the frauds the hardened model detects.
  This is one transaction, one mule and no splitting; E3 and E4 give the attacker the other levers.

### 4.3 E3: threat levels against each target, realistic capabilities only

`scripts/sprint/a04-redteam/e3_adaptive.py` (337 s); `e3_adaptive.json` (129 cells), `e3_per_fraud.csv` (every
attempt). 58 test frauds; 5 seeds for scripted parameters, 3 surrogate seeds (attacker data drawn with seeds
1001-1003), 3 search seeds for black-box. **Loss share** is the money moved by successful attacks over the total
original fraud amount; in brackets, the share of frauds whose *full* amount gets through.

| Threat level | model | deployed | hard_model | hard_deployed (refit band) | hard_deployed_cb (champion band) |
|---|---|---|---|---|---|
| baseline (no attack) | 2% (9%) | 2% (5%) | 2% (14%) | 2% (14%) | 0% (5%) |
| L0 scripted: small_amounts | 6% (6%) | 5% (3%) | 2% (10%) | 2% (10%) | 1% (4%) |
| L0 scripted: fresh_mule | 2% (24%) | 1% (9%) | 32% (55%) | 12% (50%) | 0% (9%) |
| L0 scripted: burst_split (3-8 pieces, same hour, fresh mule each) | 56% (51%) | 18% (33%) | 33% (53%) | 16% (51%) | 5% (19%) |
| L0 scripted: small_burst (everyday-sized pieces, same hour) | 41% (39%) | 30% (18%) | 36% (50%) | 32% (50%) | 13% (12%) |
| L0 scripted: slow_split (3 pieces 25 h apart) | 24% (34%) | 3% (22%) | 2% (26%) | 2% (26%) | 1% (17%) |
| L1 defense-aware: best of 10 scripted on the surrogate | 62% (41%) | 34% (24%) | 37% (57%) | 31% (55%) | 14% (15%) |
| L2 black-box, decision only, 10 transactions | 55% (21%) | 21% (17%) | 19% (25%) | 10% (24%) | 3% (8%) |
| L2 black-box, decision only, 100 | 86% (43%) | 50% (30%) | 45% (48%) | 35% (44%) | 15% (16%) |
| L2 black-box, decision only, 1,000 | 97% (85%) | 68% (44%) | 79% (84%) | 64% (84%) | 34% (40%) |
| L2 black-box, score access, 10 | 42% (25%) | 21% (14%) | 17% (30%) | 11% (26%) | 3% (9%) |
| L2 black-box, score access, 100 | 84% (43%) | 45% (25%) | 55% (55%) | 33% (46%) | 19% (16%) |
| L2 black-box, score access, 1,000 | 97% (79%) | 68% (41%) | 84% (89%) | 66% (83%) | 35% (37%) |
| L2 surrogate-ranked queries, decision only, 10 | 82% (60%) | 53% (36%) | 57% (81%) | 43% (75%) | 23% (25%) |
| L2 surrogate-ranked queries, decision only, 100 | 95% (72%) | 67% (39%) | 67% (88%) | 52% (82%) | 34% (29%) |
| L3 surrogate transfer (one attempt) | 71% (58%) | 50% (30%) | 44% (70%) | 31% (67%) | 23% (17%) |
| L4 white-box (grid optimum) | 98% (95%) | 69% (55%) | 88% (95%) | 69% (90%) | 38% (41%) |

The deployed stack in detail (intervals: bootstrap over the 58 frauds, seeds averaged per fraud first; they do not
include surrogate-seed or search-seed variance):

| Threat level | Success [95% CI] | Evade block | Moves >= 50% | Full amount [95% CI] | Money per success | Loss share [95% CI] | Transactions sent (median to first success) |
|---|---|---|---|---|---|---|---|
| baseline (no attack) | 5% [0, 12] | 79% | 5% | 5% [0, 12] | 100% | 2% [0, 8] | |
| L0 small_amounts | 71% [60, 81] | 94% | 5% | 3% [0, 7] | 20% | 5% [3, 9] | |
| L0 small_burst | 37% [27, 47] | 100% | 30% | 18% [11, 27] | 80% | 30% [18, 46] | |
| L1 defense-aware | 63% [53, 72] | 100% | 37% | 24% [14, 34] | 64% | 34% [20, 55] | |
| L2 decision, 10 | 78% [70, 84] | 99% | 37% | 17% [10, 25] | 48% | 21% [11, 37] | 10 (3) |
| L2 decision, 100 | 96% [91, 99] | 100% | 86% | 30% [20, 41] | 78% | 50% [32, 76] | 100 (7) |
| L2 decision, 1,000 | 98% [95, 100] | 100% | 97% | 44% [33, 57] | 93% | 68% [45, 95] | 1,000 (9) |
| L2 score, 100 | 98% [94, 100] | 100% | 79% | 25% [16, 34] | 72% | 45% [29, 73] | 100 (6) |
| L2 surrogate-ranked, 10 | 89% [82, 94] | 100% | 84% | 36% [24, 48] | 85% | 53% [33, 81] | 7 (8) |
| L3 surrogate transfer (surrogate seeds 1001-1003; six seeds give 29-56%) | 62% [53, 72] | 100% | 62% | 30% [20, 41] | 95% | 50% [31, 78] | 1 attempt |
| L4 white-box | 98% [95, 100] | 100% | 97% | 55% [41, 69] | 94% | 69% [46, 95] | |

Reading the tables (synthetic data throughout):

- **Every adaptive level beats every legacy attack.** The strongest realistic legacy attack moves 5% of the money
  through the deployed stack; an attacker with no access at all beyond a surrogate trained on their own data moves
  50% [31, 78] in one attempt averaged over surrogate seeds 1001-1003 (45%, 51%, 55% each), and a decision-only
  black-box attacker with 100 transactions per fraud moves 50% [32, 76], finding a first allowed plan after a median
  of 7 transactions. *Statistically convincing* that the adaptive attacker does far better than the published
  attacks (the intervals do not overlap the 2-5% of the scripted legacy attacks, and the lowest surrogate seed
  below still moves 29%); the exact loss shares are *directionally suggestive* (wide intervals: the loss share is
  dominated by a few large frauds).
- **The surrogate-transfer figure depends on the surrogate's seed more than its bracket suggests.** The bracket
  [31, 78] resamples the 58 frauds after averaging the three surrogates; it does not include surrogate-seed
  variance. The independent verification built three more surrogates with the same recipe (seeds 2001-2003) and
  measured loss shares of 29%, 56% and 54% (success 29%, 72%, 64%). Over all six seeds the zero-query loss share
  ranges 29-56% (mean 48%): "about half" holds on five of six seeds, and a defender should not read 50% as a
  stable property of the system.
- **The black-box rows assume free probing.** `query_search` treats each query as a probe of an unchanged victim
  account: a query neither moves money nor adds to the account's history. That fits an attacker who can test plans
  from accounts of their own or a sandbox; an attacker who must probe with the victim's account burns its history
  (and, after a review, likely the account) and is closer to the one-attempt L3 row. The black-box rows were not
  re-run by the independent verification.
- "Success" at any amount is close to 100% for every strong attacker against every target, because a transfer of
  10% of the theft almost always passes. That is why the tables lead with money.
- **The surrogate transfers well**: on all 73,776 candidate plans, the surrogate's decision agrees with the deployed
  stack's on 91-96% (hardened: 85-90%). With this local search, score access is not consistently more useful than
  decision access (deployed, 100 transactions: 45% vs 50%; hardened model: 55% vs 45%); the decision (allowed /
  review / blocked) already tells the attacker most of what matters. A stronger score-based optimiser might do
  better; this is not a bound.
- **No defense in the stack stops the white-box attacker** (full lever set, 98% success, 69% of the money). The OOD
  detector and the review band hold back about 30% of the money that would otherwise get through (model alone: 98%).

### 4.4 E3/E6: which defense stops which attack

Paired white-box comparisons over the same 58 frauds (`white_box_paired` in `e3_adaptive.json`). Two weightings
are shown because they differ: the **money-weighted loss share** (all money moved over all fraud money) and the
**per-fraud stolen share** (the share of each fraud's amount that gets through, averaged over frauds, unweighted).
The paired difference is on the per-fraud share, with a bootstrap interval over frauds.

| Defense (white-box attacker) | Without it: money-weighted / per fraud | With it | Paired difference, per fraud | What it does |
|---|---|---|---|---|
| Review band + OOD (deployed vs model alone) | 98% / 99% | 69% / 93% | -6.6 pts [-11.3, -3.1] | holds back part of the largest frauds; frauds still lose 93% of their amount on average (mean per-fraud share) |
| OOD override (deployed vs deployed_noood) | 97% / 98% | 69% / 93% | -4.9 pts [-9.7, -1.6] | an attacker who ignores it moves 39% [22, 69] (money-weighted); one who plans for it 69% |
| Ensemble gate, std >= 0.05 -> review (not in the deployed rule today) | 69% / 93% | 68% / 91% | -1.7 pts [-2.8, -0.9] | catches 29 of the 58 plans a gate-unaware white-box attacker picks; a gate-aware attacker loses little money, but full-amount evasions fall 55% -> 38% |
| Adversarial training, band refit as the release process requires | 69% / 93% | 69% / 96% | +3.2 pts [+1.8, +4.7] (worse) | the refit band auto-allows below calibrated 0.0909 instead of 0.0091 |
| Adversarial training, champion band kept | 69% / 93% | 38% / 70% | **-22.6 pts [-31.0, -14.6]** | real protection, at a higher review load (section 4.6) |
| Adversarial training, model alone | 98% / 99% | 88% / 98% | -1.1 pts [-3.9, +0.5] | none detectable at the raw threshold |

What the attacker needs (white-box with one lever removed, deployed stack, `e6_mechanisms.json`):

| Levers allowed | Loss share | Full amount | Paired vs all levers |
|---|---|---|---|
| all realistic levers | 69% | 55% | |
| no same-hour split | 48% | 38% | -9.3 pts [-13.4, -5.9] |
| no fresh mule | 65% | 36% | -2.3 pts [-3.7, -1.2] |
| no split at all (one transaction, fresh mule allowed) | 31% | 16% | -34.0 pts [-39.9, -27.9] |
| one transaction to the original mule (amount, timing, type only) | 22% | 5% | -50.2 pts [-56.9, -43.4] |

On the deployed stack, splitting is the dominant lever: without any split the attacker keeps 31% instead of 69%
(-34 points per fraud), and without same-hour splits 48%. Removing the fresh mule costs only 2.3 points per fraud
[1.2, 3.7] (69% -> 65%, although full-amount evasions fall 55% -> 36%). Fresh mules appear in 88% of the
white-box successes on this stack because the search's tie-break prefers them among equally good plans, not
because they are needed. Against the hardened stacks the fresh mule is the lever that matters most (removing it
costs the attacker 44 points against `hard_deployed` and 35 against `hard_deployed_cb`). All of these ablations
were reproduced exactly by the independent verification from its own rebuild of the plan table.

Mechanisms, checked directly:

- **Same-hour bursts are invisible to the velocity features.** The feature store counts an account's transactions
  at strictly earlier steps (`sequence.add_history`, hourly steps), so pieces sent in the same hour do not count
  each other (`test_same_hour_pieces_do_not_count_each_other`). Spaced pieces do count, and on this data a third
  transfer from one account within 24 h leaves the OOD envelope (`orig_prior_txns_24h` <= 1.05, because no training
  origin ever had two earlier transactions within 24 hours) and is sent to review. Of the plans an OOD-unaware
  attacker would use, the OOD detector stops 21 of 58; of all the pieces of those 21 plans, 72% are flagged, 64% by
  that envelope and 9% by the isolation forest (large pieces, median 122,432). The detector's protection is mostly
  this one envelope.
- **The model's mule signal is the destination's history.** For a single unchanged transfer, sending it to a fresh
  mule instead of the original takes the model's raw score below its threshold for 24% of frauds instead of 9%, and
  removes every block (blocked 21% -> 0%), but the deployed stack still reviews 91% of them: a fresh mule on its own
  turns blocks into reviews; combined with splitting it turns reviews into allows. On the deployed stack splitting
  alone already does most of that (see the lever table); the fresh mule is what defeats the hardened model.
- **Type switching and delays matter little** (removing either costs the attacker 0.4-1.2 points).

### 4.5 E4: adversarial training against held-out and adaptive attacks (AUD-14)

`scripts/sprint/a04-redteam/e4_hardening.py`; `e4_hardening_seed0.json` (1,936 s), `e4_hardening_seed1.json` (649 s),
`e4_hardening_seed2.json` (555 s). Each variant retrains the published hardening (champion class and
hyperparameters, training rows plus attacked copies of the training frauds)
with this branch's *fixed* legacy attacks, the attack randomness and the model's `random_state` set by the seed;
threshold tuned and calibrator and band refit on validation as after a promotion; champion OOD detector. "Realistic"
hardens on realistic scripted plans instead (fresh mule, same-hour and slow splits, type switch, partial drains,
small amounts; three per training fraud, realized with ledger history). Recall is at each variant's own threshold on
the 58 test frauds under the realistic version of each attack (3 attack seeds); white-box is the E3 grid attacker,
money-weighted loss share [95% CI], with the champion's band so that variants are compared like for like.

Seed 0, all five variants:

| Variant | Clean recall / PR-AUC | Refit band | Recall on small_amounts | on split | White-box loss, model alone | White-box loss, champion band | Full-amount evasion, champion band |
|---|---|---|---|---|---|---|---|
| champion (no hardening; E1/E3) | 0.914 / 0.889 | [0.0091, 0.9) | 0.231 | 0.714 | 98% | 69% [46, 95] | 55% [41, 69] |
| all five legacy attacks | 0.828 / 0.856 | [0.0455, 0.9) | 0.701 | 1.000 | 84% | 33% [19, 54] | 41% [29, 53] |
| hold out small_amounts | 0.862 / 0.874 | [0.0091, 0.7273) | **0.443** | 1.000 | 92% | 62% [42, 88] | 71% [59, 83] |
| hold out split_transaction | 0.879 / 0.875 | [0.0227, 0.0909) | 0.764 | **0.816** | 75% | 39% [21, 64] | 55% [43, 67] |
| hold out partial_drain | 0.862 / 0.838 | [0.0909, 0.9) | 0.787 | 1.000 | 74% | 36% [20, 59] | 53% [40, 66] |
| realistic scripted plans | 0.828 / 0.855 | [0.0091, 0.5) | 0.580 | 0.966 | 67% | 34% [20, 55] | **28% [16, 40]** |

Three seeds (0, 1, 2), the three variants run on all of them. **Brackets in this table are the minimum and maximum
over the three retrain seeds, not confidence intervals**: they show retrain-to-retrain spread on the same 58 test
frauds and say nothing about sampling over frauds (for a proportion near 0.44 on 58 frauds that alone is roughly
+-13 points). Per-seed bootstrap intervals over frauds are in the JSON files; per-fraud outcomes were not stored, so
no paired interval across variants can be computed from them.

| Variant | Clean recall | Recall on held-out / trained small_amounts | White-box loss, model alone | White-box loss, champion band | Full-amount evasion, champion band | White-box loss, refit band | Refit bands chosen |
|---|---|---|---|---|---|---|---|
| champion (no hardening) | 0.914 | 0.231 | 98% | 69% | 55% | 69% | [0.0091, 0.9) |
| all five legacy attacks | 0.851 [0.828, 0.862] | 0.743 [0.701, 0.787] | 74% [65, 84] | **33% [31, 35]** | 44% [41, 48] | 52% [39, 64] | [0.0455, 0.9), [0.0227, 0.9), [0.0227, 0.9) |
| hold out small_amounts | 0.862 [0.845, 0.879] | **0.441 [0.420, 0.460]** | 87% [80, 92] | 57% [54, 62] | 57% [50, 71] | 60% [56, 62] | [0.0091, 0.7273), [0.0227, 0.9), [0.0227, 0.1818) |
| realistic scripted plans | 0.879 [0.828, 0.914] | 0.646 [0.580, 0.690] | 60% [52, 67] | **34% [31, 35]** | **24% [17, 28]** | **36% [34, 38]** | [0.0091, 0.5), [0.0455, 0.9), [0.0455, 0.9) |

- **Leave-one-attack-out confirms AUD-14 with the fixed attacks and three seeds**: held out of training,
  `small_amounts` is caught 0.441 of the time (0.420-0.460 over three retrain seeds) against 0.743 (0.701-0.787)
  when trained on it (champion 0.231): about half of the published "recovery" is learning that one attack. Held-out
  `split_transaction` is caught 0.816 (seed 0 only; trained on: 1.000; champion: 0.714). This agrees with the
  audit's E15 (published attacks, another seed): small_amounts 0.43 held out against 0.78 trained on, and held-out
  split_transaction 0.76. Sampling over 58 frauds is not in the seed range: Wilson 95% intervals for single
  proportions of 0.441 and 0.743 on 58 frauds are about [0.32, 0.57] and [0.62, 0.84] (computed from the means
  above); they do not overlap, but this is not a paired test. *Convincing on direction* (every seed, and the audit's
  independent E15); the size of the gap is uncertain to about +-13 points. The retrains were not re-run by the
  independent verification.
- Every hardened variant scores below the seed-42 champion on clean PR-AUC (0.838-0.875 against 0.889) and, on
  average, on clean recall (single retrains 0.828-0.914 against 0.914). The recall gap is unpaired (retrain seeds 0-2
  against seed 42): over five paired seeds the defense audit finds no clean-recall cost at each model's own threshold
  (49.8 vs 50.0 of 58 frauds blocked, means over the seeds; the undefended model's recall averages 0.862 over those
  seeds, 0.914 at seed 42) but more false blocks (53.2 vs 32.8 legitimate rows), with hardening on the attacks as
  published (`docs/defense_effectiveness_audit.md`, sections 4.1 and 4.6). The PR-AUC cost of the published
  hardening holds on fresh data (means 0.855 vs 0.897, every hardened seed below every clean seed, three hardened
  against four clean seeds; `docs/deep_methodology_audit.md`, section 6.7, A01-02).
- **Against the adaptive attacker, with the champion's band**, hardening on the legacy attacks leaves 33% [31, 35]
  of the money instead of 69%, and most of that comes from the small-amount augmentation: without it, 57%.
  *Convincing* on direction (seed ranges do not overlap the champion's 69%, but the comparison is not paired by
  fraud across variants and rests on 58 frauds).
- **Hardening on the realistic levers** (fresh mules, bursts, slow splits) leaves the same money (34%) but halves
  the full-amount evasions (24%, range 17-28, against 44%, range 41-48; seed ranges do not overlap) and keeps its
  protection when the band is refit (36% against 52%). It keeps more clean recall than legacy hardening (0.879
  against 0.851) at a similar PR-AUC (0.855 against 0.860). **This is an in-sample result**: the white-box attacker
  uses the same levers the model was trained on, which is the flaw AUD-14 finds in the published hardening and which
  this report criticises above. It needs a hold-out-by-lever test before it is called robust, and the review load of
  these operating points was not measured (for the published hardened model it was 45% higher than the champion's,
  section 4.6). *Directionally suggestive.*
- **The refit band is unstable across retrains**: the eleven hardening retrains (five variants, three seeds) chose
  seven different bands, from [0.0091, 0.5) to [0.0227, 0.0909) and [0.0227, 0.1818) (the last two block everything
  above calibrated 0.0909 or 0.1818), and the same variant chose different bands on different seeds (hold out
  small_amounts: three bands in three seeds). A band chosen this way is a property of one retrain's validation
  scores, not of the policy, which is why the white-box loss with the refit band varies 39-64% across seeds of the
  same variant.

### 4.6 E7: what the impossible capabilities add, and what each operating point costs

`scripts/sprint/a04-redteam/e7_tiers.py` (145 s); `e7_tiers.json`.

**Capability tiers** (white-box, a reduced grid of 240 realistic plans per fraud: 1-5 pieces, same hour or an hour
apart, no delay; money-weighted loss share, full-amount evasion in brackets; paired difference per fraud against
REALISTIC):

| Tier | model | deployed | hard_deployed_cb |
|---|---|---|---|
| REALISTIC (the bank books the destination) | 94% (81%) | 57% (41%) | 22% (26%) |
| UNRESTRICTED (+ the attacker books the destination consistently, AUD-15) | 96% (83%), +1.7 pts [0.5, 3.2] | 60% (48%), +4.6 pts [2.8, 6.4] | **54% (53%), +34.4 pts [25.3, 43.6]** |
| EXTENDED (+ payments to a colluding merchant) | 100% (100%), +3.7 pts | 63% (**93%**), +9.3 pts [6.6, 12.0] | 55% (88%), +39.3 pts [29.6, 49.2] |

- Against the champion the AUD-15 capability adds little once the attacker is adaptive (+5 points on the deployed
  stack): the realistic levers already do most of the work. Against the hardened model it is what defeats it: the
  hardening's protection rests on the destination's "money disappeared" signal, which the impossible capability
  removes. Results that let the attacker write the destination's books overstate the hardened model's fragility and
  understate how much the realistic levers matter for the champion.
- A colluding merchant (a payment the generator never labels as fraud) gets 93% of frauds through in full against
  the deployed stack; the model has never seen a fraudulent PAYMENT. Whether that capability is realistic depends on
  merchant onboarding, which is outside this data.

**The hardened model's review band.** The tied lower edges 0.0227-0.0909 give the same white-box result (loss
68-69%, full-amount 90%, 14% of clean frauds auto-allowed), so the tie-break is not what matters; the champion's
edge 0.0091 gives 38% / 41% / 5%. The champion's edge is simply not affordable for the hardened model: its
calibrated scores pile up just above 0.0091 (330 validation rows at 0.016-0.019), which would put about 0.9% of
validation traffic in the band alone, against the 0.5% budget the band is chosen for (1.9% with the OOD override,
table below).

**What each operating point costs on ordinary traffic** (validation, 45,000 rows, 59 frauds):

| Stack | Review share | of legitimate rows | Block share | Validation frauds auto-allowed | White-box loss share (E3) |
|---|---|---|---|---|---|
| model alone (raw threshold) | 0% | 0% | 0.20% | 3 | 98% |
| deployed | 1.30% | 1.21% | 0.03% | 2 | 69% |
| deployed + ensemble gate | 1.45% | 1.35% | 0.03% | 2 | 68% |
| hardened, band refit (release process) | 1.16% | 1.07% | 0.02% | 5 | 69% |
| hardened, champion band | **1.89%** | 1.78% | 0.02% | 0 | **38%** |

The hardened model's protection against the adaptive attacker is bought with 45% more reviews (1.89% vs 1.30% of
traffic), and the release process, by refitting the band to the budget, gives the protection back. The ensemble
gate costs 0.15 points of review and, against the surrogate-transfer attacker (who does not model the ensemble),
lowers success from 62 / 52 / 72% to 53 / 43 / 66% over the three surrogate seeds, and the loss share by 0.7-4
points: a small, real effect, not a defense.

(Orchestrator's note, 26 December: the `deployed + ensemble gate` row and the gate's figures in the paragraph above,
like those of RT-12, of the ensemble-gate row in section 4.4 and of summary item 5, were measured with
`models/ensemble.joblib` as trained before the merge of `sprint/orch-oob-fix` (`84e6050`). Since that merge
`uncertainty.train_ensemble` early-stops each bootstrap member on its out-of-bag rows instead of on a tenth of its own
resample, so the gate's members change when the uncertainty step is rerun. `adaptive_attack.build_surrogate`
(`src/fraud_detection/adaptive_attack.py:627`) calls `uncertainty.train_ensemble` too when it is asked for ensemble
members, so an attacker's surrogate ensemble changes as well; this study's surrogates were built without one
(`build_surrogates.py` passes no `members`). The figures were not re-measured.)

### 4.7 E5: review flooding and the monitor (a small check)

`scripts/sprint/a04-redteam/e5_flood_monitor.py` (610 s); `e5_flood_monitor.json`. The first run of this script had a
bug of mine (the flood template was "excluded" from a ledger it was never in, undercounting history by one); the
numbers here are from the fixed re-run (`test_a_template_outside_the_ledger_is_not_subtracted`).

**The baseline review load, against capacities that are assumed, not defined.** The deployed rule sends 1.17% of
test traffic and 1.30% of validation traffic to review (AUD-09 / AUD-26 reported the test figure; the independent
verification reproduced 1.169%, and `check_stack_and_ledger.json` counts 526 of 45,000 test rows). The repository
defines no analyst capacity. This study assumed 1% of daily traffic (`CAPACITY = 0.01` in `e5_flood_monitor.py`, a
choice of this experiment): against it, the review share exceeds 1% on 20 of 31 test days and 26 of 31 validation
days (median day 1.15% / 1.21%, 90th percentile 1.45% / 1.92%), and at the synthetic system's volume (about 9,680
transactions a day) 1% is about 97 reviews a day against about 113 at baseline. Two other yardsticks exist in the
code and give different answers:

- the band's own review budget, 0.5% (`calibration.py --review-budget`, default 0.005), is exceeded on every test
  day (31 of 31 above 0.5%, independent verification), because the OOD override sends rows to review outside the
  band's budget (AUD-26);
- `replay.py` sets capacity at 1.5x the pre-shift mean daily review volume (`CAPACITY_FACTOR`), so baseline traffic
  cannot overflow it by construction; at about 113 reviews a day it would take about 57 extra reviews a day, three
  flooding accounts at 22 each, to exceed it (arithmetic from the numbers in this section, not a run).

So "the queue is already over capacity without any attack" holds only under the assumed 1%. What happens to
overflow is not defined anywhere in the code; if unreviewed cases are released, the 74% of clean frauds that go to
review are exposed.

**Forcing reviews is free.** An account the attacker owns sends one small transfer an hour to another account it
owns. The first two are allowed; from the third on, every transfer leaves the OOD envelope (`orig_prior_txns_24h`
>= 2) and goes to review: 22 reviews per account-day, none blocked, whether the amounts are a constant 10.00 or drawn
from ordinary transfer amounts (the attacker's own money moves between its own accounts). The independent
verification reproduced this with a hand-built account (2 allowed, 22 reviewed, none blocked, at 10.00 and 2,500).
Four such accounts would fill a hypothetical 2% capacity above the baseline load (80 reviews a day).

**The monitor sees neither the flood nor the evasions.** Against a reference built from validation, on 200 test
windows of 1,000 randomly sampled rows each (which span all hours; on contiguous 1,000-row windows, which is how
`/monitor` sees traffic, this monitor as found alerted on every clean window because of `hourOfDay`, OBS-01 in
`docs/observability_gap_study.md`, so at that size it could not tell a flood or an evasion from clean traffic either
way):

| Window content | ok | warn | alert |
|---|---|---|---|
| clean | 99.5% | 0% | 0.5% |
| 100 flood transfers, constant 10.00 | 90% | 10% | 0% |
| 100 flood transfers, ordinary amounts | 100% | 0% | 0% |
| 50 allowed pieces of the white-box attacker's plans | 99.5% | 0% | 0.5% |

At the time of this study the feature that drives the flood (`orig_prior_txns_24h`) was not monitored at all:
`monitor.build_reference` kept only features with at least three distinct decile edges, which removed it and every
binary indicator (the five type one-hots, `destIsNew`, `destIsMerchant`, `origEmptiedOut`): 9 features dropped
silently, on top of the 6 the monitor excludes by design (time index and cumulative counts), so 13 of 28 were
watched (`test_monitor_reference_watches_the_transaction_type_mix`, then a strict xfail). The data-realism audit
reported the same gap (STATUS.md), and the observability study (A07) fixed it later in the sprint; the test is now
an ordinary regression test. The window verdicts above were measured before that fix and were not re-run, so they
describe the old monitor; the flood's effect on the fixed monitor is not measured here. The evasions are, by construction,
transactions that look ordinary, and at 5% of a window they move no PSI past the warn line. *Directionally
suggestive* (one reference, 200 windows per cell, synthetic traffic); "slow drift under the thresholds" needs no
slowness here, since even a fast attack stays under them.

## 5. Claims invalidated

| Published claim | Where | What happens with a realistic or adaptive attacker | Strength |
|---|---|---|---|
| "49% of detected frauds can be hidden with consistent edits under 10% relative change" | README, `reports/counterfactual.md`, THREAT_MODEL | none of the 53 published flips is a transaction that can exist; with realistic actions 1.9% [0, 5.7] are within 10%, and the attacker keeps a median 46% of the amount | statistically convincing |
| "against the full stack 34% within 10%"; "the review band and OOD detector add real protection" | `reports/counterfactual.md` | 3 of 51 published full-stack flips can exist and none is within 10%; against an adaptive attacker who splits its transfers the deployed stack lets 69% of the money through (white-box), and 29-56% with no queries at all (surrogate transfer, six surrogate seeds) | convincing for the direction; loss shares directionally suggestive |
| "`small_amounts` cuts recall 91% -> 22%" read as a measure of the risk | README, robustness report | the recall number survives (0.231), but such an attacker moves 5% of the money; the attacks that matter (splitting, above all into same-hour bursts; fresh mules against the hardened model) are not in the suite and move 30-69% | convincing |
| "adversarial training recovers 78%" read as robustness | README, robustness report, THREAT_MODEL | 69% against realistic `small_amounts`, and 44% when `small_amounts` is held out of training (E4); worse than no hardening against a fresh-mule transfer (+31 pts [+19, +45] success at the raw threshold for the published fit; +3 to +38 pts across three retrain seeds, independent verification); against the adaptive white-box no detectable gain for the model alone, and none at all once the band is refit as the release process requires | convincing on direction; sizes depend on the retrain |
| `split_transaction` recall 0.603 (hardened 0.862) | robustness report | the attack was invalid for every fraud; with each piece's history correct the model catches 0.714 and the deployed stack 0.976 | convincing |
| THREAT_MODEL: the attacker "controls ... how the destination books the balance" | `THREAT_MODEL.md` | not a sender capability; 81% of `consistent_dest` / `combined` rows are impossible | by construction |
| Release gate "robustness: recall under the combined evasion attack" | `release.py` | the check measures an attack that is 81% impossible and is not among the attacks that move money | by construction |

## 6. Claims that survived

- The review band and the OOD override do restrain *non-adaptive* attackers: every realistic legacy attack,
  `small_amounts` included, moves at most about 5% of the money through the deployed stack, and an attacker who plans
  against the band but ignores the OOD detector moves 39% instead of 97%. *Convincing.* They do not survive an
  attacker who plans for them.
- `small_amounts` lowers the model's recall to about 0.23 under realistic constraints. *Convincing.*
- Adversarial training helps against the attacks it was trained on (realistic `small_amounts` success 77% -> 31%,
  paired -46 pts [-60, -32]) and, with the champion's band, against the adaptive white-box attacker (-22.6 pts
  [-31.0, -14.6]). It is not robustness in general (AUD-14 stands, now with a counterexample).
- AUD-09 (the deployed rule relies on review): confirmed from the attacker's side; the block catches 21% of clean
  frauds and almost nothing an adaptive attacker has shaped (evade-block 99-100% from L1 up).

## 7. Open uncertainties

- **Synthetic data.** Every number is on `synth.py`'s generator. The levers that win here exist in real payments
  (new payees, bursts, splitting), but their effect depends on features this generator makes trivial: legitimate
  destinations are mostly new too, so "new payee" carries no risk signal here, which it would on real data;
  legitimate origins almost never repeat within a day, so the velocity envelope is degenerate. The open PaySim copy
  (itself synthetic) was not used here. It can be downloaded and is registered as `paysim_mirror` (A16-01 in
  `docs/dataset_research.md`); its frauds go to practically unique destinations (2% to the 60 busiest fraud
  destinations, against 70% here; A16-04; DR-10 in `docs/data_realism_audit.md`), so the fresh-mule results (RT-03,
  RT-04) rest on a mechanism PaySim lacks. Origins also almost never repeat in PaySim (0.12% seen more than once,
  `docs/dataset_research.md`, section 7.1), so the velocity-envelope artefact behind RT-09 may persist there (not
  measured).
- **The booking rule.** Inheriting the original transaction's destination booking is a modelling choice
  (section 2). If instead a fresh mule at the same bank is booked consistently, attacks get easier (the
  UNRESTRICTED tier in E7 bounds it).
- **58 test frauds.** Loss shares are dominated by a few large frauds (six hold 55% of all fraud money, the two
  largest 30%) and have wide intervals (e.g. 69% [46, 95]); the per-fraud shares and the paired comparisons are
  tighter. Seeds were 3-5 per stochastic level. The bootstrap intervals cover resampling frauds only; the
  surrogate seed (29-56% loss share over six seeds) and the retrain seed (fresh-mule weakness +3 to +38 points) add
  variance that no bracket in this report includes.
- **The attacker's knowledge.** The surrogate is trained on a draw of the same generator, which is generous;
  black-box queries are assumed to be possible without burning the victim's account (probing from the
  attacker's own accounts or a sandbox): `query_search` treats every query as a side-effect-free probe of an
  unchanged victim account, so the L2 rows are an optimistic bound for an attacker who must probe for real. With decision feedback from real attempts only, an attacker gets one try
  per account, which is the L3 transfer row.
- **The grid.** White-box results are the best plan within a 1,272-plan grid per fraud: a lower bound on what a
  white-box attacker can do (finer amounts or more pieces would do at least as well).
- **Serving path.** All attacks were scored with feature-store history from the full ledger. The API computes
  history from the request alone (AUD-25), under which the mule signal is gone for every request and the fresh-mule
  lever is free.
- **Surrogate build.** The surrogates were built before the first commit, with `adaptive_attack.build_surrogate`,
  `refit_decision` and `attacker_world` identical to commit 879b5e7. The build imported `adversarial.py` before this
  branch fixed it, so the surrogates' hardened copies were trained with the published attack code, which is also
  how the target's `hardened.joblib` was trained; E4's retrains use the fixed attacks. The surrogates are
  gitignored, so E3's L1-L3 rows cannot be regenerated bit for bit from the repository (rebuilding them with
  `build_surrogates.py` follows the same recipe but at a later commit).
- **Provenance of the registry records.** The records in `experiments/registry/a04-redteam/` were written after the
  runs by `record.py` from the result JSON, so the commit each record names is the commit at recording time, not
  necessarily the one that produced the numbers (the E7 record names d96b5f7, while `e7_tiers.json` was committed
  later in 0f7e0a6; E1-E3 and E6 were produced at 879b5e7, as the commit message of 12fd9ae states).
- **Code has moved since these runs.** Later sprint work changed `sequence.add_history` (prior amount summed within
  each account; dense-rank sort key), `calibration.selective_table` (the stored rounded band is the one scored) and
  the monitor (binary features covered). The ledger and stack equivalence checks were re-run at the corrected head
  (`check_stack_and_ledger.json`: 0 mismatches); the experiments themselves were not re-run.

## 8. Recommended next steps (proposals; none implemented here except the bug fixes)

1. **Evaluate robustness against adaptive attackers, in money.** Make the plan-grid white-box and the surrogate
   transfer (`adaptive_attack.py`) the release gate's robustness check instead of `combined`, report the loss share
   and full-amount evasion, and keep the scripted attacks only as regression checks.
2. **Velocity at serving time.** Count an account's transactions in the same hour that arrived earlier
   (a sequence number or a timestamp finer than the hour), and add per-account short-window amount totals, so a
   burst cannot hide inside one step. Retrain with the same definition. Counting strictly earlier steps is also what
   the methodology audit checked as leakage-safe (no feature depends on later rows, same-step rows or labels: A01-14
   in `docs/deep_methodology_audit.md`). The finer count gives up the same-step part on purpose, so it must rest on a
   recorded order, not file order, and keep the truncation, label and file-order checks in
   `tests/test_sprint_methodology.py` passing.
3. **Treat new payees and first-time large transfers explicitly** (a payee-age feature and a rule: the first
   transfer to a payee above an amount goes to review), since the destination-history signal is what a fresh mule
   removes. Evaluate on a destination-grouped split (AUD-08).
4. **Do not refit the review band by a cost tie-break.** When validation cannot distinguish band edges, choose
   the least permissive one (or fix the auto-allow edge across model versions), and give the band and the OOD
   override one shared review budget (AUD-26). Report each operating point's review load next to its robustness.
5. **Adversarial training on the adaptive attacker's plans**, evaluated with attacks held out by lever (fresh
   mule, bursts, slow splits), not by script, and on seeds. E4's first version (realistic scripted plans) halves
   full-amount evasions against the white-box attacker (24% vs 44%, three seeds) at a smaller clean-recall cost than
   legacy hardening, but in-sample (the attacker uses the levers it was trained on); its review load and its
   behaviour on held-out levers are untested.
6. **Define review capacity and overflow.** No capacity is defined anywhere; under the 1% this study assumed, the
   queue is over capacity on most days at baseline, and the deployed share is over the band's 0.5% budget every day.
   Set a capacity, decide what happens to unreviewed cases, order the queue by risk rather than arrival, and
   rate-limit OOD-forced reviews per account.
7. **Monitor what an attacker changes**: binary indicators (type mix, new payees) and short-window velocity. The
   reference's binary-feature gap has since been fixed in the sprint (A07); whether the fixed monitor sees the flood
   and these white-box evasions has not been measured. For scripted evasions of the same kinds (amounts capped at
   1-10k, partial drain plus consistent destination, history-exact splitting) it has, on the observability study's
   synthetic worlds (`docs/observability_gap_study.md`, section 5.2): after the fixes the shipped monitor alarms (warn
   or worse) on 0-2% of 1,000-row windows, about its 1% false-alarm rate, and on 2-21% of 45,000-row windows, and
   none of the nine newly covered inputs (the binary indicators and the origin's 24-hour count among them) crosses
   PSI 0.10 (the largest, 0.098, is that count under splitting). What does see them, in that study's calibrated
   battery at 45,000 rows, is the model's own outputs (alert and auto-block counts, mean calibrated probability); a
   monitor-aware attacker who adds caught decoys defeats those too (OBS-06, directionally suggestive).

## 9. Reproduction

From the worktree root, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`:

```
bash scripts/sprint/a04-redteam/run_all.sh surrogates e1 e3 e5 e6      # E4 and E7 below
$PY scripts/sprint/a04-redteam/e7_tiers.py
$PY scripts/sprint/a04-redteam/e4_hardening.py --seed 0 --variants all holdout:small_amounts holdout:split_transaction holdout:partial_drain realistic
$PY scripts/sprint/a04-redteam/e4_hardening.py --seed 1 --variants all holdout:small_amounts realistic
$PY scripts/sprint/a04-redteam/e4_hardening.py --seed 2 --variants all holdout:small_amounts realistic
$PY scripts/sprint/a04-redteam/record.py                      # registry records, written from the result JSON
$PY scripts/sprint/a04-redteam/check_stack_and_ledger.py      # Ledger and Stack vs the feature store / predict.score
$PY -m pytest -q tests/test_sprint_redteam.py
```

Run times on the shared 8-core machine (heavily loaded by other sessions, load averages up to 300, swap nearly
full): surrogates 13 min (peak RSS 449 MB), E1 2 min, E3 6 min, E5 10 min, E6 20 s, E7 2.5 min, E4 32 min for seed 0
(five variants), 11 min for seed 1 and 9 min for seed 2 (three variants each); an exploratory full-grid white-box
run peaked at 427 MB. Seeds 1 and 2 were run for three variants (all, hold out small_amounts, realistic); the
split_transaction and partial_drain hold-outs have seed 0 only. `run_all.sh e4` runs every variant on all three
seeds, more than was run for this report. `record.py` writes records after the fact, so their commit field is the
recording commit (section 7).

## 10. Independent verification

An independent verifier re-ran the headline findings on the specialist's branch (head 6f17a9d): its own plan
realization built on `sequence.add_account_history` and `predict.score` (none of `realize`, `Ledger`, `Stack` or
`check` used), a rebuild of the 73,776-plan table with this module, three extra surrogate seeds (2001-2003), three
retrain seeds (11-13) for the fresh-mule comparison, and the regression tests against reverted code. Full suite 139
passed, 7 xfailed; ruff clean; no ownership violations; the three regression tests for the `adversarial.py` and
`counterfactual.py` fixes fail on the reverted code. This document was corrected afterwards; the corrections are in
the summary, the findings table (severity and a verification column), sections 2, 4.1-4.5, 4.7, 5, 7, 8 and 9.

| Verdict | Findings | What the verifier found |
|---|---|---|
| Confirmed | RT-01, RT-02, RT-04, RT-05, RT-06, RT-07 (both parts), RT-08, RT-09, RT-11, RT-14, AUD-15 | RT-01 reproduced on every fraud by code that shares nothing with this module (57/58 allowed, 68.9%); every white-box cell, the lever ablation and the paired differences reproduce exactly; RT-04's direction replicates over retrain seeds (+33, +38, +3 pts) but not its size; RT-06's 53 flips are 41 destination-book edits and 12 zero amounts; RT-11 overlaps the data-realism audit |
| Partially confirmed | RT-03, RT-10 | RT-03: numbers reproduce, but on the deployed stack the fresh mule is worth 2.3 pts against splitting's 34; the HIGH rating fits the hardened stacks only (now MEDIUM for the deployed stack). RT-10: the flood reproduces; the 1% capacity is an assumption of the experiment, not a system parameter |
| Refuted | none | |
| Not checked | RT-12, RT-13, RT-15, AUD-14 (E4 retrains), the black-box (L2) rows | numbers trace to the committed JSON only |

Statements the verifier found stronger than the evidence, and what changed: the zero-query transfer is now given
with its spread over six surrogate seeds (29-56%) instead of only "50% [31, 78]"; the black-box numbers carry the
side-effect-free-query assumption where they appear; "two levers do the work" became "splitting on the deployed
stack, fresh mules against the hardened model"; the "1% capacity" is labelled an assumption and compared with the
0.5% band budget and `replay.py`'s rule; the E4 brackets are labelled min-max over three retrain seeds and
"statistically convincing" was dropped; the realistic-lever hardening is marked in-sample; `check()` is no longer
called independent; the "45,000 rows" equivalence claim now has a committed check (`check_stack_and_ledger.py`);
the stale sentence about a dropped third seed, the E15 figure (0.43 held out vs 0.78 trained on) and "typical
fraud" (a mean) were fixed; registry provenance and the residual `split_transaction` history mismatch are stated.

Consequences outside this document, routed to the orchestrator: the published robustness artifacts, the
release-gate comparison and the README's "recovers 78%" and "hardened PR-AUC 0.8345" are stale relative to the
fixed attack code (section 4.1), and `reports/counterfactual.md` still states the unrestricted 49%.

**Verifier's recommendation: merge with fixes.** The fixes were to the report's wording and to stale downstream
artifacts, not to the code; the one code change made here is the `split_transaction` docstring, which now says the
destination history is approximate, with the regression test extended to check the origin history against the
ledger.

## Cross-audit corrections (26 December 2026)

A cross-audit check compared this report with the other sprint audits. The rows below are the changes it led to in
this document; everything else is the report's own text. ADVERSARIAL-07, ADVERSARIAL-09, ADVERSARIAL-10,
ADVERSARIAL-14 and ADVERSARIAL-16 asked for no change here (this report's section 4.4 and RT-09, RT-05 and
recommendation 4, RT-06, RT-07 and E4, and RT-10 are the references).

| Item | Where (section) | What changed | Source that decided it |
|---|---|---|---|
| ADVERSARIAL-03 | 4.5 (E4, clean-cost bullet) | "Every hardened variant costs clean recall (0.83-0.91 against 0.914) and PR-AUC (0.84-0.87 against 0.889)" now says the variants score below the seed-42 champion on clean PR-AUC (0.838-0.875) and, on average, on clean recall (0.828-0.914), that the recall gap is unpaired (retrain seeds 0-2 against seed 42), that over five paired seeds the defense audit finds no clean-recall cost at each model's own threshold (49.8 vs 50.0 of 58 frauds blocked) but more false blocks (53.2 vs 32.8), and that the PR-AUC cost of the published hardening holds on fresh data (0.855 vs 0.897) | `docs/defense_effectiveness_audit.md` sections 4.1 and 4.6 (`experiments/results/a05-defenses/tables.md`); `docs/deep_methodology_audit.md` section 6.7; the exact ranges from `e4_hardening_seed*.json` |
| ADVERSARIAL-05 | 1 (item 5); 4.7 (the monitor); 8 (proposal 7) | the E5 monitor windows are labelled as randomly sampled rows, which span all hours; on contiguous 1,000-row windows, which is how `/monitor` sees traffic, the monitor as found alerted on every clean window (`hourOfDay`), so it could not tell a flood or an evasion from clean traffic either way. Proposal 7 now says that the fixed monitor was measured on scripted evasions of the same kinds, not on this report's white-box plans or the flood: after the fixes it alarms on 0-2% of 1,000-row and 2-21% of 45,000-row windows, no newly covered input crosses PSI 0.10, and what sees the evasions is the model's own outputs at 45,000 rows, which caught decoys defeat | `e5_flood_monitor.py` line 127 (`rng.choice`, random rows); `docs/observability_gap_study.md` OBS-01, OBS-06, section 3 (coverage check, largest 0.098) and section 5.2 |
| ADVERSARIAL-06 | 1 (item 2) | "no training origin ever made two transfers in a day" now reads "no training origin ever had more than one earlier transaction within 24 hours": the envelope's bound of 1.05 is a training maximum of 1 plus 5% of the span, and the feature counts every transaction type | `ood.fit_envelope` and `RANGE_MARGIN` in `src/fraud_detection/ood.py`; `sequence.add_history`; section 4.7's owned-account check (two allowed, the third reviewed); `orig_prior_txns_24h` in the training split has a maximum of 1 (read for this correction) |
| ADVERSARIAL-M1 | 3 (RT-09); 4.4 (Mechanisms); 7 (Synthetic data) | RT-09's "(<= 1.05: no training origin repeats within 24 h)" now reads "had more than one earlier transaction within 24 h"; section 4.4's "because no training origin ever had two earlier transfers in a day" now reads "two earlier transactions within 24 hours"; "no legitimate origin repeats within a day" now reads "legitimate origins almost never repeat within a day" | as for ADVERSARIAL-06; `docs/dataset_research.md` section 7.1 (the generator's origins almost never repeat) |
| ADVERSARIAL-11 | 1 (item 4); 3 (RT-04); 4.1 (dated note) | the `hardened.joblib` behind RT-04's +31 points is dated as the file published before its retrain with the corrected attacks (threshold 0.6776; not re-measured on the retrained file). A dated note in 4.1 records the regeneration in 1cfc926 (champion `partial_drain` 0.914 and `split_transaction` 0.741; hardened threshold 0.8613, test PR-AUC 0.8501) and that every `hardened.joblib` figure here (E1, E3, E6, E7) is for the old file | `reports/robustness.md` and `reports/release.md` as regenerated on `worktree-sprint` in 1cfc926; the scripts that load `models/hardened.joblib` (`e1_realism.py`, `e3_adaptive.py`, `e7_tiers.py`, `build_surrogates.py`; `e6_mechanisms.py` reads E3's scored grid) |
| ADVERSARIAL-15 | 7 (Synthetic data) | "Real PaySim was not available." replaced: the open PaySim copy (itself synthetic) was not used here but can be downloaded and is registered as `paysim_mirror`; its frauds go to practically unique destinations (2% to the 60 busiest fraud destinations, against 70% here), so RT-03 and RT-04 rest on a mechanism PaySim lacks; its origins also almost never repeat (0.12%), so the envelope artefact behind RT-09 may persist there (not measured) | `docs/dataset_research.md` A16-01, A16-04 and section 7.1; `docs/data_realism_audit.md` DR-10 |
| POSITIONING-06 | 8 (proposal 2) | proposal 2 now says that counting strictly earlier steps is what the methodology audit checked as leakage-safe, so a within-hour count gives up the same-step part on purpose and must rest on a recorded order, not file order, and keep the truncation, label and file-order checks passing | `docs/deep_methodology_audit.md` A01-14 (summary item 8); `tests/test_sprint_methodology.py` (`test_engineered_features_are_bit_identical_after_truncating_the_future`, `test_history_ignores_labels_and_same_step_rows`); RT-02 here |
