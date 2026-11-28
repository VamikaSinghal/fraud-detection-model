# Adaptive red team: the deployed fraud decision against a realistic, informed attacker

_Sprint specialist A04 (adversarial ML red team), branch `sprint/a04-redteam`. All results are on the synthetic
PaySim-shaped data from `fraud_detection.synth` (300,000 rows, 0.13% fraud, 58 test frauds). They describe this
generator and this pipeline, not fraud in general (audit AUD-20)._

## 1. Summary: what matters most

1. **The deployed system does not withstand a realistic, informed attacker.** Using only levers a fraudster has
   (amount, timing, splitting, a fresh mule, the transfer type) and transactions that obey the ledger, a
   white-box attacker gets 98% of the 58 test frauds through the deployed three-way decision with no block and no
   review, and moves **69% [46, 95] of all the fraud money (93% of a typical fraud)**, against 2% with no attack.
   Without any query at all, a surrogate trained only on attacker-side data moves **50% [31, 78]** in one attempt; a
   black-box attacker who only sees allowed / review / blocked moves 50% [32, 76] with 100 transactions per fraud,
   finding a first allowed plan after a median of 7. The published evasion suite saw none of this: its strongest
   realistic attack moves 5%.
2. **Two levers do the work: same-hour splitting and fresh mules.** The feature store counts an account's
   transactions at strictly earlier hours, so pieces sent in one hour do not see each other; the model's mule signal
   is the destination's history, which a fresh mule does not have. Denying the attacker splitting and fresh mules
   cuts the white-box loss share from 69% to 22% (paired -50 points per fraud [-57, -43]). What holds back a naive
   attacker is mostly one synthetic-data artefact: no training origin ever made two transfers in a day, so the OOD
   envelope sends a third transfer from one account to review. What holds back the adaptive attacker is mainly the
   size of the two largest frauds (672k and 612k, 30% of all fraud money; 0% and 25% moved), which twelve pieces,
   the most the grid allows, do not make small enough; frauds below the top size quartile lose 95-98%.
3. **The published adversarial-robustness numbers mostly measure impossible attacks.** Every one of the 53 published
   counterfactual flips ("49% hidden under 10%") is a transaction that cannot exist (41 rewrite the recipient's books,
   12 send nothing); with realistic actions 1.9% [0, 5.7] are within 10% and the attacker must give up half the
   money. `split_transaction` was invalid for every fraud (stale history), `consistent_dest` / `combined` for 81%.
   `small_amounts` survives as a recall number (0.231) but moves only 5% of the money.
4. **Adversarial training trades one weakness for another and the release process gives its gains back.** The
   hardened model is better against the attack it trained on (small amounts: -46 points success) and **worse against
   a fresh-mule transfer it never saw (+31 points [+19, +45])**; held out of training, `small_amounts` is caught 0.44
   instead of 0.74 (three seeds). Against the adaptive attacker it helps only with the champion's review band (-22.6
   points per fraud [-31, -15]), at 45% more reviews; refit to the 0.5% budget as the release process prescribes, it
   protects nothing (+3.2 points, worse), and the refit band itself changes from retrain to retrain (seven bands in
   eleven retrains). Hardening on the realistic levers instead halves full-amount evasions (24% vs 44%, three seeds).
5. **The surrounding defenses are bypassable or blind.** The ensemble gate is not in the decision path; as a gate it
   would catch half of a naive attacker's plans and cost a gate-aware one 2 points. The review queue is over a 1%
   capacity on 20 of 31 test days without any attack, and an attacker can force 22 reviews per owned account per day
   for free. Besides the 6 features it excludes by design, the monitor silently drops 9 more, including the
   transaction-type mix and short-window velocity, and does not react to 100 flood transfers or 50 evasions in a
   1,000-row window.

Bugs fixed here (regression tests fail without each fix): `split_transaction` history, rounding overdraft and
destination books; `partial_drain` / `small_amounts` destination books; the counterfactual amount grid starting at
zero. One open bug pinned with a strict xfail: the monitor reference silently drops binary features.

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
CASH_OUT). `realize()` turns a plan into the transactions the bank would record, and `check()` verifies them
independently. These are the rules (REALISTIC capability):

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
exactly, and on modified ledgers it equals re-running `sequence.add_account_history` on the modified file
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
| deployed | `predict.score`: isotonic calibration, review band [0.0091, 0.9), block at >= 0.9, OOD forces review (verified equal to `predict.score` on all 45,000 test rows) |
| deployed_noood | the same without the OOD override (to isolate it) |
| deployed_ens | deployed plus review when the 5-member ensemble std >= 0.05 (the API's `evasion_risk` "elevated"; the API itself only reports it) |
| hard_model | `models/hardened.joblib` alone at its own threshold 0.6776 |
| hard_deployed | the hardened model as the release process would deploy it after a promotion: calibrator and band refit on validation (band [0.0909, 0.9)), the champion's OOD detector carried over |
| hard_deployed_cb | the same with the champion's band [0.0091, 0.9) (like-for-like) |

### Threat levels

| Level | What the attacker has | Target queries |
|---|---|---|
| L0 scripted | one fixed playbook per run: realistic versions of the five legacy attacks and six new scripts (fresh mule, same-hour burst, small same-hour burst, slow split, type switch, partial drain to a fresh mule); 5 seeds of each script's random parameters | 1 attempt |
| L1 defense-aware | 10 random scripted variants per fraud, scored on the attacker's surrogate stack; the best one is attempted | 1 attempt |
| L2 black-box | real feedback from the target, per fraud budgets of 10 / 100 / 1,000 transactions; **score access** (raw score and OOD flag, as the API returns) or **decision only** (allowed / review / blocked); first-improvement local search over the plan grid from the original transaction; 3 search seeds. Also surrogate-ranked queries with decision feedback | budget |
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
proportions use Wilson intervals. Comparisons between targets are paired by fraud. Nothing is selected on test: the
defender's thresholds and bands are the validation-chosen ones; the attacker's choices use only the surrogate or the
query feedback.

## 3. Findings

`$PY` is the sprint wrapper; scripts are in `scripts/sprint/a04-redteam/`, results in
`experiments/results/a04-redteam/`, registry records in `experiments/registry/a04-redteam/`. All on synthetic data.

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| RT-01 | CRITICAL | A realistic adaptive attacker defeats the deployed decision | White-box: 98% [95, 100] of test frauds get an allowed plan, 69% [46, 95] of fraud money moved (93% per fraud) vs 2% unattacked; surrogate transfer, zero queries: 50% [31, 78]; decision-only black-box, 100 transactions: 50% [32, 76], first success after median 7; best realistic legacy attack 5% (`e3_adaptive.json`) | `$PY e3_adaptive.py` | open |
| RT-02 | HIGH | Same-hour bursts are invisible to the velocity features and the OOD velocity envelope | history counts strictly earlier steps (`sequence.py:39`) with hourly steps; denying same-hour splits costs the white-box 9.3 pts per fraud [5.9, 13.4]; `burst_split` script alone moves 18% (`e6_mechanisms.json`, `test_same_hour_pieces_do_not_count_each_other`) | `$PY e6_mechanisms.py` | open (proposal 2) |
| RT-03 | HIGH | A fresh mule removes the model's mule signal (extends AUD-15, AUD-08) | single fresh-mule transfer: raw-threshold evasion 9% -> 24%, blocks 21% -> 0%; in 88% of white-box successes; removing it costs the attacker 44 pts against `hard_deployed` (`e6_mechanisms.json`) | `$PY e6_mechanisms.py` | open (proposal 3) |
| RT-04 | HIGH | Adversarial training trades one weakness for another (counterexample for AUD-14) | fresh-mule script success, hardened vs champion model at their thresholds: +31 pts [+19, +45]; partial drain to a fresh mule +19 [+9, +30]; small_amounts -46 [-60, -32] (`e3_per_fraud.csv`, paired bootstrap); held out of training, small_amounts recall 0.441 [0.420, 0.460] over 3 seeds vs 0.743 trained on (`e4_hardening_seed*.json`) | `$PY e3_adaptive.py`; `$PY e4_hardening.py --seed S` | open |
| RT-05 | MEDIUM | The release process gives the hardening's protection back | refit to the 0.5% budget the auto-allow edge moves 0.0091 -> 0.0909 (champion edge would put 0.9% of validation in the band): white-box +3.2 pts per fraud [+1.8, +4.7] vs champion; with the champion edge -22.6 [-31.0, -14.6] at review 1.89% vs 1.30%; the refit band varies across retrains (7 bands in 11 hardening retrains, E4); `choose_band` also breaks equal-cost ties toward the most permissive edge (`calibration.py:67-72`), harmless here | `$PY e7_tiers.py` | open (proposal 4) |
| RT-06 | HIGH | The published counterfactual fragility rests entirely on impossible transactions (extends AUD-15, AUD-13) | 0 of 53 published flips can exist: 41 rewrite the destination's books (the `newbalanceDest` action), 12 send an amount of zero (`counterfactual.py:56` at 8eb1d49); the amount action also re-books a frozen destination as old + amount (`counterfactual.py:77` at 8eb1d49), deciding 1 full-stack flip; realistic fragile share 1.9% [0, 5.7] vs 49%, amount kept median 46% (`e2_counterfactual.json`) | `$PY e1_realism.py` | zero-amount grid **fixed** (`test_counterfactual_amount_grid_never_sends_nothing`); realistic mode added; claim open |
| RT-07 | MEDIUM | Legacy attack bugs flattered the attacker | `split_transaction` invalid for 100% of frauds (pieces carried the parent's history; one-cent overdrafts; destination books), `partial_drain` / `small_amounts` 19% / 14% (`adversarial.py:27-68` at 8eb1d49); with correct history the deployed stack catches 97.6% of splits, not 70.7% | `$PY e1_realism.py` | **fixed** (`test_split_pieces_count_earlier_pieces_and_never_overdraw`, `test_amount_attacks_keep_the_banks_destination_booking`) |
| RT-08 | MEDIUM | "small_amounts cuts recall to 22%" overstates harm | realistic recall 0.231 [0.19, 0.26 over seeds] but 20% of the amount per success, 5% of money moved; the same attacker splitting in one hour moves 30% | `$PY e1_realism.py` | open |
| RT-09 | MEDIUM | The OOD detector stops naive attackers through one synthetic artefact, not adaptive ones | OOD-unaware attacker 97% -> 39% of money; OOD-aware 69%; of the stopped plans' pieces 64% are flagged by the `orig_prior_txns_24h` envelope (<= 1.05: no training origin repeats within 24 h) and 9% by the isolation forest | `$PY e6_mechanisms.py` | open |
| RT-10 | MEDIUM | Review flooding is free and the queue is already over a 1% capacity | deployed review share 1.17% test / 1.30% val; > 1% on 20/31 and 26/31 days; an owned account sending one transfer an hour forces 22 reviews a day, none blocked; overflow handling undefined (`e5_flood_monitor.json`) | `$PY e5_flood_monitor.py` | open (proposal 6) |
| RT-11 | MEDIUM | The monitor silently drops every binary feature and short-window origin velocity | `monitor.py:44-45` keeps features with >= 3 distinct decile edges: 9 dropped (type one-hots, `destIsNew`, `destIsMerchant`, `origEmptiedOut`, `orig_prior_txns_24h`); flood and evasions leave verdicts at the null rate | `$PY -m pytest tests/test_sprint_redteam.py -k monitor` | open, pinned (strict xfail) |
| RT-12 | LOW | The ensemble-disagreement flag is not a defense (refines AUD-11) | not in the decision rule (`api.py:180` only reports it); as a gate it would review 29 of 58 plans of a white-box attacker who ignores it, but a gate-aware attacker loses 1.7 pts [0.9, 2.8]; transfer success 62/52/72% -> 53/43/66%; costs +0.15 pts review | `$PY e7_tiers.py` | open |
| RT-13 | LOW | Lowering the review band's edge does not stop the adaptive attacker | edge 0.0091 -> 0.0025: band review share on validation 0.33% -> 1.44%, white-box loss 68.9% -> 68.2%, full-amount 55% -> 36% | `$PY e3_adaptive.py` | open |
| RT-14 | LOW | The release gate's robustness check measures an impossible attack | `release.py:68` uses `combined`, 81% of whose rows need the attacker to write the destination's books; adaptive attacks are not checked | code + E1 | open (proposal 1) |
| RT-15 | INFO | The AUD-15 capability distorts conclusions in both directions | white-box with attacker-set books: +1.7 / +4.6 pts against the champion model / stack, +34.4 [25.3, 43.6] against the hardened stack; a colluding merchant gets 93% of frauds through in full | `$PY e7_tiers.py` | n/a |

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
customers' transfers to the same mule inside the split's hours (2-3 of 58 frauds per seed); the realistic column
recomputes those exactly.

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

The deployed stack in detail (intervals: bootstrap over the 58 frauds, seeds averaged per fraud first):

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
| L3 surrogate transfer | 62% [53, 72] | 100% | 62% | 30% [20, 41] | 95% | 50% [31, 78] | 1 attempt |
| L4 white-box | 98% [95, 100] | 100% | 97% | 55% [41, 69] | 94% | 69% [46, 95] | |

Reading the tables (synthetic data throughout):

- **Every adaptive level beats every legacy attack.** The strongest realistic legacy attack moves 5% of the money
  through the deployed stack; an attacker with no access at all beyond a surrogate trained on their own data moves
  50% [31, 78] in one attempt, and a decision-only black-box attacker with 100 transactions per fraud moves 50%
  [32, 76], finding a first allowed plan after a median of 7 transactions. *Statistically convincing* that the
  adaptive attacker does far better than the published attacks (the intervals do not overlap the 2-5% of the
  scripted legacy attacks); the exact loss shares are *directionally suggestive* (wide intervals: the loss share is
  dominated by a few large frauds).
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
| Review band + OOD (deployed vs model alone) | 98% / 99% | 69% / 93% | -6.6 pts [-11.3, -3.1] | holds back part of the largest frauds; a typical fraud still loses 93% |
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

Against the hardened stacks the fresh mule is the lever that matters most (removing it costs the attacker 44
points against `hard_deployed` and 35 against `hard_deployed_cb`).

Mechanisms, checked directly:

- **Same-hour bursts are invisible to the velocity features.** The feature store counts an account's transactions
  at strictly earlier steps (`sequence.add_history`, hourly steps), so pieces sent in the same hour do not count
  each other (`test_same_hour_pieces_do_not_count_each_other`). Spaced pieces do count, and on this data a third
  transfer from one account within 24 h leaves the OOD envelope (`orig_prior_txns_24h` <= 1.05, because no training
  origin ever had two earlier transfers in a day) and is sent to review. Of the plans an OOD-unaware attacker would
  use, the OOD detector stops 21 of 58; of all the pieces of those 21 plans, 72% are flagged, 64% by that envelope
  and 9% by the isolation forest (large pieces, median 122,432). The detector's protection is mostly this one
  envelope.
- **The model's mule signal is the destination's history.** For a single unchanged transfer, sending it to a fresh
  mule instead of the original takes the model's raw score below its threshold for 24% of frauds instead of 9%, and
  removes every block (blocked 21% -> 0%), but the deployed stack still reviews 91% of them: a fresh mule on its own
  turns blocks into reviews; combined with splitting it turns reviews into allows.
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

Three seeds (0, 1, 2), the three variants run on all of them: mean [min, max over seeds]; per-seed bootstrap
intervals are in the JSON files.

| Variant | Clean recall | Recall on held-out / trained small_amounts | White-box loss, model alone | White-box loss, champion band | Full-amount evasion, champion band | White-box loss, refit band | Refit bands chosen |
|---|---|---|---|---|---|---|---|
| champion (no hardening) | 0.914 | 0.231 | 98% | 69% | 55% | 69% | [0.0091, 0.9) |
| all five legacy attacks | 0.851 [0.828, 0.862] | 0.743 [0.701, 0.787] | 74% [65, 84] | **33% [31, 35]** | 44% [41, 48] | 52% [39, 64] | [0.0455, 0.9), [0.0227, 0.9), [0.0227, 0.9) |
| hold out small_amounts | 0.862 [0.845, 0.879] | **0.441 [0.420, 0.460]** | 87% [80, 92] | 57% [54, 62] | 57% [50, 71] | 60% [56, 62] | [0.0091, 0.7273), [0.0227, 0.9), [0.0227, 0.1818) |
| realistic scripted plans | 0.879 [0.828, 0.914] | 0.646 [0.580, 0.690] | 60% [52, 67] | **34% [31, 35]** | **24% [17, 28]** | **36% [34, 38]** | [0.0091, 0.5), [0.0455, 0.9), [0.0455, 0.9) |

- **Leave-one-attack-out confirms AUD-14 with the fixed attacks and three seeds**: held out of training,
  `small_amounts` is caught 0.441 [0.420, 0.460] of the time against 0.743 when trained on it (champion 0.231): about
  half of the published "recovery" is learning that one attack. Held-out `split_transaction` is caught 0.816 (seed
  0; trained on: 1.000; champion: 0.714). This agrees with the audit's E15 (0.43 / 0.76, published attacks, another
  seed). *Statistically convincing* for small_amounts (three seeds, tight range, an independent replication).
- Every hardened variant costs clean recall (0.83-0.91 against 0.914) and PR-AUC (0.84-0.87 against 0.889).
- **Against the adaptive attacker, with the champion's band**, hardening on the legacy attacks leaves 33% [31, 35]
  of the money instead of 69%, and most of that comes from the small-amount augmentation: without it, 57%.
  *Convincing* on direction (seed ranges do not overlap the champion's 69%, but the comparison is not paired by
  fraud across variants and rests on 58 frauds).
- **Hardening on the realistic levers** (fresh mules, bursts, slow splits) leaves the same money (34%) but halves
  the full-amount evasions (24% [17, 28] against 44% [41, 48]; seed ranges do not overlap) and keeps its protection
  when the band is refit (36% against 52%). It keeps more clean recall than legacy hardening (0.879 against 0.851) at
  a similar PR-AUC (0.855 against 0.860), but the review load of these operating points was not measured (for the published hardened model it was 45% higher
  than the champion's, section 4.6), and it is evaluated on levers it was trained on, so it needs the same
  hold-out-by-lever test before it is called robust. *Directionally suggestive.*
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

### 4.7 E5: review flooding and the monitor (a small check)

`scripts/sprint/a04-redteam/e5_flood_monitor.py` (610 s); `e5_flood_monitor.json`. The first run of this script had a
bug of mine (the flood template was "excluded" from a ledger it was never in, undercounting history by one); the
numbers here are from the fixed re-run (`test_a_template_outside_the_ledger_is_not_subtracted`).

**The queue is already over a 1% capacity without any attack.** The deployed rule sends 1.17% of test traffic and
1.30% of validation traffic to review (AUD-09 / AUD-26 reported the test figure). Per calendar day the review share
exceeds 1% on 20 of 31 test days and 26 of 31 validation days (median day 1.15% / 1.21%, 90th percentile 1.45% /
1.92%). At the synthetic system's volume (about 9,680 transactions a day) a 1% capacity is about 97 reviews a day
against about 113 at baseline: an attacker needs no flood to overflow it. What happens to overflow is not defined
anywhere in the code; if unreviewed cases are released, the 74% of clean frauds that go to review are exposed.

**Forcing reviews is free.** An account the attacker owns sends one small transfer an hour to another account it
owns. The first two are allowed; from the third on, every transfer leaves the OOD envelope (`orig_prior_txns_24h`
>= 2) and goes to review: 22 reviews per account-day, none blocked, whether the amounts are a constant 10.00 or drawn
from ordinary transfer amounts (the attacker's own money moves between its own accounts). Four such accounts would
fill a 2% capacity above the baseline load (80 reviews a day).

**The monitor sees neither the flood nor the evasions.** Against a reference built from validation, on 200 random
1,000-row test windows:

| Window content | ok | warn | alert |
|---|---|---|---|
| clean | 99.5% | 0% | 0.5% |
| 100 flood transfers, constant 10.00 | 90% | 10% | 0% |
| 100 flood transfers, ordinary amounts | 100% | 0% | 0% |
| 50 allowed pieces of the white-box attacker's plans | 99.5% | 0% | 0.5% |

The feature that drives the flood (`orig_prior_txns_24h`) is not monitored at all: `monitor.build_reference` keeps
only features with at least three distinct decile edges, which removes it and every binary indicator (the five type
one-hots, `destIsNew`, `destIsMerchant`, `origEmptiedOut`): 9 features dropped silently, on top of the 6 the
monitor excludes by design (time index and cumulative counts), so 13 of 28 are watched
(`test_monitor_reference_watches_the_transaction_type_mix`, strict xfail). The evasions are, by construction,
transactions that look ordinary, and at 5% of a window they move no PSI past the warn line. *Directionally
suggestive* (one reference, 200 windows per cell, synthetic traffic); "slow drift under the thresholds" needs no
slowness here, since even a fast attack stays under them.

## 5. Claims invalidated

| Published claim | Where | What happens with a realistic or adaptive attacker | Strength |
|---|---|---|---|
| "49% of detected frauds can be hidden with consistent edits under 10% relative change" | README, `reports/counterfactual.md`, THREAT_MODEL | none of the 53 published flips is a transaction that can exist; with realistic actions 1.9% [0, 5.7] are within 10%, and the attacker keeps a median 46% of the amount | statistically convincing |
| "against the full stack 34% within 10%"; "the review band and OOD detector add real protection" | `reports/counterfactual.md` | 3 of 51 published full-stack flips can exist and none is within 10%; against an adaptive attacker who splits and uses fresh mules the deployed stack lets 69% of the money through (white-box), 50% with no queries at all (transfer) | convincing for the direction; loss shares directionally suggestive |
| "`small_amounts` cuts recall 91% -> 22%" read as a measure of the risk | README, robustness report | the recall number survives (0.231), but such an attacker moves 5% of the money; the attacks that matter (same-hour bursts, fresh mules) are not in the suite and move 30-69% | convincing |
| "adversarial training recovers 78%" read as robustness | README, robustness report, THREAT_MODEL | 69% against realistic `small_amounts`, and 44% when `small_amounts` is held out of training (E4); worse than no hardening against a fresh-mule transfer (+31 pts [+19, +45] success at the raw threshold); against the adaptive white-box no detectable gain for the model alone, and none at all once the band is refit as the release process requires | convincing |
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
  destinations are mostly new too, so "new payee" carries no risk signal here, which it would on real data; no
  legitimate origin repeats within a day, so the velocity envelope is degenerate. Real PaySim was not available.
- **The booking rule.** Inheriting the original transaction's destination booking is a modelling choice
  (section 2). If instead a fresh mule at the same bank is booked consistently, attacks get easier (the
  UNRESTRICTED tier in E7 bounds it).
- **58 test frauds.** Loss shares are dominated by a few large frauds (six hold 55% of all fraud money, the two
  largest 30%) and have wide intervals (e.g. 69% [46, 95]); the per-fraud shares and the paired comparisons are
  tighter. Seeds were 3-5 per stochastic level.
- **The attacker's knowledge.** The surrogate is trained on a draw of the same generator, which is generous;
  black-box queries are assumed to be possible without burning the victim's account (probing from the
  attacker's own accounts or a sandbox). With decision feedback from real attempts only, an attacker gets one try
  per account, which is the L3 transfer row.
- **The grid.** White-box results are the best plan within a 1,272-plan grid per fraud: a lower bound on what a
  white-box attacker can do (finer amounts or more pieces would do at least as well).
- **Serving path.** All attacks were scored with feature-store history from the full ledger. The API computes
  history from the request alone (AUD-25), under which the mule signal is gone for every request and the fresh-mule
  lever is free.
- **Surrogate build.** The surrogates were built before the first commit, with `adaptive_attack.build_surrogate`,
  `refit_decision` and `attacker_world` identical to commit 879b5e7. The build imported `adversarial.py` before this
  branch fixed it, so the surrogates' hardened copies were trained with the published attack code, which is also
  how the target's `hardened.joblib` was trained; E4's retrains use the fixed attacks.

## 8. Recommended next steps (proposals; none implemented here except the bug fixes)

1. **Evaluate robustness against adaptive attackers, in money.** Make the plan-grid white-box and the surrogate
   transfer (`adaptive_attack.py`) the release gate's robustness check instead of `combined`, report the loss share
   and full-amount evasion, and keep the scripted attacks only as regression checks.
2. **Velocity at serving time.** Count an account's transactions in the same hour that arrived earlier
   (a sequence number or a timestamp finer than the hour), and add per-account short-window amount totals, so a
   burst cannot hide inside one step. Retrain with the same definition.
3. **Treat new payees and first-time large transfers explicitly** (a payee-age feature and a rule: the first
   transfer to a payee above an amount goes to review), since the destination-history signal is what a fresh mule
   removes. Evaluate on a destination-grouped split (AUD-08).
4. **Do not refit the review band by a cost tie-break.** When validation cannot distinguish band edges, choose
   the least permissive one (or fix the auto-allow edge across model versions), and give the band and the OOD
   override one shared review budget (AUD-26). Report each operating point's review load next to its robustness.
5. **Adversarial training on the adaptive attacker's plans**, evaluated with attacks held out by lever (fresh
   mule, bursts, slow splits), not by script, and on seeds. E4's first version (realistic scripted plans) already
   halves full-amount evasions against the white-box attacker (24% vs 44%, three seeds) at a smaller clean-recall
   cost than legacy hardening; its review load and its behaviour on held-out levers are untested.
6. **Define review overflow.** The queue is over a 1% capacity on most days at baseline; decide what happens to
   unreviewed cases, order the queue by risk rather than arrival, and rate-limit OOD-forced reviews per account.
7. **Monitor what an attacker changes**: binary indicators (type mix, new payees) and short-window velocity, which
   the reference currently drops (`test_monitor_reference_watches_the_transaction_type_mix`).

## 9. Reproduction

From the worktree root, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`:

```
bash scripts/sprint/a04-redteam/run_all.sh surrogates e1 e3 e5 e6      # E4 and E7 below
$PY scripts/sprint/a04-redteam/e7_tiers.py
$PY scripts/sprint/a04-redteam/e4_hardening.py --seed 0 --variants all holdout:small_amounts holdout:split_transaction holdout:partial_drain realistic
$PY scripts/sprint/a04-redteam/e4_hardening.py --seed 1 --variants all holdout:small_amounts realistic
$PY scripts/sprint/a04-redteam/record.py                      # one registry record per headline experiment
$PY -m pytest -q tests/test_sprint_redteam.py
```

Run times on the shared 8-core machine (heavily loaded by other sessions, load averages up to 300, swap nearly
full): surrogates 13 min (peak RSS 449 MB), E1 2 min, E3 6 min, E5 10 min, E6 20 s, E7 2.5 min, E4 32 min for seed 0
(five variants); an exploratory full-grid white-box run peaked at 427 MB. A second hardening seed was run for three
variants; a third was dropped for time under that load.
