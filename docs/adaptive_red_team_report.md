# Adaptive red team: the deployed fraud decision against a realistic, informed attacker

_Sprint specialist A04 (adversarial ML red team), branch `sprint/a04-redteam`. All results are on the synthetic
PaySim-shaped data from `fraud_detection.synth` (300,000 rows, 0.13% fraud, 58 test frauds). They describe this
generator and this pipeline, not fraud in general (audit AUD-20)._

<!-- RESULTS -->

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
| split_transaction | **100%** | every piece carries its parent's history (47); destination books (11); 3 one-cent overdrafts in other seeds | 0.586 | **0.714 [0.690, 0.724]** | 0.007 / **0.969** / 0.024 | 100% | 0.2% / 33.7% |
| combined | 81% | destination books | 0.617 | 0.886 (= partial_drain) | 0.245 / 0.697 / 0.059 | 95% | 1.0% / 3.7% |
| (clean) | 0% | | 0.914 | 0.914 | 0.207 / 0.741 / 0.052 | 100% | 2.1% / 2.2% |

Hardened model (`hardened.joblib`) caught under small_amounts: 0.776 published, **0.690 [0.655, 0.707]** realistic.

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
  transaction that could exist (`fragile_and_valid_share` 0.0). The amount action is broken twice over: its grid
  starts at zero (12 of 53 model flips and 21 of 51 full-stack flips "send nothing", which is also what AUD-13's
  "half the full-stack flips zero a field" was), and it re-books a frozen customer destination as old + amount, so
  it grants the AUD-15 capability even when `newbalanceDest` is not the edited field
  (`test_published_counterfactual_amount_edit_rebooks_a_frozen_destination`).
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
  stack's on 91-96% (hardened: 85-90%). Score access is not more useful than decision access here; the decision
  (allowed / review / blocked) already tells the attacker what matters.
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
