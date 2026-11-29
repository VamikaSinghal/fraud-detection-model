# Operational realism audit (sprint a06-operations)

_Sprint agent A06 (fraud operations), branch `sprint/a06-operations-r2`. All numbers are on synthetic
PaySim-shaped data from the project's own generator (`synth.generate`), scored by the deployed bundle
`models/best.joblib` (static study) or by the project's pipeline refitted on a synthetic stream (dynamic study).
Nothing here is evidence about real fraud. Every number comes from a script in `scripts/sprint/a06-operations/` and a
file in `experiments/results/a06-operations/`; commands are in section 6.10. The work was interrupted twice by
machine restarts and resumed each time: what that means for each result file is in section 4._

## 1. Summary

The question: does the deployed decision rule (`predict.score`: calibrated score, review band [0.0091, 0.9), block
above, every out-of-distribution row forced to review) optimise outcomes once review is an operation (finite
analysts, fallible verdicts, an order and an overflow rule), a missed fraud costs its amount, and labels arrive the
way a bank receives them?

**No, and the size of the gap turns on one number the project has never measured: how often an analyst gets a case
wrong when the model is already sure.** Under the project's own analyst model (the same error rate on every reviewed
case, `policy.analyst_sweep`) the deployed rule costs more than the plain threshold in every operating condition
tested with analysts below about 93% accuracy (count costs) or 97% (money costs). If analysts never err on cases the
model calls certain, the deployed rule with a risk-ordered queue ties the plain threshold and the choice hardly
matters. In order of importance:

1. **The deployed rule puts 91% of the fraud money in the review queue and auto-blocks 8%.** On seven fresh months
   it auto-blocks 8.2% [5.3, 11.1] of fraud value where the band alone would block 57.7% [43.8, 71.6] and the plain
   threshold 96.6%. The mechanism is already known (A05-02, verified by the orchestrator: the OOD override pulls
   already-blocked frauds into review); what is new is the value dimension and the reason: the isolation forest calls
   large transactions novel, the generator's frauds are large, so the flagged frauds carry 80.0% [74.7, 85.3] of
   fraud value, and 502 of the 510 rows that were both flagged and scored p >= 0.9 were fraud. Everything below
   follows from this. (Convincing on this generator; on real data "novel" and "fraud" need not coincide.)
2. **With a finite queue the two things the project leaves undefined, the order and the overflow rule, decide the
   outcome** (OPS-02). The deployed rule asks for 123 reviews a day (1.27% of traffic). At a capacity of 1% (97 a
   day) the simplest implementation, arrival order with unreviewed cases released, loses 21.1% [17.5, 24.7] of fraud
   value and costs 6.1 times the plain threshold in money (paired day-block interval [3.6, 11.7]), 1.94 times
   [1.80, 2.10] under the project's count costs. The same queue falling back to the model's own decision loses 8.6%.
   (Convincing inside the simulator; the cost model is an assumption, the ordering of the designs is not sensitive
   to it.)
3. **More analysts is not monotonically better, because the band is inconsistent with its own cost model** (OPS-04).
   Under the project's 10:1 costs and a flat 90% analyst, the cheapest action for a case is review only for
   calibrated p in [0.011, 0.474); the deployed band reviews up to 0.9, and its upper edge is simply where the
   candidate grid ends. So with 90% analysts the deployed rule gets more expensive as capacity grows from 0.5% to
   unlimited (count cost 532 to 764; money cost 3.05M to 3.30M a month). The published "85% break-even" is
   reproduced for the band alone (84.4% [83.4, 85.3]); for the rule as deployed it is 92.8% [92.3, 93.3] (inside
   A05's 0.89-0.94) and 96.9% [93.5, 100.3] under money costs. (Exact for the closed form; convincing for the
   break-evens under the flat analyst model.)
4. **The OOD flag is novelty insurance, and that qualifies A05's "it never pays"** (OPS-07). On clean months it adds
   2,776 reviews a month (76% of all reviews) containing 1.3 frauds. On months where half the frauds are a type the
   model never saw (colluding-merchant PAYMENTs) it sends 55% of them to an analyst; the plain threshold stops 1%,
   and a score-ranked queue of the same size 6%. An override that only escalates (allow to review, never block to
   review) keeps that and costs about half as much as the deployed override on clean months (0.51 [0.40, 0.62],
   paired) (OPS-08; A05 proposed the same variant from count costs). (Suggestive: three months and one constructed
   archetype that inherits the generator's fraud signature.)
5. **An amount-aware expected-loss rule costs about half of the plain threshold on known patterns and is fragile**
   (OPS-09): 0.47 [0.33, 0.77] of the threshold's money cost, 0.56 [0.53, 0.60] under count costs. It is blind to
   the novel type (52% of fraud value lost, as the threshold), worse than the threshold when it optimises the wrong
   loss model (393k against 300k when losses are in fact capped), and worse when analysts are much weaker than it
   assumes. (Convincing on the base months; the fragility is the point.)
6. **Retraining on a bank's raw label stream is unsafe as the pipeline does it** (OPS-05, OPS-06): see section 6.8
   for what was and was not established; it depends on labelling rules that are this audit's assumptions.

Recommendation, under these assumptions: make novelty escalate-only; define the queue (risk order, unreviewed cases
decided by the model, never released); stop the band where review stops paying for the analysts you have, not at the
end of a grid; size capacity to the rule's real demand (about 1.3% of traffic here, not the 0.5% the band was chosen
for); and measure analyst accuracy by score band before believing any of the break-evens, including the ones here.

## 2. What was already known (and is not re-reported as new)

- AUD-09: the headline precision / recall describe the raw threshold, not the deployed three-way rule; on the test
  split the deployed rule auto-blocks 12 of 58 frauds, reviews 43, allows 3, and sends 1.17% of traffic to review.
- AUD-26: the band is chosen for a 0.5% budget and the OOD detector adds its own ~1% on top; the 85% break-even is
  for the band alone; "recompute the policy analysis on the combined rule" (open).
- AUD-36: review is costed as free and perfect; the band is chosen in-sample on validation.
- A05 (`docs/defense_effectiveness_audit.md`, merged; not in `audit_findings.json`), with the orchestrator's
  corrections: with a review cost of 0.25 of a false block and 95% analysts the deployed rule costs more than the
  plain threshold on the test split; with free review it is slightly cheaper; the OOD override moves about 19
  already-blocked frauds and 379 legitimate rows per test split to review and rescues none (A05-02); the deployed
  rule needs analysts of 0.89-0.94 accuracy with free review; the band is one draw of an unstable choice and
  auto-blocks only raw scores >= 0.999 (A05-06); proposals: an allow-only override, and a band chosen for the cost of
  the whole decision (A05-16). A05 states its own limit: "no queue limit, no delay", count costs only, the 45,000-row
  test split.
- RT-10 (`docs/adaptive_red_team_report.md`): the queue is over a 1% capacity on 20 of 31 test days; overflow
  handling is undefined; proposal: define overflow and order the queue by risk.
- AUD-12 / AUD-17: the replay cannot test label latency in a 31-day window; the feedback-loop ranking is not
  established (overlapping intervals, single run).
- Research-novelty audit 4.3-4.4: selective labels, verification latency, learning to defer and cost-sensitive
  deferral under workload limits are established literature. Nothing here is a new method; delayed-feedback bias in
  particular is well known in online advertising and fraud.

What none of these measured, and this audit adds: what the deployed rule costs when the queue is finite, ordered (or
not) and overflows; where the fraud *value* goes and what a missed fraud costs in money; whether the band is
consistent with its own cost model case by case; what the OOD flag does when a genuinely new fraud type appears; and
how retraining behaves on a time-ordered stream with delayed, selective labels.

## 3. Implicit operational assumptions in the current code

| # | Assumption | Where | What the operation actually has |
|---|---|---|---|
| A1 | A review is free: the band is chosen to minimise the cost of automatic decisions only; reviewed rows cost 0 | `calibration.py:49-72` (`selective_table`, `choose_band`); `policy.py:54` (`cost_with_review = band.auto_cost`) | analyst time per case; customer friction while a payment is held (AUD-36 noted "costed as free and perfect") |
| A2 | Review capacity is unlimited: every case in the band (and every OOD case) is reviewed | `predict.py:25-32`, `calibration.py:75` (`decide`); `policy.py:58-79` | a fixed number of analysts per day; the deployed rule's demand is about 1.27% of traffic against a 0.5% budget (AUD-09, AUD-26, RT-10) |
| A3 | The queue has no order, deadline or overflow rule | nowhere defined (`predict.py`, `api.py`); `replay.py:91-95` only counts a backlog whose cases are never resolved | a priority order; an SLA; a default action for cases nobody reviews |
| A4 | Analysts are equally accurate on every case, symmetric between classes, and an analyst error costs what a model error costs | `policy.py:71` (`(1 - a) * (c_fn n_f + c_fp n_l)`) | accuracy that depends on the case; analysts who also see what the model sees |
| A5 | The break-even analysis covers the band only | `policy.py:153-155` (`bundle["review_band"]`, no OOD) | the deployed rule also sends every OOD row to review (AUD-26) |
| A6 | A missed fraud costs 10 false alarms whatever its amount; a false decline costs 1 whatever its amount | `config.py:22-23`; `evaluate.py:31-41` (`tune_threshold`); `calibration.py:44` | loss equal to the amount (capped by liability rules or recoveries); decline cost that grows with the transaction |
| A7 | Novelty overrides a confident block | `predict.py:31-32` ("novelty overrides either automatic decision") | a novel transaction the model is sure is fraud is still fraud (A05-02) |
| A8 | Labels are instant and perfect for flagged rows, absent (or zero) for the rest; there are no chargebacks | `feedback.py:63-84`, `feedback.py:119-121` | analyst verdicts on review day (noisy); chargebacks for most executed frauds after weeks; complaints from some declined customers; "no news" becomes a negative only after a maturity window |
| A9 | "Flagged" means the raw score over the tuned threshold | `feedback.py:120` | the deployed rule labels what it reviews and declines: the band plus OOD rows |
| A10 | Retraining rounds are random subsets of one period, not a time-ordered stream; the threshold is tuned on the original validation split | `feedback.py:97-107` | each retrain sees only the past, with the most recent labels missing or biased, and has to choose its operating points on those labels too |
| A11 | Fraud does not react to the policy | every module except the red-team code | fraudsters move to what gets through |

### The band against its own cost model (exact, no data)

Under the project's own costs (10 per missed fraud, 1 per false alarm, review free) and its own analyst model (an
analyst errs with probability 1 - a on any reviewed case), a case with calibrated fraud probability p costs 10p if
allowed, 1 - p if blocked and (1 - a)(10p + 1 - p) = (1 - a)(1 + 9p) if reviewed. Review is the cheapest action
exactly when

    (1 - a) / (1 + 9a)  <  p  <  a / (10 - 9a)

| Analyst accuracy a | Review region |
|---|---|
| 0.85 (the published break-even) | [0.0173, 0.362) |
| 0.90 | [0.0110, 0.474) |
| 0.95 | [0.0052, 0.655) |
| 0.99 | [0.0010, 0.908) |
| deployed band [0.0091, 0.900) | its lower edge corresponds to a = 0.916, its upper edge to a = 0.989 |

The deployed band's upper edge is where the candidate grid ends (`calibration.py:53`, `his = ... 0.9`), not a cost
trade-off: with review priced as free and perfect (A1) a wider band never has a higher automatic cost, so the widest
band within the budget wins. For any analyst below 98.9% accuracy the top of the band is reviewed at a loss per case
(at a = 0.9, a case at p = 0.8 costs 0.82 to review against 0.20 to block), and the aggregate 85% break-even hides
this by averaging the top of the band, where review loses, with the bottom, where it gains. For an OOD-forced case
with p >= 0.9, review is cheaper than blocking only if a > 1 - (1 - p) / (1 + 9p): a > 0.989 at p = 0.9, and never
at p = 1. `ops_sim.actions("expected_loss", ...)` with count costs is exactly this per-case rule. (On the shipped
model the isotonic map has 12 levels and jumps from 0.867 to 1.0 (A05-06), so "the top of the band" is a handful of
levels; the statement is about the rule, not about a smooth score.)

## 4. Method

**The simulator** (`src/fraud_detection/ops_sim.py`, tests in `tests/test_sprint_ops.py`). A day is a batch. Every
transaction is scored and the policy allows it, blocks it or sends it to review. The queue reviews at most C cases a
day in the policy's priority order; a case nobody reviews by the end of its day (or within `max_wait` days) is
resolved by the overflow rule (`allow`: release it; `block`: decline it; `fallback`: the model's own decision, block
when calibrated p >= 0.0909). An analyst errs on a reviewed case with probability 1 - a ("flat", the project's own
model in `policy.analyst_sweep`) or (1 - a) * sqrt(4p(1 - p)) ("clear cases": analysts never err where the model is
certain and err most at p = 0.5). Every transaction ends in exactly one of six terminal states (auto allow / block,
review release / block, overflow allow / block). The tests check conservation, the daily capacity, the maximum
wait, the priority order, that the expected-cost mode equals the mean of sampled analyst verdicts, that no label is
visible before it arrives, and that with unlimited capacity, the band alone and the 10:1 count costs the simulator
reproduces `policy.analyst_sweep` exactly.

**Costs.** Two models, stated before any run; both are assumptions.

- `count` (the project's own, `config.py:22-23`): 10 per executed fraud, 1 per declined legitimate transaction,
  review free. A variant charges 0.25 per review (A05's assumption).
- `money` (an operational default): an executed fraud loses its amount; a declined legitimate transaction costs
  20 + 2% of its amount (service contact, churn risk, lost margin); a review costs 10 (analyst time); a reviewed
  legitimate customer costs 5 (friction). Variants: loss capped at 10,000 (liability rules, recoveries); decline
  cost x4; review cost 50.

Costs are expectations over analyst verdicts (exact, because the queue does not depend on what analysts decide), so
policy comparisons carry no analyst sampling noise; only the data varies.

**Policies.** Operating points are the deployed bundle's, chosen on validation by the pipeline; nothing is fitted on
the evaluation months.

| Policy | Allow / block / review | Queue order | Unreviewed case |
|---|---|---|---|
| `allow_all` | allow everything | - | - |
| `threshold` | block raw p >= 0.6053 (the headline rule, `evaluate.py`) | - | - |
| `threshold_cal` | block calibrated p >= 0.0909 (the model deciding the band itself) | - | - |
| `deployed_fifo` | the deployed rule: review in [0.0091, 0.9), block above, OOD forces review (`predict.score`) | arrival | overflow rule |
| `deployed_risk` / `deployed_value` | the same | raw score / calibrated p x amount | overflow rule |
| `band_only` | the deployed rule without the OOD override | raw score | overflow rule |
| `escalate_risk` | OOD may raise an allow to a review but never turn a block into one | raw score | overflow rule |
| `topk` | block calibrated p >= 0.9; the day's top C of the rest by score are reviewed | raw score | model decision |
| `expected_loss` | per transaction the cheapest of allow (p L), block ((1-p) D) and review (its cost plus expected analyst error, believing analysts are 90% accurate); review priority = the saving | saving | model decision |
| `random_audit` | `deployed_risk` plus 1% of would-be-allowed rows, reviewed with spare capacity only | raw score; audits last | allowed |
| `review_random` | review C random transactions, allow the rest | random | allowed |

`expected_loss` optimises the cost model it is scored on (it knows the business's costs; that is its point).
`expected_loss_fixed` keeps the default money model while being scored under the other money models.

**Static data.** The static study scores *fresh* 31-day months from the project's generator (300,000 rows, about
9,680 transactions and 12.6 frauds a day) with seeds the model never saw: 1001-1007 (base, 0.13% fraud), 2001-2003
(surge: fraud tripled to 0.39% against the same staffing; the prevalence-change scenario), 3001-3003 (novel: half the
frauds become colluding-merchant PAYMENTs, a type the generator never labels as fraud). Account history is recomputed
on each month. Fresh months avoid the much-reused test split (AUD-23) and give a realistic daily volume (the test
split is a 15% sample of each day; it is used here only to cross-check the decision composition against AUD-09).
Capacity is a share of the month's mean daily volume (1% = 97 reviews a day). Intervals: t-intervals over months (7
base months; 3 surge or novel months, which is a range more than an interval) and, for paired policy comparisons, a
day-block bootstrap of the ratio of summed costs over the (month, day) blocks (217 for the base months, 93 for surge
and novel; 2,000 replicates).

**Dynamic study** (`ops_sim.run_dynamic`, `scripts/sprint/a06-operations/dynamic_labels.py`). A 240-day stream of
31-day months from the same generator (2,000 transactions a day, 0.13% fraud, about 2.6 frauds a day, so the volume
is subsampled relative to the static months; seeds 0-2), absolute-time features dropped (AUD-07). A first model is
trained on the 60 warm-up days with every label; from then on the pipeline (the tuned HGB on all frauds and 10% of
legitimate rows, isotonic calibration, the cost threshold, the review band within a 0.5% budget, the OOD detector)
is refitted every 14 days on the labels known that day, the latest quarter of the training rows choosing the
operating points. From day 90 half the frauds are colluding-merchant PAYMENTs. Labels follow a bank's process
(`LabelProcess`): the analyst's verdict on review day; a chargeback `delay` days after an executed fraud for 90% of
victims; a complaint from 30% of declined legitimate customers within 2 days; an undisputed decline recorded as
fraud after 7 days; "no news" legitimate after 60 days. These five rules and their parameters are this audit's
assumptions, not measurements and not something the repository implements. `train_on="matured"` trains only on rows
older than 60 days. `flagged_only` and `implicit_negative` reproduce `feedback.py`'s assumptions (A8, A9). Policy
`deployed_risk`, capacity 1% (20 reviews a day), 90% flat analysts, overflow to the model's decision. Outcomes are
from sampled analyst verdicts with random numbers common to every run of a seed.

**Provenance and the interruptions.** Three sessions produced this audit; two were cut off by machine restarts.
(a) The first session committed the simulator and ran the static study and most of part d1. Its static result files
had lost the overflow-rule column to a name collision in the script; the second session fixed that and re-ran
`static_policies.py --months 7` unchanged otherwise. According to the second session's notes, `composition.csv` was
byte-identical to the interrupted run's file and every shared column of `grid.csv.gz` had the same checksum. This
third session did not re-run the static study: it re-read every static number in this document against the summary
tables (which `analyze.py` regenerates from the static files) and ran the simulator's tests. (b) Part d1 was run in
three pieces: seeds 0 and 1 and four configurations of seed 2 in the first session, nothing more before the second
restart, and the remaining eight configurations of seed 2 in this session (`dynamic_labels.py --resume` keeps
finished (configuration, seed) pairs and runs only the missing ones). Part d3 was run in the second session for
seed 0 (four of five configurations) and completed here for all three seeds. Parts d2 and d4 were run entirely in
this session. Runs are deterministic given configuration and seed: part d3 re-runs two d1 configurations for all
three seeds and `analyze.py` checks that they reproduce d1's rows exactly, across sessions and machine restarts
(table `D3_reproducibility`; section 6.8). The only simulator change between the first session's rows and the later
ones is the `confirm_declines` switch (default: the old behaviour). (c) According to the first session's notes,
month 1001 was used for a smoke run while the policy list was being finalised (`escalate_risk` and `threshold_cal`
were added after it); every paired comparison is therefore also computed without it (`T3_paired.csv`, column
`excluded`): no point estimate changes side, and two marginal money intervals widen to include 1 (6.2).

## 5. Findings

Severity is for the deployed system as specified (synthetic data). "New" means not reported by an earlier audit or
sprint document; findings that confirm or extend A05 or RT-10 say so.

| ID | Severity | Finding | Evidence (synthetic) | Strength | Reproduction | Status |
|---|---|---|---|---|---|---|
| OPS-01 | HIGH | The OOD override (`predict.py:31-32`) turns confident automatic blocks into reviews, and those frauds carry most of the fraud money: 91% of fraud value waits for an analyst | 7 fresh months: fraud value auto-blocked 8.2% [5.3, 11.1] (per month 4-14%) vs 57.7% [43.8, 71.6] band alone (40-80%) and 96.6% threshold; 63-82 frauds a month with calibrated p >= 0.9 are OOD-flagged and reviewed instead of blocked (502 of 510 such rows are fraud); flagged frauds carry 80.0% [74.7, 85.3] of fraud value; test split: 12 / 43 / 3 frauds (= AUD-09), 5.0% / 92.9% / 2.1% of value | convincing on this generator; unsupported for real data | `static_policies.py`; `static/composition.csv`; T1; strict xfail `test_novelty_never_turns_a_confident_block_into_a_review` | open; mechanism confirmed_prior (A05-02), value share and cause new |
| OPS-02 | MEDIUM | With finite capacity the undefined queue order and overflow rule decide the outcome; arrival order with release is the worst held-queue design in every scenario, cost model and analyst model tested | capacity 1% (97/day vs demand 123), 90% analysts, money: loss share 21.1% [17.5, 24.7] (FIFO, release) vs 8.6% [7.6, 9.5] (FIFO, model decides) vs 9.5% (risk order) vs 3.4% threshold; FIFO+release / threshold cost 6.1 [3.6, 11.7] money, 1.94 [1.80, 2.10] count, 3.4 [3.1, 3.8] capped; at 0.1% capacity FIFO+release loses 86% | convincing inside the simulator | T2, T3, T5 | open; new quantification (RT-10 flagged "overflow undefined") |
| OPS-03 | MEDIUM | The published 85% break-even is for the band alone; the deployed rule needs about 93% accurate analysts to beat the plain threshold under the project's 10:1 count costs with unlimited free review, about 97% under the money model | count, unlimited capacity, flat analysts: band alone 84.4% [83.4, 85.3], deployed 92.8% [92.3, 93.3], escalate-only 91.9% [91.3, 92.4]; money: deployed 96.9% [93.5, 100.3], escalate 94.8%, band 95.3% (wide) | convincing (count); suggestive (money) | T6 | open; confirms A05 (0.89-0.94) on fresh months, money figure new |
| OPS-04 | MEDIUM | The band's upper edge is the end of the candidate grid, not a cost trade-off; per case the band is consistent with its own cost model only for analysts >= 98.9% accurate, so with 90% analysts more review capacity raises cost | exact derivation (section 3); deployed, risk order, model fallback: count cost 532 at 0.5% capacity, 683 at 1%, 764 unlimited; money 3.05M, 3.23M, 3.30M; FIFO with block-on-overflow loses 1.1% of fraud value at 0.1% capacity and 9.5% unlimited | exact (closed form); convincing (simulation, flat analysts) | section 3; T4, T5 | open; new (A05-16 proposes the remedy) |
| OPS-05 | MEDIUM | Refitting the pipeline (model, threshold, band) every 14 days on every label a bank has that day produced a runaway false-decline loop in all 8 seed-runs | 240-day stream: false declines per 28 days grew from about 50-70 to 870-4,900 (peak window, by seed and delay); wrong training labels grew to 1,070-5,860; the tuned threshold collapsed from 0.87 to about 0.02 (seed 0); training on matured labels only stayed at 19-80 per window | see 6.8 | `dynamic_labels.py --parts d1 d3`; D1, D3 | open; new for this project (a hypothetical loop: the repository has no such retraining job); mechanism known in the delayed-feedback literature |
| OPS-06 | MEDIUM | `feedback.py`'s ranking of labelling policies does not carry over to the deployed rule on a time-ordered stream | late novel-type stop rate: oracle 0.78 / 0.83 / 0.77, implicit negatives 0.76 / 0.80, flagged-only 0.30 / 0.31, never retraining 0.62 / 0.57 / 0.56 (per seed); `feedback.py` reports oracle 0.72 > flagged-only 0.62 > implicit negatives 0.57 | suggestive (2-3 seeds, consistent sign) | D1 | open; new (AUD-17 already showed the published ranking is within noise) |
| OPS-07 | MEDIUM | The OOD flag's value is novelty insurance: on clean months it buys almost nothing, on a never-seen fraud type it is the only component that reaches it | clean: 2,776 extra reviews a month for 0-2 frauds; novel months: 51-58% of colluding-merchant frauds reach review (threshold blocks 0-6 of ~190; a same-size score-ranked queue reaches 6-7%); money cost at 1% capacity 3.2M (escalate) / 3.7M (deployed) vs 14.0M (threshold) | suggestive (3 months, one constructed archetype) | T1, T8, T11 | open; new; qualifies A05-02 ("paid in no condition tested") |
| OPS-08 | MEDIUM | An escalate-only override (novelty may raise allow to review, never unblock) was never worse than the deployed override and much cheaper under flat analysts | capacity 1%, 90% flat analysts, money, escalate / deployed: base 0.51 [0.40, 0.62] (1.65M vs 3.23M); count 0.91 [0.90, 0.92]; surge 3.69M vs 8.27M; novel 3.21M vs 3.75M; with clear-case analysts the two tie (1.05M base, 1.50M novel) | convincing (base); suggestive (surge, novel) | T2, T3, T8, T9 | proposal; extends A05's allow-only variant to money and finite capacity |
| OPS-09 | MEDIUM | Amount-aware expected-loss decisions cost about half of the plain threshold on known patterns, but are fragile: blind to novelty, worse than the threshold when the loss model is wrong or analysts are much worse than assumed | base, 1% capacity, vs threshold: money 0.47 [0.33, 0.77] (0.49M vs 1.05M), count 0.56 [0.53, 0.60], capped 0.65 [0.60, 0.70]; novel months 13.9M (52% of value lost); optimising uncapped losses when they are capped: 393k vs 300k; 60% analysts: 771 vs 588 (count), 1.31M vs 1.05M (money) | convincing (base); fragility shown by construction | T2, T3, T4, T7, T8 | proposal (with caveats); new |
| OPS-10 | LOW | Capacities of 5-20% of daily volume never bind for the deployed rule (its demand is about 1.27%); the operationally relevant range is 0.1-1.3% | review share 1.24-1.31% on the 7 base months; T4 identical from 2% up | convincing | T1, T4 | informational |
| OPS-11 | LOW | A 1-3 day review SLA absorbs day-to-day variation near capacity, but cannot fix a queue that is over capacity on average | FIFO+release at 1.25% capacity: loss 12.9% (same day) to 9.5% (3-day wait, 0.26 days mean wait per reviewed legitimate customer); at 1% capacity 21.1% to 15.3% with 2.7 days mean wait | convincing inside the simulator | T10 (`static/latency.csv`) | informational |

## 6. Experiments

Tables are condensed from `experiments/results/a06-operations/summary/*.csv` (written by `analyze.py`); the file name
is given with each. Unless stated: base scenario, seven fresh months, mean with a t-interval over months in brackets,
money in thousands per month, flat analysts at 90%, capacity 1% of daily volume (97 reviews a day). A month has
300,000 transactions and 390 frauds worth 29.7M [19.4M, 39.9M] (fraud amounts are heavy-tailed, which is why money
intervals over months are wide and the paired day-block ratios are the comparisons to read).

### 6.1 Where the frauds and the fraud money go (T1_composition)

| Rule | Fraud value auto-blocked | In review | Auto-allowed | Frauds blocked / reviewed / allowed (of 390) | Reviews a day | Share of traffic reviewed |
|---|---|---|---|---|---|---|
| deployed (`predict.score`) | 8.2% [5.3, 11.1] | 91.4% [88.5, 94.3] | 0.4% [0.3, 0.6] | 94.4 / 283.0 / 12.6 | 122.8 | 1.27% [1.25, 1.29] |
| escalate-only override | 57.7% [43.8, 71.6] | 41.9% [28.1, 55.7] | 0.4% [0.3, 0.6] | 166.1 / 211.3 / 12.6 | 120.5 | 1.24% [1.22, 1.27] |
| band alone | 57.7% [43.8, 71.6] | 40.7% [27.6, 53.8] | 1.6% [0.3, 2.9] | 166.1 / 210.0 / 13.9 | 30.9 | 0.32% [0.31, 0.33] |
| plain threshold | 96.6% [92.9, 100] | 0 | 3.4% [-0.4, 7.1] | 365.0 / 0 / 25.0 | 0 | 0 |
| deployed, project test split (58 frauds) | 5.0% | 92.9% | 2.1% | 12 / 43 / 3 (AUD-09's count) | 17.0 | 1.17% |

Inside the deployed rule's queue: OOD-forced rows are 76.1% [75.5, 76.7] of the reviews and 3.6% [3.4, 3.9] of them
are fraud, against 19.6% [18.8, 20.4] of the band's own reviews. Per month the override takes 71.7 frauds (63-82) and
1.1 legitimate rows (0-4) that the band would have blocked (calibrated p >= 0.9) and sends them to review: 502 frauds
and 8 legitimate rows over the seven months. Below the band it adds 2,776 reviews a month containing 1.3 frauds
(0-2): a fraud rate of 0.046% [0.014, 0.077], ten times the 0.004% of unflagged rows below the band and still about
one fraud per 2,100 reviews.

### 6.2 The policies at the reference condition (T2_reference_*, T3_paired)

Money costs (total = fraud loss + decline cost + review cost + friction):

| Policy | Unreviewed case | Total cost (k) | Fraud value lost | Frauds executed | False declines | Reviews a day | Unreviewed a day |
|---|---|---|---|---|---|---|---|
| expected loss | model | 487 [361, 613] | 0.5% [0.1, 1.0] | 13.0 | 422 | 49 | 0 |
| plain threshold | - | 1,047 [151, 1,944] | 3.4% [-0.4, 7.1] | 25.0 | 338 | 0 | 0 |
| top-k by score | model | 1,389 [1,081, 1,696] | 4.4% [3.0, 5.8] | 26.9 | 283 | 97 | 0 |
| band alone | any | 1,612 [1,002, 2,222] | 5.6% [3.3, 7.9] | 34.9 | 79 | 31 | 0 |
| escalate-only, risk order | model or release | 1,652 [1,324, 1,979] | 4.6% [3.1, 6.1] | 33.7 | 282 | 97 | 23.9 |
| deployed, arrival order | model | 2,951 [1,937, 3,965] | 8.6% [7.6, 9.5] | 38.6 | 326 | 97 | 26.1 |
| deployed, risk order | model or release | 3,229 [2,176, 4,281] | 9.5% [9.2, 9.8] | 40.9 | 274 | 97 | 26.1 |
| deployed, arrival order | block | 3,614 [2,622, 4,606] | 8.3% [7.6, 8.9] | 35.9 | 1,039 | 97 | 26.1 |
| deployed, risk order | block | 3,785 [2,736, 4,835] | 9.5% [9.2, 9.8] | 40.9 | 1,084 | 97 | 26.1 |
| deployed, arrival order | release | 6,434 [4,870, 7,998] | 21.1% [17.5, 24.7] | 85.9 | 280 | 97 | 26.1 |
| review 1% at random | - | 29,488 | 99.2% | 387.0 | 290 | 94 | 0 |
| allow everything | - | 29,664 | 100% | 390 | 0 | 0 | 0 |

`deployed_value` (queue ordered by p x amount) and `random_audit` (a 1% audit with spare capacity only: there is
none at this capacity) give the same numbers as `deployed_risk`. With arrival order and release, 50 frauds a month
worth 3.6M (12% of fraud value) are among the cases nobody reviewed.

Count costs (10 per executed fraud, 1 per false decline, review free): expected loss 330 [280, 380]; band alone
428 [380, 475]; top-k 552 [524, 580]; plain threshold 588 [529, 646]; escalate-only 619 [576, 663]; deployed, risk
order 683 [640, 727]; deployed, arrival order with model fallback 712 [676, 748], with release 1,138 [1,079, 1,197],
with block 1,398 [1,342, 1,453]; allow everything 3,900.

Paired cost ratios (day-block bootstrap over 217 base days, 2,000 replicates; a ratio below 1 favours the first
policy). Without month 1001 every point estimate stays on the same side of 1, and two money intervals that barely
exclude 1 here include it: band alone / threshold becomes 1.50 [0.97, 2.51] and escalate-only / threshold
1.49 [0.93, 2.79] (`T3_paired.csv`). Those two comparisons are suggestive, not convincing.

| Comparison | Money | Count | Money, loss capped at 10k |
|---|---|---|---|
| deployed, arrival order, release / threshold | 6.14 [3.64, 11.69] | 1.94 [1.80, 2.10] | 3.38 [3.08, 3.77] |
| deployed, risk order / threshold | 3.08 [1.83, 5.94] | 1.16 [1.11, 1.22] | 2.25 [2.07, 2.45] |
| arrival order, release / risk order | 1.99 [1.70, 2.37] | 1.67 [1.58, 1.76] | 1.51 [1.43, 1.58] |
| band alone / threshold | 1.54 [1.05, 2.45] | 0.73 [0.69, 0.77] | 0.93 [0.86, 1.01] |
| escalate-only / threshold | 1.58 [1.03, 2.78] | 1.05 [1.01, 1.11] | 2.04 [1.89, 2.23] |
| escalate-only / deployed (both risk order) | 0.51 [0.40, 0.62] | 0.91 [0.90, 0.92] | 0.91 [0.90, 0.92] |
| expected loss / threshold | 0.47 [0.33, 0.77] | 0.56 [0.53, 0.60] | 0.65 [0.60, 0.70] |
| top-k / threshold | 1.33 [0.86, 2.33] | 0.94 [0.89, 0.99] | 1.22 [1.13, 1.34] |

Reading: the deployed rule costs more than the plain threshold under all three cost models at 90% flat analysts
(convincing). The band alone is cheaper than the threshold under count costs, as the project says, and not under
money costs, where its reviewed frauds are large. The escalate-only override halves the deployed rule's money cost,
but only 9% of its count or capped cost: the saving is the handful of very large frauds the override would have put
in front of a fallible analyst.

Arrival order with model fallback (8.6% of value lost) does slightly better than risk order (9.5%). That is not an
argument for arrival order: under the flat analyst model a case the model would block is better left to the model
than shown to a 90% analyst, and arrival order happens to leave some such cases unreviewed. With clear-case analysts
the two tie (6.6).

### 6.3 Capacity x analyst accuracy (T4_capacity_accuracy_*, T12_components)

Total money cost (k per month), flat analysts:

| Policy | Capacity | a = 0.75 | 0.90 | 0.95 | 1.00 |
|---|---|---|---|---|---|
| deployed, arrival order, release | 0.25% | 24,525 | 23,785 | 23,538 | 23,292 |
| | 0.5% | 20,299 | 18,553 | 17,971 | 17,388 |
| | 1% | 10,465 | 6,434 | 5,090 | 3,746 |
| | 2% | 7,995 | 3,315 | 1,756 | 196 |
| | unlimited | 7,980 | 3,296 | 1,735 | 174 |
| deployed, risk order, model fallback | 0.25% | 7,355 | 3,300 | 1,948 | 596 |
| | 0.5% | 7,405 | 3,045 | 1,592 | 139 |
| | 1% | 7,829 | 3,229 | 1,695 | 162 |
| | 2% and above | 7,979 | 3,296 | 1,735 | 174 |
| escalate-only, risk order, model fallback | 0.25% | 3,385 | 1,701 | 1,140 | 578 |
| | 0.5% | 3,485 | 1,480 | 812 | 144 |
| | 1% | 3,880 | 1,652 | 909 | 166 |
| | 2% and above | 4,016 | 1,713 | 945 | 177 |
| band alone | 0.5% and above | 3,318 | 1,612 | 1,043 | 474 |
| top-k by score | 1% | 3,319 | 1,389 | 745 | 102 |
| expected loss | 0.25% | 780 | 455 | 346 | 238 |
| | 1% and above | 901 | 487 | 349 | 211 |
| plain threshold | any | 1,047 | 1,047 | 1,047 | 1,047 |

The cheapest policy per cell (`T4_best_money.csv`, 9 capacities x 6 accuracies) is expected loss for every analyst
accuracy from 0.75 to 0.95, the plain threshold at 0.60 (except at 0.1% capacity), and a review-heavy rule (deployed
or top-k) only with perfect analysts and a capacity of 0.5% or more. Under count costs the pattern is the same
(`T4_best_count.csv`). Capacities from 2% up change nothing for any policy except top-k, which fills whatever it is
given and gets worse (8.0M at unlimited capacity with 90% analysts): the 5%, 10% and 20% capacities in the brief
never bind for the deployed rule (OPS-10).

The components behind three of those rows (`T12_components.csv` has every row, with intervals):

| Policy | Capacity | Accuracy | Fraud value lost | Fraud loss (k) | False declines | Decline cost (k) | Review cost (k) | Friction (k) |
|---|---|---|---|---|---|---|---|---|
| deployed, arrival order, release | 0.25% | 0.90 | 77.8% [70.6, 85.1] | 23,696 | 72 | 77.8 | 7.4 | 3.5 |
| | 1% | 0.75 | 32.9% [30.0, 35.7] | 9,639 | 694 | 782.8 | 30.0 | 13.8 |
| | 1% | 0.90 | 21.1% [17.5, 24.7] | 6,075 | 280 | 314.6 | 30.0 | 13.8 |
| | 1% | 1.00 | 13.2% [9.1, 17.4] | 3,700 | 3 | 2.5 | 30.0 | 13.8 |
| | unlimited | 0.90 | 9.5% [9.2, 9.8] | 2,850 | 355 | 391.0 | 38.1 | 17.6 |
| deployed, risk order, model fallback | 0.25% | 0.90 | 11.0% [9.6, 12.5] | 3,266 | 62 | 23.5 | 7.4 | 2.3 |
| | 1% | 0.75 | 23.3% [22.5, 24.0] | 6,951 | 682 | 834.7 | 30.0 | 13.6 |
| | 1% | 0.90 | 9.5% [9.2, 9.8] | 2,850 | 274 | 335.4 | 30.0 | 13.6 |
| | 1% | 1.00 | 0.4% [0.3, 0.6] | 116 | 3 | 2.5 | 30.0 | 13.6 |
| | unlimited | 0.90 | 9.5% [9.2, 9.8] | 2,850 | 355 | 391.0 | 38.1 | 17.6 |
| expected loss | 1% | 0.75 | 1.0% [0.0, 2.0] | 278 | 649 | 599.3 | 15.3 | 7.6 |
| | 1% | 0.90 | 0.5% [0.1, 1.0] | 141 | 422 | 323.6 | 15.3 | 7.6 |
| | 1% | 1.00 | 0.2% [0.1, 0.3] | 49 | 271 | 139.9 | 15.3 | 7.6 |

Review time and friction are small next to the other two terms in every cell (at most 56k of a 3.3M total): at these
prices the cost of a review is not the analyst's time, it is the analyst's error. Under the flat model 90% analysts
wrongly decline about 10% of the 2,700 legitimate customers they review a month, which is where the deployed rule's
false declines come from (274-355 against 3 with perfect analysts). The expected-loss rule lowers fraud loss by
declining more legitimate transactions itself (422 against the threshold's 338).

Label delay does not enter these tables: with a fixed model, when a label arrives changes nothing about a decision.
Its effect is through retraining (6.8), where chargeback delays of 7, 30 and 60 days were crossed with the label
regime at a capacity of 1% and, for three regimes, unlimited capacity; the full capacity x accuracy x delay cube was
not run.

### 6.4 Overflow rule x queue order, and review latency (T5_overflow_order, T10_latency)

Share of fraud value lost, 90% flat analysts:

| Queue | Unreviewed case | 0.1% | 0.25% | 0.5% | 1% | 2% | unlimited |
|---|---|---|---|---|---|---|---|
| deployed, arrival order | release | 85.8% | 77.9% | 58.5% | 21.1% | 9.6% | 9.5% |
| | model decides | 4.0% | 4.7% | 5.8% | 8.6% | 9.5% | 9.5% |
| | block | 1.1% | 2.0% | 4.1% | 8.3% | 9.5% | 9.5% |
| deployed, risk order | release | 23.6% | 11.1% | 9.5% | 9.5% | 9.5% | 9.5% |
| | model decides | 10.9% | 11.0% | 9.5% | 9.5% | 9.5% | 9.5% |
| | block | 8.0% | 9.4% | 9.5% | 9.5% | 9.5% | 9.5% |
| escalate-only, risk order | release | 14.4% | 6.0% | 4.6% | 4.6% | 4.6% | 4.6% |
| | model decides | 6.5% | 6.0% | 4.6% | 4.6% | 4.6% | 4.6% |

Two things to read. First, release-on-overflow with arrival order is catastrophic below the rule's demand and no
other combination is. Second, the floor every deployed variant converges to, 9.5%, is ten percent of the 91.4% of
fraud value that the deployed rule sends to a 90% analyst plus the 0.4% it allows: more capacity cannot go below it,
only better analysts or a narrower review set can. Blocking on overflow has the lowest fraud loss at low capacity and the highest false
declines (1,039-1,084 a month at 1% capacity against about 280).

A review SLA (a case may wait up to 1 or 3 days; `static/latency.csv`): with arrival order and release, at 1.25%
capacity the loss share falls from 12.9% (same day) to 10.9% (1 day) and 9.5% (3 days, nothing left unreviewed, 0.26
days mean wait per reviewed legitimate customer); at 1% capacity, which is below the mean demand, from 21.1% to 19.5%
and 15.3%, with 16 cases a day still unreviewed and a mean wait of 2.7 days. A backlog absorbs day-to-day variation;
it does not create capacity. With risk order the loss share is 9.5% in every cell.

### 6.5 Break-even analyst accuracy (T6_break_even)

Unlimited capacity; the accuracy at which the rule's expected cost equals the comparison rule's (expected cost is
linear in the analyst error rate, so this is exact per month; mean and t-interval over the seven months):

| Cost model | Analyst model | Band alone | Deployed (band + OOD override) | Escalate-only |
|---|---|---|---|---|
| count (10:1, free review) | flat | 84.4% [83.4, 85.3] | 92.8% [92.3, 93.3] | 91.9% [91.3, 92.4] |
| money | flat | 95.3% [90.3, 100] | 96.9% [93.5, 100] | 94.8% [90.4, 99.3] |
| count | clear cases | 77.4% [75.9, 78.8] | 77.1% [75.7, 78.6] | 77.2% [75.8, 78.6] |
| money | clear cases | 93.6% [86.4, 100] | 90.9% [82.9, 98.9] | 91.0% [82.9, 99.0] |

Against `threshold`; against `threshold_cal` the numbers differ by at most 0.1 point. Under the clear-case model "a"
is the accuracy on the hardest cases (p = 0.5), so those rows are not comparable with the flat rows as numbers; what
they show is that once analysts are reliable on confident cases the OOD override stops mattering (the three columns
agree).

### 6.6 Other cost models and the other analyst model (T7_cost_models, T9_clear_case_analysts)

Mean total cost at the reference condition (count models in cost units, money models in thousands):

| Policy | count | count, review 0.25 | money | money, loss capped 10k | money, decline x4 | money, review 50 |
|---|---|---|---|---|---|---|
| expected loss (optimising the model it is scored on) | 330 | 476 | 487 | 195 | 1,147 | 473 |
| expected loss (always optimising default money) | - | - | 487 | 393 | 1,458 | 548 |
| plain threshold | 588 | 588 | 1,047 | 300 | 1,512 | 1,047 |
| band alone | 428 | 667 | 1,612 | 280 | 1,704 | 1,650 |
| top-k | 552 | 1,304 | 1,389 | 367 | 1,807 | 1,509 |
| escalate-only, risk order | 619 | 1,368 | 1,652 | 613 | 2,686 | 1,772 |
| deployed, risk order | 683 | 1,433 | 3,229 | 674 | 4,235 | 3,349 |
| deployed, arrival order, model fallback | 712 | 1,461 | 2,951 | 655 | 3,969 | 3,071 |
| deployed, arrival order, release | 1,138 | 1,888 | 6,434 | 1,016 | 7,377 | 6,554 |

The ordering "threshold below deployed" holds in all six. What changes with the cost model: the band alone beats the
threshold when losses do not grow with the amount (count, capped) and loses when they do; with a review priced at
0.25 of a false block (A05's assumption) every rule that fills a 1% queue costs more than twice the threshold; and
the expected-loss rule tuned to uncapped losses is worse than the threshold when losses are in fact capped (393
against 300), because it declines large legitimate transactions to protect amounts the bank would not have lost.

With clear-case analysts (no errors where the model is certain) at 90%, money costs: expected loss 255 [197, 312];
top-k 986; deployed arrival order with model fallback 1,029; deployed risk order 1,046 [812, 1,280]; plain threshold
1,047 [151, 1,944]; escalate-only 1,050; band alone 1,340; deployed arrival order with release 4,512 [3,681, 5,342].
So OPS-01, OPS-03 and OPS-08 are statements about analyst error on confident cases, and OPS-02 (release on overflow)
is not: it survives a perfect-on-clear-cases analyst.

### 6.7 A fraud wave and a new fraud type (T8_surge_novel, T11_novel_archetype, T1)

Three months each; the bracket is a t-interval over three months and should be read as a range. Paired ratios are
day-block bootstraps over the 93 days.

| Scenario | Policy | Fraud value lost | Total cost (k) | Reviews a day | Unreviewed a day |
|---|---|---|---|---|---|
| surge (fraud x3) | expected loss | 0.4% [-0.1, 0.9] | 637 [256, 1,019] | 49 | 0 |
| | plain threshold | 2.6% [-1.6, 6.8] | 2,261 [-1,018, 5,541] | 0 | 0 |
| | top-k | 3.9% [2.7, 5.2] | 3,341 [2,741, 3,941] | 97 | 0 |
| | escalate-only, risk order | 4.1% [2.7, 5.5] | 3,685 [3,004, 4,367] | 97 | 31.1 |
| | band alone | 5.0% [1.3, 8.7] | 4,105 [1,465, 6,745] | 40 | 0 |
| | deployed, risk order | 9.7% [9.5, 10.0] | 8,266 [7,151, 9,382] | 97 | 43.6 |
| | deployed, arrival order, release | 32.3% [17.4, 47.1] | 26,648 [15,634, 37,662] | 97 | 43.6 |
| novel (half the frauds a new type) | escalate-only, risk order | 11.0% [8.5, 13.4] | 3,213 [2,034, 4,391] | 97 | 22.2 |
| | deployed, risk order | 13.1% [12.2, 14.0] | 3,747 [2,768, 4,726] | 97 | 23.0 |
| | deployed, arrival order, release | 25.1% [12.0, 38.2] | 6,731 [5,021, 8,441] | 97 | 23.0 |
| | expected loss | 51.8% [14.3, 89.4] | 13,864 [834, 26,894] | 49 | 0 |
| | plain threshold | 53.2% [17.2, 89.2] | 14,038 [1,272, 26,805] | 0 | 0 |
| | top-k | 54.0% [18.0, 90.0] | 14,279 [1,491, 27,067] | 97 | 0 |
| | band alone | 55.2% [20.8, 89.5] | 14,427 [1,919, 26,935] | 28 | 0 |

In a fraud wave the deployed rule's demand rises to 141 reviews a day and the ordering of the base months holds, with
larger gaps. On the new type the ordering reverses: the three rules without a novelty input (threshold, expected
loss, top-k) and the band alone lose about half the fraud value, which is the new type's share, and the two rules
with the OOD flag lose 11-13%.

What happens to the new type's frauds (about 189 a month; `T11_novel_archetype.csv`, 1% capacity):

| Policy | New-type frauds executed, 90% analysts | With perfect analysts | New-type value lost, 90% analysts |
|---|---|---|---|
| plain threshold | 99% | 99% | 100% |
| band alone | 95% [94, 96] | 94% | 100% |
| top-k (same queue size, by score) | 94% [93, 95] | 93% | 98% |
| expected loss | 96% [94, 99] | 96% | 97% |
| deployed or escalate-only, risk order | 50% [42, 59] | 45% [35, 54] | 17% [13, 20] |
| deployed, arrival order, release | 60% [44, 75] | 55% | 31% [5, 56] |

The override reaches 51-58% of the new-type frauds in each month (111 of 195, 114 of 196, 90 of 176), and they are
the large ones (83% of the type's value is saved with 90% analysts). The top-k row is the placebo A05 asked of the
OOD flag: a queue of the same size ordered by the model's score reaches 6-7% of them, so on this type the flag
carries information the score does not. In the novel months 3.4% [2.2, 4.5] of the OOD rows below the band are
fraud, against 0.046% in the base months.

Caveats that keep this at "suggestive": three months; one archetype, built by this audit, which keeps the
generator's fraud signature (large amount, drained origin) and changes only the type and the destination, so it is
novel to the isolation forest almost by construction (the data-realism audit showed "frauds look novel" is a
generator artifact); A05 found the opposite for the project's own evasion attacks, which make frauds *less* novel.
The defensible reading is narrow: the override pays when a new fraud type is unusual in feature space, and an
escalate-only override keeps all of that benefit.

### 6.8 Retraining on delayed, selective labels (dynamic parts d1 and d3)

Setup as in section 4: a 240-day stream, 2,000 transactions a day, half the frauds a new type from day 90, the
deployed rule with a risk-ordered queue of 20 reviews a day (1%), 90% flat analysts, a refit every 14 days. "Late"
is days 144-239 (125, 134 and 133 new-type frauds in the three seeds). Every configuration of a seed sees the same
transactions and the same analyst, report and complaint draws, so differences within a seed are paired. There are
three seeds: every bracket below is a t-interval over three values and should be read as a range, and the three
values are given (seed 0 / 1 / 2). Tables: `D1_per_seed.csv`, `D1_paired.csv`, `D3_two_by_two.csv`,
`D3_diagnostics.csv`, `D1_threshold_curve.csv`, `D1_band_curve.csv`.

| What the refit is given | New-type frauds stopped, late | False declines, late | Worst 28-day window | Wrong training labels at the last refit |
|---|---|---|---|---|
| nothing (never retrained) | 62 / 57 / 56% | 181 / 155 / 234 | 63 / 62 / 77 | - |
| the true label at once (`oracle`) | 78 / 83 / 77% | 202 / 187 / 204 | 83 / 84 / 65 | 0 |
| flagged rows true, every other row assumed legitimate (`implicit_negative`, as `feedback.py`) | 76 / 80 / 82% | 177 / 152 / 171 | 64 / 60 / 65 | 87 / 73 / 52 |
| the bank's labels, rows at least 60 days old only (`matured`) | 62 / 61 / 65% | 207 / 182 / 213 | 53 / 80 / 72 | 141 / 140 / 183 |
| flagged rows only (`flagged_only`, as `feedback.py`) | 30 / 31 / 26% | 307 / 262 / 325 | 167 / 133 / 130 | 0 |
| the bank's labels, everything known that day; chargebacks after 7 days | 84 / 63 / 68% | 11,276 / 2,089 / 4,084 | 4,941 / 922 / 1,679 | 5,856 / 1,139 / 2,114 |
| the same; chargebacks after 30 days | 70 / 66 / 68% | 7,218 / 2,048 / 5,558 | 3,004 / 873 / 2,371 | 3,522 / 1,075 / 2,856 |
| the same; chargebacks after 60 days | 70 / 65 / 65% | 7,263 / 1,976 / 2,872 | 3,005 / 868 / 1,184 | 3,557 / 1,072 / 1,514 |

In the first window (days 60-87) every configuration in the table has 44 to 77 false declines.

**A runaway false-decline loop (OPS-05).** Refitting on every label the bank has that day ran away in all nine runs
(three chargeback delays, three seeds): the worst 28-day window has 868 to 4,941 false declines, against at most 84
in any window with true labels at the same capacity, and the daily count is still rising when the stream ends. The six runs at unlimited
capacity (with and without a 1% random audit) did the same (435 to 3,936 in the worst window). What goes wrong is
visible in the diagnostics of the rerun with chargebacks after 7 days (mean of three seeds): 2,489 of the 2,514 false
declines of days 200-227 are automatic blocks, not analyst errors; the mean calibrated fraud probability of a
legitimate transaction rises from 0.0008 to 0.019; the review band chosen by the refit shrinks from [0.036, 0.61)
to [0.083, 0.091); and the tuned raw threshold falls from 0.87 / 0.95 / 0.87 to 0.02 / 0.18 / 0.09. The refit learns
its calibrator and operating points from the most recent labelled rows, and under a bank's label process those rows
are not a sample of traffic.

Which part of the label process does it (part d3; false declines over days 144-239, seed 0 / 1 / 2):

| | An allowed transaction has no label for 60 days | An allowed transaction is recorded as legitimate at once, corrected by its chargeback |
|---|---|---|
| An undisputed decline is recorded as fraud after 7 days | 7,218 / 2,048 / 5,558 | 166 / 210 / 261 |
| An undisputed decline stays unlabelled | 702 / 504 / 763 | 182 / 257 / 201 |
| (true labels at once, for reference) | 202 / 187 / 204 | |

The loop needs the missing negatives. With provisional negatives it does not start in any seed, even though every
undisputed decline is still booked as fraud (166 to 261 false declines, the level of true labels). Without
provisional negatives it starts even when declines are left unlabelled (504 to 763, about three times the
true-label level, and the lowest new-type stop rate of any retrained configuration: 53 / 54 / 55%), and booking
undisputed declines as fraud multiplies it by four to ten. So the ingredient that looks most suspicious (calling a
decline a fraud because nobody complained) is harmless by itself here, and the one that looks innocent (waiting for
labels to mature before calling a transaction legitimate, while still training on the recent positives) is the one
that matters.

**What did not matter.** The chargeback delay: late false declines with a 7-day delay minus a 30-day delay are
+4,058 / +41 / -1,474, and 60 days minus 30 days +45 / -72 / -2,686; no consistent sign, and the loop's own
variation between seeds is larger than any delay effect. Review capacity: with true labels, unlimited capacity
stopped exactly the same new-type frauds as 1% in every seed and added 81 / 60 / 78 false declines (the queue is
ordered by risk, so the extra reviews are the least risky cases, each a chance for a 90% analyst to decline a
legitimate customer; OPS-04 again).

**The safe regime is slow.** Training only on rows at least 60 days old never ran away (53 to 80 false declines in
its worst window). Its price is detection speed: 16 / 22 / 13 points fewer new-type frauds stopped than with true
labels (-17 points [-28, -6]), a money cost 307k / 227k / 215k higher over the 96 late days, and within the five
months after the new type appears it is barely ahead of never retraining (+1 / +5 / +8 points). The new type appears
on day 90, its first allowed frauds become usable on day 150, and the first refit that sees them is on day 158.

**`feedback.py`'s two assumptions, on a stream with the deployed rule (OPS-06).** Assuming that every unflagged row
is legitimate is nearly free here: the new-type stop rate is within 5 points of true labels in every seed
(-2 / -3 / +5), with 52 to 87 wrong labels among the 336,000 deployed rows of the last refit, because at 0.13% fraud almost
every unflagged row is legitimate. Training on flagged rows only is the worst thing tested, worse than never retraining
in every seed (-31 / -26 / -30 points; +0.9M / +1.3M / +1.5M money cost): the refit picks its OOD cut-off and its
band on the latest labelled rows, those rows are the ones the rule itself flagged, and a novelty detector
recalibrated on its own alerts stops alerting (the OOD flag rate falls from 0.78% of traffic to 0.11% and the
reviews from 509 to 92 per window; `flagged_only_rerun` in `D3_diagnostics.csv`). `feedback.py` reports the opposite
order for these two (flagged-only 0.62, implicit negatives 0.57, full labels 0.72 recall on a new pattern), on random
rounds of one period, with the raw threshold and no review rule; AUD-17 already found that ranking within noise.

**Reproducibility.** Part d3 re-ran two d1 configurations for all three seeds, in a later session, after two machine
restarts and a simulator change that should not affect them: all 21 window rows of each agree exactly with d1 in
every shared column (`D3_reproducibility.csv`).

**Limits.** The five labelling rules and their rates are assumptions of this audit, and so is the refit design (the
latest quarter of the usable rows chooses calibrator, threshold, band and OOD cut-off, which is how one would port
the pipeline's validation step to a stream). The repository has no retraining job, so OPS-05 and OPS-06 describe a
loop someone would have to build, not one that exists. The stream has 2,000 transactions a day. The new type gets
easier with time even for the model that is never retrained (its stop rate rises from 28% in days 88-115 to 75% in
days 228-239), because the five colluding merchant accounts accumulate transaction history; the comparisons between
regimes are within the same stream and are not affected, but the absolute stop rates are specific to this
construction. Strength: the loop and the two-by-two are convincing inside the simulator (every run, effects of 3 to
36 times) and conditional on the label rules; the ranking of regimes is suggestive (three seeds, the same sign in
each).

SECTION_69_PLACEHOLDER

SECTION_610_PLACEHOLDER

### 6.11 Commands

Everything was run from the worktree root through the sprint's Python wrapper
(`PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`). It needs the baseline artifacts
(`models/best.joblib`, `data/processed/test.parquet`).

    $PY -m pytest -q tests/test_sprint_ops.py                                          # 209 passed, 1 xfailed, 8 s
    $PY scripts/sprint/a06-operations/static_policies.py --months 7                    # static study, about 10 min
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d1 --seeds 0 1 2 --resume   # label regimes
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d3 --seeds 0 1 2 --resume   # 2 x 2 and reruns
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d2 --seeds 0 1 2 --resume   # adaptive fraudsters
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d5 --seeds 0 1 2 --resume   # ... chasing money
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d4 --seeds 0 1 2 --resume   # the cube
    $PY scripts/sprint/a06-operations/analyze.py                                       # summary/*.csv, headline.json
    $PY scripts/sprint/a06-operations/analyze.py --record                              # the registry records
    $PY -m fraud_detection.ops_sim --seed 1001 --capacity 0.01 --accuracy 0.9 --overflow allow   # one month, one table

A dynamic run takes 20 to 60 seconds on this machine; `--resume` keeps finished (configuration, seed) runs, and
`--only NAME ...` runs single configurations. To reproduce a dynamic number from scratch, delete the part's two CSV
files first. `analyze.py` regenerates every table in `summary/` from the files in `static/` and `dynamic/`. Registry
records are in `experiments/registry/a06-operations/` (`static_policy_comparison`, `dynamic_label_regimes`,
`dynamic_adaptive_fraudsters`, `dynamic_money_seeking_fraudsters`, `dynamic_capacity_accuracy_delay`).

SECTIONS_7_10_PLACEHOLDER
