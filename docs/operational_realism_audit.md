# Operational realism audit (sprint a06-operations)

_Sprint agent A06 (fraud operations), branch `sprint/a06-operations-r3`; corrected on branch
`sprint/a06-operations-fix` after an independent verification, which reproduced the numbers and found the wording
stronger than the evidence in several places. Section 11 lists what was confirmed, what was qualified, what was not
checked and which statements changed; corrections are made in place and say so. All numbers are on synthetic
PaySim-shaped data from the project's own generator (`synth.generate`), scored by the deployed bundle
`models/best.joblib` (static study) or by the project's pipeline refitted on a synthetic stream (dynamic study).
Nothing here is evidence about real fraud. Every number comes from a script in `scripts/sprint/a06-operations/` and a
file in `experiments/results/a06-operations/`; commands are in section 6.12. The work was interrupted three times
(two machine restarts and a pause) and resumed each time: what that means for each result file is in section 4,
and what a rerun at the current head of the branch reproduces is in section 6.11._

## 1. Summary

The question: does the deployed decision rule (`predict.score`: calibrated score, review band [0.0091, 0.9), block
above, every out-of-distribution row forced to review) optimise outcomes once review is an operation (finite
analysts, fallible verdicts, an order and an overflow rule), a missed fraud costs its amount, labels arrive the way
a bank receives them, and fraud changes?

**No on fraud of known types. In the one adaptive setting tested, taking review away was worse, and that half of the
answer is conditional on the fraud pattern this audit built.** On fraud of known types, with analysts who are right
nine times in ten on every case, the deployed rule costs about three times the plain threshold in money, pooled over
seven months (3.08, paired day-block interval [1.83, 5.94]; month by month 7.6, 4.8, 8.2, 5.1, 4.6, 0.88 and 2.2, so
in one month of seven the threshold was the dearer rule), and 1.16 times [1.11, 1.22] under the project's count costs
(1.03 to 1.26, dearer in every month). It does so because it sends frauds the model is already sure about to a human
who can only make them worse and leaves the queue they wait in undefined. But the component that causes this, the
novelty review, is also the only part of the system that reached the one unseen fraud pattern this audit built: once
simulated fraudsters adapted and labels took 60 days to mature, both rules without it cost more than both rules with
it in every run (two fraudster objectives on three seeds). That reversal is shown for a menu whose only unseen
high-value pattern is one the novelty detector flags because of its amount (median 16,800 to 21,900 against 660 for a
legitimate PAYMENT; 26-30% of the same frauds were flagged before they were made to look new). It is not shown for a
large fraud that looks ordinary, against which the novelty review would not help (6.7, 6.9). What survives every
condition tested is narrow: let novelty escalate a transaction to review but never unblock one, define the queue, and
stop the band where review stops paying. How much money that is worth turns on one number the project has never
measured: how often an analyst gets a case wrong when the model is already sure. In order of importance:

1. **The deployed rule puts 91% of the fraud money in the review queue and auto-blocks 8%** (OPS-01). On seven fresh
   months it auto-blocks 8.2% [5.3, 11.1] of fraud value where the band alone would block 57.7% [43.8, 71.6] and the
   plain threshold 96.6%. The mechanism is known (A05-02: the OOD override pulls already-blocked frauds into
   review); new are the value dimension and the reason: the isolation forest calls large transactions novel, the
   generator's frauds are large, so the flagged frauds carry 80.0% [74.7, 85.3] of fraud value, and 502 of the 510
   rows that were both flagged and scored p >= 0.9 were fraud. (Convincing for the shipped bundle on this generator;
   on real data "novel" and "fraud" need not coincide.)
2. **With a finite queue, the two things the project leaves undefined, the order and the overflow rule, decide the
   outcome** (OPS-02). The deployed rule asks for 123 reviews a day (1.27% of traffic). At a capacity of 1% (97 a
   day) the simplest implementation, arrival order with unreviewed cases released, loses 21.1% [17.5, 24.7] of fraud
   value and costs 6.1 times the plain threshold in money (paired day-block interval [3.6, 11.7]; 1.5 to 16.9 in
   single months, dearer in all seven), 1.94 times [1.80, 2.10] under the project's count costs. The same queue
   falling back to the model's own decision loses 8.6%.
   (Convincing inside the simulator for the shipped bundle; the ordering of the designs is not sensitive to the
   cost model.)
3. **More review capacity is not monotonically better, because the band is inconsistent with its own cost model**
   (OPS-03, OPS-04). Under the project's 10:1 costs and a 90% analyst, review is the cheapest action only for
   calibrated p in [0.011, 0.474); the deployed band reviews up to 0.9, which is simply where the candidate grid ends.
   So with 90% analysts and known fraud patterns the deployed rule gets more expensive as capacity grows from 0.5% to
   unlimited (count cost 532 to 764); with a new fraud type in the stream the step from 0.5% to 1% paid in every cell
   of the cube (item 8). The published "85% break-even" is reproduced for the band alone (84.4% [83.4, 85.3]); for the
   rule as deployed it is 92.8% [92.3, 93.3] (inside A05's 0.89-0.94) and 96.9% [93.5, 100] under money costs. (Exact
   for the closed form; convincing for the break-evens under the flat analyst model.)
4. **The ranking reverses when fraud adapts, for the one new pattern on the menu** (OPS-12). Against simulated
   fraudsters who move to whatever gets through, the plain threshold cost more than the deployed rule in twelve of
   twelve paired runs (two fraudster objectives and two label regimes on the same three seeds, so three independent
   streams): 0.1M to 14.6M more over 180 days when the refit gets true labels at once, 10.3M to 18.7M more when it
   gets a bank's labels after 60 days, against a deployed-rule cost of 1.5M to 6.1M. An override that only escalates
   (allow to review, never block to review) was not worse there (cheaper than the deployed override by 0.8M to 1.4M
   in four of nine adaptive runs and within 0.1M of it, a tie, in the other five) and costs half as much on known
   patterns (0.51 [0.40, 0.62], paired; 0.28 to 0.73 in single months) (OPS-07, OPS-08; A05 proposed the same
   variant from count costs). (Convincing inside the simulator for matured labels; suggestive otherwise. The new
   pattern is unusual in feature space by construction, and the novelty detector reaches it through its amount and
   through the five merchant accounts its frauds share: with merchants that are not shared the review reaches
   36-41% of those frauds instead of 51-58%, and still 85-91% of their value (6.7).)
5. **An amount-aware expected-loss rule is the cheapest policy on known patterns and the most fragile** (OPS-09):
   0.47 [0.33, 0.77] of the plain threshold's money cost pooled over the seven months, 0.56 [0.53, 0.60] under count
   costs. It is cheaper than the threshold in every month, but the pooled money figure comes from the two months in
   which the threshold let large frauds through (0.25 and 0.37); in the other five the ratio is 0.68 to 0.94, a
   saving of 6-32%. It is blind to a new type (52% of fraud value lost, as the threshold), worse than the threshold
   when it optimises the wrong loss model
   (393k against 300k), and with matured labels it was dearer than the deployed rule in six of six adaptive runs,
   with four to six times the false declines. (Convincing on the base months; the fragility is the point.)
6. **A refit on a bank's raw label stream ran away in every run, in the refit design this audit built** (OPS-05):
   false declines grew from 44-68 per 28 days to 868-4,941 in the worst full 28-day window in all nine runs (three
   chargeback delays on three seeds). A two-by-two on the label process shows which rule does it: the loop needs
   recent allowed transactions to be unlabelled (remove that and it never starts: 166-261 late false declines against
   2,048-7,218), while recording undisputed declines as fraud is harmless alone and multiplies the loop four to ten
   times when the negatives are missing. Training on 60-day-old rows only did not run away with 90% analysts (item
   9), though it was not flat either: in one seed of three, in each set of runs, one window reached about 1.6 times
   the true-label level (6.8). It is slow (17 points fewer new-type frauds stopped than with true labels).
   `feedback.py`'s ranking of labelling policies does not carry over to this refit design: assuming unflagged rows
   are legitimate is nearly free, and training on flagged rows only is worse than never retraining (-31 / -26 / -30
   points), because the refit also recalibrates the OOD cut-off and the band on the rows the rule itself selected,
   a step `feedback.py` does not have (OPS-06). (Convincing inside the simulator for this refit design and
   conditional on label rules that are this audit's assumptions. The repository has no retraining job, so both
   findings describe a loop someone would have to build and are rated LOW.)
7. **Counts and money part ways under adaptation** (OPS-13). Against a deployed rule that is never retrained,
   fraudsters who chase approvals get 56-67% of their frauds through (77% in the last 96 days, from 16%), which by
   the project's count metrics is a collapse; they get there by moving to small frauds, and take 10-20% of what
   they attempt. Fraudsters who chase money stay on the large pattern and get 24-37% of frauds and 8-12% of value
   through. (Suggestive: three seeds, a menu of four patterns.)
8. **With retraining in the loop, over the ranges tested, the step in analyst accuracy moved the money cost more
   than the step in capacity, and a label delay cost detections rather than money** (OPS-14). Capacity (0.5%, 1%,
   unlimited), analyst accuracy (75%, 90%, 100%) and label delay (0, 30, 60 days) were crossed on a 240-day stream
   with a new fraud type, three seeds per cell. Going from 75% to 90% analysts saved 9.1M / 4.7M / 11.3M per seed
   over 180 days (3.7M to 13.9M in the single cells). Going from 0.5% to 1% capacity saved 1.7M / 1.9M / 3.4M per
   seed (0.2M to 5.6M in the cells) and stopped 6 to 23 points more of the new type; unlimited capacity bought
   nothing more except false declines. A 60-day label delay cost 11 points [9.5, 13.1] of new-type detection and no
   consistent amount of money. Each of these has the same sign in all 27 paired cells, but the cells are nine
   configurations of the other two factors on the same three streams with common random numbers: the independent
   sample is three seeds. The direction of the accuracy effect is largely expected by construction (with common
   analyst draws a 90% analyst's errors are a subset of a 75% analyst's on a case both review), so only its size is
   a result. And the ordering of the three factors belongs to the steps this audit chose (75 to 90%, 0.5 to 1%, 0
   to 60 days) and to the flat analyst model; it is not a ranking of the factors in general. (Suggestive: three
   seeds, flat analysts, one stream design.)
9. **"Train only on matured labels" is safe only with good analysts** (OPS-15). With 90% analysts that regime did
   not run away (item 6). With 75% analysts and a 30-day maturity the model's own declines of legitimate customers grew
   from 1-16 in the first window to 89-798 in the worst window in nine of nine runs (19-55 with true labels),
   because an analyst's wrong decline that nobody disputes stays in the training labels as a fraud. (Suggestive: three
   seeds; a mechanism check points at the analysts' verdicts but is noisy.)
10. **What reproduces at the head of this branch** (6.11). The static study reproduces exactly. The dynamic runs were
   made before this branch merged the sprint branch, and the merge changed two functions every refit uses, so 85 of
   186 reruns are identical and the rest are not; every dynamic part was run a second time at the merged head, and
   every dynamic claim above has the same direction in the second set, with the per-seed numbers side by side in
   6.11. The independent verification reran twelve configurations at this head, all identical to the second set, and
   isolated the cause of the one seed whose first model changed (`sequence.add_history`; repeated here, 6.11).
11. **What the independent verification changed** (section 11). The numbers reproduced: the static composition and
   queue costs from a check that does not use the simulator, the closed form by hand, the dynamic findings from the
   raw run files, twelve reruns bit for bit. Four things it found were not in the first version and are now: the
   novelty review's reach on the new type depends on the five shared merchants (item 4, 6.7); the "worst 28-day
   window" left out the final 12 days of the stream, which for one seed of the matured regime hold its highest rate
   (item 6, 6.8); the pooled cost ratios are driven by two months, and in one month the threshold was the dearer
   rule (the verdict above, item 5, 6.2); and the seed 2 attribution is shown, not inferred. Several statements
   were stronger than the evidence and are reworded in place (the verdict, items 4, 6 and 8, recommendations 5 and
   7); OPS-05, OPS-06 and OPS-14 are downgraded to LOW. OPS-11 and the final-mix counts of OPS-13 were not checked.

Recommendation, under these assumptions: make novelty escalate-only; define the queue (risk order, unreviewed cases
decided by the model, never released); stop the band where review stops paying for the analysts you have, not at the
end of a grid; size capacity to the rule's real demand (about 1.3% of traffic here, not the 0.5% the band was chosen
for); do not replace review with a pure score rule on the strength of the static result alone (the case against
doing so is shown only for a new pattern the novelty detector can see); and measure analyst accuracy by score band
before believing any of the break-evens, including the ones here: in the one experiment that varied all three, the
step from 75% to 90% accuracy moved the money cost more than the steps in capacity and label delay that were tested.
Details and sensitivities are in section 10.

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
- RT-10 (`docs/adaptive_red_team_report.md`): the queue is over an assumed 1% capacity (a constant of the red team's
  script; the repository defines none) on 20 of 31 test days; overflow handling is undefined; proposal: define
  overflow and order the queue by risk.
- AUD-12 / AUD-17: the replay cannot test label latency in a 31-day window; the feedback-loop ranking is not
  established (overlapping intervals, single run).
- Research-novelty audit 4.3-4.4: selective labels, verification latency, learning to defer and cost-sensitive
  deferral under workload limits are established literature. Nothing here is a new method; delayed-feedback bias in
  particular is well known in online advertising and fraud.

What none of these measured, and this audit adds: what the deployed rule costs when the queue is finite, ordered (or
not) and overflows; where the fraud *value* goes and what a missed fraud costs in money; whether the band is
consistent with its own cost model case by case; what the OOD flag does when a genuinely new fraud type appears; how
retraining behaves on a time-ordered stream with delayed, selective labels; and whether the answers survive
fraudsters who adapt.

## 3. Implicit operational assumptions in the current code

| # | Assumption | Where | What the operation actually has |
|---|---|---|---|
| A1 | A review is free: the band is chosen to minimise the cost of automatic decisions only; reviewed rows cost 0 | `calibration.py:49-76` (`selective_table`, `choose_band`); `policy.py:54` (`cost_with_review = band.auto_cost`) | analyst time per case; customer friction while a payment is held (AUD-36 noted "costed as free and perfect") |
| A2 | Review capacity is unlimited: every case in the band (and every OOD case) is reviewed | `predict.py:33-47`, `calibration.py:79` (`decide`); `policy.py:58-79` | a fixed number of analysts per day; the deployed rule's demand is about 1.27% of traffic against a 0.5% budget (AUD-09, AUD-26, RT-10) |
| A3 | The queue has no order, deadline or overflow rule | nowhere defined (`predict.py`, `api.py`); `replay.py:91-95` only counts a backlog whose cases are never resolved | a priority order; an SLA; a default action for cases nobody reviews |
| A4 | Analysts are equally accurate on every case, symmetric between classes, and an analyst error costs what a model error costs | `policy.py:71` (`(1 - a) * (c_fn n_f + c_fp n_l)`) | accuracy that depends on the case; analysts who also see what the model sees |
| A5 | The break-even analysis covers the band only | `policy.py:153-155` (`bundle["review_band"]`, no OOD) | the deployed rule also sends every OOD row to review (AUD-26) |
| A6 | A missed fraud costs 10 false alarms whatever its amount; a false decline costs 1 whatever its amount | `config.py:22-23`; `evaluate.py:31-41` (`tune_threshold`); `calibration.py:44` | loss equal to the amount (capped by liability rules or recoveries); decline cost that grows with the transaction |
| A7 | Novelty overrides a confident block | `predict.py:44-47` ("novelty overrides either automatic decision") | a novel transaction the model is sure is fraud is still fraud (A05-02) |
| A8 | Labels are instant and perfect for flagged rows, absent (or zero) for the rest; there are no chargebacks | `feedback.py:63-84`, `feedback.py:119-121` | analyst verdicts on review day (noisy); chargebacks for most executed frauds after weeks; complaints from some declined customers; "no news" becomes a negative only after a maturity window |
| A9 | "Flagged" means the raw score over the tuned threshold | `feedback.py:120` | the deployed rule labels what it reviews and declines: the band plus OOD rows |
| A10 | Retraining rounds are random subsets of one period, not a time-ordered stream; the threshold is tuned on the original validation split | `feedback.py:97-107` | each retrain sees only the past, with the most recent labels missing or biased, and has to choose its operating points on those labels too |
| A11 | Fraud does not react to the policy | every module except the red-team code | fraudsters move to what gets through |
| A12 | Policies are compared by counts of errors on raw-threshold decisions | `thresholds.py:96` (`test_cost = 10 fn + fp`), `policy.py:52-54` | the deployed decision is three-way, and a missed fraud's cost is its amount; counts and money can rank policies differently (6.2, 6.9) |

File and line references are to the head of this branch. Several were stale in the first version, because the merge
with the sprint branch had moved the lines: the OOD override was cited at lines 31-32 of `predict.py` (found by the
independent verification), and the decision path at lines 25-32 of it, `decide` at line 75 of `calibration.py`,
`choose_band` as ending at its line 72 and the threshold policies' test cost at line 72 of `thresholds.py` (found
while correcting the first). `tests/test_sprint_ops_fix.py` checks that the lines cited for the override hold it.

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
from sampled analyst verdicts with random numbers common to every run of a seed. That is part d1 (label regimes)
and part d3 (a two-by-two on the label rules, and reruns). Parts d2 and d5 replace the scripted new type by
fraudsters who re-weight four fraud patterns every 14 days towards what worked (6.9). Part d4 crosses review
capacity, analyst accuracy and label delay on d1's scenario (6.10).

**Provenance and the interruptions.** Four sessions produced this audit; two were cut off by machine restarts and
the third by a pause. "This session" in (a) and (b) is the third.
(a) The first session committed the simulator and ran the static study and most of part d1. Its static result files
had lost the overflow-rule column to a name collision in the script; the second session fixed that and re-ran
`static_policies.py --months 7` unchanged otherwise. According to the second session's notes, `composition.csv` was
byte-identical to the interrupted run's file and every shared column of `grid.csv.gz` had the same checksum. This
third session did not re-run the static study: it re-read every static number in this document against the summary
tables (which `analyze.py` regenerates from the static files) and ran the simulator's tests. (b) Part d1 was run in
three pieces: seeds 0 and 1 and four configurations of seed 2 in the first session, nothing more before the second
restart, and the remaining eight configurations of seed 2 in this session (`dynamic_labels.py --resume` keeps
finished (configuration, seed) pairs and runs only the missing ones). Part d3 was run in the second session for
seed 0 (four of five configurations) and completed here for all three seeds. Parts d2, d4 and d5 were run entirely
in this session, and two configurations were added to d1 (matured labels at unlimited capacity, with and without
the audit). Runs are deterministic given configuration and seed: part d3 re-runs two d1 configurations for all
three seeds and `analyze.py` checks that they reproduce d1's rows exactly, across sessions and machine restarts
(table `D3_reproducibility`; section 6.8). The simulator changed twice between the first rows and the last: the
`confirm_declines` switch (second session) and the fraudsters' `adapt_objective` (this session, after the first
seven d2 configurations had run); both default to the old behaviour. With the final simulator code and before the
merge described in (d), four finished configurations (two of d1 for seed 1, two of d2 for seed 0) were re-run into
a scratch folder and agreed with the stored rows window by window on all 25 to 34 shared outcome columns
(`repro_check.py`, `summary/repro_check.csv`), and two cells of the cube are d1 configurations under another name
and agree with rows written two sessions earlier (`D4_reproducibility.csv`). (c) According to the first session's notes,
month 1001 was used for a smoke run while the policy list was being finalised (`escalate_risk` and `threshold_cal`
were added after it); every paired comparison is therefore also computed without it (`T3_paired.csv`, column
`excluded`): no point estimate changes side, and two marginal money intervals widen to include 1 (6.2).
(d) The fourth session merged the sprint branch (`worktree-sprint`) into this one, wrote 6.10 from the finished
cube, and then checked what the merged head reproduces. The static study reproduces exactly. The dynamic runs do
not all reproduce, because the merge changed two functions that every refit uses; every dynamic part was therefore
run again at the merged head, and 6.11 puts each dynamic claim next to its value in that second set of runs. The
numbers in 6.8 to 6.10 are from the first set (branch `sprint/a06-operations-r2`, commit `f5f212e` and earlier).

## 5. Findings

Severity is for the deployed system as specified (synthetic data). "New" means not reported by an earlier audit or
sprint document; findings that confirm or extend A05 or RT-10 say so. Two things apply to every row. The static
findings (OPS-01 to OPS-04, OPS-07 to OPS-11) are about the one shipped bundle: their intervals are over months of
data, not over training seeds, and the shipped band is one draw of an unstable choice (A05-06), so "convincing"
there means convincing for this bundle on this generator. The dynamic findings (OPS-05, OPS-06, OPS-12 to OPS-15,
and the adaptive parts of OPS-07 to OPS-09) are quoted from the first set of runs; each has the same direction in
the second set made at the merged head, with the numbers side by side in 6.11.

Changed after the independent verification (section 11). OPS-05, OPS-06 and OPS-14 are downgraded from MEDIUM to LOW:
the first two describe a retraining loop the repository does not have, in a refit design this audit built, and the
third ranks factors over level ranges this audit chose. Every dynamic part has three seeds. Counts such as "27 of 27
paired cells" or "twelve of twelve paired runs" count configurations on those same three streams, with common random
numbers: they show that a sign does not depend on the configuration, not that it was observed that many times
independently, so no dynamic finding is called more than suggestive on their strength alone. "Worst 28-day window"
of false declines (OPS-05, 6.8) means the worst of the six full windows; the stream's final 12 days are reported
beside it. In OPS-15 and 6.10 the worst window of automatic declines is over all seven windows, the 12-day one
included as a raw count.

| ID | Severity | Finding | Evidence (synthetic) | Strength | Reproduction | Status |
|---|---|---|---|---|---|---|
| OPS-01 | HIGH | The OOD override (`predict.py:44-47`) turns confident automatic blocks into reviews, and those frauds carry most of the fraud money: 91% of fraud value waits for an analyst | 7 fresh months: fraud value auto-blocked 8.2% [5.3, 11.1] (per month 4-14%) vs 57.7% [43.8, 71.6] band alone (40-80%) and 96.6% threshold; 63-82 frauds a month with calibrated p >= 0.9 are OOD-flagged and reviewed instead of blocked (502 of 510 such rows are fraud); flagged frauds carry 80.0% [74.7, 85.3] of fraud value; test split: 12 / 43 / 3 frauds (= AUD-09), 5.0% / 92.9% / 2.1% of value | convincing on this generator; unsupported for real data | `static_policies.py`; `static/composition.csv`; T1; strict xfail `test_novelty_never_turns_a_confident_block_into_a_review` | open; mechanism confirmed_prior (A05-02), value share and cause new |
| OPS-02 | MEDIUM | With finite capacity the undefined queue order and overflow rule decide the outcome; arrival order with release is the worst held-queue design in every scenario, cost model and analyst model tested | capacity 1% (97/day vs demand 123), 90% analysts, money: loss share 21.1% [17.5, 24.7] (FIFO, release) vs 8.6% [7.6, 9.5] (FIFO, model decides) vs 9.5% (risk order) vs 3.4% threshold; FIFO+release / threshold cost 6.1 [3.6, 11.7] money (per month 1.5-16.9, dearer in 7 of 7), 1.94 [1.80, 2.10] count, 3.4 [3.1, 3.8] capped; at 0.1% capacity FIFO+release loses 86% | convincing inside the simulator | T2, T3, `T3_per_month`, T5 | open; new quantification (RT-10 flagged "overflow undefined") |
| OPS-03 | MEDIUM | The published 85% break-even is for the band alone; the deployed rule needs about 93% accurate analysts to beat the plain threshold under the project's 10:1 count costs with unlimited free review, about 97% under the money model | count, unlimited capacity, flat analysts: band alone 84.4% [83.4, 85.3], deployed 92.8% [92.3, 93.3], escalate-only 91.9% [91.3, 92.4]; money: deployed 96.9% [93.5, 100.3], escalate 94.8%, band 95.3% (wide) | convincing (count); suggestive (money) | T6 | open; confirms A05 (0.89-0.94) on fresh months, money figure new |
| OPS-04 | MEDIUM | The band's upper edge is the end of the candidate grid, not a cost trade-off; per case the band is consistent with its own cost model only for analysts >= 98.9% accurate, so with 90% analysts review capacity beyond 0.5% of traffic raises cost | exact derivation (section 3); deployed, risk order, model fallback: count cost 532 at 0.5% capacity, 683 at 1%, 764 unlimited; money 3.05M, 3.23M, 3.30M; below 0.5% the cost is not monotone (count 721 at 0.1% and 535 at 0.25%; money 3.30M at both), so "more capacity raises cost" holds from 0.5% upward only; FIFO with block-on-overflow loses 1.1% of fraud value at 0.1% capacity and 9.5% unlimited. Limit: this is on known patterns; with a new type in the stream a 0.5% queue cost 0.2M-5.6M more than a 1% queue in every paired cell, on three seeds (OPS-14) | exact (closed form); convincing (simulation, flat analysts, known patterns, capacity from 0.5% up) | section 3; T4, T5; 6.10 | open; new (A05-16 proposes the remedy) |
| OPS-05 | LOW (was MEDIUM: the loop exists only in the refit design this audit built; the repository has no retraining job) | Refitting the pipeline (model, calibrator, threshold, band, OOD cut-off) every 14 days on every label a bank has that day produced a runaway false-decline loop in every run of this audit's refit design; the cause is that recent allowed transactions have no label yet, not that undisputed declines are booked as fraud | 240-day stream, 3 seeds: worst full 28-day window 868-4,941 false declines in 9 of 9 runs (three chargeback delays on three seeds) at 1% capacity and 435-3,936 in 6 of 6 at unlimited capacity (first window 44-68; true labels at most 84); the final 12 days (228-239) are not in that maximum and hold a further 469-2,383, a higher daily rate than the worst full window in all nine runs; mean calibrated probability of a legitimate row 0.0008 to 0.019, tuned threshold 0.87-0.95 to 0.02-0.19. Two-by-two, late false declines per seed: both rules 7,218 / 2,048 / 5,558; declines left unlabelled 702 / 504 / 763; provisional negatives 166 / 210 / 261; neither 182 / 257 / 201; true labels 202 / 187 / 204. Training on rows at least 60 days old, 90% analysts: no runaway, but not "at most 80 in any window" as first written (refuted by the independent verification): worst full window 53 / 80 / 72 (second set 54 / 58 / 102), and seed 0 has 59 false declines in the final 12 days (138 per 28 days; 25 in the second set), so in one seed of three in each set one window is at about 1.6 times that seed's true-label level (not with 75% analysts: OPS-15); 17 points [6, 28] fewer new-type frauds stopped than true labels | convincing inside the simulator for this refit design (every run, 3- to 36-fold; three seeds); conditional on assumed label rules and on the refit design (the latest quarter of labelled rows fits calibrator, threshold, band and OOD cut-off) | `dynamic_labels.py --parts d1 d3`; `D1_per_seed`, `D3_two_by_two`, `D3_diagnostics` | open; new for this project (a hypothetical loop: the repository has no retraining job); delayed-feedback bias is known in the literature |
| OPS-06 | LOW (was MEDIUM: not a like-for-like test of `feedback.py`) | `feedback.py`'s ranking of labelling policies does not carry over to a refit that also recalibrates the OOD cut-off and band on rule-selected rows: there, assuming unflagged rows are legitimate is nearly free, and training on flagged rows only is worse than never retraining. That recalibration step is the cause, and `feedback.py` has no such step; the outcome here is a stop rate under the three-way rule, where `feedback.py` reports recall at the raw threshold | late new-type stop rate per seed: true labels 0.78 / 0.83 / 0.77, implicit negatives 0.76 / 0.80 / 0.82, never retrained 0.62 / 0.57 / 0.56, flagged-only 0.30 / 0.31 / 0.26; flagged-only minus never retrained -0.29 [-0.36, -0.23]; under flagged-only the OOD flag rate falls from 0.78% to 0.11% of traffic and reviews from 509 to 92 per window; `feedback.py` reports 0.72 > 0.62 (flagged-only) > 0.57 (implicit negatives); second set: flagged-only minus never retrained -31 / -26 / -26, and 231 false declines in the final 12 days of seed 2 | suggestive (3 seeds, same sign in each, large effect); conditional on the refit design, which is what produces it | `D1_per_seed`, `D1_paired`, `D3_diagnostics` | open; new (AUD-17 already showed the published ranking is within noise) |
| OPS-07 | MEDIUM | The OOD flag's value is novelty insurance: on clean months it buys almost nothing, on a never-seen fraud type that is unusual in feature space it is the only component that reaches it | clean: 2,776 extra reviews a month for 0-2 frauds; novel months: 51-58% of colluding-merchant frauds reach review with the five shared merchants of this construction, 36-41% with 50 merchants or one per fraud (independent verification: 57% to 39% on month 3001; repeated here on three months), while 85-91% of the type's value still reaches review (91-95% with five): the flag reaches these frauds through their amount (median 16,800-21,900 against 660 for a legitimate PAYMENT; 26-30% of the same frauds were flagged before the conversion); threshold blocks 0-6 of ~190; a same-size score-ranked queue reaches 6-7%; money cost at 1% capacity 3.2M (escalate) / 3.7M (deployed) vs 14.0M (threshold), and 3.8M / 4.3-4.4M vs 14.0M with unshared merchants; adaptive fraudsters with matured labels: threshold loses 40-53% of fraud value, deployed 7-17% | suggestive (3 months or 3 seeds, one constructed archetype); the money conclusion survives the merchant pool, the count figure does not | T1, T8, T11, `verification/novel_merchant_pool.csv`, `D2_whole_per_seed`, `D5_whole_per_seed` | open; new; qualifies A05-02 ("paid in no condition tested") |
| OPS-08 | MEDIUM | An escalate-only override (novelty may raise allow to review, never unblock) is much cheaper than the deployed override under flat analysts on known patterns and was not worse against adaptive fraudsters | capacity 1%, 90% flat analysts, money, escalate / deployed: base 0.51 [0.40, 0.62] (1.65M vs 3.23M); count 0.91 [0.90, 0.92]; surge 3.69M vs 8.27M; novel 3.21M vs 3.75M; with clear-case or perfect analysts the two tie (within 5k a month); per month 0.28-0.73 (cheaper in 7 of 7); adaptive fraudsters: not worse: cheaper by 0.8M-1.4M in 4 of 9 paired runs, within 0.1M either way in the other 5 (-98k, -62k, -42k, -40k, +72k on costs of 1.4M-4.0M from sampled analyst verdicts: ties); second set 6 cheaper by 0.2M-1.3M, 3 ties | convincing (base); suggestive (surge, novel); for the adaptive runs "not worse" is what is shown | T2, T3, `T3_per_month`, T8, T9, `D2_whole_paired`, `D5_whole_paired` | proposal; extends A05's allow-only variant to money, finite capacity and adaptive fraud |
| OPS-09 | MEDIUM | Amount-aware expected-loss decisions are cheaper than the plain threshold on known patterns in every month (pooled, about half its money cost; in five months of seven 6-32% less), but are fragile: blind to novelty, worse than the threshold when the loss model is wrong or analysts are much worse than assumed, and dependent on fresh labels | base, 1% capacity, vs threshold: money 0.47 [0.33, 0.77] pooled (0.49M vs 1.05M), per month 0.94, 0.79, 0.68, 0.81, 0.69, 0.25, 0.37: the pooled figure comes from months 1006 and 1007, in which the threshold let large frauds through; count 0.56 [0.53, 0.60] (0.52-0.64 per month), capped 0.65 [0.60, 0.70] (0.58-0.70); novel months 13.9M (52% of value lost); optimising uncapped losses when they are capped: 393k vs 300k; 60% analysts: 771 vs 588 (count), 1.31M vs 1.05M (money); adaptive fraudsters: cheaper than deployed with true labels (3 of 3, by 0.1M-1.6M), dearer with matured labels (6 of 6, by 1.5M-4.8M, false declines 1,695-2,548 vs 389-479) | convincing that it is cheaper on the base months (7 of 7 under all three cost models); the size of the money saving is tail-driven; fragility shown by construction; suggestive (adaptive) | T2, T3, `T3_per_month`, T4, T7, T8, `D2_whole_paired`, `D5_whole_paired` | proposal (with caveats); new |
| OPS-10 | LOW | Capacities of 5-20% of daily volume never bind for the deployed rule (its demand is about 1.27%); the operationally relevant range is 0.1-1.3% | review share 1.24-1.31% on the 7 base months; T4 identical from 2% up | convincing | T1, T4 | informational |
| OPS-11 | LOW | A 1-3 day review SLA absorbs day-to-day variation near capacity, but cannot fix a queue that is over capacity on average | FIFO+release at 1.25% capacity: loss 12.9% (same day) to 9.5% (3-day wait, 0.26 days mean wait per reviewed legitimate customer); at 1% capacity 21.1% to 15.3% with 2.7 days mean wait | convincing inside the simulator | T10 (`static/latency.csv`) | informational |
| OPS-12 | MEDIUM | The static ranking reverses when fraud adapts: a rule with no input but the model's score (the plain threshold) cost more than the deployed rule in every adaptive run, most with a bank's label maturity | 180 days, 3 seeds, fraudsters chasing approvals / money; threshold minus deployed, money cost: true labels +3.3M / +3.1M / +11.4M and +2.1M / +0.1M / +14.6M; matured labels +15.4M / +11.2M / +13.0M and +18.7M / +10.3M / +11.8M (deployed cost 1.5M-6.1M); label maturity costs the threshold +11.6M / +8.6M / +2.5M and +16.7M / +10.5M / -1.9M, the deployed rule between -0.5M and +0.9M | convincing inside the simulator for matured labels (6 of 6, 10M or more); suggestive for true labels (6 of 6, one by 0.1M); three seeds; holds for a four-pattern menu whose only unseen high-value pattern is one the isolation forest flags because of its amount, and is not shown for an ordinary-looking large fraud | `dynamic_labels.py --parts d2 d5`; `D2_whole_per_seed`, `D2_whole_paired`, `D5_*` | open; new; qualifies this audit's own static result (OPS-03) |
| OPS-13 | LOW | Under adaptation counts and money part ways, and which one moves depends on what the fraudsters want: the project's count-based metrics would report a collapse where little money is lost, and nothing where the fraud has moved to the high-value pattern | deployed rule never retrained: approval-seekers get 58 / 67 / 56% of frauds through (77 / 80 / 73% late, 16% at the start) and 10 / 20 / 16% of the value, attempting 2.4M-4.7M per 96 days instead of about 25M; money-seekers get 35 / 37 / 24% of frauds and 8 / 12 / 12% of value through and keep attempting 18M-19M; final mix: small amounts 72-96% in 14 of 15 runs with a novelty review (approvals), merchant collusion in 20 of 21 runs (money) | suggestive (3 seeds, a menu of four patterns, a fixed learning rule) | `D2_whole_per_seed`, `D2_per_seed`, `D2_final_mix_per_seed`, `D5_*` | informational; new |
| OPS-14 | LOW (was MEDIUM: the ordering is a property of the level ranges chosen) | With retraining in the loop, over the ranges tested (analysts 75% to 90%, capacity 0.5% to 1%, label delay 0 to 60 days) and under the flat analyst model, the accuracy step moved the money cost most, capacity mattered up to the rule's demand, and label delay cost detections rather than money. This is not a ranking of the factors in general | 27 cells x 3 seeds, 180 days, paired within seed: analysts 0.75 to 0.9: money cost -8.4M [-16.6, -0.1] (-9.1M / -4.7M / -11.3M), lower in 27 of 27 cells; 0.9 to 1.0 lower in 27 of 27 (1.6M-6.9M); capacity 0.5% to 1%: -2.3M [-4.6, -0.04] (-1.7M / -1.9M / -3.4M), lower in 27 of 27, new-type stop rate +12 points [9, 15]; the 27 pairs are nine configurations on the same three streams with common random numbers, so the independent sample is three seeds, and with common analyst draws the direction of the accuracy effect is largely expected by construction; 1% to unlimited: dearer in 20 of 27 (median +20k), +211 false declines; label delay 60 days against none: new-type stop rate -11.3 points [-13.1, -9.5] (27 of 27), count cost +328 [174, 482] (27 of 27), money +0.3M [-0.7, 1.3] (no consistent sign); analyst time and friction are 0.1-12% of the money cost | suggestive: three seeds, flat analysts; the same sign in every seed and every configuration for the accuracy step, the 0.5% to 1% step and the 60-day delay's effect on detections; unsupported for label delay and money, and for any ranking of the factors beyond the steps tested | `dynamic_labels.py --parts d4`; `D4_cube`, `D4_main_effects`, `D4_cell_contrasts` | informational; new |
| OPS-15 | LOW | Training only on matured labels (the regime OPS-05 found safe) is safe only with accurate analysts: an analyst's wrong decline that nobody disputes stays in the labels as a fraud, and with 75% analysts the refit starts declining legitimate customers by itself | worst 28-day window of automatic declines of legitimate rows, nine runs per entry: true labels 19-55; 75% analysts with a 30-day maturity 89-798 (9 of 9 above every true-label run; second set of runs 89-593), with 60 days 34-371 (196-371 at unlimited capacity; second set 3-378, so one run did not degrade at all); 90% analysts 13-73; whole-deployment false declines at 75%, 1% capacity: 1,821 [739, 2,902] (30 days) against 876 (true labels); with undisputed automatic declines left unlabelled the worst window still has 196 / 173 / 202 (544 / 216 / 155 with them booked as fraud) | suggestive (three seeds; the mechanism check is one cell and noisy); conditional on the assumed complaint rate of 30% | `dynamic_labels.py --parts d4 d6`; `D4_auto_declines`, `summary_merged/D6_confirm_declines` | open; new; qualifies OPS-05's "safe regime" (a hypothetical loop: the repository has no retraining job) |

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
(convincing for the months pooled; month by month it holds in seven of seven under count and capped costs and in six
of seven under money costs, see below). The band alone is cheaper than the threshold under count costs, as the
project says, and not under money costs, where its reviewed frauds are large. The escalate-only override halves the
deployed rule's money cost, but only 9% of its count or capped cost: the saving is the handful of very large frauds
the override would have put in front of a fallible analyst.

**Month by month (`T3_per_month.csv`; added after the independent verification, which computed the two money rows
that matter and found month 1006).** A ratio of costs summed over seven months is dominated by the months in which
the denominator is large, and the plain threshold's money cost is heavy-tailed: 0.41M to 0.69M in months 1001 to
1005, 3.06M in month 1006 and 1.57M in month 1007, when it let large frauds through. The same ratios for each month
by itself (months 1001 to 1007, in order):

| Comparison | Cost model | Pooled | Per month | Months in which the first policy is cheaper |
|---|---|---|---|---|
| deployed, arrival order, release / threshold | money | 6.14 | 16.9, 10.5, 13.8, 14.0, 9.6, 1.53, 3.67 | 0 of 7 |
| deployed, risk order / threshold | money | 3.08 | 7.6, 4.8, 8.2, 5.1, 4.6, 0.88, 2.2 | 1 of 7 (month 1006) |
| | count | 1.16 | 1.14, 1.23, 1.15, 1.26, 1.20, 1.03, 1.16 | 0 of 7 |
| | capped at 10k | 2.25 | 2.41, 2.57, 2.13, 2.67, 2.28, 1.87, 2.06 | 0 of 7 |
| band alone / threshold | money | 1.54 | 2.21, 2.15, 2.23, 2.32, 2.86, 0.68, 1.77 | 1 of 7 |
| escalate-only / threshold | money | 1.58 | 3.05, 2.89, 2.29, 2.56, 3.11, 0.64, 1.38 | 1 of 7 |
| escalate-only / deployed (both risk order) | money | 0.51 | 0.40, 0.60, 0.28, 0.51, 0.68, 0.73, 0.63 | 7 of 7 |
| expected loss / threshold | money | 0.47 | 0.94, 0.79, 0.68, 0.81, 0.69, 0.25, 0.37 | 7 of 7 |
| | count | 0.56 | 0.55, 0.52, 0.64, 0.53, 0.59, 0.52, 0.58 | 7 of 7 |
| | capped at 10k | 0.65 | 0.63, 0.58, 0.70, 0.67, 0.64, 0.67, 0.65 | 7 of 7 |

So "about three times" is a pooled figure with a wide interval (3.08 [1.83, 5.94]). In five months of seven the
deployed rule cost 4.6 to 8.2 times the threshold in money; in month 1007, 2.2 times; and in month 1006, when the
threshold's own cost was 3.06M, the threshold was the dearer rule (0.88). Under count costs and capped losses, which
are not driven by the tail, the deployed rule is the dearer one in every month. "About half" for the expected-loss
rule is pooled in the same way: it is cheaper than the threshold in every month, by 6-32% in five months and by
63-75% in the two months that carry the threshold's large losses.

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
Its effect is through retraining: 6.8 crosses chargeback delays of 7, 30 and 60 days with the label regime, and 6.10
crosses capacity, analyst accuracy and label delay with retraining in the loop.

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

Two things to read. First, release-on-overflow with arrival order is catastrophic below the rule's demand and no other
combination is. Second, the floor every deployed variant converges to, 9.5%, is ten percent of the 91.4% of fraud
value that the deployed rule sends to a 90% analyst plus the 0.4% it allows: more capacity cannot go below it, only
better analysts or a narrower review set can. Blocking on overflow has the lowest fraud loss at low capacity and the
highest false declines (1,039-1,084 a month at 1% capacity against about 280).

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

With the five merchant accounts of this construction the override reaches 51-58% of the new-type frauds in each
month (111 of 195, 114 of 196, 90 of 176), and they are the large ones (83% of the type's value is saved with 90%
analysts). The top-k row is the placebo A05 asked of the OOD flag: a queue of the same size ordered by the model's
score reaches 6-7% of them, so on this type the flag carries information the score does not. In the novel months
3.4% [2.2, 4.5] of the OOD rows below the band are fraud, against 0.046% in the base months.

**The reach by count depends on the merchants being shared** (added after the independent verification, which found
it on month 3001: 57% to 39% of frauds, 92% to 86% of value; repeated here with the audit's own code on all three
months, `novel_pool.py`, `verification/novel_merchant_pool.csv`; the month 3001 rows agree with the verifier's
figures). The new type sends about 190 frauds a month to five merchant accounts, so each account collects dozens of
large payments. The same frauds sent to 50 merchants, or to one merchant each (months 3001 / 3002 / 3003; costs are
means of the three months at 1% capacity, risk order, 90% flat analysts):

| Merchants | New-type frauds sent to review | Share | Share of the type's value sent to review | New-type frauds flagged as novel | New-type frauds executed | Money cost (k): deployed / escalate-only / threshold |
|---|---|---|---|---|---|---|
| 5 shared (this audit) | 111 of 195 / 114 of 196 / 90 of 176 | 57 / 58 / 51% | 92 / 95 / 91% | 52 / 52 / 46% | 50% | 3,747 / 3,213 / 14,038 |
| 50 shared | 76 / 80 / 64 | 39 / 41 / 36% | 86 / 91 / 85% | 34 / 35 / 32% | 65% | 4,377 / 3,841 / 14,039 |
| one per fraud | 75 / 76 / 66 | 38 / 39 / 38% | 86 / 91 / 87% | 35 / 34 / 34% | 66% | 4,324 / 3,789 / 14,039 |

So "51-58% of the new type reaches review" is a property of the five-merchant pool. With merchants that are not
shared it is 36-41%, and two thirds of the new-type frauds are executed instead of half. The only inputs that differ
between the three variants are the destination-history features, so about a third of the novelty flags on this type
come from the shared destinations. What reaches review in every variant is the money, 85% of the type's value or
more: the frauds the flag reaches are the large ones (with merchants that are not shared, 36-41% of the frauds carry
85-91% of the value). The flag reaches this type mainly through the generator's fraud signature, which the
conversion keeps, and above all through the amount: the type's median is 16,800 to 21,900 against 660 for a
legitimate PAYMENT, and 26-30% of the same frauds were already flagged before they were made PAYMENTs to merchants.
The money conclusion survives the change of pool (the two rules with the novelty review cost 3.8M and
4.3M to 4.4M a month against 14.0M for the threshold, where they cost 3.2M and 3.7M with five merchants); the count
figure does not. The dynamic study (6.8 to 6.10) uses the five-merchant pool throughout and was not rerun with
another, so its new-type stop rates carry the same dependence.

Caveats that keep this at "suggestive": three months; one archetype, built by this audit, which keeps the
generator's fraud signature (large amount, drained origin) and changes only the type and the destination, so it is
novel to the isolation forest almost by construction (the data-realism audit showed "frauds look novel" is a
generator artifact); the merchant pool, above; A05 found the opposite for the project's own evasion attacks, which
make frauds *less* novel. The defensible reading is narrow: the override pays when a new fraud type is unusual in
feature space, which here means large, and an escalate-only override keeps all of that benefit. Nothing here says
the override would reach a new type of ordinary size.

### 6.8 Retraining on delayed, selective labels (dynamic parts d1 and d3)

Setup as in section 4: a 240-day stream, 2,000 transactions a day, half the frauds a new type from day 90, the
deployed rule with a risk-ordered queue of 20 reviews a day (1%), 90% flat analysts, a refit every 14 days. "Late"
is days 144-239 (125, 134 and 133 new-type frauds in the three seeds). Every configuration of a seed sees the same
transactions and the same analyst, report and complaint draws, so differences within a seed are paired. There are
three seeds: every bracket below is a t-interval over three values and should be read as a range, and the three
values are given (seed 0 / 1 / 2). Tables: `D1_per_seed.csv`, `D1_paired.csv`, `D3_two_by_two.csv`,
`D3_diagnostics.csv`, `D1_threshold_curve.csv`, `D1_band_curve.csv`.

| What the refit is given | New-type frauds stopped, late | False declines, late | Worst full 28-day window | Final 12 days (228-239) | Wrong training labels at the last refit |
|---|---|---|---|---|---|
| nothing (never retrained) | 62 / 57 / 56% | 181 / 155 / 234 | 63 / 62 / 77 | 24 / 19 / 37 | - |
| the true label at once (`oracle`) | 78 / 83 / 77% | 202 / 187 / 204 | 83 / 84 / 65 | 18 / 16 / 33 | 0 |
| flagged rows true, every other row assumed legitimate (`implicit_negative`, as `feedback.py`) | 76 / 80 / 82% | 177 / 152 / 171 | 64 / 60 / 65 | 21 / 21 / 27 | 87 / 73 / 52 |
| the bank's labels, rows at least 60 days old only (`matured`) | 62 / 61 / 65% | 207 / 182 / 213 | 53 / 80 / 72 | 59 / 19 / 26 | 141 / 140 / 183 |
| flagged rows only (`flagged_only`, as `feedback.py`) | 30 / 31 / 26% | 307 / 262 / 325 | 167 / 133 / 130 | 20 / 20 / 54 | 0 |
| the bank's labels, everything known that day; chargebacks after 7 days | 84 / 63 / 68% | 11,276 / 2,089 / 4,084 | 4,941 / 922 / 1,679 | 2,383 / 474 / 1,020 | 5,856 / 1,139 / 2,114 |
| the same; chargebacks after 30 days | 70 / 66 / 68% | 7,218 / 2,048 / 5,558 | 3,004 / 873 / 2,371 | 1,911 / 542 / 1,336 | 3,522 / 1,075 / 2,856 |
| the same; chargebacks after 60 days | 70 / 65 / 65% | 7,263 / 1,976 / 2,872 | 3,005 / 868 / 1,184 | 1,911 / 469 / 691 | 3,557 / 1,072 / 1,514 |

In the first window (days 60-87) every configuration in the table has 44 to 77 false declines.

The "worst window" is the worst of the six full 28-day windows (days 60 to 227). The stream's last window has 12
days and is not in that maximum, because a 12-day count is not comparable with a 28-day one. The first version of
this document did not say so, and the independent verification found that leaving it out is not neutral. It is now
a column of its own (a raw count; multiply by 28 / 12 = 2.3 for a full-window rate; `D1_per_seed.csv`, columns
`final_window_*`). It changes three readings. For the bank-label runs the final 12 days have a higher daily rate
than the worst full window in all nine runs, so the loop is still growing when the stream ends. With matured labels
seed 0 has 59 false declines in those 12 days, a rate of 138 per 28 days against a worst full window of 53. And
"late" (days 144-239) includes those days in every row.

**A runaway false-decline loop (OPS-05).** Refitting on every label the bank has that day ran away in all nine runs
(three chargeback delays on three seeds): the worst full 28-day window has 868 to 4,941 false declines, against at
most 84 in any full window with true labels at the same capacity (and 18 / 16 / 33 in the final 12 days, a rate of at
most 77 per 28 days), and the daily count is still rising when the stream ends (the final 12 days hold another 469
to 2,383). This is a statement about the refit design of section 4, which this audit built: the repository has no
retraining job. The six
runs at unlimited capacity (with and without a 1% random audit) did the same (435 to 3,936 in the worst window). What
goes wrong is visible in the diagnostics of the rerun with chargebacks after 7 days (mean of three seeds): 2,489 of
the 2,514 false declines of days 200-227 are automatic blocks, not analyst errors; the mean calibrated fraud
probability of a legitimate transaction rises from 0.0008 to 0.019; the review band chosen by the refit shrinks from
[0.036, 0.61) to [0.083, 0.091); and the tuned raw threshold falls from 0.87 / 0.95 / 0.87 to 0.02 / 0.18 / 0.09. The
refit learns its calibrator and operating points from the most recent labelled rows, and under a bank's label process
those rows are not a sample of traffic.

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

**The regime that did not run away is slow.** Training only on rows at least 60 days old did not run away: its
worst full window has 53 / 80 / 72 false declines, where true labels have 83 / 84 / 65 and every bank-label run has
868 or more. It was not flat either, and the first version of this document overstated it ("never ran away, 53 to
80 in its worst window"; "at most 80 in any window"). Seed 0 has 59 false declines in the final 12 days, a rate of
138 per 28 days and 1.7 times the worst window of the same seed's true-label run (83). In the second set of runs
(6.11) that window has 25, and seed 2 has a full window of 102 instead, 1.6 times its true-label run (63). So in one
seed of three, in each set, one window reached about 1.6 times the true-label level (the independent verification,
which found both, puts it at "up to about twice"). Twelve days at the end of a stream cannot show whether the 59 is
the start of a growth. Its price is detection speed: 16 / 22 / 13 points fewer new-type frauds stopped than with true
labels (-17 points [-28, -6]), a money cost 307k / 227k / 215k higher over the 96 late days, and within the five
months after the new type appears it is barely ahead of never retraining (+1 / +5 / +8 points). The new type appears
on day 90, its first allowed frauds become usable on day 150, and the first refit that sees them is on day 158.

**`feedback.py`'s two assumptions, on a stream with the deployed rule (OPS-06).** Assuming that every unflagged row is
legitimate is nearly free here: the new-type stop rate is within 5 points of true labels in every seed (-2 / -3 / +5),
with 52 to 87 wrong labels among the roughly 336,000 deployed rows of the last refit, because at 0.13% fraud almost
every unflagged row is legitimate. Training on flagged rows only is the worst thing tested, worse than never
retraining in every seed (-31 / -26 / -30 points; +0.9M / +1.3M / +1.5M money cost): the refit picks its OOD cut-off
and its band on the latest labelled rows, those rows are the ones the rule itself flagged, and a novelty detector
recalibrated on its own alerts stops alerting (the OOD flag rate falls from 0.78% of traffic to 0.11% and the reviews
from 509 to 92 per window; `flagged_only_rerun` in `D3_diagnostics.csv`). `feedback.py` reports the opposite order for
these two (flagged-only 0.62, implicit negatives 0.57, full labels 0.72 recall on a new pattern), on random rounds of
one period, with the raw threshold and no review rule; AUD-17 already found that ranking within noise. This is not a
like-for-like test of `feedback.py`, a point the independent verification made. The reversal is produced by a step
`feedback.py` does not have (the refit's recalibration of the OOD cut-off and band on rule-selected rows), and the
outcome here is a stop rate under the three-way rule, not recall at the raw threshold. What is shown is that
`feedback.py`'s ranking does not carry over to such a refit, not that it is wrong in `feedback.py`'s own setting.

**A random audit (1% of the transactions the rule would allow).** As a decision device it is a cost. In the static
study, at a capacity that does not bind, it adds 96 reviews a day (219 against 123), finds 0.14 frauds a month (1%
of the 12.6 the rule allows) and, with 90% analysts, adds 297 false declines a month (count cost 764 to 1,060, money
cost 3.30M to 3.36M); at 1% capacity there is no spare capacity and nothing changes (6.2). As a source of labels it
did nothing measurable here. On top of the runaway regime the loop swamps it (late false declines +2,439 / +192 /
-3,272). On top of matured labels at unlimited capacity the new-type stop rate is the same (-0.8 / 0.0 / 0.0
points) with 194 / 77 / 261 more false declines in the 96 late days; that regime uses a label only when its row is
60 days old, so it could not show a speed benefit, and an audit feeding a regime with provisional negatives was not
run. The arithmetic says not to expect much: at 0.13% fraud a 1% audit of 2,000 transactions a day reviews 20 rows
containing 0.026 frauds, one fraud every 38 days. A targeted audit (the highest-scoring unflagged rows, as
`feedback.py`'s `flagged_plus_targeted_audit`) is what the `topk` policy does (6.2, 6.7).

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
construction. Strength: the loop and the two-by-two are convincing inside the simulator for this refit design (every
run on three seeds, effects of 3 to 36 times) and conditional on the label rules; the ranking of regimes is
suggestive (three seeds, the same sign in each).

### 6.9 Fraudsters who adapt (dynamic parts d2 and d5)

The same stream without the scripted new type. From day 60 on, every 14 days the fraudsters re-weight four ways of
committing a fraud (the generator's own pattern; `partial_drain` and `small_amounts`, two of the project's evasion
attacks; the colluding-merchant PAYMENT) towards whatever worked in the last 14 days (exponential weights, eta 4, 5%
of frauds spread uniformly; they see only whether their own transactions went through). "Worked" means the share of
attempts that went through in d2, and the money taken per attempt in d5. Each policy is refitted on true labels at
once (the defender's best case) or on the bank's labels at least 60 days old (the regime of 6.8 that does not run
away); the deployed rule is also run without any refit. Capacity 1%, 90% flat analysts, three seeds, common random
numbers. Outcomes are over the whole deployment (days 60-239, 180 days), seed 0 / 1 / 2, because the day on which
the fraudsters find what works differs between seeds, so a fixed late period catches some runs before and some after
the model has seen the new pattern. Tables: `D2_whole_per_seed.csv`, `D2_whole_paired.csv`, `D2_final_mix_per_seed.csv`
and the same with `D5`; the late-period versions are `D2_per_seed.csv` and `D2_paired.csv`.

| Fraudsters chase | Policy | Refit on | Frauds that went through | Fraud value lost (k) | False declines | Money cost (k) |
|---|---|---|---|---|---|---|
| approvals (d2) | deployed, risk order | never | 58 / 67 / 56% | 2,254 / 2,285 / 4,091 | 346 / 335 / 470 | 2,646 / 2,658 / 4,530 |
| | deployed, risk order | true labels | 32 / 34 / 38% | 3,083 / 1,101 / 3,702 | 315 / 360 / 369 | 3,471 / 1,450 / 4,100 |
| | deployed, risk order | matured labels | 41 / 56 / 51% | 2,512 / 1,660 / 4,631 | 479 / 389 / 417 | 2,952 / 2,021 / 5,047 |
| | escalate-only | true labels | 35 / 34 / 37% | 2,221 / 1,027 / 2,392 | 519 / 364 / 360 | 2,698 / 1,388 / 2,795 |
| | escalate-only | matured labels | 40 / 55 / 54% | 2,324 / 1,586 / 3,827 | 434 / 403 / 435 | 2,854 / 1,981 / 4,258 |
| | expected loss | true labels | 28 / 25 / 32% | 1,418 / 984 / 3,095 | 1,165 / 875 / 1,098 | 1,898 / 1,374 / 3,580 |
| | expected loss | matured labels | 34 / 43 / 45% | 3,952 / 4,508 / 5,955 | 2,548 / 1,695 / 2,361 | 4,728 / 4,986 / 7,071 |
| | plain threshold | true labels | 51 / 39 / 44% | 6,567 / 4,311 / 15,240 | 567 / 922 / 828 | 6,794 / 4,573 / 15,509 |
| | plain threshold | matured labels | 61 / 63 / 63% | 17,893 / 12,972 / 17,599 | 1,325 / 664 / 1,086 | 18,374 / 13,206 / 18,017 |
| money (d5) | deployed, risk order | never | 35 / 37 / 24% | 3,076 / 3,574 / 5,299 | 329 / 328 / 458 | 3,447 / 3,944 / 5,727 |
| | deployed, risk order | true labels | 30 / 23 / 12% | 2,784 / 3,272 / 4,743 | 316 / 323 / 349 | 3,179 / 3,619 / 5,141 |
| | deployed, risk order | matured labels | 33 / 34 / 27% | 2,788 / 3,577 / 5,681 | 449 / 430 / 395 | 3,215 / 3,961 / 6,090 |
| | escalate-only | matured labels | 33 / 34 / 25% | 2,757 / 3,431 / 4,250 | 371 / 493 / 439 | 3,287 / 3,920 / 4,689 |
| | expected loss | matured labels | 33 / 39 / 44% | 3,927 / 8,312 / 8,707 | 2,532 / 1,774 / 2,249 | 4,705 / 8,807 / 9,752 |
| | plain threshold | true labels | 33 / 29 / 36% | 4,992 / 3,543 / 19,602 | 678 / 639 / 432 | 5,239 / 3,760 / 19,790 |
| | plain threshold | matured labels | 67 / 62 / 37% | 21,432 / 14,028 / 17,488 | 1,222 / 696 / 926 | 21,893 / 14,274 / 17,863 |

**The ranking of the static study reverses (OPS-12).** On stationary fraud the plain threshold costs a third of the
deployed rule, pooled over the months (6.2). Against fraudsters who adapt it cost more in all twelve paired runs (two
objectives and two label regimes on three seeds): 3.3M / 3.1M / 11.4M and 2.1M / 0.1M / 14.6M more with true labels,
15.4M / 11.2M / 13.0M and 18.7M / 10.3M / 11.8M more with matured labels, over 180 days in which the deployed rule
cost 1.5M to 6.1M. With
matured labels the threshold loses 40 to 53% of the fraud value and the deployed rule 7 to 17%. The fraudsters find
the one pattern the model has never seen, a rule with no input except the model's score lets all of it through
until labelled examples arrive, and with a bank's label maturity that takes two months; the novelty review reaches
about half of those frauds, and most of their value, from the first day (6.7; with the five shared merchants used
here). The label delay is what the pure-model rule cannot afford: for the threshold, matured labels cost 11.6M /
8.6M / 2.5M and 16.7M / 10.5M / -1.9M more than true labels; for the deployed rule the same difference is between
-0.5M and +0.9M in all six runs.

**The escalate-only override was not worse.** Its money cost minus the deployed override's, in thousands, seed
0 / 1 / 2: -773 / -62 / -1,305 (approvals, true labels), -98 / -40 / -790 (approvals, matured labels), +72 / -42 /
-1,402 (money, matured labels). Four of the nine differences are savings of 0.8M to 1.4M. The other five are under
0.1M either way on costs of 1.4M to 4.0M from sampled analyst verdicts, which is a tie and not a saving; the first
version of this document counted them as "cheaper in eight of nine", and the independent verification called three
of them ties. So the recommendation of 6.2 does not give up the insurance on this menu, and is not shown to add to
it.

**The expected-loss rule depends on fresh labels.** With true labels it was cheaper than the deployed rule in all
three seeds (by 1.6M / 0.1M / 0.5M). With matured labels it was dearer in all six runs (by 1.5M to 4.8M), with four
to six times the false declines (1,695 to 2,548 against 389 to 479): it has no novelty input, and once it half-learns
the new pattern it declines large legitimate payments on small probabilities, because for a large amount a few
percent of fraud probability already outweighs the cost of a decline.

**Where the fraud goes depends on the rule, and counts and money part ways (OPS-13).** Fraudsters who chase
approvals end on small-amount fraud against every rule with a novelty review (72 to 96% of the final mix in 14 of
the 15 deployed and escalate-only runs) and on merchant collusion against the threshold with matured labels (96% in
each seed). Against the deployed rule that is never retrained, 58 / 67 / 56% of their frauds go through, 77 / 80 /
73% in the last 96 days against 16% in the first window: by the count-based metrics the project reports, the model
has collapsed. The value lost is 10 / 20 / 16% of what was attempted, and the attempted value itself is down to
2.4M / 3.5M / 4.7M in the last 96 days from about 25M at the starting pattern's rate, because small frauds are what
gets through. Fraudsters who chase money do not make that move: they end on merchant collusion in 20 of 21 runs,
keep attempting 18M to 19M per 96 days, and against the same never-retrained rule get 35 / 37 / 24% of their frauds
and 8 / 12 / 12% of the value through. A count-based recall and a money-based loss rate can therefore move in
opposite directions, and which one moves depends on what the fraudsters want.

**Refitting bought little money in 180 days.** For the deployed rule, refitting on matured labels against never
refitting changed the money cost by +0.3M / -0.6M / +0.5M (d2) and -0.2M / 0.0M / +0.4M (d5): no consistent sign.
Refitting on true labels: +0.8M / -1.2M / -0.4M (d2), -0.3M / -0.3M / -0.6M (d5). The novelty review does most of the
work on this menu of patterns; retraining lowers the number of frauds that go through (d2: 32 to 38% with true
labels against 56 to 67%) more than the money.

**Limits.** The menu has four patterns. `partial_drain` never works. `small_amounts` is the only way to look
ordinary and it is low-value by construction (amounts capped at 1,000 to 10,000). Merchant collusion is unusual in
feature space by construction, mainly through its amount and for about a third of its flags through the five shared
merchants (6.7), which is why the novelty review reaches it. A fraud that looks ordinary and
takes a large amount is not on the menu, and the red-team study (`docs/adaptive_red_team_report.md`) shows such
attacks exist against this stack; against them the novelty review would not help and these rankings need not hold.
The fraudsters learn by a fixed rule and see only approvals. Three seeds; the spread between seeds is large (seed 2
of the threshold with true labels loses 15M to 20M where the other seeds lose 3.5M to 6.6M, because of when the
new pattern is found relative to the refits). Strength: the reversal against the threshold with matured labels is
convincing inside the simulator for this menu (six of six runs on three seeds, differences of 10M or more against
costs of 2M to 6M); with true labels it is suggestive (six of six, one by 0.1M); everything else here is suggestive.
None of it is evidence about a new pattern the novelty detector cannot see.

### 6.10 Capacity x analyst accuracy x label delay, with retraining in the loop (dynamic part d4)

The static tables of 6.3 cannot show a label delay, so the three factors were crossed on the stream of 6.8 (240
days, 2,000 transactions a day, half the frauds a new type from day 90; the deployed rule, a risk-ordered queue, an
unreviewed case gets the model's decision, a refit every 14 days). Capacity: 0.5%, 1% and unlimited (10, 20 and
about 27 reviews a day). Analysts: flat accuracy 0.75, 0.9 and 1.0. Label delay L: 0 (the true label at once), 30
and 60 days (the bank's labels with chargebacks after L days, training only on rows at least L days old, so L is
both the chargeback delay and the age at which "no news" counts as legitimate; this is the regime that did not run
away in 6.8). That is 27 cells and 81 runs. Outcomes are over the whole deployment (days 60-239: 459 / 472 / 467
frauds worth 41.4M / 31.2M / 44.1M, of them 192 / 195 / 199 of the new type), from sampled analyst verdicts with
random numbers common to every run of a seed. Tables: `D4_cube.csv` (every cell with a t-interval over the seeds
and the four cost components), `D4_per_seed.csv`, `D4_main_effects.csv`, `D4_cell_contrasts.csv`,
`D4_auto_declines.csv`.

Mean of three seeds. Each cell: fraud value lost / false declines / new-type frauds stopped / money cost (k).

| Analysts | Label delay | Capacity 0.5% | 1% | Unlimited |
|---|---|---|---|---|
| 0.75 | 0 | 32.7% / 463 / 48% / 13,484 | 27.3% / 876 / 54% / 11,768 | 27.3% / 1,189 / 54% / 12,026 |
| | 30 | 39.8% / 702 / 28% / 16,096 | 30.0% / 1,821 / 47% / 13,396 | 26.9% / 2,339 / 52% / 12,336 |
| | 60 | 39.4% / 501 / 26% / 15,996 | 29.1% / 884 / 43% / 12,536 | 27.6% / 1,551 / 48% / 12,305 |
| 0.9 | 0 | 15.8% / 239 / 57% / 6,482 | 9.1% / 379 / 65% / 3,898 | 9.1% / 503 / 65% / 4,002 |
| | 30 | 16.8% / 213 / 41% / 6,768 | 11.4% / 423 / 54% / 4,893 | 9.5% / 564 / 57% / 4,177 |
| | 60 | 14.9% / 214 / 39% / 6,004 | 9.9% / 365 / 53% / 4,196 | 9.6% / 497 / 55% / 4,194 |
| 1.0 | 0 | 9.2% / 82 / 63% / 3,786 | 1.7% / 62 / 73% / 703 | 1.7% / 62 / 73% / 723 |
| | 30 | 7.4% / 51 / 57% / 2,857 | 2.1% / 54 / 68% / 859 | 2.1% / 54 / 68% / 876 |
| | 60 | 6.7% / 32 / 54% / 2,593 | 2.2% / 35 / 65% / 889 | 2.2% / 35 / 65% / 904 |

The intervals over three seeds are wide in every cell (the reference cell, 1% capacity, 90% analysts, true labels:
9.1% [1.4, 16.8] of fraud value lost, 379 [344, 413] false declines, money cost 3,898k [402, 7,394]) because the
seeds differ in how much fraud value they carry and in which large frauds reach an analyst who gets them wrong. The
factor effects are therefore read within seed. Main effects (each factor's levels averaged over the other two; mean
and t-interval over the three per-seed differences, which are given in brackets; the last column counts the 27
paired cells, the other two factors and the seed held fixed, in which the money cost fell):

| Factor | Contrast | Money cost (k) | Count cost | False declines | New-type frauds stopped (points) | Cells cheaper |
|---|---|---|---|---|---|---|
| analysts | 0.9 against 0.75 | -8,370 [-16,622, -117] (-9,088 / -4,747 / -11,274) | -1,199 [-1,602, -796] | -770 | +9.6 [4.6, 14.6] | 27 of 27 |
| | 1.0 against 0.75 | -11,750 [-23,103, -397] (-11,183 / -7,490 / -16,577) | -1,928 [-2,363, -1,492] | -1,095 | +21.0 [14.3, 27.6] | 27 of 27 (1.0 against 0.9) |
| capacity | 1% against 0.5% | -2,325 [-4,616, -35] (-1,668 / -1,929 / -3,379) | +20 [-36, 77] | +267 | +12.1 [9.0, 15.1] | 27 of 27 |
| | unlimited against 0.5% | -2,502 [-5,840, 836] (-1,573 / -1,891 / -4,043) | +182 [85, 280] | +477 | +13.8 [9.7, 17.8] | 7 of 27 (unlimited against 1%) |
| label delay | 30 days against 0 | +598 [-866, 2,063] (-69 / +1,047 / +818) | +471 [244, 698] | +263 | -8.7 [-18.7, 1.4] | 3 of 27 |
| | 60 days against 0 | +305 [-714, 1,324] (+169 / +766 / -20) | +328 [174, 482] | +29 | -11.3 [-13.1, -9.5] | 4 of 27 |

Analyst time and customer friction are 18k and 8k at 0.5% capacity, 35k and 16k at 1%, 44-49k and 20-23k unlimited:
together between 0.1% and 12% of the money cost in the 81 runs. As in 6.3, what a review costs is the analyst's
error, not the analyst's time.

**Over these ranges the accuracy step moved the money cost most (OPS-14).** From 75% to 90% the money cost fell in
all 27 paired cells, by 3.7M to 13.9M over 180 days (9.1M / 4.7M / 11.3M per seed, averaged over the nine
configurations); from 90% to 100% again in all 27, by 1.6M to 6.9M. The reason is OPS-01: the rule sends most of the
fraud value to an analyst, so the value lost is close to the analyst's error rate times that value (27-40% lost at
75%, 9-17% at 90%, 2-9% at 100%). In the cell means, no capacity or label delay in the cube makes up for the 15
points between 75% and 90%.

Three things limit what that says; the independent verification raised all three. The 27 pairs are nine
configurations of the other two factors on the same three streams, with common random numbers: the independent
sample is three seeds, and "27 of 27" shows that the sign does not depend on the configuration, not that it was
observed 27 times. The direction is largely expected by construction: with the same analyst draws, a 90% analyst's
errors are a subset of a 75% analyst's on any case both review, so a lower cost is what the simulator is built to
give and only the size is a result. And "accuracy outweighs capacity, and capacity outweighs label delay", as the
first version of this document put it, compares the steps this audit chose (75 to 90%, 0.5 to 1%, 0 to 60 days)
under the flat analyst model; other steps, or analysts who do not err on clear cases, could order the factors
differently. It is not a ranking of the factors in general.

**Capacity matters up to the rule's demand and not beyond, and the step below it costs the new type.** From 0.5% to
1% the money cost fell in all 27 paired cells (by 0.2M to 5.6M) and the new-type stop rate rose in all 27 (by 6 to
23 points), with 267 more false declines on average. From 1% to unlimited the money cost rose in 20 of 27 cells
(median +20k), the false declines never fell (+211 on average, none with perfect analysts) and the new-type stop
rate was unchanged in 15 cells. This qualifies OPS-04. On known patterns a smaller queue was the cheaper one (6.3:
3.05M at 0.5% against 3.23M at 1%), because every review it skips is an analyst error avoided. With a new type in
the stream the same small queue is the dearer one in every cell: the queue is ordered by the model's score, the new
type's frauds are the ones the model scores low, so they are the cases left unreviewed, and an unreviewed case gets
the model's decision, which is to allow it. "More capacity raises cost" is true of capacity beyond what the novelty
flags need, and of known patterns; it is not a reason to staff below the rule's demand. (A queue that reserves
places for novelty-flagged cases was not tested.)

**A label delay costs detections, not money, in 180 days.** With a 60-day delay the new-type stop rate was lower
than with true labels in all 27 paired cells (-11.3 points [-13.1, -9.5]; 30 days: lower in 24 of 27) and the count
cost higher in all 27 (+328 [174, 482]). The money cost has no consistent sign (+169k / +766k / -20k per seed; dearer
in 23 of 27 cells with a median of +250k and a range of -3.6M to +4.0M), which is the result of 6.9 again: the
novelty review reaches the large frauds of the new type from the first day whatever the labels are, so what delayed
labels lose is mostly small frauds. Between 30 and 60 days there is no consistent difference in cost (13 cells
cheaper, 14 dearer).

**Training on matured labels is only as safe as the analysts (OPS-15).** In 6.8 the regime that trains only on
matured rows did not run away with 90% analysts. The cube shows the condition. Count the legitimate transactions
that the model itself declines (automatic blocks, not analyst errors) in the worst 28-day window of each run
(`D4_auto_declines.csv`):

| Analysts | True labels | Matured, 30 days | Matured, 60 days |
|---|---|---|---|
| 0.75 | 19 to 55 | 89 to 798 (216 to 798 at 1% and unlimited capacity) | 34 to 371 (196 to 371 at unlimited capacity) |
| 0.9 | 19 to 55 | 16 to 73 | 13 to 38 |
| 1.0 | 19 to 55 | 6 to 60 | 3 to 32 |

Each entry is the range over nine runs (three capacities, three seeds); with true labels the model does not depend
on the analysts, so the first column is the same nine runs three times. The maximum here is over all seven windows,
the final 12-day window included as a raw count, so it can understate a run whose worst days are its last twelve and
cannot overstate one. In the second set of runs the 75% entries are 89 to 593 (30 days) and 3 to 378 (60 days): with
a 60-day maturity one run did not degrade at all (6.11). With 75% analysts and a 30-day maturity all
nine runs are above every true-label run, and the false declines of the whole deployment at 1% capacity are 1,821
[739, 2,902] against 876 with true labels and 884 with a 60-day maturity. A 75% analyst wrongly declines a quarter
of the legitimate customers in the queue; 70% of them do not complain, the decline stays in the labels as a fraud,
and the refit learns that customers like these are frauds. More capacity makes it worse, not better (more reviews,
more wrong verdicts, more wrong labels), and a longer maturity slows it.

A mechanism check (part d6, run at the merged head, three seeds; `summary_merged/D6_confirm_declines.csv`) re-ran
the cell with 75% analysts, 1% capacity and a 30-day maturity with undisputed automatic declines left unlabelled, so
that the model cannot learn from its own declines and only the analysts' wrong verdicts remain in the labels. The
worst window still has 196 / 173 / 202 automatic declines of legitimate transactions (0 to 3 in the first window),
against 544 / 216 / 155 with the declines booked as fraud. So the analysts' wrong verdicts are enough to start it,
and booking the model's own declines as fraud made it larger in two seeds of three and not in the third. This is a
milder relative of the loop in 6.8 (hundreds of false declines a window, not thousands), and it is suggestive, not
convincing: three seeds, one cell, and run-to-run variation of the same size as the difference between the two
variants (at 90% analysts the same switch gave 73 / 27 / 107 against 59 / 23 / 14).

**Limits.** Three seeds, one stream design, one new type that the novelty flag can see (6.7), flat analysts only,
and outcomes from sampled verdicts on heavy-tailed amounts: a single large fraud released by a simulated analyst
moves a cell by a million. The interactions are not resolved (27 cells, three seeds each). L changes two things at
once by design (the chargeback delay and the maturity age). Strength: suggestive throughout, because the
independent sample is three seeds. The accuracy effect and the 0.5% to 1% step have the same sign in every seed and
every configuration (27 of 27 paired cells each), and the direction of the first is expected by construction; the
label-delay effect on detections has the same sign in every cell for 60 days and in 24 of 27 for 30; everything
about money and label delay is unsupported, and so is any ranking of the three factors beyond the steps tested.

### 6.11 What reproduces at the head of this branch

The static study and dynamic parts d1 to d5 were run on branch `sprint/a06-operations-r2` (last commit `f5f212e`),
before this branch merged the sprint branch. The merge brought two changes into functions the simulator calls:
`sequence.add_history` now sums an account's prior amount within the account, which moves the two prior-amount
features in their last bits (by up to 7e-8 on the synthetic file, by its own docstring), and
`calibration.selective_table` now scores each candidate review band at the four decimals it is stored with, which
changes the band `choose_band` picks in some refits. Neither was made for this study and neither is wrong.

**Static study: reproduces exactly.** `static_policies.py --months 7 --out <scratch>` at the merged head (173
seconds) gives `composition.csv`, `latency.csv` and `novel.csv` byte for byte and `grid.csv.gz` and `daily.csv.gz`
with identical content after decompression. Every number in 6.1 to 6.7 is therefore reproducible at the head. (The
deployed bundle is not refitted there, and no score crossed a decision boundary.)

**Dynamic study: the same experiment, not the same runs.** Every dynamic part was run again at the merged head
(`dynamic_merged/`, 195 runs; summary tables in `summary_merged/`). Of the 186 runs that exist in both sets, 85 are
identical in every outcome column of every 28-day window (`REPLICATION_runs.csv`): 31 of 62 for seed 0, 54 of 62 for
seed 1, none of 62 for seed 2. For seeds 0 and 1 every run that differs has a refit that chose another review band at
the same threshold, which is the second change (37 and 13 runs have such a refit; in 6 and 5 of them no outcome
changed). For seed 2 the first model, trained on the warm-up days with every label, is already a different model (its
tuned threshold is 0.838 where it was 0.867). The first version of this document attributed that to the first change
by elimination, listing the stream, `features.py`, `evaluate.py` and the training code as unchanged. The argument
was incomplete (the merge also changed `synth.py` and `ood.py`) and the conclusion was right. The independent
verification isolated it, and the two runs were repeated on this branch with the same result
(`verification/seed2_isolation.csv`; commands in 6.12): with only `sequence.py` put back to commit `f5f212e`, the
never-retrained run of seed 2 is the first set's run in every outcome column (threshold 0.8665, band [0.0091,
0.3636], 462 false declines, money cost 5,556k); with only `calibration.py` put back it is the second set's (0.8382,
[0.0227, 0.7273], 341, 5,741k). So the cause is `sequence.add_history`, a perturbation of at most 1e-7 in two
feature columns, shown and not inferred. That a refit on 60 days of this stream is this sensitive is the instability
the methodology audit and A05-06 describe, seen from another side. Inside the second set the determinism checks pass
again (the d3 reruns reproduce d1, two cube cells reproduce d1, the d6 rerun reproduces its cube cell), so the second
set reproduces at the head.

So the second set is not an independent replication (half of it is the same runs), and it is not a rerun either. It
is each dynamic claim under a small perturbation nobody chose. `replication.py` computes every dynamic claim the
same way from both sets (`summary_merged/REPLICATION.csv`, 74 rows); the ones the findings rest on (seed 0 / 1 / 2):

| Finding | Quantity | First set (6.8 to 6.10) | Second set (merged head) |
|---|---|---|---|
| OPS-05 | worst 28-day window of false declines, bank labels, nine runs | 868 to 4,941 | 868 to 4,941 |
| | the same with true labels | 83 / 84 / 65 | 83 / 84 / 63 |
| | late false declines: both label rules | 7,218 / 2,048 / 5,558 | 7,218 / 2,048 / 5,212 |
| | declines left unlabelled | 702 / 504 / 763 | 702 / 504 / 607 |
| | provisional negatives | 166 / 210 / 261 | 166 / 212 / 346 |
| | neither | 182 / 257 / 201 | 263 / 257 / 302 |
| | true labels | 202 / 187 / 204 | 205 / 187 / 205 |
| | new-type stop rate, matured minus true labels (points) | -16 / -22 / -13 | -16 / -24 / -14 |
| | matured labels: worst full 28-day window of false declines | 53 / 80 / 72 | 54 / 58 / 102 |
| | matured labels: false declines in the final 12 days (228-239) | 59 / 19 / 26 | 25 / 19 / 31 |
| | true labels: false declines in the final 12 days | 18 / 16 / 33 | 18 / 16 / 33 |
| OPS-06 | new-type stop rate, implicit negatives minus true labels (points) | -2 / -3 / +5 | -3 / -3 / -1 |
| | flagged-only minus never retrained (points) | -31 / -26 / -30 | -31 / -26 / -26 |
| | flagged-only: worst full window of false declines; final 12 days | 167 / 133 / 130; 20 / 20 / 54 | 167 / 133 / 157; 20 / 20 / 231 |
| OPS-12 | threshold minus deployed, money cost (k): approvals, true labels | 3,322 / 3,123 / 11,409 | 3,322 / 3,126 / 11,410 |
| | approvals, matured labels | 15,422 / 11,185 / 12,969 | 15,461 / 11,185 / 14,093 |
| | money, true labels | 2,060 / 141 / 14,649 | 2,065 / 141 / 14,650 |
| | money, matured labels | 18,678 / 10,312 / 11,773 | 18,492 / 10,312 / 11,338 |
| OPS-08 | escalate-only minus deployed, money cost (k): approvals, true labels | -773 / -62 / -1,305 | -773 / -62 / -1,305 |
| | approvals, matured labels | -98 / -40 / -790 | -189 / -40 / -616 |
| | money, matured labels | +72 / -42 / -1,402 | -374 / -42 / -991 |
| OPS-09 | expected loss minus deployed, money cost (k): approvals, true labels | -1,573 / -76 / -520 | -1,573 / -73 / -502 |
| | approvals, matured labels | +1,776 / +2,965 / +2,023 | +1,815 / +2,965 / +832 |
| | money, matured labels | +1,490 / +4,846 / +3,662 | +1,303 / +4,846 / +1,350 |
| OPS-13 | never-retrained rule, frauds through / value lost, approvals | 58 / 67 / 56% and 10 / 20 / 16% | 58 / 67 / 56% and 10 / 20 / 17% |
| | the same, fraudsters chasing money | 35 / 37 / 24% and 8 / 12 / 12% | 35 / 37 / 28% and 8 / 12 / 13% |
| OPS-14 | analysts 0.9 against 0.75, money cost (k), main effect | -9,088 / -4,747 / -11,274 | -9,031 / -4,758 / -10,598 |
| | paired cells in which the money cost fell | 27 of 27 | 27 of 27 |
| | capacity 1% against 0.5%, money cost (k), main effect | -1,668 / -1,929 / -3,379 | -1,620 / -1,940 / -4,714 |
| | paired cells in which the money cost fell; the new-type stop rate rose | 27 of 27; 27 of 27 | 27 of 27; 27 of 27 |
| | unlimited against 1%: cells cheaper; cells with fewer false declines | 7 of 27; 0 of 27 | 8 of 27; 0 of 27 |
| | label delay 60 against 0, new-type stop rate (points), main effect | -10.6 / -11.2 / -12.1 | -10.0 / -11.6 / -14.9 |
| | paired cells in which it fell; in which the count cost rose | 27 of 27; 27 of 27 | 27 of 27; 27 of 27 |
| | label delay 60 against 0, money cost (k), main effect | +169 / +766 / -20 | +119 / +789 / +515 |
| OPS-15 | worst window of automatic declines of legitimate rows, 75% analysts, 30-day maturity, nine runs | 89 to 798 | 89 to 593 |
| | 75% analysts, 60-day maturity | 34 to 371 | 3 to 378 |
| | 90% analysts, 30-day maturity | 16 to 73 | 14 to 65 |
| | true labels | 19 to 55 | 19 to 55 |

Every direction the findings state holds in the second set. What moved: with provisional negatives or with neither
label rule the late false declines of seed 2 are 1.5 to 1.7 times the true-label run (346 and 302 against 205),
where the first set had them at its level, still an order of magnitude below the cell with both rules (5,212); the
matured regime's worst full window is 102 for seed 2 where it was 72 (and 58 for seed 1 where it was 80), while the
59 false declines in the final 12 days of seed 0 are 25, so "at most 80 in any window" held in neither set and no
run of that regime ran away in either (this row was missing from the first version of this paragraph although
`REPLICATION.csv` had the full-window half of it); flagged-only training has 231 false declines in the final 12 days
of seed 2 where the first set had 54; the escalate-only override's difference from the deployed one is negative in
nine of nine adaptive runs instead of eight (three of the nine are ties of 40k to 62k, 6.9); the money cost of a
60-day label delay is positive in all three seeds instead of two. The t-interval of the capacity main
effect, which excluded zero in the first set (-2,325k [-4,616, -35]), includes it in the second (-2,758k [-6,985,
1,469]) because seed 2 moved further; the 27 of 27 paired cells are the evidence to read, not that interval. A
verifier who reruns a single configuration at the head should compare with `dynamic_merged/`, not `dynamic/`.

### 6.12 Commands

Everything was run from the worktree root through the sprint's Python wrapper
(`PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`). It needs the baseline artifacts
(`models/best.joblib`, `data/processed/test.parquet`).

    $PY -m pytest -q tests/test_sprint_ops.py                                          # 214 passed, 1 xfailed, 11 s
    $PY -m pytest -q tests/test_sprint_ops_fix.py                                      # 17 passed, 1 s (corrections)
    $PY scripts/sprint/a06-operations/static_policies.py --months 7                    # static study, 3-10 min
    $PY scripts/sprint/a06-operations/static_policies.py --months 7 --out /tmp/a06_static   # ... to compare (6.11)
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d1 --seeds 0 1 2 --resume   # label regimes
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d3 --seeds 0 1 2 --resume   # 2 x 2 and reruns
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d2 --seeds 0 1 2 --resume   # adaptive fraudsters
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d5 --seeds 0 1 2 --resume   # ... chasing money
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d4 --seeds 0 1 2 --resume   # the cube
    $PY scripts/sprint/a06-operations/analyze.py                                       # summary/*.csv, headline.json
    $PY scripts/sprint/a06-operations/analyze.py --record                              # the registry records
    # the second set of dynamic runs, at the merged head (6.11), about 85 minutes; d6 exists only there:
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d1 d3 d2 d5 d4 d6 --seeds 0 1 2 --resume \
        --out experiments/results/a06-operations/dynamic_merged
    $PY scripts/sprint/a06-operations/analyze.py --variant merged                      # summary_merged/*.csv
    $PY scripts/sprint/a06-operations/replication.py                                   # summary_merged/REPLICATION.csv
    $PY -m fraud_detection.ops_sim --seed 1001 --capacity 0.01 --accuracy 0.9 --overflow allow   # one month, one table
    # added with the corrections (section 11):
    $PY scripts/sprint/a06-operations/novel_pool.py                                    # merchant pool (6.7), 40 s
    # which merged change moved seed 2's first model (6.11): put one file back, rerun one run, restore the file
    git show f5f212e:src/fraud_detection/sequence.py > src/fraud_detection/sequence.py
    $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d1 --seeds 2 --only no_retrain --out <scratch>/seq
    git checkout -- src/fraud_detection/sequence.py          # then the same with calibration.py

`analyze.py` now also writes `T3_per_month.csv` (the cost ratio of each month, 6.2) and the `final_window_*` columns
of `D1_per_seed.csv` and `D3_two_by_two.csv` (the stream's last 12 days, 6.8); every table and column that existed
before is unchanged, byte for byte or column for column. `novel_pool.py` writes `verification/novel_merchant_pool.csv`
and stops if its five-merchant rows do not reproduce `static/composition.csv`. `verification/seed2_isolation.csv`
holds the two isolation runs. These three additions have no registry record: the registry folder is not among the
files the correction was allowed to write. The six existing records carry commit `b0c89db`, which is where the
tables were regenerated and not where the first set of runs was made (`f5f212e` and earlier; their notes say so),
and their artifact paths are absolute paths into the worktree that wrote them.

`repro_check.py --rerun-dir DIR` compares reruns written with `--out DIR` against the first set, so at the merged
head it fails for the runs 6.11 lists as changed. A dynamic run takes 10 to 60 seconds on this machine; `--resume`
keeps finished (configuration, seed) runs, and
`--only NAME ...` runs single configurations. To reproduce a dynamic number from scratch, delete the part's two CSV
files first. `analyze.py` regenerates every table in `summary/` from the files in `static/` and `dynamic/`. Registry
records are in `experiments/registry/a06-operations/` (`static_policy_comparison`, `dynamic_label_regimes`,
`dynamic_adaptive_fraudsters`, `dynamic_money_seeking_fraudsters`, `dynamic_capacity_accuracy_delay`, and
`dynamic_second_set_merged_head` for the runs of 6.11).

## 7. Claims invalidated or qualified

| Claim | Source | Verdict | Evidence |
|---|---|---|---|
| "a review band of [0.009, 0.900) sends 0.30% of traffic to a human" | README (generated by `report.py` from `models/calibration.json`, the band alone on the test split) | True of the band alone (0.32% on fresh months). The rule as deployed asks for 1.27% [1.25, 1.29] of traffic, 123 reviews a day on 9,680 transactions (known: AUD-09, AUD-26) | 6.1 |
| "Review band pays only if analysts beat 85% accuracy" | README, `policy.py` | Holds for the band alone, under count costs, with unlimited free review and the same analyst error on every case (84.4% [83.4, 85.3]). The deployed rule needs 92.8% [92.3, 93.3] (confirms A05) and 96.9% [93.5, 100] when a missed fraud costs its amount. With a finite queue there is no single break-even: it depends on the order and the overflow rule | 6.5, 6.3 |
| Review is a safe default: a wider band and more capacity cannot hurt (the band is chosen by `choose_band` as the widest within budget, and review is costed as free) | `calibration.py:49-76` | With fallible analysts both hurt. At 90% the deployed rule's cost rises with capacity from 0.5% upward (count 532 at 0.5% to 764 unlimited; below 0.5% it is not monotone), and the band's top is reviewed at a loss per case for any analyst below 98.9% | section 3, 6.3 |
| Labelling policies rank oracle 0.72 > flagged-only 0.62 > implicit negatives 0.57 on a new pattern | README, `feedback.py` | Not invalidated in `feedback.py`'s own setting, and not tested like for like. It does not carry over to a refit that also recalibrates the OOD cut-off and band on rule-selected rows (this audit's design, not `feedback.py`'s): there implicit negatives match true labels (-2 / -3 / +5 points) and flagged-only is worse than never retraining (-31 / -26 / -30 points of a stop rate under the three-way rule). AUD-17 had already found the published ranking within noise | 6.8 |
| "The OOD override paid in no condition tested" | A05-02 (`docs/defense_effectiveness_audit.md`) | Qualified, for one constructed pattern. It is the only component that reaches a fraud type the model has not seen, when that type is unusual in feature space, which here means large: 85-95% of the new type's value reaches review on the novel months (51-58% of its frauds with five shared merchants, 36-41% with merchants that are not shared), and against adaptive fraudsters the rules with it cost 10M to 19M less than the plain threshold under matured labels. A05's finding holds for known patterns and for its evasion attacks, and nothing here shows the override paying on a new type of ordinary size | 6.7, 6.9 |
| This audit's own static result: below 93-97% analyst accuracy the plain threshold is cheaper than the deployed rule | 6.2, 6.5 | Holds on stationary fraud, pooled over the months (in one month of seven the threshold was the dearer rule in money, 6.2). Against adaptive fraudsters the plain threshold cost more in twelve of twelve paired runs on three seeds, for a menu whose only unseen high-value pattern is visible to the novelty detector | 6.2, 6.9 |
| An amount-aware expected-loss rule is the cheapest policy | 6.2, 6.3 | On known patterns and with fresh labels. Blind to a new type (6.7), worse than the threshold when the loss model is wrong (6.6), and dearer than the deployed rule in six of six adaptive runs with matured labels | 6.6, 6.7, 6.9 |
| This audit's own static result: with 90% analysts more review capacity raises cost (OPS-04) | 6.3 | Holds on known patterns, from 0.5% capacity upward. With a new fraud type in the stream a 0.5% queue cost more than a 1% queue in every paired cell (nine configurations on three seeds; 0.2M to 5.6M over 180 days), because the cases a short risk-ordered queue drops are the new type | 6.10 |
| This audit's own dynamic result: training only on matured labels is the safe regime (OPS-05) | 6.8 | Holds with 90% and 100% analysts. With 75% analysts and a 30-day maturity the model's own declines of legitimate customers grew to 89-798 in the worst window in nine of nine runs (19-55 with true labels) | 6.10 |
| This audit's own wording: training on matured labels "never ran away (53 to 80 false declines in its worst window)", "at most 80 in any window" | first version of 6.8 and OPS-05 | Refuted as worded, by the independent verification. The worst-window statistic left out the final 12 days, in which seed 0 has 59 false declines (138 per 28 days), and the second set of runs has a full window of 102. What both sets show: no runaway, and one window at about 1.6 times the true-label level in one seed of three | 6.8, 6.11 |
| This audit's own wording: "51-58% of the new type reaches review" | first version of 6.7, OPS-07 | Holds only for five shared merchants: 36-41% with merchants that are not shared. The value reaching review (85% or more) and the money ranking survive | 6.7 |
| This audit's own wording: "analyst accuracy outweighs capacity, and capacity outweighs label delay"; "the largest factor" | first version of the summary, OPS-14, recommendation 5 | Qualified. An ordering of the steps tested (75 to 90%, 0.5 to 1%, 0 to 60 days) under the flat analyst model on three seeds, with the accuracy direction expected by construction; not a ranking of the factors | 6.10 |
| This audit's own wording: the escalate-only override was "cheaper in eight of nine" adaptive runs | first version of 6.9, OPS-08 | Qualified. Cheaper by 0.8M to 1.4M in four, a tie (under 0.1M) in five: not worse | 6.9 |

## 8. Claims that survived

- AUD-09's composition of the deployed decision on the test split (12 frauds auto-blocked, 43 reviewed, 3 allowed;
  1.17% of traffic reviewed) is reproduced exactly by an independent implementation of the rule (`ops_sim.actions`
  against `predict.score`).
- The 85% break-even, as a statement about the band alone under the project's own cost and analyst model
  (84.4% [83.4, 85.3] on seven fresh months); `ops_sim` reproduces `policy.analyst_sweep` exactly in that limit
  (`test_expected_cost_matches_the_projects_analyst_break_even`).
- A05's range for the deployed rule's break-even (0.89-0.94 on the test split): 92.8% [92.3, 93.3] on fresh months.
- A05-02's mechanism (the OOD override turns blocks into reviews and rescues almost nothing on known patterns):
  72 blocked frauds a month are moved to review; below the band the override's 2,776 extra reviews a month contain
  1.3 frauds.
- RT-10's observation that the queue is over a 1% capacity, a capacity that RT-10 and this audit assume (the
  repository defines none, and the band was chosen for a 0.5% budget): the demand is 123 reviews a day against 97.
- Under the project's own count costs the band alone is cheaper than the plain threshold (0.73 [0.69, 0.77] of its
  cost at 90% analysts).
- This audit's own results, rerun at the merged head: the static study is identical file by file, and every
  direction the dynamic findings state held when all dynamic parts were run again and 101 of 186 runs came out
  differently (6.11). That is a robustness check against a small unplanned perturbation, not more seeds.
- Under an independent check (section 11): the composition of the deployed decision and the risk-order queue costs
  from code that does not import `ops_sim`, the closed form of section 3 by hand, the break-evens by hand for two
  months, the day-block bootstrap ratios, and twelve dynamic configurations rerun bit for bit.

## 9. Open uncertainties

1. **The generator.** Its frauds are large and look novel to the isolation forest (the data-realism audit showed
   that "frauds look novel" is a generator artifact). OPS-01's value shares and the novelty review's reach on the
   new type both rest on this: the flag reaches the new type mainly through its amount, and its reach by count
   depends on the five shared merchants (6.7). Nothing here was run on real data; the open PaySim copy registered by
   the dataset agent was not available in this worktree.
2. **Analyst error by score band** is not known for any real team and decides more than any other number: under
   the flat model the deployed rule loses to the plain threshold on known patterns, under the clear-case model they
   tie (6.6). Both models are assumptions.
3. **The cost models** are assumptions (10:1 counts from `config.py`; the money model is this audit's). The ordering
   "threshold below deployed on known patterns" holds in all six variants; "band alone against threshold" flips
   with the loss model.
4. **The label process** (five rules, their rates) and the **refit design** (the latest quarter of usable rows
   chooses the operating points) are this audit's constructions. OPS-05 and OPS-06 are conditional on them, and the
   repository has no retraining job.
5. **Three seeds** in every dynamic part, a stream of 2,000 transactions a day (the static months have 9,680) and
   240 days. Every dynamic bracket is a range. The spread between seeds is large where a loop or an onset time is
   involved. The second set of runs (6.11) is not three more seeds: it is the same three streams, with the same
   runs for about half of seeds 0 and 1 and a slightly different first model for seed 2. It shows that the
   directions survive a perturbation of the refits; it does not narrow any interval. Counts of paired runs or cells
   ("twelve of twelve", "27 of 27") are configurations on those three streams with common random numbers, not
   independent observations.
6. **The fraudsters** choose among four patterns by a fixed learning rule; no pattern on the menu is both
   ordinary-looking and large (6.9), so the reversal of OPS-12 and recommendation 7 are untested for the case that
   matters most to them. The new type's five merchant accounts accumulate history, which makes it easier over time
   (6.8), and the pool size was varied only in the static months (6.7), not in the dynamic stream.
7. **Multiple comparisons, and pooled ratios.** About a dozen paired comparisons under three cost models were
   computed and none is corrected. The ones called convincing have intervals far from 1; band alone / threshold and
   escalate-only / threshold under money costs are marginal and are called suggestive. The money ratios are pooled
   over seven months and driven by the two months in which the threshold lost most (6.2): "three times" and "half"
   are not what a single month looks like.
8. **One deployed model.** The static study uses the one shipped bundle, which the methodology audit showed to be
   one draw of an unstable training recipe, with a band that is one draw of an unstable choice (A05-06). The refits
   of the dynamic study choose other bands (the first one is [0.036, 0.61)), so static and dynamic numbers are not
   about the same band.
9. **Month 1001** was looked at while the policy list was being finalised; the paired comparisons are also given
   without it (6.2).
10. **The dynamic runs are sensitive to changes far below anything meaningful**: a last-bit change in two feature
    columns gave another first model for one seed of three (isolated: putting back `sequence.py` alone restores the
    first-set model exactly, 6.11), and a rounding change in the band table changed the band of some refit in 50 of
    124 runs of the other two. Single dynamic runs should not be quoted; the per-seed triples are the unit of
    evidence, and a count of paired runs says how consistent a sign is across configurations, not how often it was
    independently seen.
11. **The final 12 days of the stream** are a short window at the end of every dynamic run. They are now reported
    (6.8), but a rate over 12 days at the end of a stream cannot say whether a rise is a trend: the matured regime's
    59 false declines for seed 0 are 25 in the second set of runs.
12. **What this correction added has not been checked by a second party**: the merchant-pool table on months 3002
    and 3003, the per-month ratios other than the two rows the verifier computed, and the final-window columns for
    regimes other than the matured one.
13. **Not modelled:** customers who retry or leave after a decline, linked frauds (one review settling several
    transactions), analyst accuracy that depends on queue load, capacity that varies by day, within-day timing
    (a day is a batch), recoveries after a chargeback, and the cost of holding a legitimate payment beyond a flat
    friction charge.

## 10. Recommendations and next steps

Under the assumptions above; each line says what it depends on.

1. **Make the novelty override escalate-only** (`predict.py:44-47`: let an OOD flag raise an allow to a review, never
   turn a block into one). On known patterns it costs half of the deployed override in money at 90% flat analysts
   (0.51 [0.40, 0.62]; cheaper in each of the seven months) and 9% less under count costs; with clear-case analysts
   the two tie; on a new type it reaches the same frauds, and against adaptive fraudsters it was not worse (cheaper
   in four runs of nine, a tie in five; 6.7, 6.9). Where it was worse than the deployed override the
   difference was small: about 5k a month with perfect or clear-case analysts (it auto-blocks the one legitimate
   row a month that is both flagged and scored above 0.9), and 0.07M in one adaptive run of nine. `predict.py` is
   not this agent's file: the behaviour is pinned by a
   strict expected-failure test (`test_novelty_never_turns_a_confident_block_into_a_review`).
2. **Define the queue**: risk order, and an unreviewed case gets the model's decision (never a release). This is
   insensitive to the cost and analyst model (6.2, 6.4, 6.6): arrival order with release is the worst design in
   every condition tested.
3. **Choose the band's upper edge from the analysts you have**, not from the end of a grid: review pays up to
   p = a / (10 - 9a) under the project's costs (0.47 at 90%, 0.66 at 95%). Sensitive to the analyst model: if
   analysts do not err on confident cases the edge does not matter.
4. **Staff for the rule's real demand or shrink the rule**: 1.27% of traffic, not the 0.5% the band was chosen
   for; 76% of the reviews come from the OOD flag. In the cube a queue at 0.5% cost 0.2M to 5.6M more over 180 days
   than a queue at 1% in every paired cell (three seeds) once a new fraud type was in the stream, and capacity
   beyond the demand bought only false declines (6.10). Depends on the queue order: a queue that reserves places for
   novelty-flagged cases might need less, and was not tested. Depends also on the new type being one the novelty
   flag sees.
5. **Measure analyst accuracy by score band** before trusting any break-even, including these. It is the one
   measurement that would settle whether OPS-01, OPS-03 and OPS-08 matter in practice: under the flat model the
   deployed rule loses to the plain threshold on known patterns, under the clear-case model they tie (6.6). In the
   cube the step from 75% to 90% analysts moved the money cost by more (4.7M to 11.3M per seed) than the step from
   0.5% to 1% capacity (1.7M to 3.4M) or a label delay of up to 60 days (under 1.1M) (6.10). That compares steps
   this audit chose, under the flat analyst model, on three seeds, and the direction of the accuracy effect is
   expected by construction; it is a reason to measure the number, not a ranking of the factors.
6. **Report money next to counts** in `policy.py` and `thresholds.py` (fraud value lost, value-weighted recall):
   counts and money disagree about the band (6.2) and move in opposite directions under adaptation (6.9).
7. **Do not remove review in favour of a pure score rule on the static result alone** (plain threshold or expected
   loss): on stationary fraud they are cheaper, and against adaptive fraudsters with matured labels they were the
   most expensive rules tested. That second half is shown for one menu, whose only unseen high-value pattern is
   visible to the novelty detector (through its amount, and partly through its shared merchants). It is not shown
   for an ordinary-looking large fraud; against one the novelty review would not help, and a pure score rule might
   again be the cheaper one. So this is a caution against reading the static ranking as the whole answer, not
   evidence that review pays under adaptation in general; experiment (c) below is the test.
8. **If a retraining loop is built**: give allowed transactions provisional negative labels or train on matured
   rows only; never choose calibrator, band or OOD cut-off on rows that the rule itself selected; expect a 60-day
   maturity to cost about 17 points of detection on a new type in its first months (6.8); and do not let an
   analyst's undisputed decline count as a confirmed fraud in the training labels unless analyst accuracy is known
   to be high: with 75% analysts the matured regime degraded too (6.10). Conditional on the label rules assumed
   here.

Experiments worth running next, in order of value: (a) the static study on real data (the open PaySim copy), since
OPS-01 depends on generator artifacts; (b) the expected-loss rule with an escalate-only novelty input, which the
results suggest would combine the two strengths and which was not built; (c) fraudsters with an ordinary-looking,
large-amount pattern from the red-team library; (d) a refit that calibrates its operating points on a random audit
sample with provisional negatives; (e) more seeds for every dynamic part (three is the weakest point of sections
6.8 to 6.10); (f) a queue that reserves places for novelty-flagged cases at capacities below the rule's demand;
(g) the cube with clear-case analysts, since every analyst effect in it is under the flat model; (h) the dynamic
study with merchants that are not shared, and with a longer stream, so that the final window is a full one.

## 11. Independent verification

A verifier who did not write this audit checked it at commit `a5afd4c`, without changing it, and returned a verdict
on each finding. It ran the full test suite (655 passed, 4 skipped, 41 xfailed), mutated the simulator and the
deployed decision seven times (every mutation was caught by a test), recomputed the static composition and the
risk-order queue costs with code that does not import `ops_sim` (months 1002 and 1005), re-derived the closed form
and solved the break-evens by hand, ran its own day-block bootstrap, recomputed the dynamic findings from the raw
run files in both sets, and reran twelve dynamic configurations at this head (all identical to `dynamic_merged/`).
Its summary: "The numbers reproduce; the wording overstates in several places." Its recommendation: **merge with
fixes**. This section records its verdicts and what was changed because of them. Numbers attributed to the
verifier are its own measurements; where this branch repeated one, the file is named.

| Finding | Verdict | What the verifier did and found | What changed here |
|---|---|---|---|
| OPS-01 | confirmed | Composition identical on months 1002 and 1005 without `ops_sim` (month 1002: 114 frauds and 13.89% of value auto-blocked, 265 and 85.63% reviewed, 11 and 0.49% allowed); 502 frauds and 8 legitimate rows flagged with p >= 0.9 over seven months; test split 12 / 43 / 3 | The file and line of the override (was stale) |
| OPS-02 | confirmed | A hand-written queue gives the risk-order costs to the unit (month 1005: 2,764,709 against 2,764,710); its own bootstrap gives 6.14 [3.59, 11.57] money and 1.94 [1.80, 2.09] count | Per-month ratios added (1.5 to 16.9) |
| OPS-03 | confirmed | Break-even solved by hand: deployed rule 0.932 and 0.931 (months 1002, 1005), band alone 0.849 (month 1002) | Nothing |
| OPS-04 | confirmed | Closed form re-derived; grid means match. Cost is not monotone below 0.5% capacity (count 721 at 0.1%, 535 at 0.25%) | The finding row now says "from 0.5% upward" |
| OPS-05 | partially confirmed | Every number reproduces, three seed-1 reruns identical. But the worst-window statistic left out the final 12 days (59 false declines for the matured regime, seed 0; 102 in a full window in the second set), and the loop is produced by this audit's own refit design | "Never ran away / at most 80" replaced by what both sets show; the final 12 days are a column in 6.8 and in `D1_per_seed.csv`; MEDIUM to LOW |
| OPS-06 | partially confirmed | Numbers reproduce, two seed-1 reruns identical. Not a like-for-like test of `feedback.py`: the reversal comes from recalibrating the OOD cut-off on rule-selected rows, a step `feedback.py` does not have | "Reverses" replaced by "does not carry over to such a refit"; MEDIUM to LOW |
| OPS-07 | partially confirmed | Month 3001 reproduced (111 of 195, 92% of value). With 50 merchants or one per fraud the reach is 39.0% / 38.5% of frauds and 85.7% / 86.5% of value; 29.7% of the same frauds were flagged before the conversion; median amount 21,869 against 664 | Merchant-pool table for all three months (6.7; this branch's month 3001 rows equal the verifier's figures); stays MEDIUM because the money conclusion survives |
| OPS-08 | confirmed | Its bootstrap: 0.512 [0.39, 0.62] money, 0.907 [0.898, 0.916] count. In the adaptive runs three differences are 40k to 62k on costs of 2M to 4M: ties | "Cheaper in eight of nine" replaced by "not worse" |
| OPS-09 | partially confirmed | Pooled 0.465 [0.32, 0.76] reproduced; per month 0.94, 0.79, 0.68, 0.81, 0.69, 0.25, 0.37, so the pooled figure comes from two months | Per-month ratios in 6.2; "about half" qualified |
| OPS-10 | confirmed | Review share 1.24-1.31% per month; costs identical from 2% capacity up | Nothing |
| OPS-11 | not checked | Text read only; latency runs not reproduced | Nothing |
| OPS-12 | confirmed | Differences recomputed from the run files; four seed-0 runs rerun identical. Holds inside the simulator for a four-pattern menu whose only unseen high-value pattern the isolation forest flags because of its amount; three seeds | That condition is now in the verdict of the summary and in recommendation 7 |
| OPS-13 | not checked | Shares of frauds through agree with `REPLICATION.csv`; final-mix counts not recomputed | Nothing |
| OPS-14 | partially confirmed | Every count and main effect reproduced in both sets; three cells rerun identical. The 27 pairs are nine configurations on three streams; the accuracy direction is largely built in; the ordering of factors depends on the ranges chosen | Reworded in the summary, the finding, 6.10 and recommendation 5; "convincing" to "suggestive"; MEDIUM to LOW |
| OPS-15 | confirmed (as suggestive) | Worst-window automatic declines recomputed in both sets; part d6 read, not rerun; the second set's 60-day entry starts at 3 | The second-set range is in the finding and in 6.10 |
| 6.11 | confirmed | 85 of 186 runs identical; the seed 2 change isolated to `sequence.add_history` | The elimination argument replaced by the isolation result, repeated here (`verification/seed2_isolation.csv`) |

In sum: nine confirmed (OPS-01, 02, 03, 04, 08, 10, 12, 15 and the reproducibility section), five partially
confirmed (OPS-05, 06, 07, 09, 14), none refuted outright, none found irreproducible, two not checked (OPS-11,
OPS-13). Statements that were refuted or did not survive as worded are the last four rows of section 7 ("at most 80
in any window"; "51-58% of the new type reaches review" as a general figure; the ranking of the three factors;
"cheaper in eight of nine"), and the elimination argument for seed 2, which was incomplete though its conclusion was
right (6.11).

The verifier listed eleven overstatements. Each is corrected where it stood:

1. The flat verdict "No, and the obvious fix is worse" and recommendation 7, which rest on one constructed pattern
   the novelty detector sees through its amount: conditioned in place (summary, section 10).
2. "51-58% of the new type reaches review": the merchant-pool table (6.7, OPS-07, section 7).
3. "About three times" without its interval, and the month in which the threshold was dearer: summary, 6.2.
4. "About half" for the expected-loss rule, a pooled ratio driven by two months: summary item 5, OPS-09, 6.2.
5. "Never ran away / at most 80 in any window", and the row missing from 6.11: 6.8, OPS-05, 6.11.
6. "Accuracy outweighs capacity outweighs label delay" and "the largest factor": summary item 8, OPS-14, 6.10,
   recommendation 5.
7. "27 of 27 paired cells" as the unit of evidence for "convincing": the note under section 5, 6.10, section 9.
8. "`feedback.py`'s ranking reverses": summary item 6, OPS-06, 6.8, section 7.
9. OPS-05 rated MEDIUM for a loop the repository does not have: LOW (and OPS-06 with it).
10. "Cheaper in 8 of 9 (9 of 9)" adaptive runs for the escalate-only override: 6.9, OPS-08, 6.11.
11. "Attributed by elimination": 6.11, section 9.

Code review by the verifier: `ops_sim.py` correct; `tests/test_sprint_ops.py` correct, with a stale line reference
in the reason of its expected-failure test (corrected); `analyze.py` questionable for the silent full-window cut
(now `window_peaks`, which reports the final window, with tests); the six registry records questionable because
they carry the commit at which the tables were regenerated, not the commits that made the first set of runs, and
absolute artifact paths (disclosed in 6.12; not changed, the registry folder being outside what this correction
could write). `feedback.py` and `policy.py` were not modified, then or now.

Added by this correction and not seen by the verifier: the merchant-pool check on months 3002 and 3003, the
per-month table of 6.2 beyond the two rows the verifier computed, the final-window columns, the repeat of the
isolation runs, and `tests/test_sprint_ops_fix.py` (17 tests that pin these tables and the corrected helper
functions). They are this branch's own measurements and carry the same caveats as the rest: synthetic data, one
shipped bundle, three seeds. The full suite on this branch: 672 passed, 4 skipped, 41 xfailed (the verifier's 655
plus the 17 new tests); `ruff check src tests` is clean.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this audit or its correction pass. No number was recomputed.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| ADVERSARIAL-16 | Section 2, RT-10 | "over a 1% capacity" became "over an assumed 1% capacity (a constant of the red team's script; the repository defines none)" | `docs/adaptive_red_team_report.md`, RT-10 (the "1% capacity" is `CAPACITY = 0.01`, chosen in `e5_flood_monitor.py`, not a system parameter); `scripts/sprint/a04-redteam/e5_flood_monitor.py` (`CAPACITY = 0.01`) |
| ADVERSARIAL-16, OPERATIONS-13 | Section 8, RT-10 bullet | The capacity in "over a 1% capacity" is stated as one that RT-10 and this audit assume: the repository defines none, and the band was chosen for a 0.5% budget. The arithmetic (123 reviews a day against 97) is unchanged | as above; `src/fraud_detection/calibration.py` (`--review-budget`, default 0.005); this audit's own use of 1% as one capacity setting (section 4: 1% = 97 reviews a day) |
| OPERATIONS-M3 | Section 7, first row | The quoted README claim was not verbatim ("sends 0.30% of traffic to review"); it now reads as the README does, "a review band of [0.009, 0.900) sends 0.30% of traffic to a human", and the source names where the sentence comes from. The verdict (true of the band alone; the deployed rule asks for 1.27% [1.25, 1.29]) is unchanged. The README sentence itself is generated and was not changed here | `README.md` (generated block) and `src/fraud_detection/report.py` (`calibration.json`'s `review_rate`); `src/fraud_detection/calibration.py` (the band is chosen on validation and its `review_rate` is measured on the test split) |
