# Operations simulation: when is each decision policy the better choice?

**Summary.** Ten fraud decision policies turn a model score into approve, decline or review, and all of them
share one review team. This document asks which of them costs least under which operating conditions, using a
day-by-day simulator of a fraud operation built on the repository's own models and synthetic data. Everything about
people and time in it is assumed, and every result below is simulated (section 1).

- **The default answer is abstention**: decide on the calibrated probability with an explicit cost model, and send
  a case to review only when the review's expected saving is positive. It is within 5% of the cheapest policy in all
  nine scenarios and in 32 of 54 factorial cells, and no single assumption in the sensitivity analysis puts it more
  than 8% above the cheapest. The hybrid, which adds a daily review budget, costs the same within the noise and is
  the better choice for a small review team (about five reviews a day): cases the team cannot reach fall back to its
  automatic decision instead of being approved.
- **Two conditions change the answer.** When fraud is common and each one is cheap to miss, a cost threshold with no
  reviews does as well. When fraud is common, expensive to miss and adapting fast, a targeted audit that fills spare
  review capacity with the model's near misses is the cheapest policy, with the runner-up 14-15% behind, because the
  policies that trust the calibrated probability leave reviewers idle while the calibrator lags. That advantage
  disappears when each missed fraud is priced by its amount.
- **The static threshold costs 1.26-1.89 times the cheapest policy across the scenarios**, mostly because it is not
  refitted when the model under it is retrained: after a retrain it declines about four times as many legitimate
  payments. Without retraining the gap is 1.14.
- **The cheapest policies win on customer friction, not on fraud caught.** They use about a third of the review team,
  so more reviewers do not help them, and they are the slowest to notice a new fraud pattern (about four weeks,
  after a retrain; with slow chargebacks they catch 2-5% of it within two months).
- **Validation:** on traffic built like the training data, the simulator reproduces the repository's test-split
  recall, precision and false-positive rate within their intervals (section 4.2).

## 1. What is measured and what is simulated

Every number in this document comes from one of two places, and the two must not be confused.

| Kind | What it is | Where it comes from | How far it can be trusted |
|---|---|---|---|
| **Measured** | Thresholds, the review band, conformal quantiles, the OOD cutoff, the ensemble, the fraud rate (390 frauds in 300,000 rows), the 31-day month of hourly steps, recall and precision on the held-out test split | The saved bundles in `models/` and the repository's data, `data/raw/synthetic.csv` | As far as the data goes. That data is the repository's own generator (`synth.py`), not PaySim and not real (`docs/dataset_provenance.md`). "Measured" means measured on that generator. |
| **Repository convention** | Missed fraud costs ten times a false decline (`config.COST_FALSE_NEGATIVE`); the review budget is 0.5% of traffic (`calibration.py --review-budget`) | Choices made earlier in this repository | Conventions, not facts. Both are swept. |
| **Assumed** | Everything about people and time: reviewer accuracy, speed, fatigue, shift, label delays, chargeback and complaint rates, churn, the cost of a held payment, fraudster archetypes and how fast they learn, the novel pattern | Written down here, with a reason, and nothing more | Not findings. Reviewer accuracy, label delays and regimes, adaptation, the novel ramp, retraining and the overflow rule are swept in the sensitivity analysis (section 7); churn, the cost of a hold, reviewer speed, fatigue and shift, complaint rates and the archetype mix are not. |

Every result in sections 6 to 8 is **simulated**: it says what happens inside a model of a fraud operation built from
these pieces. It is evidence about how the policies interact with capacity, delay, drift and adaptation *under these
assumptions*, not evidence about any real bank. The only empirical check is the replica (section 4), which shows
that on traffic built like the training data the simulator reproduces the repository's own test-split numbers.

## 2. The question

Ten decision policies turn a model score into approve, decline or send-to-review. All of them share the same review
team. The question is which policy costs least under which operating conditions: how much fraud there is, how fast
fraudsters adapt, how fast the traffic drifts, how many reviewers there are, how good they are, how slow labels are,
and what a missed fraud costs relative to a false decline.

## 3. How the simulator works

Code: `src/fraud_detection/opsim/` (about 3,600 lines), configuration in `opsim/configs/*.toml`, tests in
`tests/test_opsim.py` and `tests/test_opsim_validation.py`.

### 3.1 The day loop

One run is one policy, one scenario and one seed, simulated day by day (`engine.py`):

1. Legitimate transactions arrive from customers who have not left; fraud attempts arrive from each fraudster
   archetype and from any novel wave. Every transaction's account-history features are computed against everything
   earlier in the month, exactly as the repository's pipeline computes them.
2. The policy's current model scores the day's traffic and the policy decides approve, decline or review.
3. Automatic decisions take effect at once. Review cases join the queue in their arrival hour, and the team works
   the queue hour by hour.
4. Every resolved transaction updates the fraudsters (which of their attempts got through), the customers (declines
   and holds can make them leave) and the label log (each label with the time it will arrive).
5. Post-hoc audits run; the label-free monitor compares the day's traffic with the validation split.
6. At the end of a scheduled day the model is retrained from the labels that have arrived by then, and only those.

After the last day the team keeps working, with no new arrivals, until every held case is resolved, so every
transaction ends in exactly one outcome.

All policies in a (scenario, seed) see the same legitimate traffic and the same per-transaction random draws
(reviewer verdict, chargeback report and delay, churn): common random numbers. Fraud traffic is identical across
policies until the fraudsters' learning makes it differ, which is the point. Differences between policies on the
same seed are therefore paired and much less noisy than differences between independent runs.

### 3.2 Legitimate traffic and customers

Legitimate transactions are the legitimate half of `synth.generate`, with the same random draws in the same order:
at full scale and with the generator's pool sizes, one simulated month *is* `synth.generate(300_000, 0.0, seed)`
(tested). At a smaller scale the destination pools shrink in proportion, so the account-history features keep
their distribution. Time is hourly, and history restarts on the first of each month, because the training data is a
single 31-day month whose history features count from its first hour; letting history accumulate for two months
would push every transaction off the training range and the simulation would measure that artefact instead of the
policies.

PaySim origin accounts almost never repeat (99.98% of training rows have no earlier transaction from the same
origin), so the model sees a fresh origin on every transaction. Customers exist for operations only: a separate,
persistent `customer` id with heavy-tailed activity (gamma shape 0.7, eight transactions a month on average)
carries friction. A customer whose payment is declined leaves with probability 0.05; one whose payment is held
leaves with probability 0.005. A customer who leaves makes no more transactions.

Legitimate drift is exogenous: `wallet_drain` makes more TRANSFER and CASH_OUT payments empty the account (the
pattern the model associates with fraud), `amount_scale` grows every money column, `transfer_mix` turns some
payments into transfers the model has never seen.

### 3.3 Fraudsters

A **strategy** is a way of building a fraudulent row. `classic` is the fraud half of `synth.generate`, knob for
knob; the others each turn one knob: always drain (`drain`), always leave money behind (`partial`), balance the
destination's books (`consistent`), never reuse a destination (`fresh_dest`), move small slices (`low_and_slow`),
or all evasive knobs at once (`mimic`, the repository's `combined` evasion attack with fresh destinations).

An **archetype** is a population of fraudsters with its own volume, ticket size, mule pool, burstiness, starting
mix of strategies and learning rate:

| Archetype | Share of fraud volume | Starting mix | Learning rate (eta) | Other traits |
|---|---|---|---|---|
| opportunist | 30% | classic 80%, drain 20% | 0.05 | |
| organised_ring | 25% | classic 50%, consistent 20%, partial 20%, mimic 10% | 0.5 | 20 mules reused 90% of the time; bursty (gamma 0.5) |
| account_takeover | 20% | drain 60%, partial 30%, fresh_dest 10% | 0.2 | larger balances (lognormal mu 11) |
| mule_network | 15% | classic 50%, low_and_slow 50% | 0.3 | smaller balances; 40 mules reused 95% |
| adaptive_prober | 10% | every non-novel strategy equally | 2.0 | 30% of volume spent on small probes |

**Adaptation (adversarial drift)** is multiplicative weights: each day an archetype sees which of its transactions
went through and which were stopped, smooths the counts (factor 0.8 a day), and moves weight toward strategies
that beat its average success rate. It can only choose among its own strategies. The scenario's `adaptation`
multiplies every eta; 0 means nobody ever adapts.

**Novel patterns (concept drift)** are separate on purpose. A novel wave is extra volume using a strategy no
archetype starts with, switched on at a known day whatever the policies do. The one used here, `merchant_drain`,
is a PAYMENT that empties the account into a fraudulent merchant: a transaction type on which the training data
has no fraud at all. Because the start day is known, time to detect it can be measured.

None of these archetypes, mixes or learning rates is measured. They are a plausible spread of behaviours, chosen
so that the adaptive population has something to learn from (the evasion strategies are the ones the repository's
own adversarial evaluation found effective) and the novel pattern is something the model cannot score well.

### 3.4 Models and retraining

At deployment every policy uses the saved bundles as they are: `best.joblib` (the HistGradientBoosting model, its
cost-tuned threshold 0.605, isotonic calibrator, review band [0.009, 0.9), Mondrian conformal quantiles at alpha
0.02 and an isolation-forest OOD detector flagging 1% of validation traffic) and the five members of
`ensemble.joblib`. Rate-based cutoffs (the ensemble's disagreement cutoff, the targeted audit's score cutoff) are
set on the validation split at the scenario's review capacity.

Retraining refits a HistGradientBoosting classifier with the settings of `train.py` on the original training split
(all its frauds and 20,000 of its legitimate rows) plus the feedback labels that arrived by the retraining time,
minus a 25% holdout used to refit the calibrator, review band and ensemble threshold. Conformal quantiles and
rate-based cutoffs are refitted on the validation split alone, because feedback labels are a selected, noisy sample
and conformal coverage needs calibration rows exchangeable with traffic. The static threshold is never refitted
(that is what makes it static), and the OOD detector is never refitted (it describes the original training data).

The engine asserts that no label used in a refit arrived after the refit time.

Two simplifications for speed: 20,000 rather than 210,000 legitimate training rows, and 63 histogram bins rather
than 255. A refit with no feedback at all scores test PR-AUC about 0.84 against the saved model's 0.89, so a retrain
starts slightly behind the model it replaces. The sensitivity analysis includes a no-retraining arm to separate
that from the value of the labels.

### 3.5 The review team

A transaction sent to review is held: its money does not move until a reviewer decides or the hold ends.

- **Capacity.** The team reviews `capacity_share` x expected daily legitimate volume cases a day (0.5%: 12 cases a
  day at the scale used here), spread evenly over a 12-hour shift (08:00-20:00) and two reviewers. Unused
  capacity in an hour is lost, so no day ever exceeds capacity (tested).
- **Queue.** Highest priority first (each policy sets the priority), ties to the earliest arrival.
- **Accuracy and fatigue.** A fresh reviewer declines a fraud with probability 0.90 and a legitimate payment with
  probability 0.03. By the last case of a full daily load, the first has fallen by 0.10 and the second risen by
  0.03, linearly in the reviewer's case count.
- **Overflow.** Every held case has a deadline, 24 hours after arrival. At the deadline the overflow rule acts:
  `approve` (default), `decline`, or `carry` (keep it queued across days, approve after 120 hours). A policy may set
  its own fallback per case; only the hybrid does.
- **Labels from review.** A reviewer's decision becomes a label (declined = fraud) 24 hours after the decision.
  Reviewer errors become label errors.

### 3.6 Labels

The default label regime, `production`, has four sources, each with its own delay:

- review decisions (above);
- chargebacks: 80% of approved frauds are reported by the victim, after a lognormal delay with median 14 days;
  0.05% of approved legitimate payments are wrongly reported (friendly fraud);
- complaints: 30% of declined legitimate customers complain two days later, which yields a legitimate label;
- implicit negatives: 2% of approved transactions with no chargeback after 30 days are labelled legitimate, which
  mislabels unreported or late frauds until the chargeback arrives.

Declined frauds never generate a label except through review. Other regimes switch sources on or off:
`reviewed_only`, `random_audit`, `targeted_audit`, `delayed` and `oracle` (every fraud's true label, at once).

### 3.7 Label-free monitoring

Each day the monitor compares the day's scores and features with the validation split, as `fraud_detection.monitor`
does: score PSI, a z-test on the alert rate, and PSI on every feature except the time index and cumulative history.
It alerts above PSI 0.25 or |z| > 3. Alarm time is the first alert on or after a drift event; alerts before any event
are false alarms. The `on_alarm` retraining mode retrains when the monitor alerts (at most once a week).

### 3.8 The ten policies

| # | Policy | Decides automatically with | Sends to review |
|---|---|---|---|
| 1 | static_threshold | raw score >= the bundle's threshold, never refitted | nothing |
| 2 | cost_threshold | calibrated p >= c_fp / (c_fn + c_fp), from the scenario's costs | nothing |
| 3 | review_band | the cost threshold | calibrated p in the bundle's band |
| 4 | abstention | the cheaper of approve and decline in expected cost | every case whose expected cost under review (analyst time, reviewer errors, hold, churn) is lower than the best automatic decision; priority = expected saving |
| 5 | conformal | a fraud-only prediction set is declined | two-class or empty prediction sets |
| 6 | ood_review | the static threshold | every out-of-distribution transaction; priority = OOD score |
| 7 | ensemble_disagreement | the ensemble mean at its tuned threshold | cases whose member disagreement is above the cutoff that fills capacity on validation |
| 8 | random_audit | the static threshold | a random sample of would-be approvals sized to fill capacity |
| 9 | targeted_audit | the static threshold | would-be approvals scoring just under the threshold, sized to fill capacity |
| 10 | hybrid | as abstention | a daily budget of 90% of capacity, filled by expected saving, with a cutoff set from the previous seven days; cases that overflow fall back to its own automatic decision instead of the global overflow rule |

The hybrid's design was chosen on development seeds 1000 and 1001, which are never used for any reported result.
Five variants were tried on the baseline and sudden-drift scenarios: filling spare budget with OOD cases and a random
exploration sample, with near-misses, with OOD cases alone, with both at half weight, and with nothing. Filling the
budget with anything other than positive-saving cases cost more in every case tried (for example on baseline, seed
1000: nothing 1,041, half-and-half 1,134, near-misses 1,347, OOD 1,441, OOD plus exploration 1,438), so the reported
hybrid fills with nothing: it differs from abstention only in its explicit budget and its own overflow fallback.

### 3.9 Cost model

All costs are in units of one false decline.

    total = 10   x frauds approved                       (missed fraud; repository convention)
          + 1    x legitimate payments declined          (by the model, a reviewer, or the overflow rule)
          + 0.25 x cases reviewed                        (analyst time; assumed)
          + 0.02 x hours legitimate payments were held   (assumed: a 24-hour hold costs about half a decline)
          + 0.25 x post-hoc audit labels                 (assumed)
          + 20   x customers who left                    (assumed: margin of a lost customer)

Groups used below: **fraud cost** (missed fraud), **operating cost** (reviews and audit labels), **friction cost**
(declines, holds, churn). The currency value of missed fraud is also recorded but kept out of the total so that one
large ticket cannot decide a comparison.

## 4. Validation

### 4.1 Invariants (tests)

`tests/test_opsim_validation.py` runs all ten policies through a small month with a novel wave, retraining every
eight days and tight capacity, and checks:

- **conservation**: every transaction ends in exactly one outcome; caught + missed = frauds; held cases are always
  resolved;
- **capacity**: no day's reviews exceed the team's capacity, under any policy;
- **label timing**: no label arrives before its event, and no review label before the decision plus the label delay;
- **no future labels in retraining**: each refit's labels are exactly the labels that had arrived by its time;
- **determinism and common random numbers**: a rerun reproduces the summary exactly, and every policy faces the
  same first-day fraud;
- **monitoring**: the monitor's feature PSI and alert rate rise after a fourfold amount shift.

`tests/test_opsim.py` has unit tests for every component (configuration, traffic, fast feature path, fraudsters and
adaptation, reviewers, labels, costs, policies, Pareto and paired statistics). Two of them tie the simulator to the
repository's pipeline: one month of legitimate traffic equals `synth.generate` row for row, and the fast feature
path used for fraud rows gives the same history features and feature matrix as the reference path built on the
repository's `sequence` module and `features.matrix`.

### 4.2 The replica

The strongest check is the replica: with the training data's own fraud recipe (classic fraud only, no adaptation,
no drift, no retraining) and a full-size bank, the static threshold's recall and decline precision on simulated
traffic must match what the same model achieves on the held-out test split.

The replica ran three seeds of a full-size month (898,557 legitimate transactions and 1,219 fraud attempts in all)
and compared the static threshold with its numbers on the held-out test split (44,942 legitimate rows, 58 frauds):

| metric | test split | simulated | difference | 95% interval of the difference |
|---|---|---|---|---|
| recall | 0.914 | 0.942 | +0.028 | ± 0.073 |
| decline precision | 0.576 | 0.545 | -0.031 | ± 0.103 |
| false-positive rate | 0.00087 | 0.00107 | +0.00020 | ± 0.00028 |

All three differences are inside their intervals and inside the stated tolerance (0.05; 0.001 for the false-positive
rate). The test split has only 58 frauds, so this check can rule out a gross mismatch (a feature computed
differently, a history window off by a month), not a small one. Two finer checks back it up: the simulator's
legitimate traffic is the generator's own output draw for draw, and its feature matrix equals the pipeline's
(both tested).

## 5. Experiment design

### 5.1 Size

A quarter of the PaySim-shaped bank for two 31-day months: about 2,400 legitimate transactions a day, about 3 fraud
attempts a day at the measured rate, 12 reviews a day at the default capacity. Retraining on days 21 and 42 from
the labels that have arrived. A novel wave (`merchant_drain`, 15% extra fraud volume over three days) starts on day
14 in every scenario except `calm`, so time to detect it is measured everywhere.

### 5.2 Scenario library

| Scenario | What changes from baseline |
|---|---|
| calm | fraudsters never adapt; no novel wave |
| baseline | measured fraud rate, default adaptation, the novel wave on day 14 |
| high_prevalence | three times the measured fraud rate |
| fast_adaptation | every archetype learns four times faster |
| sudden_drift | a novel wave of 40% extra volume at full strength in one day; from day 31 a quarter of legitimate TRANSFER and CASH_OUT payments empty the account, also in one day |
| gradual_drift | the same changes, each phased in over 14 days |
| understaffed | review capacity 0.2% of traffic (about 5 a day) instead of 0.5% |
| slow_labels | review labels after 4 days instead of 1; chargebacks after a median 45 days instead of 14 |
| noisy_reviewers | reviewers catch 75% of fraud (instead of 90%) and decline 10% of legitimate cases (instead of 3%) |

### 5.3 Experiments

- **Comparison**: all nine scenarios, five seeds each, all ten policies on the same traffic (450 runs).
- **One-at-a-time sensitivity**: from baseline, each assumed or conventional parameter moved alone to one or two
  other values, three seeds (`opsim/configs/full.toml` lists them).
- **Factorial**: capacity (0.2%, 0.5%, 1.25%) x prevalence (0.5, 1, 3 times measured) x missed-fraud cost (3, 10,
  30) x adaptation (0, 4 times default), one seed per cell: 54 cells, the basis of the decision map.

### 5.4 Statistics

- Per scenario and policy: mean over seeds with a t-interval.
- Paired differences: each policy against the scenario's cheapest, seed by seed (common random numbers make these
  tight); a policy is **tied** with the cheapest if the 95% interval of the paired difference includes zero.
- Because a statistical tie with five seeds can hide a real 10% difference, the report also uses a **practical tie**:
  within 5% of the cheapest mean.
- The **recommended** policy is the simplest one within 5% of the cheapest. When two policies cost the same within
  the precision of these runs, the one with fewer moving parts is the better choice, and the cheapest alone flips
  between twins from seed to seed. The order, simplest first, is a judgement: static threshold, cost threshold,
  review band, abstention, random audit, targeted audit, conformal, ensemble disagreement, OOD review, hybrid (no
  review first, then review rules that need more machinery: a cost model, an audit cutoff, quantiles, five models,
  an outlier detector, a budget controller).
- Day-block bootstrap of the runner-up against the cheapest on the pooled daily costs, as a check on the seed
  interval.
- Pareto frontiers on three objectives (operating, fraud, friction cost), and the share of all cost weightings
  under which each policy is cheapest (the weight map).

## 6. Comparison across the scenario library

Full tables, per scenario and per policy, are in `opsim/results/full/report.md`; the CSV files next to it hold every
number. Costs below are totals over the 62 days, in units of one false decline, averaged over five seeds.

### 6.1 Which policy is cheapest

| scenario | cheapest | total cost | within 5% of it | recommended | cost threshold / cheapest | static threshold / cheapest |
|---|---|---|---|---|---|---|
| calm | abstention | 620 | abstention, hybrid | abstention | 1.33 | 1.89 |
| baseline | hybrid | 911 | hybrid, abstention | abstention | 1.22 | 1.61 |
| high_prevalence | ensemble_disagreement | 2,509 | ensemble, review band, abstention, hybrid | review band | 1.11 | 1.26 |
| fast_adaptation | hybrid | 1,021 | hybrid, abstention | abstention | 1.18 | 1.48 |
| sudden_drift | hybrid | 1,196 | hybrid, abstention | abstention | 1.27 | 1.69 |
| gradual_drift | hybrid | 1,170 | hybrid, abstention, review band | review band | 1.21 | 1.55 |
| understaffed | hybrid | 919 | hybrid, abstention | abstention | 1.21 | 1.60 |
| slow_labels | hybrid | 952 | hybrid, abstention, review band | review band | 1.20 | 1.38 |
| noisy_reviewers | hybrid | 1,000 | hybrid, abstention | abstention | 1.11 | 1.47 |

![cost relative to the cheapest policy](../opsim/results/full/figures/comparison_heatmap.png)

- **The two decision-theoretic policies, abstention and the hybrid, are within 5% of the cheapest in all nine
  scenarios.** They cannot be told apart: in the eight scenarios where they finish first and second, the paired
  interval of their difference and the day-block bootstrap both include zero, and under high prevalence both are
  tied with the cheapest. The hybrid's budget almost never binds (both review 3-5 cases a day of 12), so it
  behaves like abstention with a safety valve, and the simpler abstention is the recommended choice wherever the two
  are the only policies within 5%.
- **The review band is the simple alternative.** It costs 3-16% more than the cheapest policy, and is within 5% in
  high prevalence, gradual drift and slow labels, where it becomes the recommended policy. It needs only the cost
  ratio and the band saved with the model, not estimates of reviewer accuracy, hold costs or churn.
- **The ranking barely moves across scenarios.** Mean rank over the nine scenarios: hybrid 1.4, abstention 2.0,
  review band 3.0, cost threshold 4.2, ensemble disagreement 4.3, static threshold 6.2, targeted audit 6.8, random
  audit 8.0, OOD review 9.0, conformal 10.0. The scenario changes the level of cost far more than the order.
- **The one scenario with a different winner is high prevalence.** With three times the fraud, missed fraud
  dominates the bill and ensemble disagreement's higher recall (0.72 against 0.63-0.66) pays for its extra friction.
  It was cheapest on four of five seeds, but review band, abstention and the hybrid are statistically tied with it.
- **The static threshold costs 1.26 to 1.89 times the cheapest policy.** Most of that gap opens after retraining,
  not before: the threshold is never refitted, but the model under it is. In baseline the static threshold declines
  about 1.0-1.5 legitimate payments per 1,000 before the first retrain, 1.8-2.5 between the two, and 4.2-5.8 after
  the second, while the cost threshold, whose calibrator is refitted with the model, stays between 0.9 and 1.5. Before the
  first retrain the two make the same decisions. A team that retrains its model and keeps its old threshold pays
  for it in false declines and lost customers.

### 6.2 Why: what each policy buys and what it pays

Averaged over the nine scenarios:

| policy | recall | declines per 1,000 legitimate | review utilisation | customers lost | fraud cost | friction cost | operating cost |
|---|---|---|---|---|---|---|---|
| hybrid | 0.66 | 0.33 | 34% | 3.8 | 960 | 142 | 55 |
| abstention | 0.65 | 0.32 | 35% | 3.7 | 974 | 140 | 57 |
| review_band | 0.66 | 0.21 | 70% | 3.6 | 939 | 168 | 121 |
| cost_threshold | 0.66 | 1.30 | - | 10.2 | 963 | 397 | 0 |
| ensemble_disagreement | 0.72 | 0.75 | 89% | 10.4 | 770 | 445 | 156 |
| static_threshold | 0.71 | 2.96 | - | 23.2 | 804 | 905 | 0 |
| targeted_audit | 0.76 | 3.01 | 86% | 25.1 | 663 | 1,086 | 150 |
| random_audit | 0.72 | 3.45 | 88% | 30.9 | 787 | 1,247 | 153 |
| ood_review | 0.66 | 3.58 | 100% | 32.7 | 953 | 1,662 | 174 |
| conformal | 0.81 | 17.8 | 92% | 150 | 524 | 7,134 | 159 |

- **The cheapest policies win on friction, not on fraud.** Abstention and the hybrid catch fewer frauds than the
  static threshold (0.65 against 0.71) but decline a ninth as many legitimate payments and lose a sixth as many
  customers. Against the static threshold, the hybrid misses about 16 more frauds per run (+156 in cost) and avoids
  about 390 false declines and 19 lost customers (-763).
- **They use about a third of the review team.** A review is worth its price (analyst time, a reviewer error rate,
  a hold that may lose the customer) only for a narrow band of cases, and the decision-theoretic policies send only
  those. Policies that fill the team's capacity (the audits, OOD review, ensemble disagreement) hold many more
  legitimate customers and pay for each hold.
- **Random audits buy almost nothing at decision time.** Reviewing a random sample of approvals raises recall by
  0.01 over the static threshold and costs 40% more in friction. Its value is in labels: its retrains gain the most
  recall (about 0.20 per retrain against 0.09 for the hybrid). That value is real, but under this cost model and
  horizon it does not pay back.
- **Sending more to review than the team can handle turns declines into approvals.** OOD review sends every
  out-of-distribution transaction to review, including ones the static threshold would have declined. About 1% of
  traffic is flagged, twice the team's capacity, so 11 cases a day hit the 24-hour deadline and are approved by the
  overflow rule. Its recall (0.66) ends up below the static threshold it is built on (0.71).
- **Conformal is last everywhere, for a reason specific to the saved bundle.** Its fraud quantile was set by the
  single worst-scored validation fraud, so it declines every transaction scoring above about 0.01: 18 legitimate
  payments in 1,000 and 150 lost customers per run (see the limitations).

### 6.3 Money lost

The total counts missed frauds; it does not weigh them by size. The report checks that choice two ways. In
currency, the cheapest policies lose more money than the static threshold (baseline: hybrid 1.94 million, abstention
2.74, static threshold 1.54, targeted audit 1.03), because the policies with more declines and reviews also stop more
large drains. With each missed fraud priced by its size instead of a flat ten (so the average fraud keeps its price),
the ranking holds: the hybrid is cheapest in eight scenarios and abstention in the ninth (high prevalence), with
ensemble disagreement tied there. Missed frauds are mostly the smaller ones (partial drains, small slices), so
weighting by size lowers every policy's fraud cost and makes friction matter relatively more.

The practical reading: if a missed fraud's cost is closer to its amount than to a fixed figure, the
decision-theoretic policies still win, but a team that cares about the total stolen, rather than the number of
frauds, should look at the targeted audit and ensemble disagreement, which lose 35-60% less money than the hybrid at
three to eight times its friction.

### 6.4 Operations

- **Queue.** The cheapest policies keep waits short (about 4 hours on average, backlog rarely above 10). The
  capacity-filling policies wait 6-8 hours with backlogs of 15-50 cases; conformal's backlog reaches 200-350.
- **Understaffing hurts the capacity-filling policies most.** At 0.2% capacity (about 5 reviews a day) the hybrid
  and abstention change very little, because they asked for few reviews in the first place. Ensemble disagreement
  moves closer (1.13 times the cheapest, from 1.30 in baseline).
- **Noisy reviewers** hurt the review band most (its recall in the first week falls from 0.78 to 0.66): it sends the
  most genuinely ambiguous cases, where a reviewer's error matters.
- **Label-free monitoring did not detect the novel wave.** Half a fraud a day among 2,400 legitimate payments
  does not move a score or feature distribution. The first alert after the wave came on day 31 in most runs, and
  that alert is an artefact: on the first day of a month the 24-hour destination count restarts (section 3.2), and
  its PSI jumps. The monitor caught the legitimate wallet-drain shift on its first day (lag 0 in every run). Before
  any drift event it alerted on about 3% of days, and on about 40% under high prevalence: three times the fraud
  moves the alert rate enough to trip the z-test, so the monitor cannot tell more fraud from drifting traffic.

### 6.5 New fraud patterns

The novel pattern (`merchant_drain`, a fraudulent PAYMENT, a type with no fraud in the training data) starts on
day 14. Days to the first caught novel fraud and the share of its attempts caught, median over seeds:

| scenario | conformal | OOD review | ensemble | targeted audit | static | hybrid | abstention |
|---|---|---|---|---|---|---|---|
| baseline (15% extra volume) | 2 days, 54% | 7, 42% | 22, 44% | 22, 46% | 28, 37% | 29.5, 21% | 30, 24% |
| sudden_drift (40%, one day) | 1, 64% | 4, 57% | 3, 63% | 7, 59% | 16, 43% | 27, 38% | 28, 35% |
| slow_labels | 2, 38% | 13, 32% | 28, 15% | 26, 12% | 26, 11% | 38, 2% | 29, 3% |

- **The cheapest policies are the slowest to see a new pattern.** Under abstention and the hybrid, the first novel
  fraud is typically caught after the second retrain (day 42, 28 days after the pattern starts), once enough
  chargebacks have arrived to teach the model. Their cost still comes out lowest because the wave is a modest share
  of fraud; a faster-growing pattern would make this a larger risk than the totals show.
- **Policies that review on something other than the score find it sooner, when the wave is large.** In sudden
  drift (40% extra volume from one day to the next), OOD review, ensemble disagreement and the targeted audit catch
  the first novel fraud within 3-7 days and half of the pattern within 11 days, against 27-28 and 30-31 days for
  abstention and the hybrid; under high prevalence the picture is the same. With the smaller baseline wave the gap
  narrows: OOD review needs 7 days, ensemble disagreement and the targeted audit 22. Conformal catches it at once,
  but only because it declines nearly everything above a score of 0.01.
- **With slow labels, label-driven detection stops.** When chargebacks take a median 45 days, the retrains on days
  21 and 42 see almost none of the new pattern, and abstention, the hybrid, the cost threshold and the review band
  catch 2-5% of its attempts; none reaches half within the 62 days on any seed. Only the label-independent routes
  (OOD review, conformal) still find it.

### 6.6 Over time

![weekly recall](../opsim/results/full/figures/trajectory_recall.png)

Recall starts near 0.85 for every policy and falls to 0.5-0.6 in weeks 3-6, as the adaptive archetypes shift
toward evasive strategies and the novel wave arrives. The retrain on day 42 recovers most of it. The first retrain
(day 21) helps less: the novel pattern is a week old by then and its chargebacks (median 14 days) have mostly not
arrived. Recall gained per retrain in baseline: 0.18-0.20 for the static threshold and random audit (the first
because a fixed threshold on a refitted model declines more of everything, the second helped by its review labels),
0.09-0.15 for the others.

### 6.7 Trade-offs: Pareto frontiers and weightings

On the three objectives (operating cost, fraud cost, friction cost) almost every policy is on the frontier in
every scenario: each is the best way to buy some mix. Two are not: OOD review is dominated in all nine scenarios
(always by ensemble disagreement, the static threshold and the targeted audit, among others), and random audit in
seven of nine (by the targeted audit, or under high prevalence by the static threshold).

![Pareto frontiers](../opsim/results/full/figures/pareto.png)

Weighting the three objectives differently (a 5% grid over all weightings) shows how much of the space each
policy owns. Abstention and the hybrid together are cheapest under about 40-70% of weightings in every scenario,
including equal weights everywhere except high prevalence. The rest splits by what the team cares about most: with
most weight on operating cost, policies with no reviews (static or cost threshold) win; with most weight on fraud
loss, ensemble disagreement, the targeted audit or conformal; with most weight on friction, the review band.

![weight map, baseline](../opsim/results/full/figures/weight_map.png)

## 7. Sensitivity: which assumptions move the decision

Thirteen parameters, each moved alone from the baseline scenario to one or two other values. Every level runs the
same three seeds (10-12), so levels are compared on the same customers and the same fraud draws, and the baseline
run is the centre level of every factor (bold below). The full table, with the statistical ties at each level, is
in `opsim/results/full/report.md`; the numbers are in `sensitivity.csv` and `sensitivity_curves.csv`.

| parameter | levels | recommended | abstention / cheapest | hybrid / cheapest | static threshold / cheapest |
|---|---|---|---|---|---|
| review capacity (share of traffic) | 0.002, **0.005**, 0.0125 | hybrid, abstention, abstention | 1.08, 1.00, 1.00 | 1.00, 1.04, 1.03 | 1.58, 1.67, 1.60 |
| fraud rate (x measured) | 0.5, **1**, 3 | abstention, abstention, abstention | 1.00, 1.00, 1.04 | 1.00, 1.04, 1.07 | 1.93, 1.67, 1.15 |
| fraudster adaptation speed (x default) | 0, **1**, 4 | hybrid, abstention, review band | 1.06, 1.00, 1.06 | 1.00, 1.04, 1.00 | 1.82, 1.67, 1.49 |
| reviewer: share of fraud caught | 0.75, **0.9** | cost threshold, abstention | 1.00, 1.00 | 1.00, 1.04 | 1.52, 1.67 |
| reviewer: share of legitimate declined | **0.03**, 0.1 | abstention, abstention | 1.00, 1.00 | 1.04, 1.05 | 1.67, 1.59 |
| review label delay (hours) | **24**, 96 | abstention, abstention | 1.00, 1.00 | 1.04, 1.00 | 1.67, 1.64 |
| chargeback delay (median days) | **14**, 45 | abstention, abstention | 1.00, 1.01 | 1.04, 1.00 | 1.67, 1.22 |
| label regime | oracle, **production**, reviewed only | abstention, abstention, abstention | 1.00, 1.00, 1.00 | 1.03, 1.04, 1.00 | 1.33, 1.67, 1.26 |
| cost of a missed fraud (false declines) | 3, **10**, 30 | abstention, abstention, cost threshold | 1.03, 1.00, 1.08 | 1.00, 1.04, 1.05 | 3.10, 1.67, 1.15 |
| novel wave ramp (days) | 1, **3**, 14 | abstention, abstention, abstention | 1.00, 1.00, 1.00 | 1.04, 1.04, 1.02 | 1.66, 1.67, 1.69 |
| retraining | none, on alarm, **periodic** | abstention, abstention, abstention | 1.01, 1.00, 1.00 | 1.00, 1.04, 1.04 | 1.14, 1.23, 1.67 |
| retraining interval (days) | 7, **21** | abstention, abstention | 1.00, 1.00 | 1.00, 1.04 | 1.58, 1.67 |
| overflow rule | **approve**, carry, decline | abstention, abstention, abstention | 1.00, 1.00, 1.00 | 1.04, 1.04, 1.04 | 1.67, 1.67, 1.67 |

![sensitivity, one factor at a time](../opsim/results/full/figures/sensitivity.png)

- **No single assumption pushes abstention or the hybrid more than 8% above the cheapest policy.** Abstention's
  worst levels are a review team 40% the baseline size (1.08) and a missed fraud costing 30 false declines (1.08);
  the hybrid's worst is three times the fraud rate (1.07). The review band ranges from 1.01 to 1.34 of the cheapest,
  the cost threshold from 1.04 to 1.30 and the static threshold from 1.14 to 3.10.
- **The recommended policy changes at four levels, and only one of those changes is clearly real.** Three seeds
  cannot separate costs a few percent apart, so a change of recommendation that rests on crossing the 5% line is
  weak evidence.
  - *A small review team* (0.2% of traffic, about five reviews a day) is the clear one. Abstention costs 8% more
    than the hybrid, and the paired interval excludes zero (+71 ± 34). The cause is the overflow rule: on busy days
    abstention's queue overflows and the global rule approves the excess (15 cases over the run, 3 of them frauds),
    while the hybrid's excess falls back to its own automatic decision (4 approved, 5 declined, under one fraud
    approved).
  - *Reviewers who catch 75% of fraud instead of 90%*: reviews are worth less, and the cost threshold, which reviews
    nothing, comes within 4% of the cheapest, so as the simplest policy within 5% it becomes the recommendation. It
    is statistically tied with abstention and the hybrid, which are still the cheapest.
  - *A missed fraud costing 30 false declines*: ensemble disagreement is cheapest, as under high prevalence, with the
    review band at 1.01 and the cost threshold at 1.05; the hybrid is at 1.050, just over the line, and abstention at
    1.08, the only one of the four outside the paired interval. The more a missed fraud costs, the more a policy's
    recall matters and the less its friction does.
  - *Fraudsters adapting four times faster*: the review band (1.05) comes within 5% and abstention (1.06) drops out.
    All four are statistically tied. With no adaptation at all the hybrid is cheapest and abstention 6% behind,
    again tied.
- **Most assumptions about people and time do not change the decision**: how fast review labels and chargebacks
  arrive, which labels exist at all (every true label at once, the production mix, or review labels only), the
  reviewers' false-decline rate, how fast the novel wave ramps up, how often the model is retrained, and what
  happens to the cases the team cannot reach. The overflow rule does not touch abstention or the hybrid at the
  baseline capacity because they never fill the team; it matters for the policies that do (ensemble disagreement
  goes from 1.24 to 1.38-1.40 of the cheapest when overflow cases are carried over or declined instead of
  approved).
- **More reviewers do not help the cheapest policies.** Abstention used a third of the baseline team and 11% of a
  team two and a half times bigger; it already reviews everything worth reviewing. The review band gets worse with
  a bigger team (1.10 to 1.34 of the cheapest): its band is sized to the review budget, as the repository's
  calibration step sizes it, so a bigger team means a wider band and more legitimate payments held (about 400 to
  930 over the run), more than doubling its friction cost.
- **The static threshold's gap tracks retraining.** Without retraining it costs 1.14 of the cheapest; with retraining
  on monitor alarms (about two alarm days per run, the first the spurious day-31 alert) 1.23; with the default
  retraining every 21 days 1.67, and 1.58 every 7 days. This is the effect described in section 6.1: the threshold
  stays where it was while the model under it is refitted. It also depends on what the refitted model learns from:
  1.22 with slow chargebacks, 1.26 with review labels only, 1.33 with every true label at once. When a missed fraud
  costs only three false declines the static threshold, tuned for ten, costs 3.1 times the cheapest.

## 8. Decision map: which policy when

A full factorial around the baseline scenario: review capacity (0.2%, 0.5% and 1.25% of traffic, about 5, 12 and
30 reviews a day) x fraud rate (0.5, 1 and 3 times measured) x the cost of a missed fraud (3, 10 and 30 false
declines) x fraudster adaptation (none, and four times the default), 54 cells. Each cell is **one seed** (seed 20),
so a single cell is weak evidence; what holds across neighbouring cells is what to read. Every cell is in
`opsim/results/full/decision_map.csv` (and `decision_map_amount.csv` for the amount-weighted version).

![decision map](../opsim/results/full/figures/decision_map.png)

Each cell shows the recommended policy, the simplest one within 5% of the cheapest, and how many others are also
within 5%.

- **Abstention or the hybrid is within 5% of the cheapest in 45 of 54 cells.** In the median cell abstention costs
  1.03 and the hybrid 1.02 times the cheapest; their worst cells are 1.41 and 1.39, both in the corner described
  below. No other policy comes close to that coverage: the review band is within 5% in 13 cells, the cost threshold,
  ensemble disagreement and the targeted audit in 5 each, the static threshold in none (median 1.57). Abstention is
  the recommended policy in 22 cells (41%), the review band in 12, the hybrid in 9, the cost threshold in 5, the
  targeted audit in 4, random audit and ensemble disagreement in one each.
- **Fraud is common and each one is cheap to miss** (three times the fraud rate, a missed fraud costing 3 false
  declines): the cost threshold, which reviews nothing, costs the same as abstention and the hybrid (671 against
  657-694 without adaptation), so as the simplest it is recommended in 4 of these 6 cells. It declines more (0.9
  legitimate payments per 1,000 against 0.1-0.2) and catches more fraud (recall 0.78 against 0.67-0.72) without
  spending a review. When a review saves little, automatic decisions on the calibrated probability are enough.
- **Fraud is common, expensive to miss and adapting fast** (three times the fraud rate, 30 false declines, four
  times the adaptation): the targeted audit is cheapest at all three team sizes, 14-15% ahead of the runner-up, and
  abstention and the hybrid cost 1.29-1.41 times as much. Its recall is 0.78-0.84, against 0.70 for the static
  threshold it is built on and 0.62-0.67 for abstention and the hybrid. Those two review a case only when its
  calibrated probability makes a review pay, and the calibrator is refitted only at retrains, from labels that
  arrive late; at the two larger team sizes they leave most of the team idle (utilisation 10-47%), while the
  targeted audit fills it (84-85%) with the model's near misses. When fraud is costly and moving fast, spare review
  capacity is worth spending on cases the calibrated model does not flag.
- **The hybrid is recommended mostly at half the measured fraud rate** (8 of its 9 cells), and **the review band
  mostly at the measured rate with fast adaptation** (8 of its 12 cells at the measured rate, 9 with fast
  adaptation). In half the review band's cells abstention is also within 5%; in the hybrid's cells no simpler
  policy is, which is what makes it the recommendation there.
- A depth-3 decision tree fitted to the recommended policies reproduces only 65% of the cells. Outside the two
  regions above the map has no simple shape; its differences are within 5% and within the noise of one seed.

**With each missed fraud priced by its size** the picture is simpler: abstention or the hybrid is within 5% in 52
of 54 cells (the hybrid in 39, abstention in 30), and the targeted-audit corner disappears. Priced by size, the
frauds the cheapest policies miss are mostly small ones (in that corner they miss a third of the frauds but 8-12%
of the money attempted), so the fraud bill shrinks and the targeted audit's friction (1,000-1,340 against 190-330)
no longer pays for the money it saves.

![decision map, amount-weighted](../opsim/results/full/figures/decision_map_amount.png)

### 8.1 Which policy when, in practice

Read with sections 1 and 9: all of this is simulated, on a generator's idea of fraud, under assumptions that are
written down rather than measured.

| Operating conditions | Policy | Evidence |
|---|---|---|
| Default: any conditions not listed below | **Abstention**: decide on the calibrated probability with an explicit cost model, and review a case only when the review's expected saving is positive | Within 5% of the cheapest in all nine scenarios, at all but four levels of the one-at-a-time sensitivity (worst 1.08: a small team, a missed fraud costing 30), and in 32 of 54 factorial cells |
| A small review team (about 5 reviews a day) | **Hybrid**: abstention plus a daily budget, with cases the team cannot reach decided automatically instead of by the global overflow rule | Abstention 8% behind it with a team of 0.2% of traffic, the only clear change of recommendation in the sensitivity analysis |
| Fraud common and cheap to miss | **Cost threshold**: no reviews at all | Recommended in 4 of 6 factorial cells with three times the fraud rate and a missed fraud costing 3 |
| Fraud common, expensive to miss, adapting fast, and the cost of a fraud not tied to its amount | **Targeted audit**: fill spare review capacity with the model's near misses | Cheapest in all 3 factorial cells of that corner, the runner-up 14-15% behind; not within 5% anywhere once losses are priced by size |
| No estimates of reviewer accuracy, hold costs or churn available | **Review band**: the band saved with the model, sized to the review budget | 1.03-1.16 of the cheapest across the scenarios and 1.01-1.34 in the sensitivity analysis; worse the bigger the team |
| Never, under these assumptions | The static threshold kept after retraining (1.14-3.10 in the sensitivity analysis, never within 5% in the factorial); the saved conformal bundle; OOD review (dominated in every scenario); random audit as a way to save cost | Sections 6 and 7 |

## 9. Limitations

**The data is not real.** The models were trained on the repository's own generator (`docs/dataset_provenance.md`),
and the simulator's traffic comes from that generator. A policy that does well here does well against that
generator's definition of fraud. Nothing in this document is evidence about a real bank until the same comparison
is run on real traffic or a simulator calibrated on it.

**People and time are assumed.** Reviewer accuracy, speed, fatigue, shift, label delays, chargeback and complaint
rates, churn and the cost of a hold are all written down rather than measured. The sensitivity analysis moves
reviewer accuracy, label delays and regimes, adaptation, retraining and the overflow rule, but the ranges themselves
are guesses, and churn, the cost of a hold, reviewer speed and fatigue and the fraudster mix are held fixed. A
higher cost per hold would, by the way the cost is built, weigh most on the policies that hold the most
legitimate payments (the review band and the audits), and more churn per decline on those that decline the most
(the static threshold and the targeted audit); neither was run.

**Reviewer errors do not depend on the case.** A reviewer catches a fraud with the same probability whether the
model scored it 0.95 or 0.02. Real reviewers are probably worse on the cases the model finds hard, which are exactly
the cases the deferral policies send them. This assumption favours every policy that relies on review, and most of
all the ones that send ambiguous cases.

**The policies that read the cost model are told the truth.** Abstention, the hybrid and the cost threshold decide
with the scenario's exact costs (including the churn a decline causes), and the c_fn sweep changes both what they
are told and what they are scored on. A real team knows its costs only roughly; misspecified costs are not tested.

**Fraudsters are simple learners.** Each archetype reweights a fixed menu of strategies by observed success. None
invents a new strategy, probes the threshold directly, reacts to review delays or coordinates with other archetypes.
The repository's red-team evaluation covers threshold-aware attackers separately. There is one novel pattern and one
kind of legitimate drift in the scenario library.

**History resets every month.** The training data is one 31-day month and its history features count from its first
hour, so the simulator restarts history on the first of each month. A real feature store would not. The restart
has a visible side effect: on day 31 the 24-hour destination count starts from zero, its PSI jumps, and the
label-free monitor alerts. That alert is spurious, and in the `on_alarm` retraining arm it triggers a retrain.

**Runs are small.** A quarter-size bank for two months gives roughly 200 fraud attempts per run at the measured
rate. Five seeds leave intervals of 10-20% on most totals, which is why the report uses a practical tie (within 5%)
alongside the statistical one. The sensitivity analysis has three seeds per level, and most of its changes of
recommendation sit at the 5% line with the policies statistically tied (section 7). The factorial behind the
decision map has one seed per cell, so single cells are noisy; patterns across neighbouring cells are the more
reliable reading, and the decision tree fitted to the map reproduces only 65% of its cells.

**Retraining is simplified.** Refits use a tenth of the legitimate training rows and coarser histograms, so a refit
with no feedback starts below the saved model (PR-AUC about 0.84 against 0.89). The calibrator and the policies'
thresholds move only at a retrain; a team that recalibrates more often than it retrains would narrow the lag that
gives the targeted audit its corner of the decision map (section 8).

**The conformal policy is the saved bundle, not conformal prediction in general.** Its quantiles were fitted at
alpha 0.02 on 59 validation frauds, which makes the fraud quantile the score of the single worst-scored validation
fraud: any transaction scoring above about 0.01 gets a fraud-only prediction set and is declined. Its poor showing
here is a property of that bundle. A larger alpha or more calibration frauds would behave differently; this
analysis does not test them.

**The hybrid was tuned, the others were not.** The hybrid's fill rule was chosen on development seeds (section 3.8);
every other policy runs with the parameters the repository saved. The tuning was small (five variants) and the
seeds are disjoint from the reported ones, but it is an advantage, and the hybrid that won is the simplest variant.

**Other simplifications.** Decisions are taken in daily batches; customers who leave still count in other accounts'
history features; fraud victims are not modelled as customers; the total cost counts missed frauds, not their
amounts (an amount-weighted ranking and decision map are reported alongside, sections 6.3 and 8).

## 10. Reproducing

```bash
uv run python -m fraud_detection.opsim.cli run --config opsim/configs/smoke.toml      # about 2 minutes
uv run python -m fraud_detection.opsim.cli report --config opsim/configs/smoke.toml
```

The full design (168 units; about an hour on three workers of an 8-core laptop) runs in resumable stages:

```bash
uv run python -u -m fraud_detection.opsim.cli run --config opsim/configs/full.toml --only validation,comparison --workers 3
uv run python -u -m fraud_detection.opsim.cli run --config opsim/configs/full.toml --only sensitivity --workers 3
uv run python -u -m fraud_detection.opsim.cli run --config opsim/configs/full.toml --only factorial --workers 3
uv run python -m fraud_detection.opsim.cli report --config opsim/configs/full.toml
```

Results go to `opsim/results/<run name>/`: `results.sqlite` (one row per run with every metric, the daily table and
the configuration hash), `report.md`, `summary.json`, CSV tables and figures. `once` runs a single scenario and seed
in-process and prints each policy's headline numbers, for exploring without storing anything.
