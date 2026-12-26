# Observability gap study (sprint A07): can label-free monitoring see adaptive fraud?

_Data: synthetic PaySim-shaped transactions only. 42 fresh "worlds" of 300,000 rows (31 days, 0.13% fraud) drawn
with `fraud_detection.synth` and seeds the pipeline never used, six 600,000-row worlds for the scale-up scenario,
twelve more 300,000-row worlds for the retrain check, and the shipped validation and test splits. Model: the shipped
`models/best.joblib` (HistGradientBoosting) with its isotonic calibrator, review band, OOD detector and the 5-member
ensemble. Nothing here is real data or a benchmark. Every number has a command in section 9._

_This document was written by three agents in turn: two machine restarts cut the first two off. The second checked
every number of the first draft against the result files; the third (this version) reran what the second had left
unfinished (the coverage check, the type-mix check, the label-baseline calculation and the rerun check) and checked
the numbers again. One conclusion of the first draft did not survive: the explanation of the reference's low alert
rate (point 4 and OBS-03), which failed a replication on eight new worlds. An independent verifier then reproduced the
main results from the committed tables and refuted no headline finding, but found statements stronger than the
evidence. This version corrects them: the shipped monitor's failure is stated per window size, power is counted with
worlds as the unit, every p-value says which side it tests, and the verifier's own measurements are in section 10._

## 1. Summary: what matters most

1. **"Adaptive fraud evades label-free monitoring" (reports/replay.md) is false for an adversary who ignores the
   monitor, once windows are big enough. It held against the one adversary tested who plays to the monitor
   (point 2).**
   - **Calibrated battery.** I calibrated thirteen label-free signals on 24 null worlds (one family-wise threshold, 1%
     false alarms per window). False alarms on 18 held-out worlds never used for calibration:
     - 1.0% [0.6, 1.4] at 1,000 rows;
     - 0 of 522 windows at 10,000 rows;
     - 1.0% [0, 2.6] at 45,000 rows.
   - **What it caught.** Each of the three adaptations, applied to every fraud, alarmed in 102 of 102 windows of
     45,000 rows (6 worlds): amounts capped at 1-10k, partial drain plus consistent destination, and splitting into
     2-5 pieces. The windows of one world are correlated and overlap, so 102 windows are not 102 independent trials.
     With worlds as the unit, every window alarmed in 6 of 6 worlds: a 95% Clopper-Pearson interval of [0.54, 1] for
     the share of worlds in which that happens (`alert_level_check.json`).
   - **Daily checking.** A check of the last 10,000 rows flagged a sudden adaptation on day 15 within 0 to 3 days in
     6 of 6 worlds (95% Clopper-Pearson [0.54, 1]). It raised no false alarm in 18 null worlds over the month
     ([0, 0.19]).
   - **Which signals see it.** Counts of the model's own decisions do the work: auto-blocks (97% of blocks are
     frauds), the mean calibrated probability, and alerts. Input distributions do not move, as replay.md said.
   - **Why the replay saw nothing.** It used daily windows of the test split, about 1,450 rows. At 1,000 rows every
     adaptation scenario alarms at most 1% of the time, which is the false-alarm rate. Counting alerts needs roughly
     n ≈ (c + 0.84)² · R0 / (π · precision · ΔR²) rows. That is about 50,000 rows at this model's alert precision of
     0.54, and about eleven times that if precision were 0.05 (analytic; not measured).
   - Strength, on this synthetic data: *statistically convincing* for the false-alarm control (18 held-out worlds).
     The detection power is *directionally suggestive*: it rests on 6 scenario worlds and three adaptations this study
     designed. The first version quoted a world-bootstrap interval of [1, 1] for it, which is degenerate when every
     window of every world alarms; the Clopper-Pearson interval above is the honest one.
2. **A monitor-aware adversary defeats every label-free signal tested.**
   - **The tactic.** It adapts all frauds and adds 0.75 sacrificial "old-style" frauds per real fraud. The model
     catches the decoys, so the alert and block counts stay where they were.
   - **The result.** The battery alarms on 0 of 174 windows at 10k rows and 2 of 102 at 45k, no better than chance.
     Meanwhile about 75% of the real frauds evade.
   - **No label-free signal tested here helps; labels of missed frauds are the remaining defence studied.** This shows
     that the thirteen signals of this study fail against one decoy ratio fitted to one attack, not that no label-free
     defence exists. At this world's 12.6 frauds a day and a 1-day label delay, random audits must cover at least 11%
     of allowed traffic to detect a recall drop from 0.9 to 0.6 within 14 days (80% power, α = 1%). Within 30 days
     needs 5%, and within 7 days is not reachable at audit rates up to 20%.
   - **Targeted audits** of near-threshold cases are about 130 to 155 times cheaper when the attack lands near the
     threshold (`combined`: 0.09% and 0.03% against 11.1% and 5.0%, for 14 and 30 days). Against attacks that push
     frauds far below the threshold (`small_amounts`, `split`) they need 3-6%, close to random audits.
   - **Targeted audits do not get cheaper with volume; random audits do.** At 265 frauds a day (a real-PaySim-like
     volume) a random audit needs 0.23-1.1%, but a score-targeted audit against `small_amounts` still needs 2.8%: its
     requirement is set by how far down the score ranking the adapted frauds sit, not by sample size.
   - Strength: for the label-free part, *directionally suggestive*. In every one of the 6 scenario worlds the battery
     stayed at its false-alarm level: no window of any world alarmed at 10k rows, and at 45k one window in each of
     2 worlds did. But it is the same 6-world limit as the power in point 1 (0 of 6 worlds with an alarm at 10k is a
     95% Clopper-Pearson interval of [0, 0.46] for the share of worlds that would show one), the scenario is this
     study's own, and only one decoy ratio fitted to one attack was tested. The audit numbers come from a model
     (section 5.6), not from a simulation of the pipeline.
3. **The shipped monitor (`monitor.py`) was useless on sub-day windows, and miscalibrated and insensitive at larger
   ones.** Three bugs are fixed here.
   - **As found at 1,000 rows:** it alerted on 100% of null windows, because `hourOfDay` in a window covering a few
     hours was compared with a whole-day profile (median PSI 10.5).
   - **As found at 10k and 45k rows: miscalibrated and insensitive, but not blind.** False alerts were 1.7% and 4.2%,
     and 7.1% on the calibration worlds. The alert-rate z ignored the reference's own sampling error, and this
     reference happens to sit low (point 4). It did flag the largest shifts in every window: twice the traffic,
     three and five times the fraud volume, and the daytime profile (at warn level only; at alert level in 2% and 5%
     of windows). It flagged 20% inflation and the new merchants in at most 8% of windows, and the three full
     adaptations in at most 8% of 10k windows and 11-68% of 45k windows (`alert_level_check.json`).
   - **After the two fixes to the verdict:** false alerts fall to 1.0%, 0% and 0%. But at 45k rows the monitor
     catches the strongest evasion in only 21% of windows and `combined` in 2%. It never catches 20% inflation or a
     new merchant cluster carrying 10% of legitimate traffic (0 of 102). Its 0.10/0.25 PSI lines sit far above what
     these shifts produce.
   - **Blind spots, as found:** 15 of the 28 model inputs were never monitored. Six are left out by design. Nine were
     dropped silently because their decile edges collapse, including the whole transaction-type mix (also found by the
     a02 and a04 studies). **Fixed:** the reference now carries 22 of 28 inputs.
   - **Coverage was not the limit; the thresholds are.** Measured on the study's windows, the nine added inputs raise
     no false alarm (0 of 2,556 held-out null windows over 0.10) and reveal nothing either: with 10% of legitimate
     traffic moved to new merchants, the largest PSI on a transaction-type input is 0.05 at 1,000 rows and 0.02 at
     45,000 (`destIsNew` reaches 0.07 and 0.04, against 0.07 and 0.02 with no change at all).
   - **A side effect of the coverage fix:** a stream that starts with no account history trips the new `destIsNew`
     check. All 18 held-out 10,000-row windows that overlap a world's first day cross 0.10, and 18 of 72 such
     1,000-row windows cross 0.25. Those windows are excluded from every table here as burn-in. Served traffic is in
     that state permanently (AUD-25, AUD-32: `destIsNew` is 1.0 on every request), so `/monitor` gains one more
     standing reason to alert; it already alerted there.
4. **The shipped monitoring reference sits low, and neither explanation I tried for it holds. What tuning on
   validation does bias is recall.**
   - **The gap (a fact):** the reference is the validation split. Its alert rate is 0.204% against 0.231% on fresh
     traffic; its false-positive rate is 0.080% (36 of 44,941) against 0.110% [0.108, 0.112] over 12.2M fresh rows.
     In alert counts that is 92 against 104 expected, 1.2 standard deviations of a 45,000-row sample.
   - **Explanation 1, refuted:** held-out rows of the training world are easier. Twelve retrains on fresh worlds:
     each model's own test split has 396 false positives against 403.8 expected at its fresh-world rate (×0.98).
   - **Explanation 2, not replicated:** a winner's curse on false positives, because the threshold is tuned on
     validation. The first four retrains showed it (validation 92 against test 127, one-sided exact p = 0.011) and
     the first draft of this document called it convincing. Eight further worlds, with the one-sided test fixed in
     advance, went the other way (296 against 269, p = 0.88). Over all twelve: 388 against 396.
   - **What does replicate:** the tuned threshold flatters validation *recall*. Over the twelve retrains validation
     has 39 misses against 70 on the equally sized test split (exact conditional binomial test, one-sided p = 0.001,
     two-sided 0.003; replication alone 27 against 50, one-sided p = 0.005, two-sided 0.008): recall 0.945 on
     validation, 0.899 on test, 0.901 on fresh worlds. The tuned cost is lower on validation in 11 of 12 worlds.
     Missing a fraud costs ten false positives, so the optimiser places the threshold just under individual
     validation frauds.
   - **Consequences:** (a) the reference is a noisy draw, not a biased one, and the fixed z-test now counts that
     noise; (b) a recall baseline for label-based monitoring must not come from the split the threshold was tuned on.
     With the baseline at 0.945 and the true recall at 0.899, the label test of section 5.6 would raise a "recall
     dropped" alarm with probability 84% after 30 days of complete labels although nothing changed (nominal 1%).
     That figure is an analytic calculation on the pooled averages of the twelve retrains, not a measurement on a
     monitored model. Independent verification's simpler binomial approximation gives 82% (and 27% and 51% after 7
     and 14 days, against 23% and 48% here).
   - Strength: *statistically convincing* for the recall optimism (replicated on a secondary endpoint, two-sided
     p = 0.008 in the replication batch alone) and for the refutation of explanation 1; the false-alarm
     probabilities are *directionally suggestive* (analytic); the low reference itself is *unexplained*, and chance
     is enough to produce it.
5. **Attributing an alarm to a cause works for the scenarios tried, except for the calendar.**
   - **The rule** was fixed in advance: an input-distribution alarm means legitimate drift; otherwise the sign of the
     alert, block and score change decides.
   - **At 10k and 45k rows it was right on nearly every alarm:** 100% of legitimate-drift alarms, 100% of
     fraud-volume alarms, and 98-99% of adaptation alarms.
   - **The calendar exception:** the same traffic one month later alarmed 40% of 45k windows. The rule called it
     "adversarial adaptation" in 36 of 41 alarms, because the model and the isolation forest read absolute time
     (AUD-07).
   - **At 1,000 rows** nothing is attributable.
   - Strength: *directionally suggestive* (6 worlds, scenarios I designed).
6. **Bugs fixed, each with a regression test that fails on the code as found:**
   - two-sample alert-rate z;
   - time-of-day features skipped on windows shorter than a day;
   - `drift.psi` measures binary features instead of returning 0.0;
   - the monitoring reference carries binary and near-constant inputs instead of dropping them;
   - daily recall is undefined, not 0, on days without frauds;
   - the drift report prints that undefined recall (or precision) as a dash, not "nan" (found by independent
     verification; fixed in the correction round);
   - the monitoring reference path is resolved at call time (AUD-39 remainder).

   Checked: against a copy of the package with `drift.py`, `monitor.py` and `replay.py` as found (the branch's base,
   85d8439) the seven original regression tests fail; on this branch they pass. Independent verification then
   reverted each fix on its own, and each test failed only when its own fix was reverted. The eighth test (the dash)
   fails on `drift.py` as it stood before the correction round.

What did not change: AUD-12 stands. Its replay false alarms are confirmed. Its label detector could not fire: at the
replay's 1.87 frauds a day, even complete labels need 11 labelled days after the change.

## 2. Every monitoring signal, its threshold and where the threshold came from

| Signal | Where | Statistic | Threshold | Origin of the threshold | Calibrated? |
|---|---|---|---|---|---|
| Score PSI | `monitor.py:25-26`, `check_features` | PSI of the raw score over 10 fixed bins (0, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1) | warn > 0.10, alert > 0.25 | Industry rule of thumb, added in commit 9e54d43 with no justification; A17-08 notes it has no statistical basis | No |
| Alert-rate z | `monitor.py` `alert_rate_z` (was inline) | Window alert rate (raw score ≥ 0.6053) against the reference's | alert if \|z\| > 3 | 3-sigma convention (9e54d43). Was a one-sample z (fixed: two-sample) | No |
| Feature PSI | `monitor.py` `build_reference`, `check_features` | PSI over validation deciles, 13 of 28 inputs as found (22 after the coverage fix) | warn > 0.10, alert > 0.25 | Same rule of thumb | No |
| (not monitored by design) | `drift.py:59-62` `EXPECTED_SHIFT` | step, dayOfMonth, 4 cumulative history columns | none | ADR 0009 | — |
| (not monitored, silently; fixed) | `monitor.py` `build_reference`, was `len(edges) < 3` | origEmptiedOut, destIsMerchant, destIsNew, 5 type one-hots, orig_prior_txns_24h | none as found; now the same PSI lines, binned by `drift.psi_edges` | Side effect of decile binning (quantile edges collapse) | — |
| Verdict | `check_features` | Worst of the above | ok / warn / alert | — | — |
| `/monitor` window | `api.py:390` | Last N logged requests | 10 ≤ N ≤ 100,000 | — | — |
| Replay detectors | `replay.py:99-125` | Per-day score PSI, alert rate, mean score, ensemble std, OOD rate, review count | > 3 SD of the pre-shift days (SD floored at 5% of the mean) | `Z_DETECT = 3.0` (`replay.py:38`), commit 7165e74 | No (AUD-12) |
| Replay backlog | `replay.py:91-95` | Review backlog against a capacity of 1.5 × pre-shift mean reviews | backlog > 0 | `CAPACITY_FACTOR = 1.5` | No |
| Replay labels | `replay.py:117-124` | Recall since the shift, known L days later | ≥ 10 labelled frauds and recall < pre-shift − 0.2 | Hand-chosen | No |
| Drift report | `drift.py:45-51, 117` | PSI, early 70% vs last 15% of steps | "moderate" > 0.10 (plot lines 0.10 / 0.25) | Rule of thumb | No |
| OOD flag | `ood.py:42-43, 59-72` | Isolation-forest score ≥ its 99th percentile on validation, or outside the training range ± 5% | 1% of validation | `FLAG_RATE = 0.01`, `RANGE_MARGIN = 0.05` | On validation (in-sample for the reference) |
| Ensemble disagreement | `api.py:56` | SD of 5 bootstrap members | elevated ≥ 0.05, high ≥ 0.10 | Hand-chosen | No |

No threshold in the shipped code was set from a null distribution, and nothing corrects for the many checks made per
window. The calibrated battery (section 3) replaces all of them with one family-wise threshold per window size:
c = 3.38 at 1k, 3.58 at 10k and 3.34 at 45k, in max-|z| units.

## 3. Method

**Worlds.** A world is one month of traffic generated exactly as `fraud-data` builds its file:
`synth.generate(300_000, 0.0013, seed)`, the leakage column dropped, and account history computed over the whole
world. Every scenario changes the raw transactions *before* history is computed, so prior counts, prior amounts,
24-hour velocity and `destIsNew` are exact ("history-exact"). Rows are scored by the deployed path: raw score,
calibrator, cost threshold and review band, OOD override, and ensemble disagreement.

**Burn-in.** A simulated world starts with no account history, which production traffic never does. Windows that
overlap day 0 are therefore excluded. Before this exclusion, every null alarm of the calibrated battery at 1k and 10k
came from these windows (score KS at 1k, `dest_prior_txns_24h` KS at 10k).

**Seeds and roles.**

| Role | Seeds | What it is used for |
|---|---|---|
| Calibration | 5001-5024 | Null worlds; set every threshold |
| Held-out null | 7001-7012, plus the null versions of 6001-6006 | Measure the false-alarm rate |
| Scenarios | 6001-6006 | Every scenario built from the same base world (paired) |
| Scale-up | 106001-106006 | 600,000-row worlds |
| Retrain check | 8001-8004 (first batch), 8005-8012 (replication) | Section 5.5: a model trained per world |

Seed 42 (the shipped data) is used only for the reference (validation) and the same-world comparison (test).

**Windows.** A window is a contiguous block of rows in time order, which is how `/monitor` sees traffic. Each world
gives 100 windows of 1,000 rows, 30 of 10,000, and 18 overlapping windows of 45,000 (stride about 15,000). A world
carries about 9,700 rows a day, so these windows cover about 2.5 hours, 1 day and 4.6 days. For daily monitoring I
also take trailing windows: the last 10,000 or 45,000 rows at the end of each day.

**Scenarios** (all applied to every row of the world unless stated):

| Name | Class | Change |
|---|---|---|
| legit_scale_x2 | legit | 2× transactions per hour on the same merchant and mule pools (a 600k-row world); velocity features double |
| legit_inflation_20 | legit | Every money field × 1.2, so balance identities are preserved |
| legit_daytime_profile | legit | 70% of legitimate traffic between 08:00 and 20:00 (was 50%); frauds unchanged. Synthetic hours are uniform, so a plain shift of the hour would change nothing; the hour-of-day scenario changes the profile instead |
| legit_new_merchants | legit | 10% of legitimate rows become PAYMENTs to 25 new merchants with amounts lognormal(8, 1), median about 3,000 against about 665 |
| calendar_next_month | calendar | step + 744; nothing about behaviour changes |
| fraud_volume_x2 / x3 / x5 | fraud | (k−1) × 390 extra frauds from synth's fraud process, into the same 60-account mule pool |
| adv_small_amounts | adversarial | Every fraud: `adversarial.small_amounts` (amount capped at 1-10k) |
| adv_combined | adversarial | Every fraud: partial drain plus consistent destination |
| adv_split | adversarial | Every fraud split into 2-5 sequential pieces (the pieces' origin velocity is now real) |
| adv_slow_drift | adversarial | Share of frauds adapted (small_amounts) rises linearly from 0 on day 0 to 1 on day 28 |
| adv_change_day15 | adversarial | Every fraud from day 15 on is adapted (small_amounts), none before |
| adv_small_amounts_decoys | adversarial, monitor-aware | All frauds small_amounts, plus 0.75 decoy frauds of the old kind per real fraud |

**Signals per window** (the battery):

- *Counts:* alert, review, auto-block, OOD and disagreement (ensemble SD ≥ 0.05). Anscombe transform, two-sided.
- *Means:* raw score, calibrated probability (the expected fraud count). Log transform, two-sided.
- *Score distribution:* score PSI, score KS. Log, one-sided.
- *Inputs:* the maximum feature PSI and the maximum feature KS over the 12 continuous monitored features excluding
  `hourOfDay`; the `hourOfDay` KS on its own; and a chi-square on the type mix and the three binary flags. Log,
  one-sided.

Each transformed signal is standardised by its mean and SD over the calibration windows of the same size. The window
statistic is T = max over signals of |z| (or z). The threshold c is the ⌈(M+1)(1−α)⌉-th smallest T over the M
calibration windows, α = 1%. This max-statistic (Westfall-Young-style) correction across correlated signals
answers AUD-12 and AUD-32. The shipped verdict is recomputed exactly as `monitor.check_features` computes it
(`tests/test_sprint_observability.py::test_window_statistics_reproduce_check_features`).

**The monitor the worlds were scored with.** The worlds were scored against the reference as found: 13 continuous
inputs. The coverage fix (22 inputs) came afterwards. The study code pins the 13 (`obs.has_deciles`) so that its
tables stay reproducible, and `coverage_check.py` measures the nine added inputs on the same windows: none of them
crosses the 0.10 line on any of the 14,484 study windows outside day 0 (2,556 held-out null windows and 11,928
scenario windows; the largest value is 0.098, the origin's 24-hour count at 1,000 rows under splitting). So the
"after the fixes" columns below also describe the monitor with all three fixes. Windows that overlap day 0 are the
exception, and the analysis already leaves them out: there `destIsNew` crosses 0.10 in 32 of 72 held-out 1,000-row
windows (0.25 in 18) and in 18 of 18 10,000-row windows, because every destination of a world without history is
new.

**Uncertainty.** Rates carry 95% percentile-bootstrap intervals that resample whole worlds (2,000 resamples). Windows
of one world are correlated, and the 45k windows overlap, so this matters. Scenario power uses 6 worlds: 576 windows
at 1k, 174 at 10k and 102 at 45k per scenario. When every window of every world alarms, the world bootstrap returns
the degenerate interval [1, 1], and when none does, [0, 0]. For those cells I also count worlds: the number of
worlds in which every window alarmed, or in which any did, with a 95% Clopper-Pearson interval (6 of 6 gives
[0.54, 1], 0 of 6 gives [0, 0.46] and 0 of 18 gives [0, 0.19]; `alert_level_check.py`). The same count is given for
the daily check of 5.4. These bounds are conservative, since they treat a world as one trial, but they do not
pretend that 6 worlds settle the power. All p-values in this document are one-sided (the first count is low) unless
marked two-sided; `sidedness_check.py` recomputes the exact ones and adds their two-sided values.

**Approximation checked.** Ensemble disagreement is computed only where the served score is at least 1e-3; other rows
get 0. Running the full ensemble on 6 × 12,000 sampled rows found 278 of 278 "elevated" rows (none missed).

**Reproducibility.** Three worlds were regenerated from the committed code (calibration 5001, held-out 7001, and
scenario 6002 with every scenario plus its decoy pass, ten files): identical tables, maximum relative difference 0.0
(`rerun_check.json`). The check was repeated for this version, after the coverage fix to `monitor.build_reference`
and the pin of the 13 inputs in the study code: the same ten files, again identical. The packed tables restore all
122 per-world files exactly (`pack.py --unpack`).

## 4. Findings

Severity: CRITICAL / HIGH / MEDIUM / LOW / INFO. Data: synthetic throughout. The status column also gives the
independent verifier's verdict (section 10). Severity is how much a finding matters if it holds; how sure each one is
appears in its strength label in section 1 and section 5.

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| OBS-01 | HIGH | The shipped monitor alerts on every window that spans less than a day: it compares `hourOfDay` with a whole-day reference. `/monitor`'s default window of 1,000 requests covers minutes to hours at any real volume. AUD-32 used random row samples, which span all hours, so it did not see this. | 1,000-row null windows: 2,304 of 2,304 (calibration) and 1,728 of 1,728 (held out) alert; median `hourOfDay` PSI 10.5, above 0.25 in 100%. 10k windows (about 1 day): median 0.0071. | `run_all.sh`, `analyse.py`; `monitor.py:check_features` | **fixed**: time-of-day features skipped when the window spans < 24 steps (`test_sub_day_window_is_not_compared_with_the_whole_day_hour_profile`). Residual: a 1-3 day window still has partial-day skew (a 36-hour window gives PSI ≈ 0.12, analytically), and the span is max − min step + 1, so one out-of-order row defeats the skip. Proposal: a span-matched reference. **Confirmed** by independent verification (45 of 45 contiguous 1k windows of the shipped test split alert as found, 1 of 45 after the fix) |
| OBS-02 | HIGH | The alert-rate z treated the reference rate as exact. Its SE was too small by √(1 + n/N), so false alarms grew with window size: 1.0% at 1k, 1.7% [0.8, 2.7] at 10k, 4.2% [1.6, 7.2] at 45k (7.1% [4.2, 10.3] on calibration worlds). Nominal is 0.27%. `/monitor` allows windows of 100,000 rows, larger than the 45,000-row reference. | Held-out null windows: z-only false-alarm rates as listed; two-sample z: 1.0%, 0.0%, 0.0%. | `analyse.py` (`shipped_alert_z_only`, `two_sample_alert_z`) | **fixed**: `monitor.alert_rate_z`, pooled two-sample (`test_alert_rate_z_*`). **Confirmed** by independent verification (at n = N = 45k, \|z\| > 3 is \|z\| > 2.12 of the right statistic: 3.4% two-sided) |
| OBS-03 | LOW | The shipped monitoring reference (validation) has a lower alert rate than the same model on fresh traffic: 0.204% vs 0.231%; false-positive rate 0.080% vs 0.110% [0.108, 0.112] on 12.2M fresh rows. The cause is not established. Two explanations were tested by retraining and neither holds, so the draft's claim of a winner's curse on false positives is **retracted**. | Shipped model: validation 36 false positives vs 49.4 expected (one-sided Poisson p = 0.03, two-sided 0.06), test 39 (one-sided p = 0.08); in alerts 92 vs 104, 1.2 SD of a 45k sample. Same-world advantage: 12 retrains, own test split 396 vs 403.8 expected (×0.98, stratified one-sided p = 0.36). Winner's curse on false positives: first 4 retrains validation 92 vs test 127 (one-sided exact p = 0.011); pre-specified one-sided replication on 8 new worlds 296 vs 269 (p = 0.88); all twelve 388 vs 396. Effect on the monitor: 45k null windows average 102.5-104.9 alerts vs 92.0 expected, which is what pushed the as-found z-test to 4-7% false alarms. | `same_world_check.py` (`--replication`, `--summarise`); `analyse.py` → `analysis.json:reference_bias` | open: a 45k reference carries a 10% sampling SD on its alert count; the z-test now counts it (OBS-02). Proposal 8.2. **Not checked** by independent verification: the retrains were not rerun; its numbers trace to `same_world_summary.json` and the retraction is consistent with that file |
| OBS-04 | HIGH | Even after the fixes, the shipped monitor misses legitimate drift and adaptation that a calibrated battery sees: its fixed PSI lines are an order of magnitude too high for 45k windows. As found, 15 of 28 inputs were not monitored at all, nine of them silently (the transaction-type mix among them). | 45k windows, after both verdict fixes: 20% inflation 0 of 102, new merchants 0 of 102, `small_amounts` 21%, `combined` 2%, `split` 2%. Battery: 102 of 102 for each. Unmonitored inputs: `worlds/reference.json`. Coverage check: with the nine inputs added, 0 of 14,484 windows outside day 0 cross 0.10 on one of them; under new merchants the largest PSI on a type input (`type_PAYMENT`) is 0.050 (1k), 0.026 (10k), 0.022 (45k), and `destIsNew` reaches 0.074 / 0.053 / 0.044 against 0.074 / 0.054 / 0.023 with no change. | `analyse.py`, `coverage_check.py` | coverage **fixed** (`test_monitor_reference_covers_binary_and_near_constant_inputs`; the reference carries 22 of 28 inputs). Thresholds open: proposals 8.1, 8.3. **Confirmed** by independent verification (22 of 28 inputs on the shipped bundle against 13 at base; `coverage_check.py` rerun with identical values) |
| OBS-04b | LOW | Side effect of the coverage fix: a stream with no account history trips the new `destIsNew` check. Served traffic is permanently in that state (AUD-25, AUD-32: `destIsNew` is 1.0 on every request), so `/monitor` gains one more standing reason to alert; it already alerted there. | Held-out null windows overlapping a world's first day: 32 of 72 at 1,000 rows cross 0.10 (18 cross 0.25; largest `destIsNew` 1.20), 18 of 18 at 10,000 rows, 0 of 18 at 45,000 (`coverage_check.json:windows_overlapping_day0`). These windows are excluded everywhere else as burn-in | `coverage_check.py` | open: depends on AUD-25. **Confirmed** by independent verification, including the served-traffic claim: a 5,000-row test-split window with the history features zeroed and `destIsNew` = 1 alerts as found (`dest_prior_txns_24h` PSI 3.66) and after the fix (plus `destIsNew` PSI 6.03) |
| OBS-05 | HIGH | replay.md's conclusion that adapted frauds leave the score distribution unmoved, so only labels reveal them, is false for monitor-unaware adaptation. The fraud-relevant part of the score distribution moves (blocks, calibrated mean, alerts) and is detectable from about 10k rows. Daily windows of about 1,450 rows are too small. Power directionally suggestive: 6 scenario worlds of this study's design. | Battery power, 45k: small_amounts 1.00, combined 1.00, split 1.00 (102 of 102 windows each; every window in 6 of 6 worlds, 95% Clopper-Pearson [0.54, 1]; the world bootstrap's [1, 1] is degenerate); 10k: 0.50 [0.44, 0.56], 0.24 [0.17, 0.30], 0.06 [0.03, 0.09]; 1k: ≤ 0.01. Daily trailing 10k: change on day 15 detected on days 15, 15, 17, 15, 16, 18 (6/6 worlds); null 0 of 18 worlds | `analyse.py`, `alert_level_check.py` | evidence (refines AUD-12). **Partially confirmed** by independent verification: every number reproduced from the packed tables; the worlds were not regenerated (the study's own rerun check covers 3), and the evidence rests on 6 scenario worlds and adaptations this study designed |
| OBS-06 | HIGH | A monitor-aware adversary who adds caught decoys is invisible to every label-free signal tested, at every window size tested (1k, 10k and 45k rows). Directionally suggestive: 6 worlds, one decoy ratio. | adv_small_amounts_decoys: battery 0.01 (1k), 0 of 174 (10k: no window in any of the 6 worlds; 95% Clopper-Pearson [0, 0.46] for the share of worlds with an alarm), 0.02 [0, 0.04] (45k: one window in each of 2 worlds); every mean signed z within ±0.3; window recall 0.56 counting decoys (real frauds about 0.25) | `run_worlds.py --extra`, `analyse.py` | open. Labels of missed frauds are the remaining defence studied (OBS-08); a label-free defence the study did not test is not ruled out. **Partially confirmed** by independent verification: 0.00 at 10k and 0.02 [0, 0.04] at 45k reproduced from the packed tables; the worlds were not regenerated, and one decoy ratio (0.75 per real fraud, fitted to small_amounts) was tested |
| OBS-07 | MEDIUM | A calendar-only change alarms, and the alarm pattern reads as evasion. The model uses step/dayOfMonth (AUD-07) and the isolation forest still sees step (AUD-04 residual). | calendar_next_month at 45k: battery alarms 40% [33, 47] of windows, 36 of 41 attributed "adversarial". Mean signed z: alerts −1.7, OOD +2.9, review +2.7, score PSI +2.7. Alerts per window 88.6 vs about 103 on the null. Score PSI alone has 0.99 power at a 1% per-signal false-alarm rate | `analyse.py`, `facts.py` | open: fix AUD-07 (drop absolute time from the model and the isolation forest). Not checked by independent verification |
| OBS-08 | MEDIUM | Label-based detection is slow at this volume, and audit placement decides whether it works. | Random audit at L = 1 day: 11.1% of allowed traffic for 14 days, 5.0% for 30; 7 days not reachable at ≤ 20%. Targeted by score: combined 0.19% / 0.09% / 0.03% (7 / 14 / 30 days); small_amounts 6.2% / 4.2% / 3.5%. At r = 1% the targeted audit catches 79.6% of clean misses but 10.6% after small_amounts. Model-based (section 5.6), not a simulation of the pipeline | `label_delay.py` | proposal 8.4. **Partially confirmed** by independent verification: traced to `label_delay.json` (random L = 1 needs 11.15% and 5.0%, targeted `combined` 0.085% and 0.032% for 14 and 30 days: 131 and 155 times cheaper); `label_delay.py` was not rerun |
| OBS-09 | LOW | `drift.psi` reported PSI 0.0 for 9 binary or near-constant features whatever happened to them. | Before the fix: the type one-hots, origEmptiedOut, destIsMerchant, destIsNew, orig_prior_txns_24h all 0.0. After: destIsNew is the top drift in the temporal split (0.022; 57.5% → 50.2% new destinations; derived from a cumulative count, so it drifts by construction). No feature crosses 0.10, so drift.md's verdict holds | `drift_checks.py` | **fixed** (`test_psi_measures_binary_and_near_constant_features`). **Confirmed** by independent verification (fallback binning checked by hand; continuous features keep their decile bins). When drift.md is next regenerated its numbers change for these 9 features |
| OBS-10 | LOW | drift.md's largest "drift" (`hourOfDay`, 0.0148) is an artifact of the split boundary. The last 15% starts at step 633, mid-day (5,938 rows that day against 9,693 on a full day). | Day-aligned boundaries give 0.0003 | `drift_checks.py` | open: proposal, day-aligned temporal split. Not checked by independent verification |
| OBS-11 | LOW | `drift.daily_monitoring` showed recall 0.00 on a day without frauds and precision 0.00 on a day without alerts, which reads as a collapse. | Unit test | test file | **fixed** (NaN). **Confirmed** by independent verification, which also noted that `drift.write_report` then printed the NaN as "nan"; it prints a dash since the correction round (`test_drift_report_prints_undefined_daily_rates_as_a_dash`). The shipped temporal test period (days 26-30) has frauds and alerts every day, so the shipped drift.md is unaffected. Seen while checking this: the same table prints transaction counts as floats (`5,938.0` in reports/drift.md), because `write_report` formats rows from `iterrows()`, which upcasts them; cosmetic, older than this study, not changed here |
| OBS-12 | LOW | AUD-39 remainder: `monitor.REFERENCE_PATH` is bound at import, so a workspace that moves `config.MODELS_DIR` read the repository's reference. | — | test file | **fixed** in `monitor.main` and `replay.main` (`monitor.reference_path()`); `api.py` (not owned here) still read `monitor.REFERENCE_PATH` when this study was written (`api.py:391` on the merged branch), so `/monitor` did not get the fix; since `352204a` (26 December 2026) `api.py:391` calls `monitor.reference_path()` too. **Confirmed** by independent verification, with OBS-09 and OBS-11 (each test fails when only its own fix is reverted) |
| OBS-13 | INFO | AUD-12's label half, quantified: at the replay's test-split volume (58 frauds / 31 days = 1.87 a day), even complete labels need 11 labelled post-change days for 80% power. With random audits ≤ 20%, detection within 30 days is impossible at any delay. | `label_delay.json` (replay volume) | `label_delay.py` | confirms AUD-12. Not checked by independent verification |
| OBS-14 | INFO | Seen in passing: with history-exact splitting, 61% of split pieces are flagged OOD (their origin's count of earlier transactions within 24 hours is at most 1 in training, so a third piece within a day exceeds the envelope's upper bound of 1.05) and 67% go to review. adversarial.py at this study's commit copied stale history columns, so this effect was invisible there; since the red team's rewrite (`879b5e7`) `split_transaction` updates the origin's history piece by piece (`docs/adaptive_red_team_report.md`, RT-07). | `facts.json:fraud_decisions_by_scenario` | `facts.py` | not studied further (relevant to the red-team work). Not checked by independent verification |
| OBS-15 | MEDIUM | Tuning the cost threshold on validation makes validation recall at that threshold optimistic, by about 4.5 points. A recall baseline for label-based monitoring taken from that split manufactures a "recall drop". | 12 retrains on fresh worlds: misses 39 on validation vs 70 on the equally sized test split (exact conditional binomial test, one-sided p = 0.001, two-sided 0.003; replication batch alone 27 vs 50, one-sided p = 0.005, two-sided 0.008); recall 0.945 vs 0.899 (test) vs 0.901 (fresh worlds); tuned cost 64.8 vs 91.3, lower on validation in 11 of 12. With the baseline at 0.945 and a true, unchanged recall of 0.899, the exact label test of 5.6 would alarm with probability 23% / 48% / 84% after 7 / 14 / 30 days of complete labels (nominal 1%): an analytic calculation on the pooled averages of the 12 retrains, not a measurement on a monitored model. The shipped model's own counts (56 of 59 vs 53 of 58) are too few to show it. | `same_world_check.py --summarise` → `same_world_summary.json`; `sidedness_check.py` | open: proposal 8.7. The headline recall is measured on test and is not affected. **Partially confirmed** by independent verification: the exact p-values recomputed (they are one-sided; the first version did not say so); a simpler binomial approximation of the false alarm gives 27% / 51% / 82%, the same magnitude; the 12 retrains were not rerun |

## 5. Experiments with uncertainty

### 5.1 False alarms with no change (held-out fresh worlds)

| Window | Shipped, as found | Shipped, after both fixes | Alert z alone, as found | Two-sample z alone | Calibrated battery | Windows (worlds) |
|---|---|---|---|---|---|---|
| 1,000 | **1.000** | 0.010 | 0.010 | 0.010 | 0.010 [0.006, 0.014] | 1,728 (18) |
| 10,000 | 0.017 [0.008, 0.027] | 0.000 | 0.017 | 0.000 | 0.000 [0, 0] | 522 (18) |
| 45,000 | 0.042 [0.016, 0.072] | 0.000 | 0.042 | 0.000 | 0.010 [0, 0.026] | 306 (18) |

The shipped columns count a window as an alarm when its verdict is warn or worse; on these null windows the
alert-level rates are the same in every cell (`alert_level_check.json`). The battery's [0, 0] at 10k is a
degenerate interval: no window of any of the 18 worlds alarmed. Counted by world, that is a 95% Clopper-Pearson
interval of [0, 0.19] for the share of worlds with a false alarm in a month of 10k windows; at 45k, 2 of 18 worlds
had one ([0.01, 0.35]), and at 1k, where 1% of windows alarm by design, 12 of 18 did. On the calibration worlds the
shipped rates were 1.000, 0.023 and 0.071. On windows of the shipped test split (same world as training; 100, 30
and 1 evenly spaced windows, which overlap) the shipped monitor alerted at 1k (100%) and nowhere at 10k or 45k.
Independent verification repeated the 1k check with 45 contiguous, non-overlapping windows of that split, sorted by
step: 45 of 45 alert as found, 1 of 45 after the fixes. The 1k figure of 1.0% for the z-test alone is discreteness:
7 or more alerts in 1,000 rows.

*Statistically convincing.* At 1k the shipped monitor is useless. At 10k and 45k its alarms are more often false than
nominal. With the fixes or the battery, false alarms are at or below 1%.

### 5.2 Detection power by scenario and window size (6 worlds)

Each cell gives the battery / shipped as found / shipped after the fixes, as the share of windows that alarm. For the
two shipped-monitor entries an alarm is a verdict of **warn or worse**. At alert level the rates are the same in
every cell except `legit_daytime_profile` at 10k (0.02 as found, 0.01 after the fixes) and at 45k (0.05 and 0.00):
that change moves the `hourOfDay` PSI to 0.10-0.23, past the warn line but not the alert line
(`alert_level_check.py`). "Recall" is the hindsight recall at the raw threshold over 45k windows.

| Scenario | Recall | 1,000 rows | 10,000 rows | 45,000 rows |
|---|---|---|---|---|
| null (false alarms) | 0.94 | 0.01 / 1.00 / 0.01 | 0.00 / 0.02 / 0.00 | 0.01 / 0.04 / 0.00 |
| legit_scale_x2 | 0.94 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| legit_inflation_20 | 0.93 | 0.82 / 1.00 / 0.01 | 1.00 / 0.04 / 0.00 | 1.00 / 0.08 / 0.00 |
| legit_daytime_profile | 0.94 | 0.01 / 1.00 / 0.01 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| legit_new_merchants | 0.94 | 1.00 / 1.00 / 0.01 | 1.00 / 0.01 / 0.00 | 1.00 / 0.00 / 0.00 |
| calendar_next_month | 0.93 | 0.03 / 1.00 / 0.01 | 0.07 / 0.00 / 0.00 | 0.40 / 0.00 / 0.00 |
| fraud_volume_x2 | 0.95 | 0.03 / 1.00 / 0.07 | 0.13 / 0.55 / 0.41 | 0.97 / 1.00 / 0.91 |
| fraud_volume_x3 | 0.95 | 0.07 / 1.00 / 0.21 | 0.76 / 1.00 / 0.96 | 1.00 / 1.00 / 1.00 |
| fraud_volume_x5 | 0.95 | 0.20 / 1.00 / 0.56 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| adv_small_amounts | 0.25 | 0.01 / 1.00 / 0.00 | 0.50 / 0.03 / 0.03 | 1.00 / 0.68 / 0.21 |
| adv_combined | 0.56 | 0.00 / 1.00 / 0.00 | 0.24 / 0.01 / 0.01 | 1.00 / 0.11 / 0.02 |
| adv_split (pieces) | 0.31 | 0.01 / 1.00 / 0.02 | 0.06 / 0.08 / 0.02 | 1.00 / 0.18 / 0.02 |
| adv_slow_drift | 0.55 | 0.01 / 1.00 / 0.01 | 0.15 / 0.01 / 0.01 | 0.60 / 0.19 / 0.10 |
| adv_change_day15 | 0.57 | 0.01 / 1.00 / 0.01 | 0.21 / 0.02 / 0.02 | 0.54 / 0.33 / 0.16 |
| adv_small_amounts_decoys | 0.56* | 0.01 / 1.00 / 0.01 | 0.00 / 0.02 / 0.01 | 0.02 / 0.02 / 0.00 |

\* Decoys counted as frauds; the real frauds' recall is about 0.25.

Battery power with uncertainty, two ways: the share of windows with a 95% world-bootstrap interval
(`analysis.json`), and the number of the 6 worlds in which every window alarmed and in which any window alarmed
(`alert_level_check.json`).

| Scenario | 10k: share of windows | 10k: worlds, every / any | 45k: share of windows | 45k: worlds, every / any |
|---|---|---|---|---|
| small_amounts | 0.50 [0.44, 0.56] | 0 / 6 | 1.00 [1, 1]† | 6 / 6 |
| combined | 0.24 [0.17, 0.30] | 0 / 6 | 1.00 [1, 1]† | 6 / 6 |
| split | 0.06 [0.03, 0.09] | 0 / 5 | 1.00 [1, 1]† | 6 / 6 |
| fraud ×2 | 0.13 [0.11, 0.15] | 0 / 6 | 0.97 [0.93, 1.00] | 4 / 6 |
| calendar | 0.07 [0.07, 0.09] | 0 / 6 | 0.40 [0.33, 0.47] | 0 / 6 |
| slow drift | 0.15 [0.09, 0.20] | 0 / 6 | 0.60 [0.53, 0.68] | 0 / 6 |
| change on day 15 | 0.21 [0.16, 0.26] | 0 / 6 | 0.54 [0.53, 0.56] | 0 / 6 |
| decoys (monitor-aware) | 0.00 [0, 0]† | 0 / 0 | 0.02 [0, 0.04] | 0 / 2 |

† Degenerate: every window of every world alarmed (or none did), so resampling the worlds cannot move the rate and
the interval says nothing about uncertainty. Counted by world instead, 6 of 6 worlds alarming in every window is a
95% Clopper-Pearson interval of [0.54, 1] for the share of worlds that do so, and 0 of 6 worlds with any alarm is
[0, 0.46]. The first version of this document quoted the [1, 1] intervals alone.

The change-point scenario alarms in 0.54 of 45k windows, which is about every post-change window.

*Directionally suggestive* for the power: 6 scenario worlds and adaptations designed by this study (the false-alarm
side, section 5.1, rests on 18 held-out worlds).

Which signals carry the evidence: single-signal power at a 1% per-signal false-alarm rate (`facts.json`).

| Scenario | Window | Strongest signals |
|---|---|---|
| small_amounts | 45k | alert rate 1.00, calibrated mean 1.00, mean score 0.99, block rate 0.97 |
| combined | 45k | block rate 1.00, calibrated mean 1.00, alert rate 0.61 |
| split | 45k | block rate 1.00, calibrated mean 0.57, disagreement 0.38 |
| small_amounts | 10k | calibrated mean 0.68, alert rate 0.33 |
| any adaptation | any | every input-distribution signal at the false-alarm level |

The auto-block count works because blocks are nearly pure frauds. On fresh null traffic 97% of blocks are frauds (573
of 593) and blocks catch 25% of frauds. combined and split move frauds out of the block region (block share of
frauds 0.254 → 0.000 and 0.001).

How the window needed scales. The alert count alone shifts by z ≈ √n · π · ΔR / √a0. Here π = 0.0013, a0 = 0.231% is
the alert rate, and ΔR = 0.94 − 0.25 for small_amounts. That predicts z = 3.96 at 45k against a measured 4.87 on the
Anscombe scale, and n* ≈ 50,000 rows for 80% power at c = 3.34. Since a0 = π · R0 / precision, the requirement is
n* ∝ 1 / (π · precision · ΔR²). At an alert precision of 0.05 instead of this model's 0.54, the window needed grows
about elevenfold. This extrapolation is analytic: *unsupported by a measurement here*.

### 5.3 Can the pattern of signals tell the causes apart?

Pre-specified rule (`analyse.py:Battery.classify`). It was written before the first world was scored. One later
edit: when `hourOfDay` was split out of the feature maximum (section 7), its KS joined the list of input signals.
- no alarm if T ≤ c;
- otherwise "legit drift" if any input-distribution signal is over c;
- otherwise the signed sum of the alert, block and mean-score z decides: positive means fraud shift, negative means
  adversarial.

At 45,000 rows (held-out null plus scenario windows; adversarial excludes the slow drift):

| True \ predicted | no alarm | legit drift | fraud shift | adversarial |
|---|---|---|---|---|
| null | 303 | 1 | 0 | 2 |
| legit (4 scenarios) | 0 | 408 | 0 | 0 |
| calendar | 61 | 0 | 5 | 36 |
| fraud volume (3) | 3 | 0 | 303 | 0 |
| adversarial (5 incl. decoys) | 147 | 0 | 3 | 360 |

The 147 unalarmed adversarial windows are the decoys (100) and pre-change windows of the day-15 change point (47).

At 10,000 rows: null 522 / 0 / 0 / 0; legit 0 / 696 / 0 / 0; calendar 161 / 0 / 3 / 10; fraud 192 / 0 / 330 / 0;
adversarial 695 / 0 / 3 / 172. Among alarms that is 696 of 696 legit, 330 of 330 fraud and 172 of 175 adversarial
attributed correctly. At 1,000 rows almost nothing alarms except legitimate scale, inflation and new merchants.

As an optimistic upper bound I also trained a multinomial logistic regression on the 13 signed z-scores,
leave-one-world-out, on these same scenario types. Accuracy was 0.61 (1k), 0.84 (10k) and 0.90 (45k). It learns the
calendar signature (102 of 102 at 45k) but calls 45 of 306 null windows "adversarial", worse than the rule on null
traffic.

*Directionally suggestive.* Six worlds, scenarios I designed, and attribution counted only among alarms. A real
deployment would meet drifts the rule has never seen.

### 5.4 Time to detect with a daily check (trailing windows, frozen reference, battery thresholds)

| Scenario | Window | First alarm day per world | Worlds alarmed |
|---|---|---|---|
| null | 10k | none | 0 of 18 |
| null | 45k | days 10 and 16, in 2 worlds | 2 of 18 (0.6% of daily checks) |
| sudden adaptation on day 15 | 10k | 15, 15, 17, 15, 16, 18 | 6 of 6 |
| sudden adaptation on day 15 | 45k | 17, 17, 18, 17, 17, 17 | 6 of 6 |
| slow drift (0→100% over 28 days) | 10k | 20, 17, 10, 10, 21, 11 (median 14) | 6 of 6 |
| slow drift | 45k | 16, 7, 19, 10, 18, 11 (median 13.5) | 6 of 6 |

With worlds as the unit, 6 of 6 is a 95% Clopper-Pearson interval of [0.54, 1], 0 of 18 is [0, 0.19] and 2 of 18 is
[0.01, 0.35] (`alert_level_check.json:trailing_daily_check_by_world`).

The slow drift is caught when 25-75% of frauds are adapted. This is against a *frozen* reference. A rolling reference
that lags by Δt sees only the fraction Δt / T_ramp of a linear ramp's effect, so its sample size grows by
(T_ramp / Δt)². That follows from the formula in 5.2 and was not simulated. *Directionally suggestive* (6 worlds).

### 5.5 The reference itself

On 42 fresh null worlds (day 0 excluded, 12,209,673 rows):

| | Fresh worlds | Validation (the reference) | Test |
|---|---|---|---|
| Alert rate | 0.231% | 0.204% | 0.204% |
| False-positive rate | 0.110% [0.108, 0.112] | 36 / 44,941 = 0.080% | 39 / 44,942 = 0.087% |
| Recall at the threshold | 0.937 | 56 / 59 | 53 / 58 |

Per-row block, review and OOD rates (validation: 12 / 587 / 450 of 45,000):

| | Fresh worlds | Validation |
|---|---|---|
| Block | 0.0318% | 0.0267% |
| Review | 1.252% | 1.304% |
| OOD | 0.949% | 1.000% (set by construction: the OOD cut-off is the 99th percentile of validation) |

**Why is the reference low? Two explanations, both tested by retraining, neither holds.** Pooling validation and
test (75 / 89,883 = 0.083%; against the fresh rate one-sided Poisson p = 0.008, two-sided 0.015) suggests that
something makes the shipped splits easier than fresh traffic. For each of twelve fresh worlds
(`same_world_check.py`) I trained the shipped recipe on the world's training split, tuned the cost threshold on its
validation split as `evaluate` does, and counted errors at that threshold on its validation split, its test split
and the next world (day 0 out).

| World | Threshold | Validation FP | Test FP | Expected at the fresh rate | Misses, validation / test | Tuned cost, validation / test |
|---|---|---|---|---|---|---|
| 8001 | 0.942 | 26 | 38 | 26.9 | 5 / 5 | 76 / 88 |
| 8002 | 0.392 | 25 | 33 | 35.9 | 2 / 3 | 45 / 63 |
| 8003 | 0.936 | 17 | 20 | 26.0 | 2 / 7 | 37 / 90 |
| 8004 | 0.788 | 24 | 36 | 37.9 | 3 / 5 | 54 / 86 |
| **first batch** | | **92** | **127** | **126.8** | **12 / 20** | mean 53.0 / 81.8 |
| 8005 | 0.780 | 42 | 35 | 33.6 | 6 / 7 | 102 / 105 |
| 8006 | 0.939 | 16 | 18 | 17.6 | 5 / 11 | 66 / 128 |
| 8007 | 0.329 | 42 | 38 | 46.8 | 5 / 7 | 92 / 108 |
| 8008 | 0.646 | 52 | 56 | 46.6 | 1 / 4 | 62 / 96 |
| 8009 | 0.790 | 44 | 26 | 36.2 | 0 / 1 | 44 / 36 |
| 8010 | 0.836 | 52 | 50 | 40.8 | 3 / 5 | 82 / 100 |
| 8011 | 0.946 | 27 | 24 | 29.2 | 3 / 8 | 57 / 104 |
| 8012 | 0.979 | 21 | 22 | 26.2 | 4 / 7 | 61 / 92 |
| **replication** | | **296** | **269** | **277.0** | **27 / 50** | mean 70.8 / 96.1 |
| **all twelve** | | **388** | **396** | **403.8** | **39 / 70** | mean 64.8 / 91.3 |

- **Same-world advantage (held-out rows of the training world are easier): refuted.** Each model's own test split
  matches fresh traffic: 396 false positives against 403.8 expected (×0.98; stratified conditional test, one-sided
  p = 0.36, two-sided 0.72). A 25% advantage, the size of the shipped gap, would have given about 300.
- **Winner's curse on false positives (the threshold is tuned on validation): not replicated.** The first batch
  showed validation 92 against test 127 (exact conditional binomial test, one-sided p = 0.011, two-sided 0.021;
  against the fresh rate ×0.73, one-sided p = 0.002 once the fresh world's own sampling error is counted, 0.0007
  without). The first draft of this study concluded from these four worlds that the reference is "biased low by
  about a quarter" and called it statistically convincing. I then fixed one test (validation false positives below
  test, one-sided exact binomial, α = 0.05) and ran eight new worlds: 296 against 269, one-sided p = 0.88, the wrong
  direction (two-sided 0.26: no difference either way). Over all twelve: 388 against 396 (one-sided p = 0.40,
  two-sided 0.80). **Retracted.**
- **What the tuning does bias is recall.** Misses on validation against test: 39 against 70 over the twelve worlds
  (exact conditional binomial test, one-sided p = 0.001, two-sided 0.003), fewer on validation in 11 worlds and tied
  in one; in the replication batch alone 27 against 50 (one-sided p = 0.005, two-sided 0.008). Recall at the tuned
  threshold is 0.945 on validation, 0.899 on test and 0.901 on the fresh world. The tuned cost (10 × misses + false
  positives) is lower on validation in 11 of 12 worlds (64.8 against 91.3 on average). A miss costs ten false
  positives, so the optimiser sets the threshold just under individual validation frauds; false positives do not
  move systematically. This comparison was computed for the first batch before the replication ran (12 against 20,
  one-sided p = 0.10, two-sided 0.16), but it was not the pre-specified test: *statistically convincing* as a
  replicated secondary endpoint, with that caveat. Independent verification recomputed the exact tests from the
  counts and got the same values (one-sided 0.0014 and 0.0047, two-sided 0.0028 and 0.0084); the twelve retrains
  themselves were not rerun.

**What is left of the low reference.** The fact stands: this reference has 92 alerts where fresh traffic gives 104,
and 36 false positives where it gives 49.4 (one-sided Poisson p = 0.03, two-sided 0.06; test 39, one-sided 0.08,
two-sided 0.15). No mechanism for it survived. A 45,000-row reference has a sampling SD of about 10% on its alert
count, so a draw this low needs no mechanism: *unexplained; chance is sufficient*. Selection steps the retrains do
not repeat (the hyperparameter search and the model choice, both on validation) remain untested. The thresholds also
vary widely across retrains (0.33 to 0.98), a reminder that the cost threshold is itself noisy.

**What the recall optimism does to label-based monitoring.** A recall baseline read off the tuning split is about
4.5 points too high. Feeding the exact label test of 5.6 a baseline of 0.945 while the true recall stays at 0.899
(every miss labelled, 12.6 frauds a day) gives a "recall dropped" alarm with probability 23% after 7 days of
labels, 48% after 14 and 84% after 30, against a nominal 1% (`same_world_summary.json:label_baseline_optimism`).
This is an analytic power calculation on the pooled averages of the twelve retrains, not a simulation of a monitored
model. Independent verification's simpler binomial approximation of the same false alarm gives 27%, 51% and 82%:
the same magnitude, and a gap consistent with how the label delay is handled.
With the baseline taken from the test split the same test stays at or below 1%. Complete labels are the worst case:
with a 5% random audit the missed frauds surface slowly and the false alarm probability is 1.0%, 2.2% and 4.4%
after 7, 14 and 30 days, and 14% after 90. The 4.5 points are an average over twelve retrains; a single model's
optimism varies around it (validation had fewer misses than test in 11 worlds and as many in one).

### 5.6 Label delay and audit rate (recall 0.9 → 0.6, 80% power, one-sided exact test at α = 1%)

**Model** (`label_delay.py`). Frauds arrive as a Poisson process at f per day. Alerted frauds are confirmed by
reviewers. A missed fraud is labelled only if an audit picks it, L days after the transaction. The test conditions on
caught plus found frauds, so it stays valid if the fraud volume changes.

**h, the share of missed frauds an audit catches.** For targeted audits it was measured on the six scenario worlds:
137 clean missed frauds, and 1,058 to 5,667 missed adapted frauds per attack. The post-change mixture adapts a share
φ of frauds so that recall becomes 0.6: φ = 0.49 for small_amounts, 0.87 for combined, 0.54 for split.

Minimum audit rate (share of allowed traffic audited per day) at f = 12.6 frauds a day, for detection within 7 / 14
/ 30 days:

| Policy | L = 1 | L = 7 | L = 14 |
|---|---|---|---|
| Random (any attack) | — / 11.1% / 5.0% | — / — / 6.2% | — / — / 9.2% |
| Targeted by score, small_amounts | 6.2% / 4.2% / 3.5% | — / 6.2% / 4.2% | — / — / 4.2% |
| Targeted by score, combined | 0.19% / 0.09% / 0.03% | — / 0.15% / 0.05% | — / — / 0.07% |
| Targeted by score, split | 4.2% / 3.5% / 2.8% | — / 4.2% / 2.8% | — / — / 2.8% |
| Targeted by disagreement | about the same as by score (AUD-11: disagreement tracks the score) | | |

"—" means not reachable with an audit rate up to 20%. With L = 30, nothing is detected within 30 days.

With every missed fraud labelled at once, 2 labelled days are enough at this volume, 11 at the replay's 1.87 frauds a
day, and 1 at a real-PaySim-like 265 a day. At 265 a day, random audits of 1.1% / 0.49% / 0.23% (L = 1) suffice for
7 / 14 / 30 days.

**Why targeted audits split two ways.** At r = 1% a score-targeted audit catches 79.6% of clean missed frauds but only
10.6% after small_amounts, because adapted frauds land far below the threshold. combined frauds land just below it, so
71% are still caught. Against an attacker who pushes scores to near zero, a small targeted audit sees *fewer* misses
after the attack.

**Volume helps random audits, not targeted ones.** The random audit's requirement is a sample size, so it falls with
fraud volume: 5.0% for 30 days at 12.6 frauds a day, 0.23% at 265 a day. A score-targeted audit against
small_amounts needs 2.8% at 265 a day for every deadline (6.2% to 3.5% at 12.6 a day): it has to reach far enough
down the score ranking to include the adapted frauds, whatever the volume. At that volume the targeted audit costs
2.6 to 12.6 times more than the random one against small_amounts, and 23 to 88 times less against combined (where
the 30-day figure sits at the 0.01% floor of the audit-rate grid).

Figure: `experiments/results/a07-observability/label_delay.png`.

**Caveats.**
- The recalls 0.9 and 0.6 are stylized. The world's clean recall at the threshold is 0.94.
- The baseline recall is taken as known. In practice it is an estimate, and one read off the split the threshold
  was tuned on is about 4.5 points too high (5.5, OBS-15), which this test would report as a drop.
- Minimum audit rates are the smallest value on a grid of 46 rates between 0.01% and 20%, not a continuous optimum.
- The test is fixed-horizon. A team testing every day needs a sequential correction, which lengthens these times.
- The exact test's sawtooth makes power non-monotone in the number of labelled days (largest dip 0.095 on the check
  grid). Days-to-detect is a bisection result and is approximate where the power curve is flat.
- *Directionally suggestive.*

### 5.7 The drift report (`drift_checks.py`, the shipped temporal split)

- Before the fix, 9 features were reported at PSI 0.0: the five type one-hots, origEmptiedOut, destIsMerchant,
  destIsNew and orig_prior_txns_24h. After the fix:
  - destIsNew: 0.022;
  - type_DEBIT: 4e-5;
  - the rest below 4e-5.
- `hourOfDay`: 0.0148 with the shipped split vs 0.0003 day-aligned.
- No feature crosses 0.10 either way.

## 6. Claims invalidated, claims that survived

| Claim (source) | Verdict | Evidence |
|---|---|---|
| "The evasion shift is seen only by ood_rate, review, backlog grows" (replay.md, README "Time to detect") | invalidated (already AUD-12) | A null replay fires the same; per-day battery power ≤ 1% at 1k |
| "Distributions of scores and features do not move while recall falls" (replay.md) | half true | Features: true (every input signal at the null level). Scores: false. Blocks, calibrated mean and alerts move and are detected at ≥ 10k rows (OBS-05) |
| "Label latency, not monitoring statistics, is the real time-to-detect for an adaptive adversary" (replay.md) | invalidated for a monitor-unaware adversary; supported for a monitor-aware one | Daily label-free detection in 0-3 days vs ≥ 5-11% random audit rates for 14-30 days; decoys defeat every label-free signal tested here (OBS-06: one decoy ratio, 6 worlds; a label-free defence not tested here is not ruled out) |
| "Alert rate and mean score are available without labels, so they are the signals to watch" (drift.md) | partly survives | They do see fraud-only change at ≥ 10k rows. The calibrated mean and the block count are stronger, and thresholds must come from null windows |
| "Frozen reference + PSI checks + alert-rate z-test with an ok/warn/alert verdict" (README) as a working monitor | invalidated as shipped at its default window; at 10k-45k rows miscalibrated and insensitive, not blind | 100% alerts on null windows at 1k, `/monitor`'s default (OBS-01). At 10-45k: 1.7-7.1% false alerts against 0.27% nominal (OBS-02); it did flag doubled traffic, 3× and 5× fraud volume and the daytime profile (warn level) in every window, but 20% inflation and new merchants in at most 8% and the three full adaptations in at most 8% of 10k and 11-68% of 45k windows; after the fixes, blind to inflation and new merchants at 45k (OBS-04) |
| "Population shift: monitor lag 0 days" (README) | survives | ×100 rescaling is trivially visible (`test_replay_detects_population_shift`) |
| "No feature crosses the 0.10 moderate-drift line" (drift.md) | survives, with caveats | True after measuring the 9 skipped features. The top line is a split artifact (OBS-10) |
| OOD flags about 1% of traffic | survives on fresh worlds (0.949%) | `analysis.json:reference_bias` |
| "The monitoring reference is biased low by about a quarter because the threshold was tuned on it; statistically convincing" (this study's first draft, commits b21b3d0 and 338cc40) | invalidated by its own replication | 4 worlds: 92 vs 127 false positives (one-sided p = 0.011). 8 new worlds, one-sided test fixed in advance: 296 vs 269 (p = 0.88). The tuning biases recall instead (OBS-15) |
| "Held-out rows of the training world are easier than fresh traffic" (this study, earlier still) | invalidated | 12 retrains: own test split ×0.98 of the fresh-world rate |

## 7. Open uncertainties

- **Synthetic data.** Fraud here is easy to separate: alert precision 0.54, block precision 0.97. Real alert
  precision is usually far lower, which weakens every label-free fraud-count signal, by roughly a factor of ten in the
  window needed at precision 0.05. Real data also has seasonality and growth that would need their own null model.
  The detection windows found here (≥ 10k rows, about 1 day of this world) do not transfer as numbers.
- **Worlds are independent months with fresh accounts.** Production is the next month of the *same* accounts.
  Calendar effects (OBS-07) mimic part of "next month" but not accumulating history. The retrain check found no
  same-world advantage on held-out rows over twelve worlds, with one recipe (the shipped hyperparameters; the
  hyperparameter search itself was not repeated per world).
- **The low reference is unexplained.** Its false-positive count is low at one-sided p = 0.03 (0.008 pooled with
  test; two-sided 0.06 and 0.015), found post hoc among many comparisons, and both mechanisms proposed for it
  failed. Treat it as a property of this draw.
- **The adversary.**
  - Adaptations reuse the project's own attacks.
  - The monitor-aware adversary uses one decoy ratio fitted to one attack. An adversary with less knowledge of the
    recall loss would leave a residual signal; one with more could also match the score distribution.
  - Mixing adaptation with volume growth was not tried.
- **Calibration.** The battery's thresholds rest on 24 calibration worlds: 408 overlapping 45k windows, about 136
  independent. The 45k held-out false-alarm interval reaches 2.6%. Power intervals rest on 6 worlds.
- **Researcher degrees of freedom.** The battery was revised once, after the null diagnostics and a preliminary run
  that already included one scenario world (6001). Two changes were made:
  - windows overlapping day 0 were excluded, since every null alarm at 1k and 10k came from them;
  - `hourOfDay` was taken out of the feature maximum, where its window-alignment noise dominated, and made a signal of
    its own.
  Both changes are about the null and lowered the thresholds (c at 1k went from 6.64 to 3.38), which raised power.
  The thresholds themselves were only ever set on calibration worlds. The 1k, 10k and 45k sizes and the thirteen
  original scenarios were fixed before any world was scored. The decoy scenario was added after seeing that block and
  alert counts carry the evidence, deliberately, to attack that finding.
- **A lesson from this study's own draft.** The winner's-curse reading of OBS-03 was formed on four retrains and
  written up as convincing at one-sided p = 0.0007. That p-value took the fresh-world rate as exact (0.002
  otherwise), came after an earlier explanation had already been dropped, and tested a hypothesis on the data that
  suggested it. The replication reversed it. The recall optimism that replaced it is a secondary endpoint: its code
  was written before the replication ran, but only the false-positive test was fixed in advance. Three comparisons
  were looked at (false positives, misses, cost); at p = 0.005 one-sided (0.008 two-sided) in the replication batch
  the miss comparison survives a Bonferroni factor of three either way.
- **The coverage fix is measured on windows, not through the scored tables.** The worlds were scored before it.
  `coverage_check.py` rebuilds every world's inputs and shows no added input crosses a PSI line on any study window
  outside day 0, so no verdict in this document changes; the scored tables themselves still hold 13 features.
  On windows that overlap a cold start the fix does change the verdict (`destIsNew`, see section 3), and that was
  not scored either.
- **The label model is stylized.** Labels for caught frauds share the audit delay. There are no chargebacks and no
  analyst errors. The h values for targeted audits at very small rates rest on few missed frauds.
- **The battery is a demonstration, not a product.**
  - Its OOD and review signals inherit AUD-04/AUD-07 (calendar alarms).
  - Its categorical signal is badly built: the type-mix chi-square is pooled with the binary flags, and destIsNew's
    within-month drift (null median of the flags' chi-square: 68 at 10k rows on 3 degrees of freedom) drowns it.
    The battery caught the new merchants through amounts, review and OOD counts, not through the type mix.
  - The KS on `hourOfDay` assumes windows of whole days.
  - The battery's thresholds are tied to this model and this reference: any retrain needs a new calibration.

## 8. Recommended next steps (proposals; none implemented beyond the seven fixes of point 6)

1. **Replace the fixed PSI/z traffic lights with null-calibrated thresholds** per window size, with one family-wise
   level per window (the max-statistic in `analyse.py:Battery`). Add the count signals that carry the evidence: the
   auto-block count, the calibrated-probability sum (expected frauds), review and OOD counts. The categorical inputs
   are now in the reference, but at the 0.10 line they see nothing short of a wholesale change of the type mix. A
   chi-square on the type mix, calibrated on null windows by itself, sees the new merchant cluster in 90% of
   1,000-row windows and in every 10k and 45k window, at 1.0%, 1.7% and 0% held-out false alarms
   (`type_mix_check.py`; one signal, chosen after the fact, no family-wise correction). Keep it apart from
   destIsNew: pooled with the binary flags, as in this study's battery, the same shift crosses the pooled signal's
   own 1% threshold in 53%, 79% and 100% of windows, and the battery's family-wise threshold in at most 1% of them,
   because destIsNew drifts within a month and widens the pooled null (null median of the pooled chi-square 72 at
   10k rows against 3.5 for the type mix alone). Compare `hourOfDay` only against a span-matched reference.
2. **Build the reference from more traffic, and from traffic the calibrator and OOD cut-off were not fitted on.** A
   45,000-row reference carries a 10% sampling SD on its alert count (OBS-03). Ideally use a post-deployment
   burn-in, and calibrate thresholds on resampled windows of it.
3. **Set `/monitor`'s minimum window from power, not convenience.** On this data nothing fraud-related is visible
   below about 10,000 rows. The 10-row minimum gives noise, and the default 1,000 alarmed on every window before the
   fix.
4. **Plan labels as a budget.** Keep a small random audit of allowed traffic (attack-agnostic; about 5% for 30-day
   detection at 12.6 frauds a day, roughly proportionally less at higher volume). Add a targeted near-threshold audit
   (cheap against attacks that land near the threshold). Track the targeted audit's yield both ways: a *drop* in
   near-threshold misses can mean frauds moved far below.
5. **Fix AUD-07** (drop step/dayOfMonth from the model and the isolation forest). Next month's traffic then stops
   looking like an attack (OBS-07).
6. **Use a day-aligned temporal split** in `drift.py`, and say in the drift report that destIsNew is derived from a
   cumulative count, so the report does not lead with an expected shift (OBS-09/10). Adding it to `EXPECTED_SHIFT`
   is not a one-line change: `ood.py` reads the same list.
7. **Take recall baselines from data the threshold was not tuned on.** Recall at the tuned threshold is about 4.5
   points optimistic on the tuning split (OBS-15), enough to make a label-based monitor report a drop that did not
   happen. The same caution applies to any quantity read off the split a cut-off was chosen on, including the OOD
   cut-off's 1%.
8. **For the orchestrator:**
   - `api.py` should resolve the reference with `monitor.reference_path()` instead of reading
     `monitor.REFERENCE_PATH` (`api.py:391` after merging `worktree-sprint`; OBS-12). Until then `/monitor` reads the
     path bound at import.
   - The red-team work should note OBS-14 (history-exact splitting trips the OOD envelope).
   - Done: three strict expected-failure tests written by other specialists pinned bugs this branch fixes
     (`tests/test_sprint_data_realism.py::test_psi_sees_a_shift_in_a_binary_feature`,
     `tests/test_sprint_data_realism.py::test_monitor_reference_covers_binary_features` and
     `tests/test_sprint_redteam.py::test_monitor_reference_watches_the_transaction_type_mix`). Their `xfail` markers
     were removed on `worktree-sprint` when the first version of this branch was merged there (independent
     verification checked this). With `worktree-sprint` merged into this branch they now run here as plain tests,
     and all three pass.

## 9. Reproduction

From the worktree root, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`:

```
# either regenerate every world (about 25 minutes of one core; one compute slot at a time) ...
bash scripts/sprint/a07-observability/run_all.sh
# ... or restore them exactly from the committed tables
$PY scripts/sprint/a07-observability/pack.py --unpack
$PY scripts/sprint/a07-observability/analyse.py        # 5.1-5.5 -> analysis.json, power.png
$PY scripts/sprint/a07-observability/facts.py          # decision purity, sample-size check, single-signal power
$PY scripts/sprint/a07-observability/label_delay.py    # 5.6 -> label_delay.json, label_delay.png
$PY scripts/sprint/a07-observability/drift_checks.py   # 5.7 -> drift_checks.json
$PY scripts/sprint/a07-observability/same_world_check.py                 # 5.5 retrain check, worlds 8001-8004
$PY scripts/sprint/a07-observability/same_world_check.py --replication   # worlds 8005-8012 (about 3 minutes)
$PY scripts/sprint/a07-observability/same_world_check.py --summarise     # -> same_world_summary.json
$PY scripts/sprint/a07-observability/coverage_check.py  # the nine added inputs on every window (about 1 minute)
$PY scripts/sprint/a07-observability/type_mix_check.py  # proposal 8.1: the type-mix chi-square on its own
# written for the corrections after independent verification (post hoc, from the saved tables; nothing rescored)
$PY scripts/sprint/a07-observability/alert_level_check.py  # 5.1, 5.2, 5.4: warn vs alert level; worlds as the unit
$PY scripts/sprint/a07-observability/sidedness_check.py    # one- and two-sided p-values of 5.5, OBS-03, OBS-15
$PY -m pytest -q tests/test_sprint_observability.py    # the fixes and the study's machinery
```

`alert_level_check.py` reads the unpacked per-world tables (`worlds/`, or `--worlds <dir>` after
`pack.py --unpack --to <dir>`); under a minute of compute and about 240 MB. The wrapper limits how many sprint
Python processes run at once, so a command may wait for a slot before it starts.

**Outputs** are in `experiments/results/a07-observability/`:
- `analysis.json`, `facts.json`, `label_delay.json`, `drift_checks.json`, `rerun_check.json`, the two figures;
- `same_world_check.json`, `same_world_check_replication.json`, `same_world_summary.json`, `coverage_check.json`,
  `type_mix_check.json`;
- `alert_level_check.json`, `sidedness_check.json` (the corrections);
- `tables/`: every per-window, per-day and per-fraud row, exact.

**Provenance.** There are 13 records in `experiments/registry/a07-observability/`:
- eight point at commit ac2ae43, from which the main analysis was run. Their notes were written then: the
  `reference_alert_rate_bias` record still speaks of shared accounts (refuted since) and the false-alarm record says
  12 signals (there are 13);
- five point at commit 9e977c8, which holds the finished scripts: `threshold_tuning_winners_curse` (first batch),
  `threshold_tuning_winners_curse_replication`, `recall_optimism_on_tuning_split` (OBS-15),
  `monitor_coverage_added_inputs` and `type_mix_chi2_single_signal`. These record saved result files. The coverage
  check, the type-mix check and the retrain summary were rerun with the scripts as committed; the two retrain batches
  themselves ran earlier (see below).

The two checks written for the corrections (`alert_level_check.py`, `sidedness_check.py`) recompute from the saved
tables and result files and have no registry record; each names its inputs in its docstring. `sidedness_check.py`
asserts that its one-sided values equal those in `same_world_summary.json` and `analysis.json` before it adds the
two-sided ones.

The worlds were generated by the same code before ac2ae43, and the rerun check shows the committed code reproduces
them exactly. The first retrain batch ran before its script was committed (b21b3d0); the script has since gained
the replication and summary modes (the per-world loop is unchanged apart from holding two worlds in memory instead
of four). Rerun for this version with the script as committed, the first batch gives identical per-world
thresholds and counts (the `models` block of `same_world_check.json`, compared field by field; 60 seconds). The
replication batch was not rerun: its file was written by the same loop, before the summary and record modes were
finished.

## 10. Independent verification

An independent verifier reviewed the first complete version of this study (branch `sprint/a07-observability-r2` at
0fca1e3; the verdict is in `experiments/results/orchestrator/agent_reports/a07-observability.verdict.json`). It
reproduced the main results from the committed tables and code, refuted no headline finding, and recommended
**merge with fixes**. The fixes were wording in this document, plus two small follow-ups. At that commit the full
suite gave 174 passed and 14 xfailed, ruff was clean, every changed file was one this study owned, and each of the
seven regression tests failed when only its own fix was reverted.

**What it measured itself** (quoted above as "independent verification"):
- OBS-01: with the reference built from validation, 45 contiguous 1,000-row windows of the shipped test split, sorted
  by step, all alert on the code as found (median `hourOfDay` PSI 2.56; such a window spans about 16 hours). After
  the fix, 1 of 45 does.
- OBS-02: the alert-rate SE is understated by √(1 + n/N). At n = N = 45k, |z| > 3 is |z| > 2.12 of the correct
  statistic, 3.4% two-sided.
- OBS-04: on the shipped bundle the reference carries 22 of 28 inputs (13 as found). The nine added are the five type
  one-hots, `origEmptiedOut`, `destIsMerchant`, `destIsNew` and `orig_prior_txns_24h`.
- OBS-04b: a 5,000-row test-split window built like served traffic (history features zero, `destIsNew` = 1) alerts
  as found (`dest_prior_txns_24h` PSI 3.66) and after the fix (plus `destIsNew` PSI 6.03).
- OBS-15: the exact conditional binomial tests give one-sided p = 0.0014 and 0.0047, two-sided 0.0028 and 0.0084. A
  simpler binomial approximation of the false recall-drop alarm gives 27%, 51% and 82% after 7, 14 and 30 days (this
  study: 23%, 48%, 84%).
- Reruns: `analyse.py` and `type_mix_check.py`, run from the packed tables, give JSON identical to the committed
  files; `coverage_check.py` does too, apart from its runtime and memory fields.

| Finding | Verdict | Basis | Correction made |
|---|---|---|---|
| OBS-01 | confirmed | 45 of 45 shipped-split windows alert as found, 1 of 45 after the fix; `analysis.json` reproduced | Summary point 3 and section 6 describe the as-found monitor per window size |
| OBS-02 | confirmed | formula checked; false-alarm rates reproduced | none |
| OBS-04 | confirmed | 22 of 28 inputs against 13; `coverage_check.py` reproduced | none |
| OBS-04b | confirmed | the served-traffic window checked directly | none |
| OBS-09, OBS-11, OBS-12 | confirmed | each regression test fails when only its own fix is reverted | OBS-11: the "nan" in the drift report is now a dash, with a test; OBS-12: `api.py` left to the orchestrator (8.8) |
| OBS-05 | partially confirmed | every number reproduced from the packed tables; worlds not regenerated; 6 scenario worlds and adaptations of this study's design | power also counted by world (6 of 6, Clopper-Pearson [0.54, 1]); its strength lowered to directionally suggestive |
| OBS-06 | partially confirmed | 0 of 174 at 10k and 0.02 [0, 0.04] at 45k reproduced; one decoy ratio tested | "the only defence is labels" restated; strength lowered to directionally suggestive, counted by world |
| OBS-08 | partially confirmed | traced to `label_delay.json` (131 and 155 times cheaper); `label_delay.py` not rerun | none needed |
| OBS-15 | partially confirmed | p-values recomputed (one-sided, as reported); approximation 27% / 51% / 82%; retrains not rerun | sides stated with two-sided values; the false-alarm figures labelled analytic wherever they appear |
| OBS-03 | not checked | numbers trace to `same_world_summary.json`; retrains not rerun; the retraction is consistent with that file | p-values marked one-sided, with two-sided values |
| OBS-07, OBS-10, OBS-13, OBS-14 | not checked | — | — |

Refuted: none. No finding the verifier checked was refuted, and the code review found each fix in `src` correct.

**Overstatements it found, and what changed:**
1. "The shipped monitor could not work at any window size." Now: useless on sub-day windows, miscalibrated and
   insensitive at 10k-45k rows, where it did flag the largest shifts (summary point 3, section 6).
2. "The only defence is labels of missed frauds." Now: no label-free signal tested here helps; labels of missed
   frauds are the remaining defence studied (summary point 2, OBS-06, section 6).
3. p-values without their side. Now every p-value is one-sided (lower tail) unless marked, and the recall and
   false-positive tests carry their two-sided values (summary point 4, OBS-03, OBS-15, sections 5.5, 6 and 7;
   `sidedness_check.py`).
4. Table 5.2 counted a warn as an alarm of the shipped monitor without saying so. Now stated, with the alert-level
   rates where they differ: only under the daytime profile at 10k and 45k (`alert_level_check.py`).
5. A degenerate [1, 1] interval from 6 worlds, labelled statistically convincing. Now the power is also counted by
   world (6 of 6, Clopper-Pearson [0.54, 1]) and its strength is lowered (summary point 1, sections 3 and 5.2,
   OBS-05). The same counting is applied to the decoys, to the null false alarms and to the daily check.
6. The 84% false recall-drop alarm without its qualifier. Now labelled an analytic calculation on pooled averages,
   next to the verifier's approximation (summary point 4, OBS-15, section 5.5).

**Not checked by the verifier.** No world was regenerated and none of the twelve retrains was rerun, so OBS-03,
OBS-05, OBS-06 and OBS-15 rest on the committed tables plus this study's own rerun checks (three worlds, and the
first retrain batch). `label_delay.py` was not rerun. OBS-07, OBS-10, OBS-13 and OBS-14 were not examined.

**Severity.** No severity changed. The verifier refuted nothing and reproduced every number it checked; its partial
confirmations concern the evidence base (6 scenario worlds, one decoy ratio, worlds and retrains not regenerated),
and the strength labels now carry that.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this study or its correction pass. No number was recomputed.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| OPERATIONS-08 | Section 4, OBS-12 | "`api.py` ... still reads `monitor.REFERENCE_PATH` ..., so `/monitor` does not get the fix" is dated to when this study was written, and the row adds that `api.py:391` has called `monitor.reference_path()` since `352204a` (26 December 2026). Recommendation 8.8 already said "Until then" and is unchanged | `src/fraud_detection/api.py:391` (`ref_path = monitor.reference_path()`); commit `352204a` ("api: /monitor reads the reference from monitor.reference_path() (A07 to-do, OBS-12)") |
| ADVERSARIAL-06 | Section 4, OBS-14 | "their origin's 24-hour count was never non-zero in training" became "is at most 1 in training, so a third piece within a day exceeds the envelope's upper bound of 1.05"; "adversarial.py copies stale history columns, so this effect is invisible there" is dated to this study's commit, and the row adds that `split_transaction` has updated the origin's history piece by piece since the red team's rewrite (`879b5e7`) | `ood.fit_envelope` (training range widened by 5% of its span); the envelope stored in `models/best.joblib` for `orig_prior_txns_24h`, (-0.05, 1.05), read from the file: a training maximum of 1; `docs/adaptive_red_team_report.md` RT-07 and section 4.4 (`orig_prior_txns_24h` <= 1.05); `split_transaction` at this study's commit `162b3d7` (unchanged since `ac28766`: each piece is a copy of the parent row, history columns included) and its docstring since `879b5e7` |
