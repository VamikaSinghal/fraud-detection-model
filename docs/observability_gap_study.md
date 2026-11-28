# Observability gap study (sprint A07): can label-free monitoring see adaptive fraud?

_Data: synthetic PaySim-shaped transactions only. 43 fresh "worlds" of 300,000 rows (31 days, 0.13% fraud) drawn
with `fraud_detection.synth` and seeds the pipeline never used, plus the shipped validation and test splits. Model:
the shipped `models/best.joblib` (HistGradientBoosting) with its isotonic calibrator, review band, OOD detector and
the 5-member ensemble. Nothing here is real data or a benchmark. Every number has a command in section 9._

## 1. Summary: what matters most

1. **"Adaptive fraud evades label-free monitoring" (reports/replay.md) is false for an adversary who ignores the
   monitor, once windows are big enough. It is true for an adversary who plays to the monitor.**
   - **Calibrated battery.** I calibrated thirteen label-free signals on 24 null worlds (one family-wise threshold, 1%
     false alarms per window). False alarms on 18 held-out worlds never used for calibration:
     - 1.0% [0.6, 1.4] at 1,000 rows;
     - 0 of 522 windows at 10,000 rows;
     - 1.0% [0, 2.6] at 45,000 rows.
   - **What it caught.** Each of the three adaptations, applied to every fraud, alarmed in 102 of 102 windows of
     45,000 rows (6 worlds): amounts capped at 1-10k, partial drain plus consistent destination, and splitting into
     2-5 pieces.
   - **Daily checking.** A check of the last 10,000 rows flagged a sudden adaptation on day 15 within 0 to 3 days in
     6 of 6 worlds. It raised no false alarm in 18 null worlds over the month.
   - **Which signals see it.** Counts of the model's own decisions do the work: auto-blocks (97% of blocks are
     frauds), the mean calibrated probability, and alerts. Input distributions do not move, as replay.md said.
   - **Why the replay saw nothing.** It used daily windows of the test split, about 1,450 rows. At 1,000 rows every
     adaptation scenario alarms at most 1% of the time, which is the false-alarm rate. Counting alerts needs roughly
     n ≈ (c + 0.84)² · R0 / (π · precision · ΔR²) rows. That is about 50,000 rows at this model's alert precision of
     0.54, and about eleven times that if precision were 0.05 (analytic; not measured).
   - Strength: *statistically convincing* on this synthetic data.
2. **A monitor-aware adversary defeats every label-free signal tested.**
   - **The tactic.** It adapts all frauds and adds 0.75 sacrificial "old-style" frauds per real fraud. The model
     catches the decoys, so the alert and block counts stay where they were.
   - **The result.** The battery alarms on 0 of 174 windows at 10k rows and 2 of 102 at 45k, no better than chance.
     Meanwhile about 75% of the real frauds evade.
   - **The only defence is labels of missed frauds.** At this world's 12.6 frauds a day and a 1-day label delay,
     random audits must cover at least 11% of allowed traffic to detect a recall drop from 0.9 to 0.6 within 14 days
     (80% power, α = 1%). Within 30 days needs 5%, and within 7 days is not reachable at audit rates up to 20%.
   - **Targeted audits** of near-threshold cases are 120 to 170 times cheaper when the attack lands near the threshold
     (`combined`: 0.03-0.19% against 5-11%). Against attacks that push frauds far below the threshold
     (`small_amounts`, `split`) they need 3-6%, close to random audits.
   - Strength: *statistically convincing* for the label-free part. The audit numbers come from a model (section 5.6).
3. **The shipped monitor (`monitor.py`) could not work at any window size.** Two bugs are fixed here.
   - **As found at 1,000 rows:** it alerted on 100% of null windows, because `hourOfDay` in a window covering a few
     hours was compared with a whole-day profile (median PSI 10.5).
   - **As found at 10k and 45k rows:** false alerts were 1.7% and 4.2%, and 7.1% on the calibration worlds. The
     alert-rate z ignored the reference's own sampling error, and the reference is biased low (point 4).
   - **After the fixes:** false alerts fall to 1.0%, 0% and 0%. But at 45k rows the monitor catches the strongest
     evasion in only 21% of windows and `combined` in 2%. It never catches 20% inflation or a new merchant cluster
     carrying 10% of legitimate traffic (0 of 102). Its 0.10/0.25 PSI lines sit far above what these shifts produce.
   - **Blind spots:** 15 of the 28 model inputs are never monitored, including the transaction-type mix.
4. **The monitoring reference is biased low, because the threshold was tuned on it (new).**
   - **The gap:** the reference is the validation split, whose alert rate is 0.204% against 0.231% on fresh traffic
     (+13%). Its false-positive rate is 0.080% (36 of 44,941) against 0.110% [0.108, 0.112] over 12.2M fresh rows.
   - **The cause, tested:** I retrained the shipped recipe on four fresh worlds and tuned each threshold on that
     world's validation split. Validation then showed 27% fewer false positives than the same model on fresh traffic
     (92 against 126.8 expected, p = 0.0007). Each model's own *test* split matched fresh traffic (127 against 126.8).
     It is a winner's curse of threshold tuning, of the same size (×0.73) as the shipped model's validation deficit.
   - **Consequence:** alert-rate tests lean towards "more alerts" on new traffic and lose sensitivity to drops.
   - **Retraction:** I first read the gap as a same-world advantage of held-out rows (pooling validation and test,
     p = 0.008). The retrain check refutes that. The shipped test split's 39 false positives against 49 expected
     (p = 0.08) are chance, as the a03 audit concluded.
   - Strength: *statistically convincing*.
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
   - daily recall is undefined, not 0, on days without frauds;
   - the monitoring reference path is resolved at call time (AUD-39 remainder).

What did not change: AUD-12 stands. Its replay false alarms are confirmed. Its label detector could not fire: at the
replay's 1.87 frauds a day, even complete labels need 11 labelled days after the change.

## 2. Every monitoring signal, its threshold and where the threshold came from

| Signal | Where | Statistic | Threshold | Origin of the threshold | Calibrated? |
|---|---|---|---|---|---|
| Score PSI | `monitor.py:25-26`, `check_features` | PSI of the raw score over 10 fixed bins (0, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1) | warn > 0.10, alert > 0.25 | Industry rule of thumb, added in commit 9e54d43 with no justification; A17-08 notes it has no statistical basis | No |
| Alert-rate z | `monitor.py` `alert_rate_z` (was inline) | Window alert rate (raw score ≥ 0.6053) against the reference's | alert if \|z\| > 3 | 3-sigma convention (9e54d43). Was a one-sample z (fixed: two-sample) | No |
| Feature PSI | `monitor.py:75-88` (reference), `95-133` (check) | PSI over validation deciles, 13 of 28 inputs | warn > 0.10, alert > 0.25 | Same rule of thumb | No |
| (not monitored by design) | `drift.py:59-62` `EXPECTED_SHIFT` | step, dayOfMonth, 4 cumulative history columns | none | ADR 0009 | — |
| (not monitored, silently) | `monitor.py:83` `len(edges) < 3` | origEmptiedOut, destIsMerchant, destIsNew, 5 type one-hots, orig_prior_txns_24h | none | Side effect of decile binning (quantile edges collapse) | — |
| Verdict | `check_features` | Worst of the above | ok / warn / alert | — | — |
| `/monitor` window | `api.py:376` | Last N logged requests | 10 ≤ N ≤ 100,000 | — | — |
| Replay detectors | `replay.py:99-125` | Per-day score PSI, alert rate, mean score, ensemble std, OOD rate, review count | > 3 SD of the pre-shift days (SD floored at 5% of the mean) | `Z_DETECT = 3.0` (`replay.py:38`), commit 7165e74 | No (AUD-12) |
| Replay backlog | `replay.py:91-95` | Review backlog against a capacity of 1.5 × pre-shift mean reviews | backlog > 0 | `CAPACITY_FACTOR = 1.5` | No |
| Replay labels | `replay.py:117-124` | Recall since the shift, known L days later | ≥ 10 labelled frauds and recall < pre-shift − 0.2 | Hand-chosen | No |
| Drift report | `drift.py:45-51, 109` | PSI, early 70% vs last 15% of steps | "moderate" > 0.10 (plot lines 0.10 / 0.25) | Rule of thumb | No |
| OOD flag | `ood.py:42-43, 59-72` | Isolation-forest score ≥ its 99th percentile on validation, or outside the training range ± 5% | 1% of validation | `FLAG_RATE = 0.01`, `RANGE_MARGIN = 0.05` | On validation (in-sample for the reference) |
| Ensemble disagreement | `api.py:54` | SD of 5 bootstrap members | elevated ≥ 0.05, high ≥ 0.10 | Hand-chosen | No |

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

**Uncertainty.** Rates carry 95% percentile-bootstrap intervals that resample whole worlds (2,000 resamples). Windows
of one world are correlated, and the 45k windows overlap, so this matters. Scenario power uses 6 worlds: 576 windows
at 1k, 174 at 10k and 102 at 45k per scenario.

**Approximation checked.** Ensemble disagreement is computed only where the served score is at least 1e-3; other rows
get 0. Running the full ensemble on 6 × 12,000 sampled rows found 278 of 278 "elevated" rows (none missed).

**Reproducibility.** Four worlds were regenerated from the committed code (calibration 5001, held-out 7001, scenario
6002 with every scenario, and the decoy pass): identical tables, maximum relative difference 0.0
(`rerun_check.json`). The packed tables restore all 122 per-world files exactly (`pack.py --unpack`).

## 4. Findings

Severity: CRITICAL / HIGH / MEDIUM / LOW / INFO. Data: synthetic throughout.

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| OBS-01 | HIGH | The shipped monitor alerts on every window that spans less than a day: it compares `hourOfDay` with a whole-day reference. `/monitor`'s default window of 1,000 requests covers minutes to hours at any real volume. AUD-32 used random row samples, which span all hours, so it did not see this. | 1,000-row null windows: 2,304 of 2,304 (calibration) and 1,728 of 1,728 (held out) alert; median `hourOfDay` PSI 10.5, above 0.25 in 100%. 10k windows (about 1 day): median 0.0071. | `run_all.sh`, `analyse.py`; `monitor.py:check_features` | **fixed**: time-of-day features skipped when the window spans < 24 steps (`test_sub_day_window_is_not_compared_with_the_whole_day_hour_profile`). Residual: a 1-3 day window still has partial-day skew (a 36-hour window gives PSI ≈ 0.12, analytically). Proposal: a span-matched reference |
| OBS-02 | HIGH | The alert-rate z treated the reference rate as exact. Its SE was too small by √(1 + n/N), so false alarms grew with window size: 1.0% at 1k, 1.7% [0.8, 2.7] at 10k, 4.2% [1.6, 7.2] at 45k (7.1% [4.2, 10.3] on calibration worlds). Nominal is 0.27%. `/monitor` allows windows of 100,000 rows, larger than the 45,000-row reference. | Held-out null windows: z-only false-alarm rates as listed; two-sample z: 1.0%, 0.0%, 0.0%. | `analyse.py` (`shipped_alert_z_only`, `two_sample_alert_z`) | **fixed**: `monitor.alert_rate_z`, pooled two-sample (`test_alert_rate_z_*`) |
| OBS-03 | MEDIUM | The monitoring reference (validation) is biased low because the cost threshold was tuned on the same rows: a winner's curse on false positives. Alert rate 0.204% vs 0.231% on fresh traffic; validation false-positive rate 0.080% vs 0.110% [0.108, 0.112] on 12.2M fresh rows. | Retrain check, 4 fresh worlds: validation false positives 92 vs 126.8 expected at each model's fresh rate (×0.73, p = 0.0007); own test split 127 vs 126.8 (×1.00, p = 0.53). Shipped model: validation 36 vs 49.4 (×0.73, p = 0.03). 45k null windows average 102.5-104.9 alerts vs 92.0 expected from the reference. My first reading (a same-world advantage) is retracted. | `same_world_check.py`; `analyse.py` → `analysis.json:reference_bias` | open: proposal 8.2 |
| OBS-04 | HIGH | Even after the fixes, the shipped monitor misses legitimate drift and adaptation that a calibrated battery sees: its fixed PSI lines are an order of magnitude too high for 45k windows. 15 of 28 inputs are not monitored at all; the transaction-type mix is invisible. | 45k windows, after both fixes: 20% inflation 0 of 102, new merchants 0 of 102, `small_amounts` 21%, `combined` 2%, `split` 2%. Battery: 102 of 102 for each. Unmonitored inputs: `worlds/reference.json`. | `analyse.py` | open: proposals 8.1, 8.3 |
| OBS-05 | HIGH | replay.md's conclusion that adapted frauds leave the score distribution unmoved, so only labels reveal them, is false for monitor-unaware adaptation. The fraud-relevant part of the score distribution moves (blocks, calibrated mean, alerts) and is detectable from about 10k rows. Daily windows of about 1,450 rows are too small. | Battery power, 45k: small_amounts 1.00, combined 1.00, split 1.00 [1.00, 1.00]; 10k: 0.50 [0.44, 0.56], 0.24 [0.17, 0.30], 0.06 [0.03, 0.09]; 1k: ≤ 0.01. Daily trailing 10k: change on day 15 detected on days 15, 15, 17, 15, 16, 18 (6/6 worlds); null 0 of 18 worlds | `analyse.py` | evidence (refines AUD-12) |
| OBS-06 | HIGH | A monitor-aware adversary who adds caught decoys is invisible to every label-free signal tested, at every window size. | adv_small_amounts_decoys: battery 0.01 (1k), 0 of 174 (10k), 0.02 [0, 0.04] (45k); every mean signed z within ±0.3; window recall 0.56 counting decoys (real frauds about 0.25) | `run_worlds.py --extra`, `analyse.py` | open: inherent. Mitigation is labels (OBS-08) |
| OBS-07 | MEDIUM | A calendar-only change alarms, and the alarm pattern reads as evasion. The model uses step/dayOfMonth (AUD-07) and the isolation forest still sees step (AUD-04 residual). | calendar_next_month at 45k: battery alarms 40% [33, 47] of windows, 36 of 41 attributed "adversarial". Mean signed z: alerts −1.7, OOD +2.9, review +2.7, score PSI +2.7. Alerts per window 88.6 vs about 103 on the null. Score PSI alone has 0.99 power at a 1% per-signal false-alarm rate | `analyse.py`, `facts.py` | open: fix AUD-07 (drop absolute time from the model and the isolation forest) |
| OBS-08 | MEDIUM | Label-based detection is slow at this volume, and audit placement decides whether it works. | Random audit at L = 1 day: 11.1% of allowed traffic for 14 days, 5.0% for 30; 7 days not reachable at ≤ 20%. Targeted by score: combined 0.19% / 0.09% / 0.03% (7 / 14 / 30 days); small_amounts 6.2% / 4.2% / 3.5%. At r = 1% the targeted audit catches 79.6% of clean misses but 10.6% after small_amounts | `label_delay.py` | proposal 8.4 |
| OBS-09 | LOW | `drift.psi` reported PSI 0.0 for 9 binary or near-constant features whatever happened to them. | Before the fix: the type one-hots, origEmptiedOut, destIsMerchant, destIsNew, orig_prior_txns_24h all 0.0. After: destIsNew is the top drift in the temporal split (0.022; 57.5% → 50.2% new destinations; derived from a cumulative count, so it drifts by construction). No feature crosses 0.10, so drift.md's verdict holds | `drift_checks.py` | **fixed** (`test_psi_measures_binary_and_near_constant_features`) |
| OBS-10 | LOW | drift.md's largest "drift" (`hourOfDay`, 0.0148) is an artifact of the split boundary. The last 15% starts at step 633, mid-day (5,938 rows that day against 9,693 on a full day). | Day-aligned boundaries give 0.0003 | `drift_checks.py` | open: proposal, day-aligned temporal split |
| OBS-11 | LOW | `drift.daily_monitoring` showed recall 0.00 on a day without frauds and precision 0.00 on a day without alerts, which reads as a collapse. | Unit test | test file | **fixed** (NaN) |
| OBS-12 | LOW | AUD-39 remainder: `monitor.REFERENCE_PATH` is bound at import, so a workspace that moves `config.MODELS_DIR` read the repository's reference. | — | test file | **fixed** in `monitor.main` and `replay.main` (`monitor.reference_path()`); `api.py` (not owned here) still reads `monitor.REFERENCE_PATH` |
| OBS-13 | INFO | AUD-12's label half, quantified: at the replay's test-split volume (58 frauds / 31 days = 1.87 a day), even complete labels need 11 labelled post-change days for 80% power. With random audits ≤ 20%, detection within 30 days is impossible at any delay. | `label_delay.json` (replay volume) | `label_delay.py` | confirms AUD-12 |
| OBS-14 | INFO | Seen in passing: with history-exact splitting, 61% of split pieces are flagged OOD (their origin's 24-hour count was never non-zero in training) and 67% go to review. adversarial.py copies stale history columns, so this effect is invisible there. | `facts.json:fraud_decisions_by_scenario` | `facts.py` | not studied further (relevant to the red-team work) |

## 5. Experiments with uncertainty

### 5.1 False alarms with no change (held-out fresh worlds)

| Window | Shipped, as found | Shipped, after both fixes | Alert z alone, as found | Two-sample z alone | Calibrated battery | Windows (worlds) |
|---|---|---|---|---|---|---|
| 1,000 | **1.000** | 0.010 | 0.010 | 0.010 | 0.010 [0.006, 0.014] | 1,728 (18) |
| 10,000 | 0.017 [0.008, 0.027] | 0.000 | 0.017 | 0.000 | 0.000 [0, 0] | 522 (18) |
| 45,000 | 0.042 [0.016, 0.072] | 0.000 | 0.042 | 0.000 | 0.010 [0, 0.026] | 306 (18) |

On the calibration worlds the shipped rates were 1.000, 0.023 and 0.071. On windows of the shipped test split (same
world as training; 100, 30 and 1 windows) the shipped monitor alerted at 1k (100%) and nowhere at 10k or 45k. The
1k figure of 1.0% for the z-test alone is discreteness: 7 or more alerts in 1,000 rows.

*Statistically convincing.* At 1k the shipped monitor is useless. At 10k and 45k its alarms are more often false than
nominal. With the fixes or the battery, false alarms are at or below 1%.

### 5.2 Detection power by scenario and window size (6 worlds)

Each cell gives the battery / shipped as found / shipped after the fixes, as the share of windows that alarm.
"Recall" is the hindsight recall at the raw threshold over 45k windows.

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

Battery 95% intervals (world bootstrap):

| Scenario | 10k | 45k |
|---|---|---|
| small_amounts | [0.44, 0.56] | [1, 1] |
| combined | [0.17, 0.30] | [1, 1] |
| split | [0.03, 0.09] | — |
| fraud ×2 | [0.11, 0.15] | [0.93, 1.00] |
| calendar | — | [0.33, 0.47] |
| slow drift | — | [0.53, 0.68] |

The change-point scenario alarms in 0.54 of 45k windows, which is about every post-change window.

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

Pooling validation and test (75 / 89,883 = 0.083%, Poisson p = 0.008 against the fresh rate) first suggested that
held-out rows of the training world are easier, for example through shared accounts. A retrain check refutes that
(`same_world_check.py`, fresh worlds 8001-8004). For each world I trained the shipped recipe on its training split,
tuned the cost threshold on its validation split as `evaluate` does, and counted false positives at that threshold:

| World | Threshold | Validation FP (ratio to fresh) | Test FP (ratio to fresh) | Fresh-world FPR |
|---|---|---|---|---|
| 8001 | 0.942 | 26 (0.97) | 38 (1.41) | 0.060% |
| 8002 | 0.393 | 25 (0.70) | 33 (0.92) | 0.080% |
| 8003 | 0.936 | 17 (0.65) | 20 (0.77) | 0.058% |
| 8004 | 0.788 | 24 (0.63) | 36 (0.95) | 0.084% |
| pooled | | 92 vs 126.8 expected: ×0.73, p = 0.0007 | 127 vs 126.8: ×1.00, p = 0.53 | |

The split the threshold is tuned on has about a quarter fewer false positives than new traffic. Held-out rows the
threshold never saw do not. The shipped model fits that pattern: validation 36 against 49.4 expected (×0.73,
p = 0.03), test 39 against 49.4 (p = 0.08, chance, as the a03 audit concluded). The reference's low alert rate
follows: the monitor's reference rows are the rows the threshold was fitted to. *Statistically convincing* for the
winner's curse (4 retrains). The thresholds also vary widely across retrains (0.39 to 0.94), a reminder that the cost
threshold is itself noisy.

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

Figure: `experiments/results/a07-observability/label_delay.png`.

**Caveats.**
- The recalls 0.9 and 0.6 are stylized. The world's clean recall at the threshold is 0.94.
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
| "Label latency, not monitoring statistics, is the real time-to-detect for an adaptive adversary" (replay.md) | invalidated for a monitor-unaware adversary; supported for a monitor-aware one | Daily label-free detection in 0-3 days vs ≥ 5-11% random audit rates for 14-30 days; decoys defeat label-free signals (OBS-06) |
| "Alert rate and mean score are available without labels, so they are the signals to watch" (drift.md) | partly survives | They do see fraud-only change at ≥ 10k rows. The calibrated mean and the block count are stronger, and thresholds must come from null windows |
| "Frozen reference + PSI checks + alert-rate z-test with an ok/warn/alert verdict" (README) as a working monitor | invalidated as shipped | 100% alerts at 1k; 1.7-7.1% false alerts at 10-45k; after the fixes, blind to inflation and new merchants at 45k (OBS-01, 02, 04) |
| "Population shift: monitor lag 0 days" (README) | survives | ×100 rescaling is trivially visible (`test_replay_detects_population_shift`) |
| "No feature crosses the 0.10 moderate-drift line" (drift.md) | survives, with caveats | True after measuring the 9 skipped features. The top line is a split artifact (OBS-10) |
| OOD flags about 1% of traffic | survives on fresh worlds (0.949%) | `analysis.json:reference_bias` |

## 7. Open uncertainties

- **Synthetic data.** Fraud here is easy to separate: alert precision 0.54, block precision 0.97. Real alert
  precision is usually far lower, which weakens every label-free fraud-count signal, by roughly a factor of ten in the
  window needed at precision 0.05. Real data also has seasonality and growth that would need their own null model.
  The detection windows found here (≥ 10k rows, about 1 day of this world) do not transfer as numbers.
- **Worlds are independent months with fresh accounts.** Production is the next month of the *same* accounts.
  Calendar effects (OBS-07) mimic part of "next month" but not accumulating history. The retrain check found no
  same-world advantage on held-out rows, but it used four worlds and one recipe.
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
- **The label model is stylized.** Labels for caught frauds share the audit delay. There are no chargebacks and no
  analyst errors. The h values for targeted audits at very small rates rest on few missed frauds.
- **The battery is a demonstration, not a product.**
  - Its OOD and review signals inherit AUD-04/AUD-07 (calendar alarms).
  - The KS on `hourOfDay` assumes windows of whole days.
  - The battery's thresholds are tied to this model and this reference: any retrain needs a new calibration.

## 8. Recommended next steps (proposals; none implemented beyond the five fixes)

1. **Replace the fixed PSI/z traffic lights with null-calibrated thresholds** per window size, with one family-wise
   level per window (the max-statistic in `analyse.py:Battery`). Add the count signals that carry the evidence: the
   auto-block count, the calibrated-probability sum (expected frauds), review and OOD counts. Monitor the categorical
   inputs (a type-mix chi-square) and compare `hourOfDay` only against a span-matched reference.
2. **Build the reference from traffic the threshold, calibrator and OOD cut-off were not tuned on.** Ideally use a
   post-deployment burn-in, and calibrate thresholds on resampled windows of it, not on the validation split (OBS-03).
3. **Set `/monitor`'s minimum window from power, not convenience.** On this data nothing fraud-related is visible
   below about 10,000 rows. The 10-row minimum gives noise, and the default 1,000 alarmed on every window before the
   fix.
4. **Plan labels as a budget.** Keep a small random audit of allowed traffic (attack-agnostic; about 5% for 30-day
   detection at 12.6 frauds a day, roughly proportionally less at higher volume). Add a targeted near-threshold audit
   (cheap against attacks that land near the threshold). Track the targeted audit's yield both ways: a *drop* in
   near-threshold misses can mean frauds moved far below.
5. **Fix AUD-07** (drop step/dayOfMonth from the model and the isolation forest). Next month's traffic then stops
   looking like an attack (OBS-07).
6. **Use a day-aligned temporal split** in `drift.py`. Treat destIsNew as cumulative-derived (EXPECTED_SHIFT) so the
   report does not lead with an expected shift (OBS-09/10).
7. **Never use the threshold-tuning split as a monitoring reference or as an estimate of the live alert rate.** Its
   false-positive count is biased low by about a quarter (OBS-03). The same holds for any quantity read off the split
   a cut-off was chosen on, including the OOD cut-off's 1%.
8. **For the orchestrator:** `api.py` should resolve the reference with `monitor.reference_path()` (OBS-12). The
   red-team work should note OBS-14 (history-exact splitting trips the OOD envelope).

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
$PY scripts/sprint/a07-observability/same_world_check.py   # 5.5 retrain check (4 worlds, about 4 minutes)
$PY -m pytest -q tests/test_sprint_observability.py    # the fixes and the study's machinery
```

**Outputs** are in `experiments/results/a07-observability/`:
- `analysis.json`, `facts.json`, `label_delay.json`, `drift_checks.json`, `rerun_check.json`, the two figures;
- `tables/`: every per-window, per-day and per-fraud row, exact.

**Provenance.** There are 9 records in `experiments/registry/a07-observability/`:
- eight point at commit ac2ae43, from which the analysis was run;
- `threshold_tuning_winners_curse` points at b21b3d0, which holds the retrain script.

The worlds were generated by the same code before ac2ae43, and the rerun check shows the committed code reproduces
them exactly. The retrain check ran just before its script was committed; the script is unchanged in b21b3d0.
