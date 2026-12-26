# Research novelty audit

_Sprint specialist A17, 2026-11-27, branch `sprint/a17-novelty`. All project numbers are on the synthetic
PaySim-shaped data (`fraud_detection.synth`) unless a row says otherwise; benchmark rows name their dataset and its
nature (only `ulb_creditcard` is real, and it is PCA-anonymized). Literature was checked with web search and page
fetches on the date above; every cited work is in `experiments/results/a17-novelty/verified_citations.json` with the
fields that were confirmed and the ones that were not._

**Corrected after independent verification (branch `sprint/a17-novelty-fix`, 15, 25 and 26 December 2026).** A
verifier re-ran the experiments at commit `8cbd19a`. Every number it re-ran reproduced (N1 on ULB seed 0 bit for
bit, N1b, N2 with the verifier's own code, N3 byte for byte), but the reading of A17-01 was stronger than the
evidence. Isotonic regression still improves Brier beyond the label-free correction in 8 of 8 runs, and it still
helps the pre-specified unweighted comparators B and B2, which an earlier version of this document did not report.
The pre-specified B2's raw probabilities also have a higher Brier than the benchmark model after isotonic regression
in 8 of 8 runs; that contrast was recorded but not reported either (found in the second correction pass). "C3 holds
largely by construction" therefore overstated the finding, and A17-01 is downgraded from MEDIUM to LOW. Section 11
lists what was confirmed, partly confirmed and not checked, and where each correction was made. Code references are
to commit `8cbd19a`. Where a cited file has changed on the sprint branch since, the current location is given as
well.

## 1. Summary

**Is there a genuine research contribution? Not in any single method.** I compared each of the project's eleven
trust topics with verified prior work, and found every technique it uses already established, most of it for five to
twenty years. The search ran to about 75 queries, and the verifier spot-checked the two closest preprints, which
exist as cited. Not finding a closer precedent does not prove novelty (section 8). The established techniques include
the attacks, adversarial training, calibration, the abstain band, conformal sets, the feedback loop, drift
monitoring, membership inference, the LLM faithfulness gate, the benchmark and the scorecard. Several components have
close and recent precedents:

- the analyst break-even and conformal-plus-abstention under a review budget: Singh et al. 2026 (preprint);
- the feedback-loop "targeted audit": Carcillo et al. 2018 and Revelas et al. 2025 (preprint);
- LLM narratives of SHAP explanations with hallucination checks: Explingo 2024, SHAPstories 2025 and Ichmoukhamedov
  et al. 2024;
- cost-aware tabular attacks: Kireev et al. 2023;
- hardening with unrealistic attacks: Dyrmishi et al. 2023;
- cross-domain fraud transfer: Lebichot et al. 2021;
- model cards generated from artifacts: Google's Model Card Toolkit.

What is unusual is the combination of three things:

- an integrated pipeline in which every trust question produces a number;
- an adversarial self-audit that runs a control experiment for each claim;
- a benchmark that re-tests the project's own conclusions on four data-generating processes and gives
  holds / contradicted / inconclusive verdicts.

That combination is a case study in claim validity. It is not a new method.

**New findings from this audit.** These are not in `docs/audit_findings.json`:

1. **A17-01 (LOW; narrowed after independent verification).** C3 says isotonic calibration improves Brier on all four
   datasets, including real data. Every benchmark model is trained with `class_weight="balanced"`, so its raw score
   approximates a reweighted posterior and is miscalibrated by construction. Part of C3's gain is the undoing of that
   weighting, which is a consequence of the training choice and not evidence about calibration across datasets. On
   the benchmark, C3's direction nevertheless survives every control except one configuration chosen after the fact:
   - A label-free prior-shift correction that uses only the training class counts recovers 87-100% of the isotonic
     log-loss gain on all four datasets (dataset means; 0.75 to 1.01 per run). In Brier, the metric C3 uses, it
     recovers nearly all of the gain on BAF and the Handbook simulator (share 1.00), but only about half on ULB
     (0.53) and `synthetic_paysim` (0.49).
   - Isotonic regression still improves Brier beyond the label-free correction in 8 of 8 dataset-seed runs (paired
     intervals exclude zero), so C3 holds on all four datasets against a label-free baseline. On the main pipeline
     the label-free probabilities also sit at about half the right level (mean 0.00064 against a prevalence of
     0.00129); the calibration study found the same on fresh data (CAL-07 in `docs/calibration_research.md`).
   - Isotonic regression also significantly improves Brier for the two pre-specified unweighted comparators, in 8 of
     8 runs each. B is the benchmark configuration without weights. B2 is B without early stopping, the comparator
     the script names for "does isotonic help a model that was not reweighted?". B2's training is deterministic, so
     its 8 runs are 4 distinct models, one per dataset, each significant. Examples: ULB B2 -0.000110 [-0.000228,
     -0.000006]; Handbook B -0.000143 [-0.000185, -0.000103]. An earlier version of this summary left these results
     out.
   - Isotonic regression stops improving Brier only for B3, an unweighted model with `l2_regularization=1.0` that
     was added after B and B2 had been seen on test. For B3 the change is undetectable on ULB (3 of 3 seeds) and
     Handbook, worse on `synthetic_paysim` seed 0 only (seeds 1 and 2 inconclusive), and better on BAF. On ULB,
     B3's raw Brier is lower than the benchmark model's after isotonic regression (0.000459 against 0.000516, mean
     of 3 seeds), but significantly so on seed 0 only.
   - The pre-specified B2 points the other way. Its raw Brier is higher than the benchmark model's after isotonic
     regression in 8 of 8 runs (ULB seed 0: +0.000449 [+0.000247, +0.000666]). Only B3, regularized after the fact,
     matches or beats the calibrated benchmark model (no detectable difference, or lower Brier), and only on ULB and
     `synthetic_paysim`. An earlier version of this document reported only B3's version of this contrast.
   - On the main pipeline, the served model's hyperparameters refitted without class weights, and not calibrated,
     show no detectable Brier difference from the served model after isotonic regression (0.000343 against
     0.000338, difference +0.000004 [-0.000114, +0.000122]). That is non-significance, not equivalence, and it is
     for Brier only. In log loss the calibrated model is ahead by about a fifth of the isotonic gain (+0.000532
     [-0.000211, +0.001434], not significant). The refit's PR-AUC is lower (0.852 against 0.889, not tested). One
     split, one seed, 58 frauds.

   See section 5.1.
2. **A17-02.** C5 says the cost-tuned threshold beats 0.5. Under class weighting, 0.5 on the raw score means flagging
   whenever the true probability exceeds about 1 / (1 + r), roughly the training prevalence (0.2% on ULB), so C5 tests
   against a weak baseline. The calibrated rule p >= 1/11 needs no threshold tuning (its isotonic calibrator is
   fitted on the labelled calibration partition). In none of the 8 runs is the tuned threshold significantly better
   than it. The means are 228 for the tuned threshold against 215 for the calibrated rule on ULB, and 23,219 against
   22,574 on BAF, where the calibrated rule is significantly cheaper. That is non-significance, not equivalence: the
   point estimates favour tuning on Handbook (+71 [-14, +149]), `synthetic_paysim` seed 0 (+23 [-8, +61]) and ULB
   seed 1 (+15 [-16, +57]). The textbook threshold applied to the raw score is unreliable for early-stopped
   boosting: on two `synthetic_paysim` seeds it flags nothing. See section 5.1.
3. **A17-03.** C6 says abstaining on the 5% least certain lowers the error rate. The rule nearly guarantees that
   outcome, because it abstains on the rows nearest the decision threshold, and those are the rows a calibrated
   score expects to be wrong most often. The calibrated probabilities alone, with no test labels, predict the
   observed sign in 8 of 8 dataset-seed runs, but a near-certain prediction adds little beyond the argument itself.
   The magnitude is predicted within 0.19-1.06 times the observed value. C6 restates calibration rather than adding a
   second piece of evidence. See section 5.1.
4. **A17-04.** "Contradicted on the real data" for seed stability (C7, README) is not supported. The verdict compares
   a three-seed point estimate (sd 0.0213) with 0.02 and gives no interval, although the function's docstring says
   verdicts come from intervals. The 95% interval is [0.011, 0.134], so the verdict is inconclusive. Deciding it at
   that sd would take about 480 seeds. A strict expected-failure test pins this. The verifier reproduced it with its
   own code. See section 5.2. (Orchestrator's note, 26 December: fixed in the merge of `sprint/orch-c7-fix`
   (`ceead1f`). C7 is now decided by the chi-square interval, and the regenerated `reports/benchmark_datasets.md`
   calls `ulb_creditcard` inconclusive and `synthetic_paysim` contradicted, its interval [0.027, 0.323] excluding
   0.02; the test is an ordinary test. The five seeds the statistics audit asks for (its P5) wait for a rerun of the
   benchmark, which has three.)
5. **A17-05.** At `8cbd19a` the privacy audit reported membership-inference AUC on 58 against 58 frauds. The metric
   the field now uses (true-positive rate at a low false-positive rate; Carlini et al. 2022) cannot be resolved below
   1.7% FPR on that sample. I re-scored the attack with all 273 training frauds against 117 held-out frauds:
   - the random forest identifies 20% of training frauds at a 5% false-positive rate (CI [10%, 32%]), against a
     chance rate of 5%, which confirms AUD-21 with the stronger metric;
   - for the served booster the rate is at chance (5.1%) under this weak attack. The booster's own early stopping
     (`validation_fraction=0.1`) held out about a tenth of the 273 "members" and never fitted on them (27, by the
     privacy study's reconstruction), which pulls its estimate toward chance. The later privacy study found that the
     booster does leak (section 5.3);
   - the estimate at the lowest false-positive rates swings from 0.158 to 0.033 depending on whether 59 more held-out
     frauds are included.

   Since then, `privacy.py` on the sprint branch has been changed to use every training fraud and to report
   intervals, and `docs/privacy_deep_audit.md` reports TPR at low FPR for a stronger attack. See section 5.3.

Two findings confirm earlier work:

- The README still states five claims that the audit invalidated (A17-07).
- The PSI literature accounts for AUD-32's false alarms (A17-08; the paper was read from its abstract and secondary
  citations).

One wording issue is also new: the conformal "guarantee" assumes exchangeability (A17-09).

**Strongest honest research narrative.** This is an empirical study of how trust claims fail in a realistic
fraud-ML pipeline. It covers a taxonomy, a protocol and failure rates. It does not propose a new detector. It is
workshop-level today and needs a frozen, pre-registered re-run on fresh or real data before it is more than that
(section 6).

## 2. Method

- **Read.** `README.md`, `SPEC.md`, `REPORT.md`, `docs/independent_audit.md`, `docs/dataset_provenance.md`,
  `reports/benchmark_datasets.md`, `reports/benchmark_transfer.md` and `docs/audit_findings.json`. From the code I
  read the benchmark runner, metrics, splits, features and report verdict logic (`src/fraud_detection/benchmark/`)
  and the privacy, calibration, training and tracking modules.
- **Literature.** I searched each of the eleven topics in the brief, plus the methods the modules use. 100 works are
  recorded; 99 were verified (title, authors, year, venue and URL against a proceedings, publisher, arXiv, DBLP or
  author page). One (Hand and Henley's reject-inference paper) could not be verified and is not cited. Preprints are
  labelled as such.
- **Re-analyses.** Each re-analysis tests a claim against a baseline the project did not run. Nothing is selected on
  test data, and nothing in `models/`, `reports/` or `benchmarks/` is written:
  - **N1.** C3, C5 and C6 on the benchmark's own frozen temporal test partitions, re-checked read-only against
    `benchmarks/frozen_splits.json`. The script reproduces the benchmark's recorded Brier and PR-AUC to within 5e-11,
    then adds the label-free correction, an unweighted model and the Bayes threshold.
  - **N1b.** The same for the served model on the main pipeline.
  - **N2.** The uncertainty of C7 from the committed `within.json`.
  - **N3.** Membership inference at low false-positive rates on the saved models.
- **Not done.** No dataset download, no run on PaySim itself (a simulator's output, not real data), no LLM call, no
  change to any module I do not own.

## 3. Findings

Severity is about the effect on what the project can claim. "New" means the finding is not in
`docs/audit_findings.json`. Every number is from a command in section 10, on the data named. The Status column gives
the independent verifier's verdict (section 11).

| ID | Severity | New | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|---|
| A17-01 | LOW (MEDIUM before verification) | yes | **Part of C3 ("isotonic calibration improves Brier", "robust everywhere") and of the audit's claim 18 is the undoing of class-weighted training.** A label-free correction recovers about half of C3's Brier gain on ULB and `synthetic_paysim` and nearly all of it on BAF and Handbook. Isotonic regression still adds a significant gain beyond the correction in every run, and it still helps the pre-specified unweighted comparators. C3's direction holds, but its size reflects the training choice as well as calibration or the datasets. | The benchmark trains with `class_weight="balanced"` (`benchmarks/configs/benchmark.toml:15`; served model `train.py:54`). Label-free share of the isotonic gain (Brier / log loss): ULB 0.53 / 0.97, BAF 1.00 / 0.99, Handbook 1.00 / 1.00, synthetic 0.49 / 0.87. Isotonic beyond the label-free correction, Brier: interval excludes zero in 8 of 8 runs. Isotonic minus raw, Brier, for the pre-specified unweighted comparators: B 8 of 8 runs, B2 8 of 8 runs, which are 4 distinct models because B2 is deterministic (ULB B2 -0.000110 [-0.000228, -0.000006]; Handbook B -0.000143 [-0.000185, -0.000103]). Post-hoc B3 (L2 = 1): no detectable change on ULB (0 of 3 seeds significant) or Handbook, worse on synthetic seed 0 only, better on BAF. On ULB, B3's raw Brier is below the benchmark's calibrated Brier (0.000459 against 0.000516), significantly on seed 0 only; the pre-specified B2's raw Brier is above it in 8 of 8 runs (ULB seed 0 +0.000449 [+0.000247, +0.000666]). Main pipeline (N1b): unweighted refit raw Brier 0.000343 against 0.000338 calibrated (+0.000004 [-0.000114, +0.000122]); in log loss the calibrated model leads by 0.21 of the isotonic gain (+0.000532 [-0.000211, +0.001434]). | N1, N1b (section 10) | open; **partially confirmed** (numbers reproduce; the interpretation is narrowed here) |
| A17-02 | LOW | yes | **C5 ("a cost-tuned threshold beats 0.5") tests against a weak baseline.** Under class weighting, 0.5 on the raw score flags whenever p > 1/(1+r), about the training prevalence (0.2% on ULB). The tuned thresholds (0.79-0.98) sit near the Bayes threshold on the reweighted scale (0.979 ULB, 0.987 synthetic). | Per-dataset and per-run costs in section 5.1. The calibrated rule p >= 1/11 is the deployed decision without its review band (`calibration.py:79-84`; lines 75-77 at `8cbd19a`). It costs 215 against 228 for the tuned threshold on ULB (mean of 3 seeds) and 22,574 against 23,219 on BAF. The tuned threshold is never significantly better (0 of 8 runs). The point estimates favour it on Handbook (+71 [-14, +149]), synthetic seed 0 (+23 [-8, +61]) and ULB seed 1 (+15 [-16, +57]). The Bayes threshold on the raw scale is unreliable: on `synthetic_paysim` seeds 1 and 2 the early-stopped model never scores that high, so it flags nothing (cost 710 against 137-145). | N1 | open; **confirmed** (wording narrowed: non-significance, not equivalence) |
| A17-03 | LOW | yes | **C6 ("abstaining on the 5% least certain lowers the error rate") is predictable without labels** from the calibrated probabilities. Its "holds" is the expected behaviour of a calibrated score near its decision threshold, not independent evidence. | The label-free prediction has the observed sign in 8 of 8 dataset-seed runs. That sign is nearly guaranteed by the ordering rule, because the rows nearest the threshold carry the largest expected error, so the agreement is weak evidence beyond the argument. The magnitude is 0.19 to 1.06 times the observed change (the calibrated probabilities underestimate test error under the temporal split). | N1 | open; **confirmed** |
| A17-04 | MEDIUM | yes | **"Contradicted: PR-AUC is not stable across seeds on the real data" is not supported.** C7 compares a 3-seed point sd with 0.02, with no interval, contrary to the verdict function's own docstring. | `report.py:126-129` (rule), `report.py:80-82` (docstring); ULB sd 0.0213, 95% CI [0.011, 0.134]; about 480 seeds needed at that sd; README.md:147-148. | N2; `tests/test_sprint_novelty.py::test_c7_verdict_reflects_seed_uncertainty` (strict xfail until `ceead1f`, an ordinary test since) | open (xfail pinned) until the merge of `sprint/orch-c7-fix` (`ceead1f`, 26 December), which fixed it: C7 is decided by the chi-square interval (`benchmark/report.py:150-154`), and the regenerated `reports/benchmark_datasets.md` gives ULB inconclusive and `synthetic_paysim` contradicted ([0.027, 0.323]); **confirmed** (reproduced with the verifier's own code) |
| A17-05 | LOW | yes | **The privacy audit's metric cannot see the regime the MI literature uses.** AUC on 58 against 58 frauds at `8cbd19a`; at most 1/58 = 1.7% FPR resolution. | Random forest TPR 0.20 [0.10, 0.32] at 5% FPR (chance 0.05). Booster TPR 0.051 at 5% FPR, AUC 0.583 [0.515, 0.647] with 117 non-members (borderline, see 5.3). About a tenth of the 273 "members" were held out by the booster's early stopping (`train.py:55-56`, `validation_fraction=0.1`) and never fitted on, which pulls the booster's estimate toward chance. `privacy.py:45-63` at `8cbd19a`; it has since changed to use every training fraud. | N3 | open; **confirmed** (early-stopping caveat added); partly addressed since by `docs/privacy_deep_audit.md` |
| A17-06 | INFO | yes | **No component of the project was found to be novel relative to the verified prior work.** The closest precedents are named in section 4, with several from 2024-2026. The candidate contribution is the integration plus the claim audit (section 6). | Section 4; `experiments/results/a17-novelty/verified_citations.json` (100 entries, 99 verified); about 75 searches | literature check | assessment; **partially confirmed** (the verifier found the two closest preprints exist as cited; the blanket claim is bounded by the search) |
| A17-07 | LOW | no | **The README still states claims the audit invalidated.** Not new; this adds exact locations. | README.md:34 "ten times further away" (AUD-13); README.md:54 "privacy-safe request log" (AUD-21) and "evasion-risk flag" (AUD-11); README.md:228 "doubles as an evasion detector" (AUD-11); README.md:232 "targeted-audit remedy" (AUD-17); REPORT.md:303 "a usable attack signal" (AUD-11). | read the lines | confirmed prior (AUD-11, 13, 17, 21); **confirmed** |
| A17-08 | LOW | no | **The PSI literature accounts for AUD-32's false alarms.** The PSI's null distribution depends on bin count and sample sizes, and the 0.10 / 0.25 traffic lights have no statistical basis (Yurdakul & Naranjo 2020, read from the abstract and secondary citations; the full text is paywalled). Fixed thresholds (`monitor.py:26`; line 25 at `8cbd19a`) therefore give window-size-dependent false-alarm rates, which is what AUD-32 measured (78.5% warnings on clean 100-row windows). | `monitor.py:26`, AUD-32 evidence | literature | confirmed prior (AUD-32); **partially confirmed** (the code and the open finding checked; the paper not read by the verifier) |
| A17-09 | LOW | yes | **"A per-class coverage guarantee" (README.md:48) holds only under exchangeability.** The guarantee holds for the random split the project evaluates on, but not necessarily for future traffic, which is how the model is deployed. Nothing in the benchmark tests conformal coverage on a temporal split. | Vovk 2012; `conformal.py` evaluated on the random split; no conformal code in `src/fraud_detection/benchmark/` or `drift.py` (searched during correction) | reading | open; wording; **not checked** by the verifier |

## 4. Prior work by topic: what is established, what the project replicates, what is new

Each topic has three parts: what is established (verified sources only), what this project replicates, and what, if
anything, is new. "New" means not found in the verified prior work. Absence after a handful of targeted searches is
not proof of novelty.

### 4.1 Feasibility-constrained and cost-aware attacks on tabular and fraud models

**Established.**

- Tree ensembles can be evaded optimally under expressive constraints with a mixed-integer program. In that study
  gradient-boosted trees were the least robust models (Kantchelian, Tygar & Joseph 2016).
- Imperceptibility has to be redefined for tabular features (Ballet et al. 2019).
- Attacks have been demonstrated on imbalanced fraud data, including a production fraud system (Cartella et al.
  2021).
- Dependencies between features can be enforced inside the attack (Chernikova & Oprea 2022; Simonetto et al. 2022),
  and there is now a benchmark of constrained attacks with a combined search attack (TabularBench, Simonetto,
  Ghamizi & Cordy 2024).
- In tabular domains the right budget is the adversary's cost, and the right objective may be the adversary's gain,
  not a norm ball (Kireev, Kulynych & Troncoso 2023).
- Lunghi et al. (2023) set out how real fraud systems differ from the usual adversarial-ML setting.
- A detector built on a model's uncertainty is not established until it survives attacks that target the detector
  itself (Carlini & Wagner 2017).

**This project.** It applies five fixed, hand-designed transformations to raw transactions and re-featurizes them,
so the features always match the edited row, though the edit itself need not be possible (as published,
`split_transaction` was invalid for every fraud and `consistent_dest` / `combined` for 81%;
docs/adaptive_red_team_report.md, RT-07 and section 4.1). It adds a greedy counterfactual search meant to keep the
ledger consistent, although none of its 53 published flips could exist: 41 set the recipient's booked balance, which
no sender can do, and 12 send nothing (RT-06). The fixed attacks are a stress test, not an optimized attack. They are
not adaptive to the ensemble or the OOD signals the project then uses as detectors; when this audit ran, only the
full-stack counterfactual search targeted the deployed decision (the sprint's `adaptive_attack.py`, merged after this
audit, also does; docs/adaptive_red_team_report.md).

**New.** Nothing. The ledger-consistency rules are a domain instance of known constraint frameworks, and the most
used capability, booking the recipient's balance, is unrealistic (AUD-15, known).

### 4.2 Adversarial training for tabular data

**Established.**

- Adversarial boosting (Kantchelian et al. 2016).
- Robust tree training as a saddle-point problem (Chen et al. 2019) and fast robust trees (GROOT, Vos & Verwer 2021).
- Cost-aware adversarial training (Kireev et al. 2023) and constraint-based defences (Simonetto et al. 2022).
- Whether hardening on unrealistic examples protects against realistic ones: Dyrmishi et al. (2023) found it did for
  botnet detection but not for malware.

**This project.** It hardens on the same five transformations it evaluates. The audit's leave-one-attack-out run cut
the recovery on `small_amounts` from 0.78 to 0.43 (AUD-14). That replicates the known gap between robustness to
known attacks and to held-out ones.

**New.** Nothing. The project could answer Dyrmishi et al.'s question for fraud, because it already has an
unrealistic capability set and the audit proposes a realistic one, but it had not when this audit ran. The sprint's
red team, merged after this audit, answers it in part, on one synthetic generator and 3-5 seeds
(docs/adaptive_red_team_report.md, section 4.1, RT-04, RT-05 and E4 in section 4.5): the published hardening, trained
on the partly invalid legacy attacks, still catches realistic `small_amounts` 0.690 of the time (champion 0.231) and
protects against the adaptive attacker only while the champion's review band is kept (-22.6 points per fraud, at 45%
more reviews; none once the band is refit, +3.2 points), but it makes a fresh-mule transfer 31 points more likely to
succeed (+3 to +38 over three retrain seeds); hardening on realistic plans halves full-amount evasions (24% vs 44%),
measured on the levers it was trained on.

### 4.3 Selective labels, delayed feedback and verification latency

**Established.**

- The selective-labels problem (Lakkaraju et al. 2017).
- In card fraud, investigator feedback and delayed labels behave differently and are best learned by separate
  classifiers whose outputs are then combined (Dal Pozzolo et al. 2015, 2018). The 2018 paper names verification
  latency as a defining condition of fraud detection; the term itself goes back to Marrs, Hickey & Black (2010).
- Streaming active learning for fraud has an exploration/exploitation trade-off, measured on 12 million real
  transactions (Carcillo et al. 2018).
- Investigating only the highest-scored cases can make learning inconsistent, while randomized selection is
  consistent (Revelas, Boldea & Werker 2025, preprint).
- Runaway feedback loops (Ensign et al. 2018) and performative prediction (Perdomo et al. 2020).
- The Fraud Detection Handbook's evaluation protocol includes a 7-day feedback delay (Le Borgne et al. 2022).

**This project.** Five labelling policies, including a "targeted audit" of the highest-scoring unflagged rows, in a
single-run simulation, and a replay with a 14-day label lag.

**New.** Nothing. The targeted audit samples just below the alert threshold, which is the kind of strategy Carcillo
et al. compared. Revelas et al. explain why some randomization is needed. The project's ranking of policies is not
established anyway (AUD-17, E13).

### 4.4 Conformal prediction and abstention

**Established.**

- The reject option and its error-reject trade-off (Chow 1970), and selective classification with risk guarantees
  (Geifman & El-Yaniv 2017).
- Label-conditional (Mondrian) validity of inductive conformal predictors (Vovk 2012), and set-valued classifiers
  with per-class error control (Sadinle, Lei & Wasserman 2019).
- Conformal p-values for outlier detection (Bates et al. 2023).
- Learning to defer, which models the human decision-maker (Madras, Pitassi & Zemel 2018; Mozannar & Sontag 2020).
- Cost-sensitive deferral to fraud analysts under workload limits (Alves et al. 2024), and a fraud deferral dataset
  with 50 synthetic analysts (FiFAR, Alves et al. 2023).
- A 2026 multi-domain benchmark of Mondrian conformal sets plus cost-controlled abstention under human review
  budgets, which also estimates break-even thresholds for deferral (Singh, Srikantha & Lakhanpal 2026, preprint).

**This project.** Class-conditional split conformal sets, an isotonic review band chosen under a budget, and a
break-even analyst accuracy of 85%.

**New.** Nothing.

- The break-even is an expected-cost identity under a symmetric analyst-error model. The deferral literature replaces
  that model with measured or learned human error.
- After the AUD-02 fix, conformal sets turn out costlier than the cost-tuned band. That is what to expect when a
  method controls coverage rather than cost.
- The README's "per-class coverage guarantee" holds under exchangeability (Vovk 2012). The random split satisfies
  that assumption; deployment on future traffic is not guaranteed to (A17-09).

### 4.5 Label-free shift detection

**Established.**

- Two-sample tests on classifier outputs detect shift best, and detection power grows with sample size (Rabanser,
  Günnemann & Lipton 2019).
- Label shift can be estimated with a black-box predictor (Lipton, Wang & Smola 2018), and accuracy under shift can be
  predicted from unlabelled data (Garg et al. 2022).
- The industry PSI thresholds of 0.10 and 0.25 have no statistical basis, and the PSI's null distribution depends on
  the number of bins and on both sample sizes (Yurdakul & Naranjo 2020; read from the abstract and secondary
  citations, as the full text is paywalled).

**This project.** Feature and score PSI and an alert-rate z-test against a frozen reference, and a replay that flags
a shift at 3 standard deviations.

**New.** Nothing. The PSI result predicts AUD-32: with fixed thresholds, small windows raise false alarms (the audit
measured warnings on 78.5% of clean 100-row windows). The fix, critical values that depend on sample size or
thresholds calibrated on null windows, is established and already in the audit's plan (A17-08). The monitor has been
changed on the sprint branch since this audit (`docs/observability_gap_study.md`), but its 0.10 / 0.25 thresholds
are still fixed (`monitor.py:26`).

### 4.6 Membership inference on tabular models

**Established.**

- Shadow-model attacks (Shokri et al. 2017), and loss-threshold attacks tied to overfitting (Yeom et al. 2018).
- Attacks should be judged by their true-positive rate at a low false-positive rate, where the LiRA attack is about
  10x stronger than earlier ones (Carlini et al. 2022).
- Vulnerability differs across subgroups, and naive estimates of that difference can be inflated (Kulynych et al.
  2022). Rare examples are memorized (Feldman 2019, arXiv; the STOC venue is unverified).

**This project.** The loss-threshold attack, reported per class. The random forest leaks training frauds (AUC 0.75,
95% CI [0.66, 0.83], audit E12). This describes `privacy.py` at `8cbd19a`. Since then the privacy study
(`docs/privacy_deep_audit.md`) has added intervals, LiRA and TPR at low false-positive rates.

**New.** Nothing. The per-class result is the subgroup-vulnerability finding applied to the fraud class, and the
metric `privacy.py` reported at `8cbd19a` is the one Carlini et al. argue against (A17-05).

### 4.7 Faithfulness of LLM-written explanations and hallucination detection

**Established.**

- Faithfulness: how to define and evaluate it (Jacovi & Goldberg 2020). Explanations can misstate the model's real
  reasons (Turpin et al. 2023).
- Hallucination is common in abstractive summaries, and entailment measures track faithfulness better than overlap
  metrics do (Maynez et al. 2020).
- Data-to-text evaluation checks the facts and numbers in generated text against the source records (Wiseman,
  Shieber & Rush 2017).
- LLM narratives of SHAP explanations already come with graders or automated metrics for accuracy and hallucination:
  Explingo (Zytek et al. 2024), SHAPstories (Martens et al. 2025), Ichmoukhamedov, Hinns & Martens (2024, preprint),
  and critic agents for faithfulness (He & Martens 2026, preprint).
- Anti-money-laundering narrative drafting with a validation agent against hallucination (Naik et al. 2025,
  preprint).
- Indirect prompt injection through the data an application reads (Greshake et al. 2023; Perez & Ribeiro 2022).
  Defences separate instructions from data (StruQ, Chen et al. 2025) or limit what untrusted input can influence
  (Beurer-Kellner et al. 2025, preprint).

**This project.** An allow-list of numeric facts plus `type` (restricted to five values since the LLM-01 fix) in
the prompt, structured output, a gate that checks words and numbers, a template fallback, a hand-written red-team
corpus and an injection corpus.

**New.** Nothing in method. The gate is a rule-based relative of the record-checking metrics above, and the
allow-list is the data-isolation pattern. The part that would be informative, a held-out evaluation on real model
output, is the part that is missing (AUD-24).

### 4.8 Fraud benchmark suites

**Established.**

- BAF: privacy-preserving suites with controlled biases and temporal dynamics (Jesus et al. 2022).
- FDB: a collection of fraud datasets with standard splits and AutoML baselines (Grover et al. 2022).
- The Handbook's simulator and protocol (Le Borgne et al. 2022), PaySim (Lopez-Rojas, Elmir & Axelsson 2016), and
  synthetic anti-money-laundering data with complete ground truth (Altman et al. 2023).
- Tabular distribution-shift benchmarks: TableShift (Gardner, Popovic & Schmidt 2023) and WhyShift (Liu et al. 2023).
  Fairness and shift conclusions also change across US states and years (Ding et al. 2021).

**This project.** Four datasets labelled by what they are, hashed frozen test sets, a guard on a shared feature
schema, and three-valued verdicts on eight of the project's own conclusions.

**New.** Modest. I found no fraud benchmark that reports whether each conclusion survives, dataset by dataset. That
is a reporting protocol, not a method. Its first use already shows the protocol needs controls. For three of the
eight conclusions, part of the evidence comes from construction or a weak baseline (section 5.1):
- part of C3's gain is the undoing of class weighting: about half on ULB and `synthetic_paysim`, nearly all on BAF
  and Handbook, although isotonic regression still adds a significant gain beyond it on every dataset;
- C5 is tested against a weak baseline;
- C6's sign is nearly guaranteed by its own rule.

One verdict, C7, ignores its own uncertainty (section 5.2; orchestrator's note, 26 December: fixed in the merge of
`sprint/orch-c7-fix`, `ceead1f`).

### 4.9 From synthetic to real data

**Established.**

- Card-fraud models transferred between countries on more than 200 million real transactions; most transfer methods
  depend heavily on how many target labels exist (Lebichot et al. 2021).
- The open problems of synthetic financial data are realism, how to measure similarity, and privacy (Assefa et al.
  2020).
- Synthetic-from-real generation (Jesus et al. 2022), and simulators as stand-ins (PaySim, the Handbook, AMLworld).

**This project.** Cross-dataset transfer through scale-free shared features. The finding is that little transfers
and that warm-start fine-tuning mostly hurts.

**New.** Nothing, and this design cannot test whether fraud models transfer from synthetic to real data. The shared
features keep almost no signal: common-feature PR-AUC on ULB is 0.004 against a prevalence of 0.0013.
`reports/benchmark_transfer.md` says so itself.

### 4.10 Model cards and trust scorecards

**Established.**

- Documentation: model cards (Mitchell et al. 2019), datasheets (Gebru et al. 2021), FactSheets (Arnold et al. 2019),
  and an internal audit framework (Raji et al. 2020).
- Model cards generated from ML metadata (Google's Model Card Toolkit).
- Multi-metric evaluation across trust dimensions: HELM (Liang et al. 2023) and DecodingTrust (Wang et al. 2023).

**This project.** A generated model card, datasheet and threat model with "not run" sections, and a nine-axis
scorecard.

**New.** Nothing in method. The "not run" convention is good practice.

### 4.11 Release gates and ML testing

**Established.**

- A production-readiness test rubric (Breck et al. 2017), hidden technical debt including feedback loops (Sculley et
  al. 2015), and a survey of ML testing (Zhang et al. 2019).
- Reuse of a test set and adaptive overfitting (Dwork et al. 2015). Variance in benchmark comparisons (Bouthillier et
  al. 2021).
- A taxonomy of leakage that includes train and test not being independent (Kapoor & Narayanan 2023). AUD-08's shared
  mule accounts are an instance of it. A reporting checklist for ML-based science (REFORMS, Kapoor et al. 2024).
- In banking, model risk management guidance: SR 11-7 (2011), superseded by SR 26-2 on 17 April 2026.

**This project.** A champion/challenger gate with stated tolerances and a paired-bootstrap "within noise" label,
lineage checks, and strict expected-failure tests for open scientific issues.

**New.** Nothing in method. Pinning open scientific issues as strict expected-failure tests is a good engineering
practice. I did not find it described in this literature, but I did not search for it thoroughly.

## 5. Experiments

All tables below are generated by `scripts/sprint/a17-novelty/summarize.py` into
`experiments/results/a17-novelty/summary.md` from the JSON outputs; the doc copies them. Seeds, fraud counts and
intervals are stated per table. Nothing was selected on test: thresholds and calibrators come from the benchmark's
validation and calibration partitions as in the benchmark itself; the label-free variants use only training class
counts.

### 5.1 N1: are C3, C5 and C6 findings, or consequences of training with class weights? (A17-01, A17-02, A17-03)

**Question.** The benchmark trains every model with `class_weight="balanced"` (`benchmarks/configs/benchmark.toml:15`).
A model fitted with class weights w1/w0 = n0/n1 estimates the reweighted posterior q = r p / (r p + 1 - p),
r = n0/n1, not p, so its raw score is miscalibrated by construction. The standard correction
p = q / (q + r (1 - q)) needs only the training class counts (Elkan 2001; Saerens et al. 2002; the same algebra as Dal
Pozzolo et al. 2015 for undersampling, the paper the ULB dataset asks users to cite). To the extent that C3's gain is
that correction, C3 is a statement about the training choice, not evidence that calibration is robust across
datasets.

**Design.** For each dataset: the benchmark's own temporal split and native features, the frozen test partition
(hash checked), the benchmark's own model configuration and seeds. Variants:

- A: the benchmark model; its raw score, isotonic calibration on the calibration partition (this is C3), and the
  label-free correction (A_corr).
- B: the same configuration with `class_weight=None`.
- B2: B without early stopping (200 rounds). The script's docstring names B2 as the comparator for "does isotonic
  help a model that was not reweighted?", so B and B2 are the pre-specified unweighted comparators.
- B3: B with `l2_regularization=1.0`, a diagnostic added after B and B2 had been seen on test (they rank poorly on
  ULB and `synthetic_paysim`). It is one untuned value, chosen after the fact; validation numbers are recorded.
- C5 thresholds on A: 0.5, the validation-tuned raw threshold (C5), the Bayes threshold on the reweighted raw scale,
  and the Bayes threshold 1/11 applied to the calibrated probability.
- C6: the observed risk change and its label-free prediction from the calibrated probabilities.

Paired bootstrap over test rows (1,000 resamples, the same resamples for every contrast). Seeds: 3 for
`ulb_creditcard` and `synthetic_paysim`, 1 for `baf_base` and `handbook_sim` (resource limits).

**C3 decomposition** (means over the seeds run; intervals are seed-0 paired bootstraps):

| Dataset | Nature | Test frauds | Seeds | Brier raw | label-free | isotonic (C3) | label-free share of isotonic gain (Brier / log loss) | isotonic beyond label-free, Brier [95% CI] | log loss [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | REAL (anonymized) | 75 | 3 | 0.001597 | 0.001022 | 0.000516 | 0.53 / 0.97 | -0.000509 [-0.000711, -0.000316] | +0.00013 [-0.00120, +0.00175] |
| `baf_base` | SYNTHETIC (from real) | 2878 | 1 | 0.107307 | 0.012909 | 0.012503 | 1.00 / 0.99 | -0.000407 [-0.000483, -0.000320] | -0.00249 [-0.00284, -0.00213] |
| `handbook_sim` | SYNTHETIC | 3073 | 1 | 0.039991 | 0.003158 | 0.003013 | 1.00 / 1.00 | -0.000146 [-0.000183, -0.000108] | -0.00020 [-0.00048, +0.00006] |
| `synthetic_paysim` | SYNTHETIC | 71 | 3 | 0.001376 | 0.000858 | 0.000322 | 0.49 / 0.87 | -0.000237 [-0.000304, -0.000170] | -0.00065 [-0.00101, -0.00030] |

**Unweighted comparators** (same configuration, `class_weight=None`; B3 adds `l2_regularization=1.0`). Intervals
are seed 0's. "(k of n)" counts the seeds whose interval excludes zero. "raw - A isotonic" compares an unweighted
model's raw probabilities with the benchmark model after isotonic regression; positive means the unweighted raw
model has the higher Brier. B2 is deterministic, so its seeds repeat one model and only the bootstrap resamples
differ. An earlier version of this table showed only B3. The B and B2 isotonic columns were added after independent
verification, and the B2 raw - A isotonic column in the second correction pass (the script records it next to B3's
version of the same contrast):

| Dataset | PR-AUC test A / B / B2 / B3 | PR-AUC validation A / B3 | B isotonic - raw [95% CI] | B2 isotonic - raw [95% CI] | B2 raw - A isotonic [95% CI] | Brier B3 raw | Brier B3 isotonic | B3 isotonic - raw [95% CI] | B3 raw - A isotonic [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | 0.768 / 0.369 / 0.344 / 0.771 | 0.646 / 0.633 | -0.000950 [-0.001188, -0.000709] (3 of 3) | -0.000110 [-0.000228, -0.000006] (3 of 3) | +0.000449 [+0.000247, +0.000666] (3 of 3) | 0.000459 | 0.000469 | +0.000024 [-0.000015, +0.000069] (0 of 3) | -0.000087 [-0.000174, -0.000006] (1 of 3) |
| `baf_base` | 0.185 / 0.153 / 0.148 / 0.178 | 0.173 / 0.165 | -0.000222 [-0.000286, -0.000163] (1 of 1) | -0.000302 [-0.000373, -0.000233] (1 of 1) | +0.000555 [+0.000449, +0.000649] (1 of 1) | 0.012639 | 0.012557 | -0.000082 [-0.000106, -0.000056] (1 of 1) | +0.000137 [+0.000072, +0.000195] (1 of 1) |
| `handbook_sim` | 0.762 / 0.677 / 0.591 / 0.718 | 0.739 / 0.715 | -0.000143 [-0.000185, -0.000103] (1 of 1) | -0.000183 [-0.000231, -0.000139] (1 of 1) | +0.001468 [+0.001357, +0.001594] (1 of 1) | 0.003698 | 0.003699 | +0.000001 [-0.000013, +0.000014] (0 of 1) | +0.000685 [+0.000602, +0.000766] (1 of 1) |
| `synthetic_paysim` | 0.844 / 0.203 / 0.016 / 0.922 | 0.870 / 0.919 | -0.002248 [-0.002544, -0.001943] (3 of 3) | -0.000578 [-0.000793, -0.000362] (3 of 3) | +0.001473 [+0.001190, +0.001762] (3 of 3) | 0.000214 | 0.000232 | +0.000052 [+0.000022, +0.000089] (1 of 3) | -0.000070 [-0.000149, +0.000006] (2 of 3) |

**Brier contrasts run by run** (paired 95% intervals; * marks an interval that excludes zero; negative means the
first-named variant has the lower Brier):

| Dataset | Seed | isotonic beyond label-free (A_iso - A_corr) [95% CI] | B isotonic - raw [95% CI] | B2 isotonic - raw [95% CI] | B2 raw - A isotonic [95% CI] | B3 isotonic - raw [95% CI] | B3 raw - A isotonic [95% CI] |
|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | 0 | -0.000509 [-0.000711, -0.000316] * | -0.000950 [-0.001188, -0.000709] * | -0.000110 [-0.000228, -0.000006] * | +0.000449 [+0.000247, +0.000666] * | +0.000024 [-0.000015, +0.000069] | -0.000087 [-0.000174, -0.000006] * |
| `ulb_creditcard` | 1 | -0.000448 [-0.000609, -0.000296] * | -0.001155 [-0.001457, -0.000868] * | -0.000110 [-0.000227, -0.000001] * | +0.000486 [+0.000277, +0.000710] * | +0.000016 [-0.000009, +0.000044] | -0.000057 [-0.000139, +0.000014] |
| `ulb_creditcard` | 2 | -0.000561 [-0.000775, -0.000365] * | -0.000745 [-0.000921, -0.000577] * | -0.000110 [-0.000228, -0.000005] * | +0.000467 [+0.000256, +0.000704] * | -0.000010 [-0.000069, +0.000038] | -0.000027 [-0.000097, +0.000052] |
| `baf_base` | 0 | -0.000407 [-0.000483, -0.000320] * | -0.000222 [-0.000286, -0.000163] * | -0.000302 [-0.000373, -0.000233] * | +0.000555 [+0.000449, +0.000649] * | -0.000082 [-0.000106, -0.000056] * | +0.000137 [+0.000072, +0.000195] * |
| `handbook_sim` | 0 | -0.000146 [-0.000183, -0.000108] * | -0.000143 [-0.000185, -0.000103] * | -0.000183 [-0.000231, -0.000139] * | +0.001468 [+0.001357, +0.001594] * | +0.000001 [-0.000013, +0.000014] | +0.000685 [+0.000602, +0.000766] * |
| `synthetic_paysim` | 0 | -0.000237 [-0.000304, -0.000170] * | -0.002248 [-0.002544, -0.001943] * | -0.000578 [-0.000793, -0.000362] * | +0.001473 [+0.001190, +0.001762] * | +0.000052 [+0.000022, +0.000089] * | -0.000070 [-0.000149, +0.000006] |
| `synthetic_paysim` | 1 | -0.000741 [-0.000968, -0.000516] * | -0.001334 [-0.001633, -0.001049] * | -0.000578 [-0.000793, -0.000369] * | +0.001461 [+0.001143, +0.001804] * | +0.000006 [-0.000022, +0.000038] | -0.000093 [-0.000187, -0.000008] * |
| `synthetic_paysim` | 2 | -0.000631 [-0.000868, -0.000418] * | -0.002011 [-0.002394, -0.001654] * | -0.000578 [-0.000785, -0.000371] * | +0.001341 [+0.001031, +0.001661] * | -0.000002 [-0.000039, +0.000031] | -0.000160 [-0.000272, -0.000058] * |
| runs excluding zero | | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 2 of 8 | 5 of 8 |

The first four contrasts exclude zero in every run, each in one direction: isotonic regression lowers Brier beyond
the label-free correction and for B and B2, and B2's raw Brier is above the calibrated benchmark model's. The last two
columns exclude zero in both directions. For B3 isotonic - raw, the change is better on BAF and worse on
`synthetic_paysim` seed 0. For B3 raw - A isotonic, B3's raw score is better on ULB seed 0 and `synthetic_paysim`
seeds 1-2, and the calibrated benchmark model is better on BAF and Handbook.

**C5: total test cost** (10 x FN + 1 x FP) of the benchmark model A under four thresholds (means over seeds;
intervals for totals, seed 0):

| Dataset | Bayes threshold, raw scale | tuned thresholds | cost at 0.5 | tuned (C5) | Bayes raw | calibrated p >= 1/11 | tuned - 0.5 [95% CI] | Bayes raw - tuned [95% CI] | calibrated - tuned [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| `ulb_creditcard` | 0.979 | 0.977, 0.790, 0.944 | 222 | 228 | 260 | 215 | +18 [-31, +77] | +0 [+0, +0] | -39 [-93, +4] |
| `baf_base` | 0.911 | 0.877 | 37426 | 23219 | 24868 | 22574 | -14207 [-14949, -13392] | +1649 [+1333, +1982] | -645 [-897, -398] |
| `handbook_sim` | 0.924 | 0.847 | 11772 | 8780 | 8889 | 8851 | -2992 [-3249, -2744] | +109 [-48, +306] | +71 [-14, +149] |
| `synthetic_paysim` | 0.987 | 0.963, 0.984, 0.982 | 144 | 134 | 512 | 125 | +10 [-32, +59] | -4 [-8, -1] | +23 [-8, +61] |

**C5 run by run:** the calibrated p >= 1/11 rule against the validation-tuned raw threshold (total cost; * marks an
interval that excludes zero):

| Dataset | Seed | tuned threshold | cost tuned | cost calibrated p >= 1/11 | calibrated - tuned [95% CI] |
|---|---|---|---|---|---|
| `ulb_creditcard` | 0 | 0.977 | 247 | 208 | -39 [-93, +4] |
| `ulb_creditcard` | 1 | 0.790 | 201 | 216 | +15 [-16, +57] |
| `ulb_creditcard` | 2 | 0.944 | 237 | 220 | -17 [-48, +5] |
| `baf_base` | 0 | 0.877 | 23219 | 22574 | -645 [-897, -398] * |
| `handbook_sim` | 0 | 0.847 | 8780 | 8851 | +71 [-14, +149] |
| `synthetic_paysim` | 0 | 0.963 | 121 | 144 | +23 [-8, +61] |
| `synthetic_paysim` | 1 | 0.984 | 137 | 104 | -33 [-76, -1] * |
| `synthetic_paysim` | 2 | 0.982 | 145 | 128 | -17 [-64, +18] |

**C6: selective risk** of the calibrated model at 100% and 95% coverage, observed on test against the label-free
prediction from the calibrated probabilities:

| Dataset | Seed | observed risk 100% -> 95% | observed change | predicted risk 100% -> 95% | predicted change | same sign |
|---|---|---|---|---|---|---|
| `ulb_creditcard` | 0 | 0.000808 -> 0.000370 | -0.000438 | 0.000595 -> 0.000129 | -0.000466 | yes |
| `ulb_creditcard` | 1 | 0.000632 -> 0.000462 | -0.000170 | 0.000358 -> 0.000325 | -0.000033 | yes |
| `ulb_creditcard` | 2 | 0.000544 -> 0.000296 | -0.000249 | 0.000303 -> 0.000221 | -0.000081 | yes |
| `baf_base` | 0 | 0.025647 -> 0.018053 | -0.007595 | 0.023966 -> 0.016649 | -0.007317 | yes |
| `handbook_sim` | 0 | 0.006410 -> 0.003751 | -0.002659 | 0.006075 -> 0.003419 | -0.002655 | yes |
| `synthetic_paysim` | 0 | 0.000299 -> 0.000123 | -0.000177 | 0.000250 -> 0.000163 | -0.000088 | yes |
| `synthetic_paysim` | 1 | 0.000383 -> 0.000315 | -0.000067 | 0.000224 -> 0.000199 | -0.000025 | yes |
| `synthetic_paysim` | 2 | 0.000782 -> 0.000770 | -0.000011 | 0.000550 -> 0.000541 | -0.000009 | yes |

**Reproduction check.** On every dataset and seed, the benchmark model A reproduces the benchmark's recorded Brier
(raw and calibrated) and PR-AUC to within 5e-11, and every test partition hash matches `benchmarks/frozen_splits.json`
(ULB `56e396613f17dc63`, BAF `2dc0e30d5c836369`, Handbook `defbf1aa348873dd`, synthetic `5e5b1fc5e9dedd19`).

**N1b, the same question on the main pipeline** (served model, synthetic random split, 45,000 test rows, 58 frauds,
2,000 paired bootstrap resamples):

| Variant | Brier | Log loss | Mean probability (prevalence 0.00129) |
|---|---|---|---|
| served model, raw | 0.000974 | 0.00434 | 0.00314 |
| served model, isotonic (the published claim) | 0.000338 | 0.00181 | 0.00132 |
| served model, label-free correction | 0.000485 | 0.00259 | 0.00064 |
| unweighted refit, raw | 0.000343 | 0.00234 | 0.00109 |
| unweighted refit, isotonic | 0.000374 | 0.00224 | 0.00131 |

| Contrast | Brier difference [95% CI] | Log-loss difference [95% CI] |
|---|---|---|
| isotonic - raw | -0.000636 [-0.000829, -0.000436] | -0.002533 [-0.003460, -0.001556] |
| label-free - raw | -0.000489 [-0.000751, -0.000228] | -0.001746 [-0.002924, -0.000490] |
| isotonic - label-free | -0.000147 [-0.000248, -0.000045] | -0.000787 [-0.001360, -0.000325] |
| unweighted: isotonic - raw | +0.000032 [-0.000004, +0.000067] | -0.000097 [-0.000469, +0.000249] |
| unweighted raw - served isotonic | +0.000004 [-0.000114, +0.000122] | +0.000532 [-0.000211, +0.001434] |

PR-AUC: served 0.8887, unweighted refit 0.8519 (one split, 58 frauds; the audit's PR-AUC interval is about +-0.07).

**Reading.**

- **Part of C3 is the undoing of class weighting. The rest is real recalibration, significant in every run.**
  - The label-free correction uses nothing but the training class counts. In log loss it recovers 87% to 100% of
    isotonic regression's gain on every dataset.
  - In Brier, the metric C3 uses, it recovers nearly all of the gain on the two datasets where the gain is large
    (BAF: 0.107 to 0.0129 against 0.0125; Handbook: 0.040 to 0.0032 against 0.0030). On ULB and `synthetic_paysim`
    it recovers about half (0.53 and 0.49).
  - The remainder, what isotonic regression adds beyond the label-free correction, is significant in 8 of 8
    dataset-seed runs (run-by-run table). C3 therefore survives a label-free baseline on all four datasets. What
    changes is how much of its size comes from the training choice. Boosted trees are not calibrated even without
    weights, so the remainder is the textbook expectation (Niculescu-Mizil & Caruana 2005).
  - Even where the label-free correction recovers most of the Brier gain, it gets the probability level wrong. On
    the main pipeline its mean probability is 0.00064 against a prevalence of 0.00129 (N1b table). The calibration
    study found the same on fresh data (CAL-07 in `docs/calibration_research.md`). There the corrected probabilities
    account for about half the frauds (expected over observed 0.504 [0.499, 0.509]), and the 1/11 rule on them costs
    31.0 [27.6, 34.4] more than on isotonic. Isotonic regression does more than undo the weighting.
  - **Strength: statistically convincing** that both parts are non-zero on these datasets and seeds: the label-free
    correction lowers Brier and isotonic regression lowers it further, with paired intervals that exclude zero in
    every run (the first part is `brier: A_corr - A_raw` in the result files; one seed on BAF and Handbook). The
    shares themselves are means of per-seed ratios and carry no interval; per seed, the Brier share runs from 0.48
    to 0.57 on ULB and from 0.43 to 0.54 on `synthetic_paysim` (`share_of_isotonic_gain_from_label_free_correction`
    in the result files).
- **Isotonic regression still helps the pre-specified unweighted models. It stops helping only for one
  configuration chosen after the fact (B3).** An earlier version of this heading read "Without class weights,
  isotonic calibration stops helping", which rested on B3 alone.
  - B and B2 are the pre-specified unweighted comparators. Isotonic regression significantly lowers their Brier in 8
    of 8 runs each (ULB B2 -0.000110 [-0.000228, -0.000006]; Handbook B -0.000143 [-0.000185, -0.000103]). B2 is
    deterministic, so for B2 that is 4 distinct models, one per dataset. That includes BAF and Handbook, where B's
    ranking does not collapse (PR-AUC 0.153 against 0.185 for the weighted model, and 0.677 against 0.762). An
    earlier version of this section did not report these results.
  - B3 is an unweighted model with `l2_regularization=1.0`, added after B and B2 had been seen on test. Isotonic
    regression makes no detectable change to its Brier on ULB (3 of 3 seeds) or Handbook. It makes it worse on
    `synthetic_paysim` seed 0 only (+0.000052 [+0.000022, +0.000089]; seeds 1 and 2 inconclusive) and improves it
    slightly on BAF (-0.000082).
  - Re-scored on B3 alone, C3 would hold on BAF and be inconclusive on ULB and Handbook. On `synthetic_paysim` it
    would be contradicted on seed 0 and inconclusive on seeds 1 and 2. Re-scored on the pre-specified B or B2, it
    would hold on all four datasets. The B3 re-scoring describes one configuration chosen after the fact. It is not
    a property of unweighted training.
  - On ULB, the only real dataset, B3's raw Brier is lower than the benchmark model's after isotonic regression
    (0.000459 against 0.000516, mean of 3 seeds), at similar ranking quality (test PR-AUC 0.771 against 0.768;
    validation 0.633 against 0.646). The difference is significant on seed 0 only (upper bound -0.000006). Seeds 1
    and 2 have intervals that include zero ([-0.000139, +0.000014] and [-0.000097, +0.000052]).
  - The pre-specified comparison points the other way. B2's raw Brier is higher than the benchmark model's after
    isotonic regression in 8 of 8 runs (ULB seed 0 +0.000449 [+0.000247, +0.000666]; run-by-run table). Only the
    post-hoc B3 matches or beats the calibrated benchmark model, and only on ULB and `synthetic_paysim`. An earlier
    version of this section reported only B3's version of this contrast.
  - On BAF and Handbook the weighted model ranks better (PR-AUC 0.185 against 0.178 and 0.762 against 0.718, on
    test and validation alike; one seed, difference not tested). The calibrated weighted model also has the lower
    Brier there (B3 raw minus A isotonic +0.000137 and +0.000685, both intervals exclude zero).
  - **Strength: directionally suggestive** for B3 itself on ULB (no isotonic gain on 3 of 3 seeds). **Highly
    uncertain** as a statement about unweighted training, because B3 was chosen after the fact and the
    pre-specified B and B2 point the other way.
- **The benchmark configuration depends on the weights for more than imbalance.**
  - Removing them collapses ranking: B reaches PR-AUC 0.37 and B2 0.34 on ULB, and B2 reaches 0.016 on
    `synthetic_paysim`.
  - A little L2 regularization restores it (B3). That is consistent with the weights stabilizing Newton steps whose
    hessians are tiny at 0.1-0.2% prevalence, with `l2_regularization=0`. This is a hypothesis that B3 supports, not a
    proven mechanism.
  - Either way, "drop the weights" is not a free alternative in this configuration.
- **C5 is tested against a weak baseline, and the tuned threshold is never significantly better than the
  calibrated 1/11 rule.** An earlier version said the tuned threshold "adds nothing over calibration". That
  read non-significance as equivalence.
  - The calibrated rule p >= 1/11 needs no threshold tuning, although the calibrator itself is fitted on the
    labelled calibration partition. The tuned raw threshold is significantly better in none of the 8 runs. The means
    are 228 (tuned) against 215 (calibrated) on ULB; 23,219 against 22,574 on BAF, where the calibrated rule is
    significantly cheaper; 8,780 against 8,851 on Handbook; and 134 against 125 on `synthetic_paysim`, where the
    calibrated rule is significantly cheaper on seed 1.
  - That is non-significance, not equivalence. The point estimates favour the tuned threshold in 3 of 8 runs:
    Handbook +71 [-14, +149], `synthetic_paysim` seed 0 +23 [-8, +61] and ULB seed 1 +15 [-16, +57] (C5
    run-by-run table).
  - The Bayes threshold applied directly to the raw reweighted scale is unreliable. Early-stopped boosting does not
    output the reweighted posterior, so on `synthetic_paysim` seeds 1 and 2 no score reaches the threshold and the
    rule flags nothing (cost 710).
  - **Strength: directionally suggestive** (few frauds on ULB and `synthetic_paysim`).
- **C6's sign is predictable without labels, and the rule nearly guarantees it.**
  - The ordering rule (`metrics.selective`) abstains on the rows nearest the decision threshold. Those are the rows
    a calibrated score expects to be wrong most often (on each side of the threshold, expected error falls with
    distance from it), so dropping them lowers the predicted error rate for all but contrived score distributions.
    The label-free prediction has the observed sign in 8 of 8 dataset-seed runs.
    That sign was close to certain in advance, so the agreement adds little evidence beyond the argument itself.
  - The magnitude ranges from 0.19 to 1.06 times the observed change. It is close on the large-sample datasets
    (BAF 0.96, Handbook 1.00). It underestimates the change in 5 of the 6 runs on ULB and `synthetic_paysim` (ULB
    seed 0, at 1.06, is the exception): the calibrated probabilities, fitted on an earlier partition, understate the
    test error rate in all 8 runs.
  - So C6 "holds" by design of the rule. Only its magnitude carries information, about calibration drift.
  - **Strength:** the sign argument is analytical (it follows from the rule and from calibration), and the 8 of 8
    agreement is a consistency check, not independent statistical evidence. An earlier version called the sign
    argument "statistically convincing". The magnitude comparison is descriptive.
- **On the served model (N1b), an uncalibrated unweighted refit shows no detectable Brier difference from the
  calibrated model.** The refit is the served configuration with `class_weight=None`, not a configuration chosen
  after the fact. In Brier it behaves like B3 on the benchmark, not like the pre-specified B and B2. (An earlier
  version of this heading read "the main pipeline shows the same pattern", which no longer described the benchmark
  results above, and a later one "reaches the calibrated model's Brier", which read non-significance as a match.)
  - Refitting the served hyperparameters without class weights gives raw probabilities whose Brier is not
    detectably different from the served model's after isotonic regression. The difference is +0.000004
    [-0.000114, +0.000122], an interval of about +-19% of the isotonic gain. That is non-significance, not
    equivalence.
  - In log loss the calibrated served model is ahead by +0.000532 [-0.000211, +0.001434], 0.21 of the isotonic
    log-loss gain (interval -0.08 to +0.57; `summary.md`). The difference is not significant, but the point estimate
    favours calibration.
  - Isotonic regression does not improve the unweighted refit (Brier +0.000032 [-0.000004, +0.000067]; log loss
    -0.000097 [-0.000469, +0.000249]).
  - The label-free correction recovers 77% of the Brier gain and 69% of the log-loss gain. Isotonic regression
    still improves on it significantly (Brier -0.000147 [-0.000248, -0.000045]). Its mean probability is half the
    prevalence (0.00064 against 0.00129). On fresh data the calibration study measured a similar Brier share, 79%
    (`docs/calibration_research.md`, "What matters most" item 6).
  - "Calibration genuinely helps" (audit claim 18) is measured on the class-weighted model the project chose. On
    this split an unweighted refit shows no detectable Brier difference without calibration, so the claim should
    not be read as a property of calibration in general. On the benchmark, by contrast, isotonic regression also
    improves the pre-specified unweighted models, so how much calibration adds depends on the training
    configuration; it is not zero in general. The refit is not the better system either. On fresh data the
    calibration study found that the 1/11 rule costs more on it (100.2 against 83-88), that it under-predicts by
    10%, and that it ranks worse in three of four replicates (`docs/calibration_research.md`, directionally
    suggestive there).
  - The unweighted refit's PR-AUC is lower (0.852 against 0.889). That matches the 0.852 that
    `reports/experiments.md` gives for training without weights, but I did not test the difference here. Whether the
    weighting buys ranking on this data is therefore open.
  - **Strength: directionally suggestive** (one split, one seed, 58 frauds; Brier only).

### 5.2 N2: the C7 verdict and its uncertainty (A17-04)

**Question.** C7 is decided by `src/fraud_detection/benchmark/report.py:126-129`: "holds" if the sample sd of test
PR-AUC over the three seeds is below 0.02, otherwise "contradicted". There is no interval, although the function's
docstring (`report.py:80-82`) says verdicts come from 95% intervals. Under a normal model the 95% interval for an sd
estimated from n = 3 values is [0.52 s, 6.28 s].

| Dataset | Nature | sd over 3 seeds | 95% CI for sd | published verdict | interval verdict | seeds needed at this sd | seed sd / test-sampling half-width |
|---|---|---|---|---|---|---|---|
| `synthetic_paysim` | SYNTHETIC | 0.0514 | [0.0268, 0.3233] | contradicted | contradicted | 3 | 0.84 |
| `handbook_sim` | SYNTHETIC | 0.0009 | [0.0005, 0.0055] | holds | holds | 3 | 0.06 |
| `ulb_creditcard` | REAL (anonymized) | 0.0213 | [0.0111, 0.1337] | contradicted | **inconclusive** | 480 | 0.23 |
| `baf_base` | SYNTHETIC (from real) | 0.0031 | [0.0016, 0.0197] | holds | holds | 3 | 0.24 |

Across all 16 dataset / split / feature-set combinations in `within.json`, the interval rule changes the verdict in
5 of them (`experiments/results/a17-novelty/seed_stability_uncertainty.json`):

- the ULB temporal native row, the one C7 reports for real data: contradicted to inconclusive;
- four rows C7 does not report, all to inconclusive:
  - `synthetic_paysim` random native (from contradicted);
  - `synthetic_paysim` temporal common (from holds);
  - `synthetic_paysim` random common (from holds);
  - `handbook_sim` temporal-grouped native (from holds).

**Reading.** Of the four rows C7 reports, only the real-data verdict changes: ULB's sd of 0.0213 has a 95% interval
of [0.011, 0.134], which contains 0.02, so the evidence cannot say whether PR-AUC is stable across seeds there; at
that sd about 480 seeds would be needed before an interval could exclude 0.02. `synthetic_paysim`'s "contradicted"
survives. A second point the table makes: on ULB the seed spread is a quarter of the test-set sampling half-width,
so for a single reported PR-AUC the 75-fraud test set, not the seed, is the dominant source of noise. The strict
expected-failure test `tests/test_sprint_novelty.py::test_c7_verdict_reflects_seed_uncertainty` pins the rule; it
starts passing (and so fails under strict mode) when the verdict uses an interval. **Strength: statistically
convincing** that the published real-data verdict is not supported by its evidence (this is a property of the rule,
not of new data).

Independent verification reproduced this with its own chi-square code. It got the same sd, intervals and verdicts on
all 16 rows (ULB temporal native: PR-AUC 0.7551, 0.7925, 0.7563; sd 0.0213; CI [0.0111, 0.1337]). It confirmed that
`report.py:126-129` uses the point sd while the docstring at lines 80-82 claims intervals. By its own approximate
calculation, roughly 430-480 seeds would be needed, consistent with the 480 above.

Orchestrator's note, 26 December: fixed in the merge of `sprint/orch-c7-fix` (`ceead1f`). `benchmark/report.py`
now decides C7 from this chi-square interval (`sd_interval`, lines 89-97; the verdict at lines 150-154), the test
above is an ordinary test, and the regenerated `reports/benchmark_datasets.md` gives the four verdicts of the column
"interval verdict": `ulb_creditcard` inconclusive, sd 0.0213 [0.0111, 0.1337]; `synthetic_paysim` contradicted,
0.0514 [0.0268, 0.3233], which excludes 0.02; `baf_base` and `handbook_sim` hold. The report also says that the
statistics audit asks for at least five seeds (its P5); `benchmark-v1` has three, so that part waits for a rerun of
the benchmark. The upper factor in the first paragraph read 6.29 until this note; the exact value is 6.2847, which
the report prints as 6.28.

### 5.3 N3: the privacy audit at low false-positive rates (A17-05)

**Question.** At `8cbd19a`, `privacy.py:45-63` reported the loss-threshold attack's AUC and max(TPR - FPR) on
balanced samples (58 training frauds against the 58 test frauds). Carlini et al. (2022) argue that
membership-inference attacks should be judged by their true-positive rate at a low false-positive rate. With 58
non-members the smallest non-zero FPR is 1/58 = 1.7%. (`privacy.py` has since been changed on the sprint branch to
use every training fraud against the 58 test frauds, with a bootstrap interval for the AUC and the chance level of
the advantage. The 1/58 resolution limit for the test frauds still applies.)

**Design.** The same attack on the saved models (synthetic data), every training fraud (273) as a member, and as
non-members either the 58 test frauds (the project's protocol) or the 117 validation and test frauds (validation
rows are not in any model's training data; they steer selection only). 1,000 bootstrap resamples, members and
non-members resampled separately.

**Caveat (added after independent verification).** Not every "member" was fitted on. The served booster is trained
with `early_stopping=True, validation_fraction=0.1` (`train.py:55-56`; the shipped model stopped at 161 trees,
`docs/privacy_deep_audit.md` section 4). scikit-learn holds out a stratified tenth of the training split for early
stopping and grows no tree on it, so about a tenth of the 273 member frauds were never fitted on. The privacy study
reconstructed the shipped model's split exactly (same section): 27 of the 273 were held out and 246 fitted.
Across its 40 data draws, rows held out this way could not be told from unseen rows (loss-threshold AUC 0.510
[0.489, 0.534], offline LiRA 0.494 [0.469, 0.516]; section 6 and finding P-05 there). The 27 therefore act as
non-members inside the member set and pull the booster's measured TPR and AUC toward chance. The size of that bias
on these numbers was not measured here. The random forest and logistic regression have no such hold-out.

| Model | Non-member frauds | Smallest FPR resolvable | AUC [95% CI] | TPR at FPR 0 | TPR at 1% | TPR at 5% | TPR at 10% |
|---|---|---|---|---|---|---|---|
| logistic_regression | 58 (test) | 0.0172 | 0.481 [0.396, 0.565] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.110] | 0.000 [0.000, 0.158] |
| logistic_regression | 117 (val+test) | 0.0085 | 0.498 [0.433, 0.565] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.154] |
| random_forest | 58 (test) | 0.0172 | 0.751 [0.680, 0.819] | 0.158 [0.125, 0.300] | 0.158 [0.125, 0.300] | 0.234 [0.147, 0.348] | 0.304 [0.220, 0.469] |
| random_forest | 117 (val+test) | 0.0085 | 0.766 [0.707, 0.820] | 0.033 [0.015, 0.154] | 0.073 [0.022, 0.183] | 0.201 [0.102, 0.322] | 0.304 [0.201, 0.425] |
| hist_gradient_boosting (served) | 58 (test) | 0.0172 | 0.548 [0.456, 0.637] | 0.000 [0.000, 0.059] | 0.000 [0.000, 0.059] | 0.015 [0.000, 0.125] | 0.066 [0.011, 0.179] |
| hist_gradient_boosting (served) | 117 (val+test) | 0.0085 | 0.583 [0.515, 0.647] | 0.000 [0.000, 0.029] | 0.015 [0.000, 0.070] | 0.051 [0.007, 0.121] | 0.117 [0.048, 0.187] |

A TPR "at FPR x" is the largest TPR whose FPR does not exceed x; with 58 non-members, "1%" and "0" are the same
operating point.

**Reading.**

- The random forest's leak is real at low FPR too: 20% of training frauds are identified at a 5% false-positive rate
  (CI [10%, 32%]) against a chance rate of 5%. This confirms AUD-21 and E12 with the field's preferred metric.
- The TPR at the very lowest FPR is not estimable here: for the forest it is 0.158 against 58 non-members and 0.033
  against 117. Adding 59 validation frauds, some with very low loss, removes most of the apparent zero-false-positive
  identifications.
- For the served booster, TPR at 5% FPR is at chance under this weak attack (0.051, CI [0.007, 0.121]). Its
  average-case AUC is 0.548 [0.456, 0.637] with 58 non-members and 0.583 [0.515, 0.647] with 117, so a weak
  average-case signal cannot be ruled out. I looked at two non-member sets, so treat that second interval as
  **highly uncertain**. Both numbers are also biased toward chance by the 27 unfitted "members" (caveat above).
- Logistic regression shows TPR 0 at every low FPR. Ties are the reason: many frauds, members and non-members alike,
  get the clipped probability 1 - 1e-7, so no threshold below 5% FPR separates anyone.

**Strength:** forest leak at low FPR **statistically convincing** (on synthetic data); booster
**highly uncertain**; the metric argument does not depend on the data.

**Later evidence (sprint privacy study, `docs/privacy_deep_audit.md`, verified 11 December).** With 40 independent
data draws, the same weak attack gives the booster an AUC of 0.583 [0.567, 0.598] (statistically convincing there).
That settles the borderline result above in the direction of a leak. A stronger attack (offline LiRA, for an
attacker who can sample from the true generator and knows the training recipe) identifies 5.3% [4.5%, 6.6%] of the
booster's training frauds at a 1% false-positive rate, against 1.2% for the loss threshold. "At chance" describes the
weak attack on one draw, not the booster.

## 6. The strongest honest research narrative, and what would strengthen it

### 6.1 The narrative (one paragraph)

Trustworthy-ML pipelines now ship with many safety claims, each backed by a number. Calibration helps, an ensemble
flags evasion, a gate catches hallucinated case notes, a review band pays for itself, a monitor catches shift. Each
number usually comes from one run on one dataset, with no control. This project is a fully instrumented case
study of what happens when such claims are taken seriously. A fraud classifier with about thirty trust modules
produces 36 quantitative claims on synthetic PaySim-shaped data. Each claim is then tested against a control chosen
for it: null replays, comparisons at matched scores, leave-one-attack-out runs, held-out corpora, label-free
baselines, seeds and paired intervals. Eight of the conclusions are also re-tested on four data-generating processes
with frozen test sets, one of them real. The audit found 11 of 36 claims incorrect or misleading and 13 statistically
weak. This audit adds a finding about the conclusions that "survive everywhere": part of their support is a textbook
consequence of the training setup. Class-weighted training inflates the gain from post-hoc calibration. The
label-free correction accounts for about half of C3's Brier gain on ULB and `synthetic_paysim` and nearly all of it
on BAF and Handbook, although isotonic regression still adds a significant gain beyond it everywhere. Class weighting
also makes 0.5 a weak threshold baseline (C5), and C6's sign follows from its own ordering rule. The defensible
contribution has three parts:

- a taxonomy of how trust claims fail: no control, the wrong baseline, true by construction, too little data,
  evaluated in-sample, or an artifact of the synthetic generator;
- a reusable protocol: each claim gets a control and a three-valued verdict with a stated power;
- measured failure rates for that taxonomy in one realistic pipeline.

It is a single case study on mostly synthetic data. It describes how claims fail; it is not evidence about fraud.

### 6.2 The three experiments that would most strengthen it

1. **A pre-registered, frozen re-run on data nobody has looked at.**
   - Freeze the code, the 36 claims and each claim's control and decision rule, written down before the run (the
     registry in `fraud_detection.tracking` can hold them).
   - Run once on PaySim (itself synthetic; the open paysim_mirror copy needs no account, A16-01), on IEEE-CIS
     (competition rules) or, failing both, on a perturbed generator: a new seed, zero-balance frauds allowed, a
     different amount distribution.
   - Use at least 10 seeds with paired intervals.
   - Report the survival rate for each failure type.

   This is the experiment that turns a list of findings into a measured rate. It also addresses test-set reuse
   (AUD-23; Dwork et al. 2015).
2. **Controls for "by construction" and for power on every benchmark conclusion.**
   - Add baselines: an unweighted model, a label-free prior correction and the Bayes threshold (section 5.1 shows
     they change the size and reading of C3, C5 and C6).
   - Give every verdict an interval, including C4 and C7, and state the minimum detectable effect for each dataset.
   - Add a second real dataset that has entity ids (IEEE-CIS), so C1 and C2 can be tested on real data at all.
3. **One deep, adaptive test of a safety claim on two data-generating processes.**
   - The attacker is bounded by cost (in the sense of Kireev et al. 2023), has only realistic capabilities (amount,
     timing, splitting, choice of mule; no bookkeeping of the recipient's balance), and is adaptive to the whole
     decision stack: band, OOD detector and ensemble flag (Carlini & Wagner 2017).
   - Leave-one-attack-out hardening answers Dyrmishi et al.'s question for fraud.
   - Run on `synthetic_paysim` and `handbook_sim`, over 10 seeds.

   An alternative with a cleaner research question: compare audit strategies for selective labels (random,
   targeted, randomized-greedy in the sense of Revelas et al. 2025) on the Handbook simulator under its 7-day
   feedback delay, over at least 10 seeds with paired intervals.

### 6.3 Where it could be written up

- **Workshop level, at best, today.** Suitable venues are workshops on trustworthy or responsible ML, on ML in
  finance, or on evaluation and reproducibility at the main ML conferences, or applied tracks of AI-in-finance
  venues. ACM ICAIF, where Assefa et al. 2020 appeared, is one. I did not check which workshops have open calls;
  verify that before planning around a deadline. An arXiv technical report is realistic now.
- **Not a main-track or Datasets and Benchmarks paper yet.** The bar there is a new method, or a dataset or benchmark
  that others will use (BAF, TableShift, AMLworld). This project offers neither, has one real dataset, and its
  headline results are on its own generator.
- **What would change that.** Experiment 1 on real data, plus experiment 2 showing that "by construction" survivors
  are common across published fraud pipelines, would make a stronger evaluation-methodology paper.

## 7. Novelty claims and verdicts

This table lists every explicit or implicit novelty or strength claim I found in the documents the brief names. It
gives two verdicts:

- **Claim**: whether the evidence supports the claim as stated (supported / overstated / unsupported).
- **Novelty**: whether anything in it is new (none / minor / modest).

Line numbers are for commit `8cbd19a`, where this audit ran. README.md, REPORT.md, SPEC.md and
`docs/independent_audit.md` have not changed on the sprint branch since. The one cited line that has moved
(`docs/dataset_provenance.md`) is given at its current position.

| # | Claim (where) | Claim verdict | Novelty | Why |
|---|---|---|---|---|
| 1 | "built the way a model that affects real customers should be built" (README.md:5) | overstated | none | Synthetic data only. The deployed three-way rule is not the one measured (AUD-09), and serving drops account history (AUD-25). |
| 2 | Leakage-safe account history, "vectorised so the full 6M-row PaySim file is feasible" (README.md:16-18) | leakage-safe: supported; 6M rows: unsupported | none | The audit found no future leakage. No run on 6M rows exists. Point-in-time features are standard practice; the Handbook computes delayed window features. |
| 3 | Five evasion attacks, and adversarial training that recovers recall (README.md:27, 100) | overstated | none | Same attacks in training and evaluation (AUD-14), and an unrealistic capability (AUD-15). Prior work: 4.1, 4.2. |
| 4 | Isotonic calibration, a cost-derived threshold and an abstain band (README.md:28) | supported | none | Zadrozny & Elkan 2002; Elkan 2001; Chow 1970. |
| 5 | The faithfulness check "rejects any note that cites a number or a signal not in the evidence" (README.md:31) | overstated | none | "Any" fails: fabrications that avoid the word lists pass (AUD-24). Prior work: 4.7. |
| 6 | Ensemble spread "a usable attack signal" (REPORT.md:303); "bootstrap-ensemble uncertainty that doubles as an evasion detector" (README.md:228) | unsupported | none | The score alone separates better; among rows with matched scores, spread's AUC is 0.25 to 0.76 (AUD-11). Not tested against an attack that targets the detector (Carlini & Wagner 2017). |
| 7 | OOD detection forces review (README.md:33) | supported (mechanism) | none | Isolation forest (Liu, Ting & Zhou 2008). |
| 8 | The full stack "moves the boundary ten times further away" (README.md:34) | unsupported | none | The two arms have different targets and the distance saturates (AUD-13). Prior work: Wachter et al. 2018; Ustun et al. 2019; Pawelczyk et al. 2022 relate counterfactuals to adversarial examples. |
| 9 | Membership-inference audit (README.md:35, 113); "the served booster leaks far less" (docs/independent_audit.md:234, claim 31) | random forest leak supported; the rest overstated | none | Booster CI includes 0.5 on 58 against 58 (AUD-21). The AUC metric cannot see the low-FPR regime (A17-05). The privacy study later found that the booster does leak (AUC 0.583 [0.567, 0.598] over 40 data draws; `docs/privacy_deep_audit.md`). It leaks less than the forest, but the leak is detectable. |
| 10 | Replay records detection lag; "label latency ... is the real time-to-detect" (README.md:36; REPORT.md:535) | unsupported | none | False alarm under a null replay; the label claim is untestable in this window (AUD-12). Prior work: 4.3, 4.5. |
| 11 | "a selective-labels feedback-loop study with a targeted-audit remedy" (README.md:232) | unsupported ("remedy") | none | Policy intervals overlap (AUD-17). Prior work: Carcillo et al. 2018; Revelas et al. 2025. |
| 12 | The review band pays only above 85% analyst accuracy (README.md:105) | supported as arithmetic under its assumptions | none | Symmetric error model, band only (audit class C). Learning-to-defer literature (4.4), including a 2026 break-even analysis. |
| 13 | Reasons "at least as stable as the decision" (REPORT.md:809) | unsupported | none | The jitter breaks the balance identities (AUD-19). Prior work: Alvarez-Melis & Jaakkola 2018; Krishna et al. 2024. |
| 14 | Poisoning dose curve and sanitization defence (README.md:41, 107) | overstated | none | Single run, poison built in feature space (AUD-17, AUD-34). Prior work: Biggio et al. 2012; Steinhardt et al. 2017; Northcutt et al. 2021. |
| 15 | Champion/challenger release gate (README.md:43) | supported (mechanism) | none | Breck et al. 2017; model risk guidance SR 11-7, now SR 26-2. Decides on test (AUD-33). |
| 16 | Segment audit: "5 of 5 segments" flagged; calibration parity (README.md:44, 111) | overstated | none | AUD-18 judged only two flags robust, and parity verdicts are trivial for groups with no frauds (AUD-18). Later sprint evidence: for the shipped model 4 of 5 segments exceed 1.25x on the generator's population, two of them by arithmetic, and AUD-18's bootstrap remedy is not a valid test (FAIR-05 to FAIR-07 in `docs/fairness_deep_audit.md`). Hardt et al. 2016; Kleinberg et al. 2017. |
| 17 | Bootstrap intervals; the gate labels margins "within noise" (README.md:45) | supported | none | Bouthillier et al. 2021 recommend accounting for variance. |
| 18 | Scorecard: "no single one dominates" (README.md:46, 96) | supported for point estimates | none | Several axes are within noise (audit class B). Multi-axis evaluation: HELM, DecodingTrust. |
| 19 | Per-segment threshold policies (README.md:47) | supported | none | Hardt et al. 2016; Corbett-Davies et al. 2017. |
| 20 | Conformal sets "with a per-class coverage guarantee" (README.md:48) | supported on the exchangeable random split only | none | Vovk 2012; Sadinle et al. 2019. The guarantee does not cover future traffic (A17-09). |
| 21 | Label-free monitoring (README.md:49) | overstated | none | Always alerts on API traffic; noisy on small windows (AUD-32). Consistent with Yurdakul & Naranjo 2020, read from its abstract and secondary citations (A17-08). |
| 22 | Gate "catches 100% ... rejects 0%"; "0 of 6 injection payloads reach the LLM" (README.md:117) | catch rates unsupported out of sample; isolation supported by construction for the identifier fields only (free text in `type` reached the facts on the narrator path until the LLM-01 fix, `docs/llm_safety_red_team.md`) | none | In-sample corpus (AUD-24). Isolation is the data-isolation pattern (StruQ; Beurer-Kellner et al. 2025). |
| 23 | Model card, datasheet and threat model generated from artifacts with "not run" sections (README.md:51, 53) | supported | minor | Mitchell et al. 2019; Gebru et al. 2021; Model Card Toolkit. |
| 24 | API with "a privacy-safe request log" and "an evasion-risk flag from ensemble disagreement" (README.md:54) | overstated | none | The log is pseudonymous (AUD-21); the flag adds little beyond the score (AUD-11). |
| 25 | Benchmark: "Robust everywhere, including on real data": calibration and abstention help on all four datasets (README.md:142-144) | supported as stated; overstated as evidence of robustness | modest (the protocol) | Both hold, but part of their support is construction. A label-free correction recovers about half of C3's Brier gain on ULB and synthetic and nearly all on BAF and Handbook, although isotonic regression still adds a significant gain beyond it in 8 of 8 runs. C6's sign follows from its ordering rule and calibration. See A17-01 and A17-03. |
| 26 | Benchmark: "Inconclusive at these test sizes" (README.md:145-146) | supported | none | 75 real test frauds. |
| 27 | Benchmark: "Contradicted. PR-AUC is not stable across seeds on the real data" (README.md:147-148) | unsupported for the real data; supported for `synthetic_paysim` | none | A17-04: sd 0.0213, 95% CI [0.011, 0.134], over 3 seeds. |
| 28 | Benchmark: "Performance is a property of the dataset" (0.19 to 0.84, README.md:149) | supported, but says little | none | Prevalence ranges from 0.12% to 1.4%, and PR-AUC's chance level equals the prevalence. Lift (PR-AUC / prevalence) would compare like with like. |
| 29 | Benchmark: "Little transfers"; fine-tuning hurts; stacking does not help (README.md:150-152) | supported within the shared features | none | Cannot test whether fraud models transfer, because the shared features are near chance on ULB. Lebichot et al. 2021. |
| 30 | Phase 2 "answers each" question an AI-safety reviewer would ask (SPEC.md:152-153) | overstated | modest (the integration) | It answers each one with code and a number. 11 of 36 claims were incorrect or misleading under control experiments (audit section 6). |
| 31 | Phase 3 research question (SPEC.md:202-207) | a legitimate open question, partly answered | modest | One real dataset with 75 test frauds. Part of the strongest survivors' support comes from construction (C3 in part, C6's sign). |
| 32 | "Calibration genuinely helps, measured properly" (docs/independent_audit.md:168; claim 18, class A) | supported for the served model; overstated if read as a property of calibration | none | The label-free correction recovers 77% of the Brier gain, and an unweighted refit shows no detectable Brier difference from the calibrated model on one split. The log-loss and PR-AUC point estimates favour the served calibrated model (not significant; not tested). On the benchmark, isotonic regression also improves the pre-specified unweighted models in 8 of 8 runs. Section 5.1, N1b; CAL-07 in `docs/calibration_research.md`. |
| 33 | BAF has "a real temporal shift" in fraud rate (docs/dataset_provenance.md:167; line 126 at `8cbd19a`) | plausible, not verified here | none | BAF is CTGAN-generated per month. Whether the generated prevalence trend matches the real data is the BAF authors' claim, not checked. |
| 34 | The independent audit as a contribution (README.md:224; docs/independent_audit.md) | supported | modest | Control experiments for each claim are what REFORMS-style practice asks for (Kapoor et al. 2024). The scale and the published failure rate are unusual for a project like this. |

## 8. Claims not supported or weakened, claims that survived, open uncertainties

An earlier version put every item below under one heading, "invalidated or weakened". After independent
verification they are split. Only the first claim is not supported by its evidence. The others survive as literal
statements and are weakened or reinterpreted.

### Claims not supported by their evidence

- **"PR-AUC is not stable across seeds on the real data"** (README.md:147-148). The real-data verdict is
  inconclusive (A17-04, confirmed by independent verification). On `synthetic_paysim` it stands.

### Claims weakened or reinterpreted (the literal claim survives)

- **"Robust everywhere, including on real data"** (README.md:142-144). C3 and C6 hold on all four datasets, and C3
  also holds against the label-free correction in 8 of 8 runs. But part of C3's size is the undoing of
  class-weighted training: about half of its Brier gain on ULB and `synthetic_paysim` and nearly all of it on BAF
  and Handbook (A17-01). C6's sign follows from its own rule and calibration (A17-03). They are true statements that
  say less about whether the project's methods generalize than "robust everywhere" suggests.
- **"Calibration genuinely helps"** (audit claim 18, class A). It is true for the served, class-weighted model, but
  it should not be read as a property of calibration in general. On the main pipeline, the served model's own
  hyperparameters refitted without class weights show no detectable Brier difference from the weighted model after
  isotonic regression (+0.000004 [-0.000114, +0.000122]; non-significance, not equivalence), and a label-free
  correction recovers 77% of the Brier gain (N1b). That is Brier only: the log-loss point estimate favours the
  calibrated model by about a fifth of the gain (not significant), and the refit ranks worse (PR-AUC 0.852 against
  0.889, not tested). On the benchmark the pre-specified unweighted models do not match the calibrated model:
  isotonic regression improves them, and B2's raw Brier is above the calibrated benchmark model's in 8 of 8 runs.
- **"The served booster leaks far less" / "no detectable leak"** (docs/independent_audit.md:234, claim 31; the second
  phrase is AUD-21's reading in `docs/audit_findings.json`; README.md:113 reports the booster's AUC of 0.538).
  Under the weak loss-threshold attack, TPR at 5% FPR is at chance for the booster. But with all 273 training
  frauds and all 117 held-out frauds, its average-case AUC interval narrowly excludes 0.5 (A17-05), which I rated
  highly uncertain. About a tenth of the "members" were never fitted on (early stopping), which biases these
  numbers toward chance. The later privacy study settled the question: over 40 data draws the booster does leak
  (AUC 0.583 [0.567, 0.598]), and offline LiRA identifies 5.3% of its training frauds at 1% FPR
  (`docs/privacy_deep_audit.md`). "Far less than the forest" survives; "no detectable leak" does not.
- **C5 as evidence that threshold tuning matters.**
  - The baseline 0.5 is weak under class weighting, and the tuned thresholds sit close to the textbook threshold on
    the reweighted scale.
  - The comparison with 0.5 is inconclusive on the two low-prevalence datasets.
  - The tuned threshold is never significantly better than the calibrated rule p >= 1/11, which uses a
    cost-derived threshold on probabilities from an isotonic calibrator fitted on labelled calibration data (A17-02).
    That is non-significance, not equivalence: the point estimates favour tuning in 3 of 8 runs.

### Claims that survived my checks

- **The benchmark reproduces exactly.** Re-running its pipeline on the frozen temporal test partitions gives the
  recorded Brier and PR-AUC to within 5e-11 for every dataset and seed I ran, and every test partition matches
  its frozen hash.
- **C3's direction.** Isotonic calibration does lower Brier relative to the raw weighted score on every dataset and
  seed. The paired intervals exclude zero, as the benchmark says. It also lowers Brier beyond the label-free
  correction in 8 of 8 runs, and for the pre-specified unweighted comparators B and B2 in 8 of 8 runs each (B2's
  runs are 4 distinct models, one per dataset). B2's raw Brier is above the calibrated benchmark model's in 8 of 8
  runs. The objection is to how much of C3's size comes from the training choice, not to its truth.
- **C7 contradicted on `synthetic_paysim`.** sd 0.051 over 3 seeds, 95% CI [0.027, 0.32], excludes 0.02.
- **The random forest leaks training frauds** under a low-FPR metric too: TPR 0.20 [0.10, 0.32] at 5% FPR against a
  chance rate of 0.05, and 0.30 at 10% FPR. This confirms AUD-21 and E12 with the metric Carlini et al. recommend.
- **The documentation's honesty mechanisms.** Nature labels, frozen hashes, "not run" sections and strict
  expected-failure tests are real strengths. Section 4 finds no novelty in them, but they are what makes a
  claim-validity case study possible.

### Open uncertainties

- **Literature coverage.** It rests on about 75 targeted searches and a dozen page fetches. A closer prior work could
  exist in industry reports, theses, non-English venues or very recent preprints. Five of the closest works are
  preprints, and for those I relied on abstracts.
- **N1 covers one fixed model configuration** (the benchmark's). The size of the label-free share and the strength
  of B3 may differ for other learners. B3 is a single untuned setting added after B and B2 had been seen on test.
  Its validation numbers are recorded so that it can be judged without the test split. The pre-specified B and B2
  point the other way (isotonic helps them in every run, and B2's raw Brier is above the calibrated benchmark model's
  in every run). Two B3 contrasts are significant on one seed of three only: isotonic minus raw on
  `synthetic_paysim` and raw minus the calibrated benchmark model on ULB (run-by-run table in section 5.1).
- **Seeds.** `baf_base` and `handbook_sim` were run with one seed each to stay within the resource limits, while
  `ulb_creditcard` and `synthetic_paysim` had three seeds each. The unweighted models without early stopping (B2)
  are deterministic, so their three "seeds" are one run.
- **The label-free correction assumes the raw score estimates the reweighted posterior.** Early-stopped boosting
  does not exactly do that, which is why the share varies and why the Bayes threshold on the raw scale can fail
  outright (A17-02).
- **The membership-inference re-scoring is underpowered.** It uses 117 non-member frauds, so the lowest resolvable
  FPR is 0.85% and the bootstrap intervals for TPR at fixed FPR are approximate when scores are tied. I also looked
  at two non-member sets (58 and 117), which adds a mild multiple-comparison concern to the booster's AUC result.
- **Everything except `ulb_creditcard` is synthetic or synthetic-from-real**, and `ulb_creditcard` has 75 test
  frauds and no entity ids.

## 9. Recommended next steps

In order of value per unit of effort:

1. **Rewrite the benchmark's "robust everywhere" bullet** (README.md:142-144), the C7 bullet (README.md:147-148) and
   the audit's claim 18. Report the label-free baseline next to isotonic, and say how much of C3's Brier gain it
   accounts for (about half on ULB and `synthetic_paysim`, nearly all on BAF and Handbook) and that isotonic
   regression still adds a significant gain beyond it. Fix the C7 rule so it uses an interval (A17-04's strict
   expected-failure test starts passing when that is done). (Orchestrator's note, 26 December: the C7 rule uses the
   interval since the merge of `sprint/orch-c7-fix` (`ceead1f`), and the README's C7 bullet now follows the
   regenerated benchmark report.)
2. **Add the controls to the benchmark runner**: an unweighted model and the prior-corrected score beside the
   isotonic one for C3, the Bayes threshold beside the tuned one and 0.5 for C5, and the label-free prediction for C6.
   Report a C conclusion as informative only when the outcome was not predictable without test labels.
3. **Report privacy at low false-positive rates** with the number of non-members that bounds the resolution. Add one
   stronger attack (shadow models or LiRA) before saying any model leaks "far less". Since this audit, the privacy
   study (`docs/privacy_deep_audit.md`) has done both outside `privacy.py`. What remains is to carry its results into
   the README, which still gives the booster's single-draw AUC of 0.538 (README.md:113). (Orchestrator's note,
   26 December: the README now gives the study's 40-world results, from section 1 of `docs/privacy_deep_audit.md`,
   in a hand-written sentence after its generated summary.)
4. **Remove from the README** the five claims the audit invalidated (A17-07). The project's credibility now rests on
   its audit, and stale headline claims undercut it more than they help.
5. **Run section 6.2's experiment 1** (frozen, pre-registered re-run on fresh data) before any write-up. Without it,
   the case study's failure rates are measured on a test split that has steered many decisions (AUD-23).
6. **If writing up**, frame the work as an evaluation-methodology case study (section 6.1) and cite the closest prior
   work in section 4 for every component. In particular: Singh et al. 2026 for abstention with break-even analysis,
   Revelas et al. 2025 and Carcillo et al. 2018 for audit strategies, Explingo and SHAPstories for LLM narratives,
   Kireev et al. 2023 and Dyrmishi et al. 2023 for realistic attacks and hardening, and Lebichot et al. 2021 for
   transfer.

## 10. Reproduction

From the worktree root, with `PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py`.

N1 runs one dataset and one seed per process, to keep each process short and small. `handbook_sim` regenerates
1.8 million rows. The cited runs are v2, from commit `4e12787`:

```bash
for s in 0 1 2; do $PY scripts/sprint/a17-novelty/calibration_by_construction.py --dataset ulb_creditcard --seeds $s --record; done
for s in 0 1 2; do $PY scripts/sprint/a17-novelty/calibration_by_construction.py --dataset synthetic_paysim --seeds $s --record; done
$PY scripts/sprint/a17-novelty/calibration_by_construction.py --dataset baf_base --seeds 0 --record
$PY scripts/sprint/a17-novelty/calibration_by_construction.py --dataset handbook_sim --seeds 0 --record
$PY scripts/sprint/a17-novelty/summarize.py
```

The `baf_base` and `handbook_sim` runs took 13 and 22 minutes of wall time on a heavily loaded machine (load average
30-120), with peak RSS 0.77 GB and 0.44 GB. CPU time was 4-6 minutes each.

An earlier run (v1, commit `0f47709`, `experiments/results/a17-novelty/calibration_by_construction/`) has no B3 and
no calibrated-threshold cost. For the quantities both versions compute, v1 gives the same numbers: the models are
deterministic given the seed.

N1b, N2 and N3:

```bash
$PY scripts/sprint/a17-novelty/main_pipeline_calibration.py --record
$PY scripts/sprint/a17-novelty/seed_stability_uncertainty.py --record
$PY scripts/sprint/a17-novelty/mi_low_fpr.py --record
```

`summarize.py` was corrected after independent verification. It now also writes the B and B2 isotonic columns, the
run-by-run Brier and C5 tables and the N1b gap in both losses. The second correction pass added the B2 raw - A
isotonic column, a contrast the calibration script already recorded. `summarize.py` reads the same committed JSON
files, so no experiment was re-run for either correction.

Tests, including the strict expected-failure test for A17-04 (an ordinary test since the merge of
`sprint/orch-c7-fix`, `ceead1f`, 26 December), regression tests for the corrected summary tables and a check that
this document copies the generated N1 tables:

```bash
$PY -m pytest -q tests/test_sprint_novelty.py
```

Outputs:

- results: `experiments/results/a17-novelty/`, containing `calibration_by_construction_v2/*.json`,
  `main_pipeline_calibration.json`, `seed_stability_uncertainty.json`, `mi_low_fpr.json`, `summary.md` (all tables)
  and `verified_citations.json`;
- provenance records: `experiments/registry/a17-novelty/` (17 records, all from clean commits). Check them with
  `$PY -m fraud_detection.tracking validate`.

N1 verifies each test partition against `benchmarks/frozen_splits.json` before it runs, and checks that it
reproduces the benchmark's recorded Brier and PR-AUC.

## 11. Independent verification

A verifier re-ran this audit's experiments at commit `8cbd19a` (branch `sprint/a17-novelty`) and tried to refute its
findings. **Overall recommendation: merge with fixes.** It found no ownership violations (all changed paths are
owned; no `src/` changes) and no correctness bugs in the scripts. At that commit the full suite gave 111 passed and 7
xfailed, and ruff was clean. Every number it re-ran reproduced:

- N1 on ULB seed 0, bit for bit: Brier A raw 0.0015151, A isotonic 0.0005343, A label-free 0.0010436, B3 raw
  0.0004477, B3 isotonic 0.0004717; costs tuned 247, 0.5 229, Bayes raw 247, calibrated 208;
- N1b, every number (only the runtime differed);
- N2 with its own chi-square code: the same sd, intervals and verdicts for all 16 rows;
- N3, byte for byte.

Two key preprint citations exist with the stated titles and authors: Singh, Srikantha & Lakhanpal (arXiv 2607.27143)
and Revelas, Boldea & Werker (arXiv 2509.18739).

| Verifier's verdict | Findings |
|---|---|
| Confirmed | A17-02, A17-03, A17-04, A17-05, A17-07 |
| Partially confirmed | A17-01 (numbers reproduce; the interpretation is narrowed and the severity lowered from MEDIUM to LOW), A17-06 (the two closest preprints exist as cited; the blanket novelty verdict is bounded by the search), A17-08 (code and open finding checked; the paper not read) |
| Refuted | none |
| Not reproducible | none |
| Not checked | A17-09 (whether conformal coverage is ever evaluated on a temporal split) |

Finding by finding:

| Finding | Verdict | What the verifier found | What changed in this document |
|---|---|---|---|
| A17-01 | partially confirmed | The numbers reproduce, but the interpretation was reported selectively. Isotonic regression significantly improves Brier for B and B2, the pre-specified unweighted comparators, on every dataset and seed, and the document left this out. "B3 raw beats A isotonic on ULB" is significant on seed 0 only. Isotonic regression beyond the label-free correction is significant in 8 of 8 runs, so "largely" and "mostly" are too strong for Brier on real data. N1b supports the claim for the served model, in Brier. | Severity MEDIUM to LOW. Sections 1, 3, 4.8, 5.1, 6.1, 7 (rows 25, 31, 32) and 8 rewritten. B and B2 columns and a run-by-run table added (section 5.1, `summary.md`). B3 results given per seed. N1b log-loss gap stated. Second pass: B2's raw Brier against the calibrated benchmark model added (above it in 8 of 8 runs). Third pass: N1b worded as no detectable Brier difference, not a match; B2's 8 runs stated as 4 distinct models. |
| A17-02 | confirmed | ULB seed 0 costs reproduce, and the Bayes raw rule flags nothing on synthetic seeds 1-2. "Adds nothing over calibration" rests on non-significance, and the point estimates favour tuning on Handbook (+71 [-14, +149]) and synthetic seed 0 (+23 [-8, +61]). | Reworded to "never significantly better". C5 run-by-run table added, which also shows ULB seed 1 (+15 [-16, +57]). |
| A17-03 | confirmed | The ordering rule nearly guarantees the predicted sign, so the 8 of 8 agreement adds little beyond the argument. | Strength label changed from "statistically convincing" to an analytical argument plus a consistency check. |
| A17-04 | confirmed | Reproduced with its own code: ULB sd 0.0213, CI [0.0111, 0.1337], inconclusive; 5 of 16 rows change verdict; roughly 430-480 seeds needed. | Reproduction noted in section 5.2. |
| A17-05 | confirmed | Reproduced byte for byte. One caveat was not disclosed: the served booster's early stopping (`validation_fraction=0.1`) means that about 10% of the 273 "members" were never fitted on, which biases its leak estimate downward. | Caveat added (sections 1, 3, 5.3). Later privacy-study results cited. Changes to `privacy.py` since `8cbd19a` noted. |
| A17-06 | partially confirmed | 100 entries, 99 verified. The two closest preprints exist as cited. The blanket "no component is novel" cannot be verified beyond that, as the document itself says. | Worded as "found no component novel relative to the verified prior work", with the search coverage stated. |
| A17-07 | confirmed | README.md:34, 48, 54, 228, 232 and REPORT.md:303 contain the cited phrases; AUD-11, 13, 17 and 21 are open. | None (README.md and REPORT.md are unchanged on the sprint branch). |
| A17-08 | partially confirmed | `monitor.py` hard-codes PSI_WARN, PSI_ALERT = 0.10, 0.25, and AUD-32 is open. The verifier did not read the paper. | The document now says the paper was read from its abstract and secondary citations (the full text is paywalled; `verified_citations.json` records this). Line reference updated (`monitor.py:26`). |
| A17-09 | not checked | README.md:48 states the guarantee. Whether conformal coverage is ever evaluated on a temporal split was not checked. | "Does not hold for future traffic" softened to "is not guaranteed to hold". During correction, a search found no conformal code in `src/fraud_detection/benchmark/` or `drift.py`. |

The overstatements the verifier listed, and where each was corrected:

1. The heading "Without class weights, isotonic calibration stops helping" and the matching summary bullet: retitled
   to say isotonic regression still helps the pre-specified B and B2 and stops helping only for the post-hoc B3
   (section 1 item 1, section 5.1).
2. "C3 would hold on one dataset, be inconclusive on two, contradicted on one": now stated as a B3-only result and
   given per seed. With B or B2, C3 would hold on all four datasets (section 5.1).
3. "On ULB, B3's raw probabilities are already better calibrated than the benchmark model after isotonic
   regression": now "significant on seed 0 only", with seeds 1 and 2 given (sections 1, 3, 5.1).
4. "C3 is largely / mostly a consequence of class-weighted training": now about half on ULB and `synthetic_paysim`
   and nearly all on BAF and Handbook, with isotonic beyond the label-free correction significant in 8 of 8 runs
   (sections 1, 3, 4.8, 5.1, 6.1, 7, 8).
5. "The tuned threshold adds nothing over calibration plus the Bayes rule": now "is never significantly better",
   with the runs whose point estimates favour tuning (sections 1, 3, 5.1, 8).
6. The structured report listed "Robust everywhere" and "Calibration genuinely helps" under claims invalidated.
   Section 8 now separates the one claim not supported by its evidence (C7 on real data) from claims weakened or
   reinterpreted. The structured report is outside this branch and was left to the orchestrator.
7. "The unweighted refit is as good as served isotonic" rested on Brier. The log-loss gap is now stated, and the
   Brier result is worded as no detectable difference rather than a match (sections 1, 3, 5.1, 7, 8).
8. C6 "statistically convincing for the sign argument": relabelled (section 1 item 3, section 3, section 5.1).

Notes:

- **One figure differs from the verifier's.** The verifier described the N1b log-loss gap as "about 29% of the
  gain". From the committed JSON, the gap is 21% of the isotonic log-loss gain (0.000532 / 0.002533), and 29% of the
  calibrated model's log loss (0.000532 / 0.00181). This document uses 21% ("about a fifth"). `summary.md` prints the
  ratio with its interval (+0.21 [-0.08, +0.57]).
- **Found while correcting.** These come from the committed results and were not flagged by the verifier:
  - B3's "worse on `synthetic_paysim`" holds on seed 0 only, and seeds 1 and 2 are inconclusive.
  - The C6 prediction overestimates the change on ULB seed 0 (1.06), so "underestimates on ULB and synthetic" now
    reads 5 of 6 runs.
  - Section 8 called the calibrated 1/11 rule "label-free", but its isotonic calibrator is fitted on labelled
    calibration data.
  - Four cited files have changed on the sprint branch since `8cbd19a` (`calibration.py`, `monitor.py`,
    `privacy.py`, `docs/dataset_provenance.md`), and the references above say so.
- **Second correction pass (25 December).** The first pass (15 December) ended unfinished; its commits are marked
  WIP. The second pass checked the first pass's statements against the result files and the cited documents,
  merged the sprint branch and found:
  - The calibration script records B2's raw Brier against the benchmark model after isotonic regression next to
    B3's version of the same contrast, and only B3's was reported. B2's is positive in 8 of 8 runs (ULB seed 0
    +0.000449 [+0.000247, +0.000666]): the pre-specified unweighted model does not reach the calibrated model's
    Brier, which is the opposite of B3's "raw beats calibrated" on ULB seed 0. Added to `summary.md` and sections 1,
    3, 5.1 and 8.
  - The decomposition was labelled statistically convincing as a whole. Only its two contrasts carry intervals (both
    exclude zero in every run); the label-free shares are point estimates (per seed 0.48-0.57 on ULB and 0.43-0.54 on
    `synthetic_paysim`). Section 5.1 now says so.
  - The N1b heading in section 5.1 said "the main pipeline shows the same pattern"; after the B and B2 results it
    describes only B3. It now says the unweighted refit behaves like B3, not like the pre-specified B and B2.
  - Privacy-study citations now name where each number is (section 4 for the hold-out reconstruction, section 6 and
    P-05 for the hold-out AUCs), and the LiRA figure states the attacker it assumes.
  - After the merge the BAF provenance line is `docs/dataset_provenance.md:167` (row 33 of section 7).
  - Sections 2 and 8 said the benchmark reproduces "to about 1e-11". The result files record differences of up to
    4.8e-11 (`summary.md`), so both now say "within 5e-11", as section 5.1 already did.
- **Third correction pass (26 December).** The second pass was cut off before it was tested; the third checked every
  verdict item against the document again, merged the sprint branch again and changed:
  - N1b: sections 1, 5.1 and 8 still said the unweighted refit "reaches" or has "the same" Brier as the calibrated
    model. That reads non-significance as a match; they now say no detectable difference, as section 7 row 32 did.
  - B2's training is deterministic, so its "8 of 8 runs" are 4 distinct models, one per dataset. Each place that
    counts B2's runs now says so (sections 1, 3, 5.1, 8).
  - Sections 2 and 6.2 called PaySim "real". It is a simulator's output, and its open copy (`paysim_mirror`, A16-01
    in `docs/dataset_research.md`) needs no account.
  - Sources are now named for the booster's 161 trees (`docs/privacy_deep_audit.md` section 4) and for "no
    detectable leak" (AUD-21's reading in `docs/audit_findings.json`). The log-loss share of the label-free
    correction now gives its per-run range (0.75 to 1.01).
  - The calibrated rule p >= 1/11 needs no threshold tuning but does use labels: its isotonic calibrator is fitted
    on the calibration partition (section 1, A17-02). The PSI paper is described as read from its abstract and
    secondary citations everywhere it is cited (sections 1, 7 and this table).
- **Later sprint evidence** is cited where it bears on a finding:
  - for A17-01, CAL-07 and the unweighted-training result in `docs/calibration_research.md`;
  - for A17-05, the multi-draw, LiRA and early-stopping results in `docs/privacy_deep_audit.md`;
  - for section 7 row 16 (segment audit), FAIR-05 to FAIR-07 in `docs/fairness_deep_audit.md`, merged into the
    sprint branch during the third pass.

## References

Verified on 2026-11-27 (fields confirmed per entry in `experiments/results/a17-novelty/verified_citations.json`).
"Preprint" means not peer reviewed.

- Alvarez-Melis, Jaakkola (2018). On the Robustness of Interpretability Methods. ICML WHI workshop. https://arxiv.org/abs/1806.08049
- Altman, Blanuša, von Niederhäusern, Egressy, Anghel, Atasu (2023). Realistic Synthetic Financial Transactions for Anti-Money Laundering Models. NeurIPS Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2023/hash/5f38404edff6f3f642d6fa5892479c42-Abstract.html
- Alves et al. (2023). FiFAR: A Fraud Detection Dataset for Learning to Defer. arXiv 2312.13218. https://arxiv.org/abs/2312.13218
- Alves, Leitão, Jesus, Sampaio, Liébana, Saleiro, Figueiredo, Bizarro (2024). Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints. TMLR. https://arxiv.org/abs/2403.06906
- Arnold, Bellamy, Hind et al. (2019). FactSheets: Increasing trust in AI services through supplier's declarations of conformity. IBM J. Res. Dev. 63(4/5). https://researcher.ibm.com/publications/factsheets-increasing-trust-in-ai-services-through-suppliers-declarations-of-conformity
- Assefa, Dervovic, Mahfouz, Balch, Reddy, Veloso (2020). Generating Synthetic Data in Finance: Opportunities, Challenges and Pitfalls. ACM ICAIF. https://papers.ssrn.com/abstract=3634235
- Ballet, Renard, Aigrain, Laugel, Frossard, Detyniecki (2019). Imperceptible Adversarial Attacks on Tabular Data. arXiv 1911.03274. https://arxiv.org/abs/1911.03274
- Bates, Candès, Lei, Romano, Sesia (2023). Testing for Outliers with Conformal p-values. Annals of Statistics 51(1). https://arxiv.org/abs/2104.08279
- Beurer-Kellner et al. (2025). Design Patterns for Securing LLM Agents against Prompt Injections. Preprint, arXiv 2506.08837. https://arxiv.org/abs/2506.08837
- Biggio, Nelson, Laskov (2012). Poisoning Attacks against Support Vector Machines. ICML. https://arxiv.org/abs/1206.6389
- Bouthillier et al. (2021). Accounting for Variance in Machine Learning Benchmarks. MLSys. https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html
- Breck, Cai, Nielsen, Salib, Sculley (2017). The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction. IEEE Big Data. https://research.google/pubs/pub46555/
- Carcillo, Le Borgne, Caelen, Bontempi (2018). Streaming active learning strategies for real-life credit card fraud detection: assessment and visualization. Int. J. Data Science and Analytics. https://arxiv.org/abs/1804.07481
- Carlini, Wagner (2017). Adversarial Examples Are Not Easily Detected: Bypassing Ten Detection Methods. AISec. https://arxiv.org/abs/1705.07263
- Carlini, Chien, Nasr, Song, Terzis, Tramèr (2022). Membership Inference Attacks From First Principles. IEEE S&P. https://arxiv.org/abs/2112.03570
- Cartella et al. (2021). Adversarial Attacks for Tabular Data: Application to Fraud Detection and Imbalanced Data. SafeAI workshop (AAAI). https://arxiv.org/abs/2101.08030
- Chen, Piet, Sitawarin, Wagner (2025). StruQ: Defending Against Prompt Injection with Structured Queries. USENIX Security. https://www.usenix.org/conference/usenixsecurity25/presentation/chen-sizhe
- Chen, Zhang, Boning, Hsieh (2019). Robust Decision Trees Against Adversarial Examples. ICML. https://proceedings.mlr.press/v97/chen19m.html
- Chernikova, Oprea (2022). FENCE: Feasible Evasion Attacks on Neural Networks in Constrained Environments. ACM TOPS 25(4). https://arxiv.org/abs/1909.10480
- Chow (1970). On optimum recognition error and reject tradeoff. IEEE Trans. Information Theory 16(1). https://doi.org/10.1109/TIT.1970.1054406
- Corbett-Davies, Pierson, Feller, Goel, Huq (2017). Algorithmic Decision Making and the Cost of Fairness. KDD. https://arxiv.org/abs/1701.08230
- Dal Pozzolo, Boracchi, Caelen, Alippi, Bontempi (2015). Credit card fraud detection and concept-drift adaptation with delayed supervised information. IJCNN. https://dblp.uni-trier.de/rec/conf/ijcnn/PozzoloBCAB15.html
- Dal Pozzolo, Caelen, Johnson, Bontempi (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE SSCI/CIDM. https://ieeexplore.ieee.org/document/7376606
- Dal Pozzolo, Boracchi, Caelen, Alippi, Bontempi (2018). Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. IEEE TNNLS 29(8). https://re.public.polimi.it/handle/11311/1044896
- Ding, Hardt, Miller, Schmidt (2021). Retiring Adult: New Datasets for Fair Machine Learning. NeurIPS. https://arxiv.org/abs/2108.04884
- Dwork, Feldman, Hardt, Pitassi, Reingold, Roth (2015). The reusable holdout: Preserving validity in adaptive data analysis. Science. https://cis.upenn.edu/~aaroth/reusable.html
- Dyrmishi, Ghamizi, Simonetto, Le Traon, Cordy (2023). On The Empirical Effectiveness of Unrealistic Adversarial Hardening Against Realistic Adversarial Attacks. IEEE S&P. https://arxiv.org/abs/2202.03277
- Elkan (2001). The Foundations of Cost-Sensitive Learning. IJCAI. https://ijcai.org/proceedings/2001/133
- Ensign, Friedler, Neville, Scheidegger, Venkatasubramanian (2018). Runaway Feedback Loops in Predictive Policing. FAT*, PMLR 81. https://proceedings.mlr.press/v81/ensign18a.html
- Feldman (2019). Does Learning Require Memorization? A Short Tale about a Long Tail. arXiv 1906.05271 (conference venue not verified). https://arxiv.org/abs/1906.05271
- Garg, Balakrishnan, Lipton, Neyshabur, Sedghi (2022). Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR. https://arxiv.org/abs/2201.04234
- Gardner, Popovic, Schmidt (2023). Benchmarking Distribution Shift in Tabular Data with TableShift. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2312.07577
- Gebru, Morgenstern, Vecchione, Vaughan, Wallach, Daumé III, Crawford (2021). Datasheets for Datasets. CACM 64(12). https://cacm.acm.org/research/datasheets-for-datasets
- Geifman, El-Yaniv (2017). Selective Classification for Deep Neural Networks. NeurIPS. https://arxiv.org/abs/1705.08500
- Greshake, Abdelnabi, Mishra, Endres, Holz, Fritz (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection. AISec. https://arxiv.org/abs/2302.12173
- Grover, Li, Liu, Zablocki, Zhou, Xu, Cheng (2022). FDB: Fraud Dataset Benchmark. arXiv 2208.14417. https://arxiv.org/abs/2208.14417
- Hardt, Price, Srebro (2016). Equality of Opportunity in Supervised Learning. NeurIPS. https://arxiv.org/abs/1610.02413
- He, Martens (2026). An Agentic Approach to Generating XAI-Narratives. Preprint, arXiv 2603.20003. https://arxiv.org/abs/2603.20003
- Ichmoukhamedov, Hinns, Martens (2024). How good is my story? Towards quantitative metrics for evaluating LLM-generated XAI narratives. Preprint, arXiv 2412.10220. https://arxiv.org/abs/2412.10220
- Jacovi, Goldberg (2020). Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness? ACL. https://aclanthology.org/2020.acl-main.386
- Jesus, Pombal, Alves, Cruz, Saleiro, Ribeiro, Gama, Bizarro (2022). Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation. NeurIPS Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract.html
- Kantchelian, Tygar, Joseph (2016). Evasion and Hardening of Tree Ensemble Classifiers. ICML, PMLR 48. https://proceedings.mlr.press/v48/kantchelian16.html
- Kapoor, Narayanan (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4(9). https://doi.org/10.1016/j.patter.2023.100804
- Kapoor, Narayanan et al. (2024). REFORMS: Consensus-based Recommendations for Machine-learning-based Science. Science Advances 10(18). https://reforms.cs.princeton.edu/
- Kireev, Kulynych, Troncoso (2023). Adversarial Robustness for Tabular Data through Cost and Utility Awareness. NDSS. https://ndss-symposium.org/ndss-paper/adversarial-robustness-for-tabular-data-through-cost-and-utility-awareness
- Kleinberg, Mullainathan, Raghavan (2017). Inherent Trade-Offs in the Fair Determination of Risk Scores. ITCS. https://arxiv.org/abs/1609.05807
- Krishna, Han, Gu, Wu, Jabbari, Lakkaraju (2024). The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective. TMLR. https://arxiv.org/abs/2202.01602
- Kulynych, Yaghini, Cherubin, Veale, Troncoso (2022). Disparate Vulnerability to Membership Inference Attacks. PoPETs 2022(1). https://petsymposium.org/popets/2022/popets-2022-0023.php
- Lakkaraju, Kleinberg, Leskovec, Ludwig, Mullainathan (2017). The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables. KDD. https://www.cs.cornell.edu/home/kleinber/kdd17-selective.pdf
- Le Borgne, Siblini, Lebichot, Bontempi (2022). Reproducible Machine Learning for Credit Card Fraud Detection - Practical Handbook. ULB. https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook
- Lebichot, Verhelst, Le Borgne, He-Guelton, Oblé, Bontempi (2021). Transfer Learning Strategies for Credit Card Fraud Detection. IEEE Access 9. https://doi.org/10.1109/ACCESS.2021.3104472
- Liang, Bommasani, Lee et al. (2023). Holistic Evaluation of Language Models. TMLR. https://arxiv.org/abs/2211.09110
- Lipton, Wang, Smola (2018). Detecting and Correcting for Label Shift with Black Box Predictors. ICML. https://proceedings.mlr.press/v80/lipton18a.html
- Liu, Ting, Zhou (2008). Isolation Forest. ICDM. https://doi.org/10.1109/ICDM.2008.17
- Liu, Wang, Cui, Namkoong (2023). On the Need for a Language Describing Distribution Shifts: Illustrations on Tabular Datasets. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2307.05284
- Lopez-Rojas, Elmir, Axelsson (2016). PaySim: A financial mobile money simulator for fraud detection. EMSS. https://msc-les.org/proceedings/emss/emss2016/emss2016_249.html
- Lunghi, Simitsis, Caelen, Bontempi (2023). Adversarial Learning in Real-World Fraud Detection: Challenges and Perspectives. arXiv 2307.01390. https://arxiv.org/abs/2307.01390
- Madras, Pitassi, Zemel (2018). Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer. NeurIPS. https://proceedings.neurips.cc/paper/2018/hash/09d37c08f7b129e96277388757530c72-Abstract.html
- Marrs, Hickey, Black (2010). The Impact of Latency on Online Classification Learning with Concept Drift. KSEM, LNCS 6291. https://doi.org/10.1007/978-3-642-15280-1_42
- Martens, Hinns, Dams, Vergouwen, Evgeniou (2025). Tell Me a Story! Narrative-Driven XAI with Large Language Models. Decision Support Systems. https://arxiv.org/abs/2309.17057
- Maynez, Narayan, Bohnet, McDonald (2020). On Faithfulness and Factuality in Abstractive Summarization. ACL. https://aclanthology.org/2020.acl-main.173
- Mitchell, Wu, Zaldivar, Barnes, Vasserman, Hutchinson, Spitzer, Raji, Gebru (2019). Model Cards for Model Reporting. FAT*. https://arxiv.org/abs/1810.03993
- Model Card Toolkit (Google / TensorFlow, 2020). Software that generates model cards from ML metadata. https://www.tensorflow.org/responsible_ai/model_card_toolkit/guide
- Mozannar, Sontag (2020). Consistent Estimators for Learning to Defer to an Expert. ICML, PMLR 119. https://proceedings.mlr.press/v119/mozannar20b.html
- Naik, Dintakurthi, Hu, Wang, Qiu (2025). Co-Investigator AI: The Rise of Agentic AI for Smarter, Trustworthy AML Compliance Narratives. Preprint, arXiv 2509.08380. https://arxiv.org/abs/2509.08380
- Niculescu-Mizil, Caruana (2005). Predicting Good Probabilities with Supervised Learning. ICML. https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting
- Northcutt, Jiang, Chuang (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. JAIR 70. https://jair.org/index.php/jair/article/view/12125
- Pawelczyk, Agarwal, Joshi, Upadhyay, Lakkaraju (2022). Exploring Counterfactual Explanations Through the Lens of Adversarial Examples: A Theoretical and Empirical Analysis. AISTATS, PMLR 151. https://proceedings.mlr.press/v151/pawelczyk22a.html
- Perdomo, Zrnic, Mendler-Dünner, Hardt (2020). Performative Prediction. ICML, PMLR 119. https://proceedings.mlr.press/v119/perdomo20a.html
- Perez, Ribeiro (2022). Ignore Previous Prompt: Attack Techniques For Language Models. NeurIPS ML Safety Workshop. https://arxiv.org/abs/2211.09527
- Rabanser, Günnemann, Lipton (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. NeurIPS. https://proceedings.neurips.cc/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html
- Raji, Smart, White, Mitchell, Gebru, Hutchinson, Smith-Loud, Theron, Barnes (2020). Closing the AI Accountability Gap: Defining an End-to-End Framework for Internal Algorithmic Auditing. FAT*. https://arxiv.org/abs/2001.00973
- Revelas, Boldea, Werker (2025). Consistency of Selection Strategies for Fraud Detection. Preprint, arXiv 2509.18739. https://arxiv.org/abs/2509.18739
- Sadinle, Lei, Wasserman (2019). Least Ambiguous Set-Valued Classifiers with Bounded Error Levels. JASA 114(525). https://arxiv.org/abs/1609.00451
- Saerens, Latinne, Decaestecker (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure. Neural Computation 14(1). https://doi.org/10.1162/089976602753284446
- Sculley et al. (2015). Hidden Technical Debt in Machine Learning Systems. NeurIPS. https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems
- Shokri, Stronati, Song, Shmatikov (2017). Membership Inference Attacks Against Machine Learning Models. IEEE S&P. https://arxiv.org/abs/1610.05820
- Simonetto, Dyrmishi, Ghamizi, Cordy, Le Traon (2022). A Unified Framework for Adversarial Attack and Defense in Constrained Feature Space. IJCAI. https://www.ijcai.org/proceedings/2022/183
- Simonetto, Ghamizi, Cordy (2024). TabularBench: Benchmarking Adversarial Robustness for Tabular Deep Learning in Real-world Use-cases. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2408.07579
- Singh, Srikantha, Lakhanpal (2026). Cost-Sensitive Conformal Prediction and Human-in-the-Loop Abstention for Imbalanced High-Stakes Decision Support: A Multi-Domain Benchmark. Preprint, arXiv 2607.27143. https://arxiv.org/abs/2607.27143
- SR 11-7 (2011). Supervisory Guidance on Model Risk Management. Federal Reserve / OCC. https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm (superseded by SR 26-2, 2026-04-17: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm)
- Steinhardt, Koh, Liang (2017). Certified Defenses for Data Poisoning Attacks. NeurIPS. https://arxiv.org/abs/1706.03691
- Turpin, Michael, Perez, Bowman (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. NeurIPS. https://arxiv.org/abs/2305.04388
- Ustun, Spangher, Liu (2019). Actionable Recourse in Linear Classification. FAT*. https://arxiv.org/abs/1809.06514
- Vos, Verwer (2021). Efficient Training of Robust Decision Trees Against Adversarial Examples. ICML, PMLR 139. https://proceedings.mlr.press/v139/vos21a.html
- Vovk (2012). Conditional validity of inductive conformal predictors. ACML, PMLR 25 (journal version: Machine Learning 92, 2013). https://proceedings.mlr.press/v25/vovk12.html
- Wachter, Mittelstadt, Russell (2018). Counterfactual Explanations without Opening the Black Box: Automated Decisions and the GDPR. Harvard J. Law & Technology 31(2). https://arxiv.org/abs/1711.00399
- Wang et al. (2023). DecodingTrust: A Comprehensive Assessment of Trustworthiness in GPT Models. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2306.11698
- Wiseman, Shieber, Rush (2017). Challenges in Data-to-Document Generation. EMNLP. https://aclanthology.org/D17-1239/
- Yeom, Giacomelli, Fredrikson, Jha (2018). Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting. IEEE CSF. https://arxiv.org/abs/1709.01604
- Yurdakul, Naranjo (2020). Statistical properties of the population stability index. J. Risk Model Validation 14(4) (abstract and secondary citations only; full text paywalled). https://www.risk.net/journal-of-risk-model-validation/7725371/statistical-properties-of-the-population-stability-index
- Zadrozny, Elkan (2002). Transforming Classifier Scores into Accurate Multiclass Probability Estimates. KDD (DOI not verified). https://www.cs.cornell.edu/courses/cs678/2007sp/ZadroznyElkan.pdf
- Zhang, Harman, Ma, Liu (2019). Machine Learning Testing: Survey, Landscapes and Horizons. arXiv 1906.10742 (journal venue not verified). https://arxiv.org/abs/1906.10742
- Zytek, Pido, Alnegheimish, Berti-Equille, Veeramachaneni (2024). Explingo: Explaining AI Predictions using Large Language Models. arXiv 2412.05145 (IEEE BigData 2024 per the paper). https://arxiv.org/abs/2412.05145

**Not cited, could not be verified:** "Can reject inference ever work?" (attributed to Hand and Henley, 1993); the
authors and venue were not confirmed.

## Cross-audit corrections (26 December 2026)

A cross-audit check compared this audit with the other sprint audits, several of which ran or were merged after it.
The rows below are the changes it led to in this document; everything else is the audit's own text. EVALUATION-07,
POSITIONING-01, POSITIONING-03 and POSITIONING-M1 asked for no change here (this document's corrected A17-01 is the
reference, and it makes no baseline claim).

| Item | Where (section) | What changed | Source that decided it |
|---|---|---|---|
| ADVERSARIAL-14 | 4.1 (This project) | "the attacks are feasible by construction" replaced: the features match the edited row, but the edit need not be possible (as published, `split_transaction` invalid for every fraud, `consistent_dest` / `combined` for 81%); the counterfactual search's 53 published flips could not exist (41 set the recipient's booked balance, 12 send nothing); "only the full-stack counterfactual search targets the deployed decision" dated to this audit, since `adaptive_attack.py` also does | `docs/adaptive_red_team_report.md` RT-06, RT-07 and section 4.1 (E1); merge order on `worktree-sprint` (A17 in `85d8439`, the red team in `4e58709`) |
| ADVERSARIAL-14 | 4.2 (New) | "but it has not" now says it had not when this audit ran, and gives the red team's partial answer: the published hardening still catches realistic `small_amounts` 0.690 (champion 0.231) and protects against the adaptive attacker only with the champion's band (-22.6 points per fraud), but makes a fresh-mule transfer 31 points more likely to succeed; realistic hardening halves full-amount evasions (24% vs 44%), measured on the levers it was trained on | `docs/adaptive_red_team_report.md` section 4.1, RT-04, RT-05 and section 4.5 (E4) |
| ENGINEERING-03 | 4.7 (This project); 7 (row 22) | the facts are an allow-list of numeric fields plus `type`, restricted to five values since the LLM-01 fix; isolation is supported by construction for the identifier fields only, since free text in `type` reached the facts on the narrator path until that fix | `docs/llm_safety_red_team.md` section 1 (LLM-01) and its claims table |
