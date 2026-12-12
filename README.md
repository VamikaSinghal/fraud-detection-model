# Fraud Detection Model

[![ci](https://github.com/VamikaSinghal/fraud-detection-model/actions/workflows/ci.yml/badge.svg)](https://github.com/VamikaSinghal/fraud-detection-model/actions/workflows/ci.yml)

Fraud detection on the PaySim mobile-money dataset, built the way a model that affects real customers
should be built: a strong classifier, and then the work that asks whether it can be trusted.

Full design in [SPEC.md](SPEC.md); how the modules fit together in [ARCHITECTURE.md](ARCHITECTURE.md); why the main
choices were made in the [decision records](docs/adr/README.md).
Generated model card in [MODEL_CARD.md](MODEL_CARD.md), datasheet in [DATASHEET.md](DATASHEET.md) and threat
model in [THREAT_MODEL.md](THREAT_MODEL.md).
Compiled write-up with every result in [REPORT.md](REPORT.md).

## What is in it

**Base pipeline.** Feature engineering from balance arithmetic plus leakage-safe account-history features
(what each destination and origin account did strictly before this transaction, vectorised so the full 6M-row
PaySim file is feasible), an input validation gate, three classifiers compared on identical stratified splits
(Logistic Regression, Random Forest, HistGradientBoosting; XGBoost joins when libomp is installed), a decision
threshold chosen by business cost rather than
defaulting to 0.5, a feature-group ablation, an append-only experiment log, and a CLI that scores new transactions.

**Trustworthy-ML layer.** Each question below has a module, a report with numbers, and tests.

| Question | What the code does | Report |
|---|---|---|
| Can a fraudster evade it? | Five evasion attacks (partial drain, consistent books, small amounts, split transfers, combined). Measures recall under each, then retrains on attacked frauds and measures again. | `reports/robustness.md` |
| Is the score a probability? When should it defer to a human? | Isotonic calibration, ECE and Brier before/after, a cost-derived threshold, and an abstain band that routes uncertain cases to review within a review budget. | `reports/calibration.md` |
| Does it survive time? | Time-based split instead of random, population stability index per feature, day-by-day alert rate and recall through the held-out period. | `reports/drift.md` |
| Why this transaction? | SHAP global summaries and per-transaction reasons in log-odds, with a model-agnostic fallback. | `fraud-explain` |
| Can an LLM write the case note safely? | Claude writes an analyst note via structured output from the facts the model produced. A faithfulness check rejects any note that cites a number or a signal not in the evidence, or overrides the decision. | `fraud-narrate` |
| Does the model know what it doesn't know? | A bootstrap ensemble. Members disagree far more on attacked frauds than on legitimate traffic, but the independent audit found the disagreement adds little beyond the score itself, so it is not established as an evasion detector (audit AUD-11). | `reports/uncertainty.md` |
| Has it seen inputs like this before? | Out-of-distribution detection: an isolation forest for odd combinations plus a per-feature training envelope for values never seen. Either fires and the decision is forced to review. The report shows which shifts it catches (a new currency scale) and which it misses. Time-index and cumulative features are excluded from the envelope so later traffic is not flagged by date alone (audit AUD-04). | `reports/ood.md` |
| What is the smallest change that flips the decision? | Counterfactual search with consistent books: recourse for wrongly flagged customers, and per-transaction fragility of detected frauds, baseline vs hardened model, and against the full deployed stack (review band plus OOD detector), which moves the boundary ten times further away. | `reports/counterfactual.md` |
| Does it leak who it was trained on? | Membership-inference audit (loss-threshold attack) per model, overall and on the fraud class, plus a random-forest leaf-size privacy/utility sweep. | `reports/privacy.md` |
| How long until anyone notices it broke? | A day-by-day replay of the test period with a population shift and an evasion shift, recording the detection lag of every label-free signal and of delayed labels, plus the review backlog under fixed analyst capacity. | `reports/replay.md` |
| Does the review queue teach the model its own blind spots? | A selective-labels simulation: five labelling policies over several retrains while new frauds use the evasion pattern. In a single run, labelling only flagged rows learns the new pattern less well than full labels and a targeted audit sits close to full labels, but the policies' 95% intervals overlap, so no ranking is established yet (audit AUD-17). | `reports/feedback.md` |
| How much of the operating point is policy, not model? | A cost-ratio sweep (threshold, recall, alert rate, review band) and an analyst-accuracy break-even: the review band only pays if reviewers beat the model on the cases it finds hard. | `reports/policy.md` |
| Can an analyst trust the reasons? | Explanation stability: top-reason overlap under a 1% input jitter for true and false positives, and agreement between the baseline and hardened models. | `reports/stability.md` |
| Do the reports describe the model that is actually deployed? | Artifact lineage: model and data fingerprints, write times of every report and JSON, stale and missing flags, a strict mode for CI. | `reports/lineage.md` |
| Can poisoned training data blind it to one fraud pattern? | Label-flip poisoning at several doses with per-pattern and headline metrics side by side, and a loss-based sanitisation defence with its cost in genuine rows. | `reports/poison.md` |
| What exactly was it trained on? | A datasheet (Gebru et al.) computed from the raw file and the splits, honest about simulator artefacts. | `DATASHEET.md` |
| May this retrain replace the one in production? | A release gate: champion vs challenger on feature contract, PR-AUC, recall, recall under attack, calibration error and FPR disparity, with stated tolerances, a promote/hold verdict and a rollback copy. | `reports/release.md` |
| Who bears the errors? | Segment audit: false-positive rate by transaction type, amount band, origin balance, destination and hour, with a 1.25x disparity flag, plus calibration parity (is the probability equally honest for every group?). PaySim has no demographics, and the report says so. | `reports/fairness.md` |
| How sure are the numbers? | Bootstrap 95% intervals for every headline metric and the spread across training seeds. On the synthetic split the PR-AUC interval is 0.14 wide, so the release gate marks margins inside the paired-bootstrap noise and says "not shown to be worse" instead of "worse". | `reports/confidence.md` |
| Is the best model best on everything? | A trust scorecard: every saved model ranked on nine axes (accuracy, robustness, boundary distance, calibration, privacy, disparity, cost). No model dominates; the selected one loses on precision, boundary distance and privacy. | `reports/scorecard.md` |
| Can thresholds fix the disparity? | Per-segment threshold policies (global, FPR cap, per-segment cost) scored on cost, recall and disparity, so the trade is explicit. | `reports/threshold_policy.md` |
| Is there a guarantee behind "not sure"? | Class-conditional conformal prediction sets with a per-class coverage guarantee, compared to the isotonic band on review-rate vs cost. | `reports/conformal.md` |
| How do you watch it without labels? | A frozen reference of score and feature distributions; new batches get PSI checks and an alert-rate z-test with an ok/warn/alert verdict. | `fraud-monitor` |
| Are the safety mechanisms themselves tested? | A red-team corpus against the narrative gate (seven fabrication styles), a deletion test for the SHAP explanations, and a prompt-injection corpus planted in the input fields (isolation from the prompt, containment by the gate, rejection by the schema). The corpus is hand-written and in-sample, and the audit found realistic faithful notes the gate wrongly rejected (fixed, AUD-05); evaluation on real model output is still open (AUD-24). | `reports/safety_evals.md` |
| Is it documented honestly? | A model card generated from the artifacts, with sections that say "not run" rather than disappearing. | `MODEL_CARD.md` |
| What does a decision cost in milliseconds? | An in-process benchmark of the API: latency percentiles with and without SHAP reasons, batch throughput, with the attachments present named so runs can be compared. | `reports/bench.md` |
| Who can hurt it, and what is left? | A threat model generated from the artifacts: seven adversaries, each with capability, surface, the measured number, mitigations and residual risk. | `THREAT_MODEL.md` |
| Can it be served? | FastAPI with pydantic validation, optional API-key auth, three-way decisions, an evasion-risk flag from ensemble disagreement, SHAP reasons on request, request IDs and the model fingerprint on every response, a privacy-safe request log, a `/version` route and a `/monitor` endpoint that runs the drift check on recent traffic. Dockerfile. | `fraud_detection/api.py` |
| Can a reviewer read it in one sitting? | `fraud-report` compiles an executive summary from every artifact plus all reports into one file; `fraud-site` builds the same content as a single self-contained HTML page with every figure embedded. | `REPORT.md`, `site/index.html` |

## Quick start

```bash
make setup                                   # uv venv (Python 3.11) + all extras
make data                                    # needs ~/.kaggle/kaggle.json; downloads PaySim
make splits && make train && make evaluate   # base pipeline -> reports/results.md (validates input first)
make tune                                    # random search on validation; fraud-train applies the winner
make ablation                                # which feature groups carry the signal -> reports/ablation.md
make experiments                             # cost-sensitive weighting vs thresholding; learning curve
make runs                                    # experiment log: every training run with git sha and metrics
make trust                                   # every trust module, then MODEL_CARD.md and REPORT.md
make release CHALLENGER=models/hardened.joblib  # champion vs challenger gate; add PROMOTE=1 to act on a pass
make replay && make feedback && make poison   # time-to-detect, selective-labels loop, data poisoning (slow)
make scorecard                               # every saved model on nine trust axes
make threat-model && make bench              # THREAT_MODEL.md from the artifacts; API latency and throughput
make site                                    # site/index.html: every report and figure in one offline page
make lineage STRICT=1                        # fail if any report predates the current model or data
make narrate INPUT=some.csv                  # template case notes; add LLM=1 with ANTHROPIC_API_KEY set
make monitor BATCH=some.csv                  # label-free drift verdict for a new batch
make serve                                   # http://localhost:8000/docs   (make docker for the image)
make demo                                    # Streamlit: score a transaction, see decision, SHAP, case note
make test
```

No Kaggle account yet? `make synth` writes a 300k-row PaySim-shaped synthetic CSV; then
`make splits INPUT=data/raw/synthetic.csv` and continue from `make train`.

XGBoost needs the OpenMP runtime on macOS (`brew install libomp`); without it the other three models still run.

## What the current run shows

The bullets below are regenerated by `fraud-report` from the artifacts, so they cannot drift from the reports.
They describe whatever data the artifacts were produced from; the first line says which.

<!-- summary:start -->
_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

- **Model.** `hist_gradient_boosting` wins on validation PR-AUC; on the test split it reaches PR-AUC 0.8887, precision 0.5761 and recall 0.9138 at a cost-tuned threshold of 0.6053.
- **Confidence.** With 58 test frauds the PR-AUC 95% interval is [0.81, 0.95] and recall's is [0.83, 0.98]; differences smaller than that are noise.
- **Scorecard.** Across 3 models no single one dominates; `hist_gradient_boosting` is best on 6 of 9 axes and loses on precision, boundary distance, privacy (MI AUC).
- **Tuning.** Hyperparameters come from a seeded random search on the validation split (`reports/tuning.md`).
- **Features.** Most load-bearing group: `balance_errors` (-0.408 PR-AUC when removed); account-history features are computed from strictly earlier transactions only.
- **Training.** Lowest test cost from `balanced` weighting with a `tuned` threshold (89).
- **Evasion.** `small_amounts` cuts recall from 91% to 22%; adversarial training recovers it to 78%.
- **Fragility.** 49% of detected frauds can be hidden with consistent edits under 10% relative change (median distance 0.103 -> 0.291 after hardening).
- **Uncertainty.** A 5-member bootstrap ensemble disagrees 80x more on combined-attack frauds than on legitimate traffic (PR-AUC 0.889 as an ensemble).
- **Novelty.** The OOD detector flags 0.88% of test traffic for review; it catches currency_x100, combined_attack and misses far_future, payment_to_customer, corrupted_balances.
- **Calibration.** ECE 0.0019 -> 0.0002; a review band of [0.009, 0.900) sends 0.30% of traffic to a human.
- **Policy.** The review band pays only if analysts beat 85% accuracy on its cases (the model alone: 70%); the FN:FP ratio moves recall and alert rate without retraining (`reports/policy.md`).
- **Conformal.** At alpha 0.02, class coverage legit 0.981 / fraud 0.966 with 0.60% ambiguous sets.
- **Poisoning.** 1.00% label-flipped CASH_OUT rows take that pattern's recall 0.84 -> 0.66 while PR-AUC moves 0.889 -> 0.746.
- **Time to detect.** Population shift: monitor lag 0 days. Evasion shift: only ood_rate, review, backlog grows react.
- **Feedback loop.** Recall on the new fraud pattern after 4 retrains: 0.72 with full labels vs 0.62 labelling only what the model flags; a targeted audit of unflagged near-misses gets 0.71.
- **Time.** Temporal-split PR-AUC 0.9381 vs random-split 0.8887; largest feature PSI 0.015.
- **Segments.** 5 of 5 segments exceed the 1.25x false-positive disparity line: type, amount_band, origin_balance, destination, hour_band. PaySim has no demographics; this is an operational audit.
- **Thresholds.** Capping per-segment FPR moves disparity 4.19 -> 2.84 at cost 89 -> 124; not applied by default.
- **Privacy.** Membership inference identifies training frauds with AUC 0.751 for `random_forest` (0.5 = none); the served `hist_gradient_boosting` scores 0.538.
- **Release gate.** `models/hardened.joblib` vs champion: **hold** (test PR-AUC: 0.8345 vs champion 0.8887; recall at own threshold: 0.8621 vs champion 0.9138; worst FPR disparity: 5.8795 vs champion 4.1869).
- **Explanations.** Top reason survives a 1% jitter 70% of the time; baseline and hardened models agree on it 18% of the time.
- **Lineage.** Model fingerprint `32dbb8fc4dbd2364`; every artifact postdates the current model and data.
- **Safety mechanisms.** The narrative faithfulness gate catches 100% of fabricated case notes and rejects 0% of faithful ones; the explanation deletion test gives a top-5 vs random ratio of 2.1; 0 of 6 injection payloads reach the LLM.

<!-- summary:end -->

## Multi-dataset benchmark

The question: how much of the performance, and of the trust conclusions, survives when the data-generating process
changes? `fraud-benchmark` runs one fixed model configuration on four datasets. Each is labelled by what it actually
is (`docs/dataset_provenance.md`):

| Dataset | What it is |
|---|---|
| `ulb_creditcard` | **real** card transactions, PCA-anonymized, 2 days (OpenML 1597) |
| `baf_base` | **synthetic from real** account applications, 8 months (Feedzai BAF, OpenML mirror) |
| `handbook_sim` | **synthetic**, a re-implementation of the Fraud Detection Handbook simulator |
| `synthetic_paysim` | **synthetic**, this project's own generator |

Each dataset gets temporal, entity-grouped and random splits with separate validation and calibration data. Every
test set is frozen by hash, and every run writes a manifest with data fingerprints, code version, seeds, feature
schemas and configs. PaySim and IEEE-CIS are registered but need Kaggle credentials, so they produce no numbers until
supplied.

What it found (run `benchmark-v1`; full tables in `reports/benchmark_datasets.md` and
`reports/benchmark_transfer.md`):

- **Robust everywhere, including on real data.** Isotonic calibration on a held-out split improves Brier score, and
  abstaining on the least-certain 5% lowers the error rate. Both hold with intervals excluding zero on all four
  datasets.
- **Inconclusive at these test sizes.** Whether a random split overstates performance, whether the cost-tuned
  threshold beats 0.5, and whether performance decays inside the test window. The real dataset has 75 test frauds.
- **Contradicted.** PR-AUC is not stable across seeds on the real data or on this project's generator (sd 0.02 and
  0.05).
- **Performance is a property of the dataset.** The same model gets test PR-AUC from 0.19 to 0.84 across datasets.
- **Little transfers.** The features that mean the same thing everywhere (relative amount, time of day, entity
  activity) keep almost none of each model's signal. Warm-start fine-tuning across datasets mostly hurts; using the
  source model's score as a feature is harmless but does not help.

```bash
uv run fraud-benchmark download
```

```bash
uv run fraud-benchmark run benchmarks/configs/benchmark.toml
```

## Defense evaluation

`fraud-defense` asks which defenses work, which fail, which are redundant and which only work under unrealistic
assumptions. It is not set up to show that defenses work, and it can conclude that the plain model is best. Thirteen
defenses (adversarial training, robust features, calibration, segment thresholds, abstention, conformal sets,
ensemble disagreement, OOD detection, human review, data cleaning, targeted audits, drift detection, release gates)
are tested on the four benchmark datasets against seven threat models and a white-box bound: no attack, a random
playbook, a defense-aware single evasion, adaptive attackers with a small budget, with realistic constraints, without
knowledge of the defenses (otherwise identical, so the gap is the value of that knowledge) and without constraints.
The attacker knows the model family, the features, the thresholds, the defenses and the monitoring. It does not
know the training data, the seeds, or individual review outcomes. Attacks edit raw transactions (split, delay,
reroute to a fresh mule, take less, imitate a legitimate applicant), and features are recomputed against the real
history. Deferral defenses share one review capacity, which each system uses only where it pays.

The design is staged rather than exhaustive: each defense alone, then a 128-run resolution VI fraction of the 512
combinations for main effects and two-factor interactions, then confirmation and leave-one-out ablations on seeds the
selection never saw. Every comparison is a paired cluster bootstrap interval (a compromised terminal, customer or
mule account resamples as one unit) with Holm correction and the same sign required on every seed where the system
changed anything. Two further experiments test the assumptions behind it: `fraud-defense sweep` varies the review
numbers the main run fixes (the analysts' catch rate, the step-up challenge's stop rate, the review capacity), and
`fraud-defense rounds` retrains adversarial training over several rounds against an attacker who re-adapts each time.
Results: `docs/defense_comparison.md` and `docs/defense_ablation_report.md`; every number in them is in
`defenses/results/defense-v2/analysis.json`.

Findings of the `defense-v2` run (four datasets; 3 screening seeds and 5 confirmation seeds each, 2 on BAF, whose
data holds only eight disjoint blocks). Its 20 seeds shared with the earlier `defense-v1` run reproduce bit for bit.
The reports derive every label from a rule printed next to it:

- Against the plain model, the realistic adaptive attacker moves 99% of attacked fraud value on the BAF suite, 98% on
  the handbook simulation and 84% on the PaySim-shaped data, and on BAF and the handbook simulation the plain model
  then costs more than allowing every transaction. ULB, the only real dataset, is attack-inert, so no attack result
  rests on real data.
- The best single defenses are human review on clean traffic and under three of four distribution shifts,
  adversarial training against the playbook and the limited-budget attacker, conformal prediction against the
  defense-aware, unaware and realistic adaptive attackers, and robust features against the unconstrained one. The
  largest effect is adversarial training on the PaySim-shaped data (−59% under the realistic attacker); it costs 65%
  more on the handbook simulation when amounts inflate by half, and knowing the defenses defeats it there.
- Segment thresholds and targeted audits show no measurable benefit. Calibration, abstention and ensemble
  disagreement raise cost on BAF under the realistic attacker, and release gates make their own decisions worse on
  the handbook simulation and ULB. Calibration adds nothing over re-tuning the threshold on the same recent data.
- With five confirmation seeds the full stack beats the plain model in 4 of 9 cells (7 of 9 with two seeds). The
  price sheet recommends a combination over the plain model on the PaySim-shaped data and on the handbook
  simulation's clean traffic; on BAF the realistic-attack pick is a priced trade-off and the others are no better
  than the plain model. Several selected systems carry an ensemble or isolation forest that never defers anything.
- The deferral defenses work only under favourable review numbers: with a step-up challenge that stops 80% of
  deferred frauds instead of 50%, abstention and conformal prediction help on all three attackable datasets, while at
  20% abstention stops deferring and neither helps; human review helps only with analysts who stop 90% of what they
  review, not 50% or 70%.
- Retraining in rounds keeps paying on the PaySim-shaped data (the attacker's take falls from 54% after one round to
  25% after three, at no clean-traffic cost) but shows no measurable change on BAF and the handbook simulation.

```bash
make defense
```

## Operations simulation

`fraud-opsim` asks under what operating conditions each decision policy is the better choice. It simulates a fraud
operation day by day: customers who may leave after a decline or a hold, five fraudster archetypes that learn from
what gets through, a new fraud pattern switched on at a known day, a review team with a fixed capacity, a shift,
fatigue, errors and an explicit overflow rule, labels from reviews, chargebacks, complaints and audits that arrive
late and are sometimes wrong, label-free monitoring, and retraining only from labels that have arrived. Ten policies
(static threshold, cost threshold, review band, abstention, conformal sets, OOD review, ensemble disagreement,
random and targeted audits, and a cost-aware hybrid) share one review team and face the same customers and the same
fraud draws. Everything about people and time is assumed rather than measured and is swept in a sensitivity
analysis; a replica run checks that, on traffic built like the training data, the simulator reproduces the
repository's own test-split recall and precision. Method, assumptions, results and limitations:
`docs/operations_simulation.md`; every number is in `opsim/results/full/`.

```bash
uv run fraud-opsim run --config opsim/configs/smoke.toml      # a couple of minutes; needs the saved bundles
uv run fraud-opsim report --config opsim/configs/smoke.toml
```

Findings of the `full` run (nine scenarios x five seeds, a one-at-a-time sensitivity analysis and a 54-cell
factorial; all simulated, under assumptions the doc lists one by one):

- Deciding on the calibrated probability and reviewing only the cases where a review is worth its cost
  (abstention, or the hybrid that adds a budget) is within 5% of the cheapest policy in all nine scenarios. The
  two cannot be told apart; the simpler abstention is the recommended choice. They use about a third of the review
  team and win on customer friction, not on fraud caught.
- The static threshold costs 1.3-1.9 times as much, mostly because it is not refitted when the model is: after a
  retrain it declines about four times as many legitimate payments as before.
- Policies that fill the review team (random and targeted audits, OOD review) pay for every hold; OOD review flags
  twice the team's capacity and ends up approving, through the overflow rule, frauds its threshold would have
  declined. The saved conformal bundle declines everything above a score of 0.01 and is last everywhere.
- The cheapest policies are the slowest to notice a new fraud pattern (about four weeks, after a retrain), and with
  slow chargebacks they catch only 2-5% of it within two months; OOD review and ensemble disagreement find a
  large new wave within a week.
- Across a 54-cell factorial (team size, fraud rate, cost of a missed fraud, adaptation), abstention or the hybrid
  is within 5% of the cheapest in 45 cells, and no single assumption in the sensitivity analysis puts abstention more
  than 8% above it. Three conditions change the choice: a small team (about five reviews a day), where the hybrid's
  automatic fallback for cases nobody can reach beats abstention by 8%; common fraud that is cheap to miss, where a
  cost threshold with no reviews does as well; and common, expensive, fast-adapting fraud, where a targeted audit of
  the model's near misses wins because the calibrated policies leave reviewers idle while the calibrator lags (but
  not once each missed fraud is priced by its amount).

## Red-team study

`fraud-redteam` attacks the system with attacks that respect the ledger. The attacker chooses the transaction type,
how much to take, how to split it, when, and which mule receives it; the ledger decides every balance, history count
and feature, and a validator rejects anything that could not happen (invalid attacks are reported as invalid, never
dropped). Eight decision systems, from the model alone to the deployed stack with review, OOD and ensemble gates and
real-time origin rules, face attacks at four knowledge tiers: an ordinary gang, an organised gang with months of
probing or a look-alike dataset, an insider with the models, and impossible feature-space edits as a bound. An online
attacker learns over a month from delayed victim reports, another floods the review queue, and the label-free monitor
is checked for whether it notices. Results, the most realistic dangerous attack and what would stop it:
`docs/red_team_report.md`; every attack's threat model and the review of the older attacks:
`docs/red_team_threat_models.md`.

```bash
uv run fraud-redteam run --config redteam/configs/redteam.toml
```

```bash
uv run fraud-redteam report --name redteam-v2
```

## Layout

```
src/fraud_detection/
  config.py        paths, seed, split ratios, cost weights
  data.py          load raw CSV, drop leakage column, stratified splits -> parquet
  features.py      balance-error, ratio, time and merchant features (pure functions)
  sequence.py      leakage-safe per-account history (prior txns, prior amount, trailing window)
  schema.py        input validation gate
  ablation.py      feature-group ablation
  experiments.py   cost-sensitive weighting vs thresholding; learning curve
  tune.py          seeded random hyperparameter search on validation
  report.py        compiles REPORT.md from every artifact
  uncertainty.py   bootstrap ensemble: disagreement under attack, abstention
  ood.py           out-of-distribution detection (isolation forest + feature envelope), forces review
  counterfactual.py smallest consistent edit that flips a decision: recourse and fragility
  privacy.py       membership-inference audit and leaf-size privacy/utility sweep
  release.py       champion vs challenger release gate with promote/hold and rollback
  replay.py        day-by-day replay with injected shifts: detection lag per signal, review backlog
  feedback.py      selective-labels retraining loop under five labelling policies
  policy.py        cost-ratio sweep and analyst-accuracy break-even for the review band
  stability.py     explanation stability under input jitter and across models
  lineage.py       model/data fingerprints; stale and missing artifact check
  scorecard.py     every saved model ranked on nine trust axes
  confidence.py    bootstrap intervals, seed variance, paired bootstrap for the gate
  threat_model.py  THREAT_MODEL.md generator
  bench.py         API latency and throughput benchmark
  site.py          self-contained HTML results site
  benchmark/       multi-dataset benchmark: registry, loaders, schema guard, splits, metrics, runner, reports, CLI
  poison.py        label-flip data poisoning at several doses, loss-based sanitisation
  datasheet.py     DATASHEET.md generator (Gebru et al.)
  thresholds.py    per-segment threshold policies as a fairness lever
  runlog.py        append-only experiment log
  train.py         fit all models, rank by validation PR-AUC, save joblib bundles
  evaluate.py      cost-tuned thresholds, test metrics, figures, results table
  predict.py       score a CSV (probability, calibrated probability, legit/review/fraud)
  synth.py         PaySim-shaped synthetic data for running without Kaggle
  adversarial.py   evasion attacks, robustness report, adversarial training
  calibration.py   isotonic calibration, ECE/Brier, cost threshold, human-review band
  drift.py         temporal split, PSI, daily monitoring
  explain.py       SHAP global figures and per-transaction reasons
  narrate.py       LLM/template case notes with a faithfulness check
  fairness.py      segment audit of false-positive disparity
  conformal.py     class-conditional conformal prediction sets
  monitor.py       label-free batch monitoring against a frozen reference
  safety_evals.py  red-team the narrative gate; deletion test; prompt-injection corpus
  dashboard.py     Streamlit demo
  model_card.py    MODEL_CARD.md generator
  api.py           FastAPI scoring service (Dockerfile at the root)
docs/adr/          ten architecture decision records
docs/              independent audit, dataset provenance
benchmarks/        configs, dataset lock file, frozen test splits, results with manifests
notebooks/         01_eda, 02_features, 03_modeling, 04_trust, 05_trust_layer (reads the artifacts)
tests/             106 tests: features, splits, end-to-end pipeline, every trust module, the API, the LLM path with a fake client, property-based invariants, the benchmark
reports/           markdown reports; figures/ is generated and git-ignored
```

## Resume summary

Built an end-to-end fraud-detection system in Python (pandas, scikit-learn, SHAP, FastAPI) for the PaySim
mobile-money dataset (developed and evaluated so far on a 300k-row synthetic stand-in with the same schema and
0.13% fraud), with leakage-safe account-history features and a feature ablation, and commissioned an independent
audit of its own claims (`docs/independent_audit.md`).
Beyond the classifier: an evasion-attack suite with adversarial
training, isotonic calibration with a cost-optimal human-review abstain band, time-based drift monitoring,
SHAP explanations and counterfactual recourse, conformal prediction sets, bootstrap-ensemble uncertainty that
doubles as an evasion detector, out-of-distribution detection that forces human review, a segment fairness audit
with per-segment threshold policies, label-free production monitoring, a membership-inference privacy audit,
LLM-written case notes gated by an automated faithfulness check that is itself red-teamed and injection-tested,
a champion/challenger release gate with artifact lineage checks, a streaming replay that measures time-to-detect,
a selective-labels feedback-loop study with a targeted-audit remedy, a data-poisoning study with a sanitisation
defence, decision-policy and explanation-stability analyses, a generated model card, datasheet and threat model,
a Streamlit demo and a benchmarked FastAPI service with Dockerfile. CI on GitHub Actions.
