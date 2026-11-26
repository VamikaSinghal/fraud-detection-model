# Fraud Detection Model

[![ci](https://github.com/VamikaSinghal/fraud-detection-model/actions/workflows/ci.yml/badge.svg)](https://github.com/VamikaSinghal/fraud-detection-model/actions/workflows/ci.yml)

Fraud detection on the PaySim mobile-money dataset, built the way a model that affects real customers
should be built: a strong classifier, and then the work that asks whether it can be trusted.

Full design in [SPEC.md](SPEC.md); how the modules fit together in [ARCHITECTURE.md](ARCHITECTURE.md).
Generated model card in [MODEL_CARD.md](MODEL_CARD.md), datasheet in [DATASHEET.md](DATASHEET.md) and threat
model in [THREAT_MODEL.md](THREAT_MODEL.md).
Compiled write-up with every result in [REPORT.md](REPORT.md).

## What is in it

**Base pipeline.** Feature engineering from balance arithmetic plus leakage-safe account-history features
(what each destination and origin account did strictly before this transaction, vectorised over 6M rows),
an input validation gate, four classifiers compared on identical stratified splits (Logistic Regression,
Random Forest, HistGradientBoosting, XGBoost), a decision threshold chosen by business cost rather than
defaulting to 0.5, a feature-group ablation, an append-only experiment log, and a CLI that scores new transactions.

**Trustworthy-ML layer.** Each question below has a module, a report with numbers, and tests.

| Question | What the code does | Report |
|---|---|---|
| Can a fraudster evade it? | Five evasion attacks (partial drain, consistent books, small amounts, split transfers, combined). Measures recall under each, then retrains on attacked frauds and measures again. | `reports/robustness.md` |
| Is the score a probability? When should it defer to a human? | Isotonic calibration, ECE and Brier before/after, a cost-derived threshold, and an abstain band that routes uncertain cases to review within a review budget. | `reports/calibration.md` |
| Does it survive time? | Time-based split instead of random, population stability index per feature, day-by-day alert rate and recall through the held-out period. | `reports/drift.md` |
| Why this transaction? | SHAP global summaries and per-transaction reasons in log-odds, with a model-agnostic fallback. | `fraud-explain` |
| Can an LLM write the case note safely? | Claude writes an analyst note via structured output from the facts the model produced. A faithfulness check rejects any note that cites a number or a signal not in the evidence, or overrides the decision. | `fraud-narrate` |
| Does the model know what it doesn't know? | A bootstrap ensemble. Member disagreement is 250x higher on combined-attack frauds than on legitimate traffic, so it doubles as an evasion detector and a third way to abstain. | `reports/uncertainty.md` |
| Has it seen inputs like this before? | Out-of-distribution detection: an isolation forest for odd combinations plus a per-feature training envelope for values never seen. Either fires and the decision is forced to review. The report shows which shifts it catches (new currency scale, future dates) and which it misses. | `reports/ood.md` |
| What is the smallest change that flips the decision? | Counterfactual search with consistent books: recourse for wrongly flagged customers, and per-transaction fragility of detected frauds, baseline vs hardened model, and against the full deployed stack (review band plus OOD detector), which moves the boundary ten times further away. | `reports/counterfactual.md` |
| Does it leak who it was trained on? | Membership-inference audit (loss-threshold attack) per model, overall and on the fraud class, plus a random-forest leaf-size privacy/utility sweep. | `reports/privacy.md` |
| How long until anyone notices it broke? | A day-by-day replay of the test period with a population shift and an evasion shift, recording the detection lag of every label-free signal and of delayed labels, plus the review backlog under fixed analyst capacity. | `reports/replay.md` |
| Does the review queue teach the model its own blind spots? | A selective-labels simulation: five labelling policies over several retrains while new frauds use the evasion pattern. Labelling only what the model flags seals the blind spot; a random audit barely helps; the same budget spent on the model's near-misses recovers nearly the full-label result. | `reports/feedback.md` |
| How much of the operating point is policy, not model? | A cost-ratio sweep (threshold, recall, alert rate, review band) and an analyst-accuracy break-even: the review band only pays if reviewers beat the model on the cases it finds hard. | `reports/policy.md` |
| Can an analyst trust the reasons? | Explanation stability: top-reason overlap under a 1% input jitter for true and false positives, and agreement between the baseline and hardened models. | `reports/stability.md` |
| Do the reports describe the model that is actually deployed? | Artifact lineage: model and data fingerprints, write times of every report and JSON, stale and missing flags, a strict mode for CI. | `reports/lineage.md` |
| Can poisoned training data blind it to one fraud pattern? | Label-flip poisoning at several doses with per-pattern and headline metrics side by side, and a loss-based sanitisation defence with its cost in genuine rows. | `reports/poison.md` |
| What exactly was it trained on? | A datasheet (Gebru et al.) computed from the raw file and the splits, honest about simulator artefacts. | `DATASHEET.md` |
| May this retrain replace the one in production? | A release gate: champion vs challenger on feature contract, PR-AUC, recall, recall under attack, calibration error and FPR disparity, with stated tolerances, a promote/hold verdict and a rollback copy. | `reports/release.md` |
| Who bears the errors? | Segment audit: false-positive rate by transaction type, amount band, origin balance, destination and hour, with a 1.25x disparity flag, plus calibration parity (is the probability equally honest for every group?). PaySim has no demographics, and the report says so. | `reports/fairness.md` |
| Is the best model best on everything? | A trust scorecard: every saved model ranked on nine axes (accuracy, robustness, boundary distance, calibration, privacy, disparity, cost). No model dominates; the selected one loses on precision, boundary distance and privacy. | `reports/scorecard.md` |
| Can thresholds fix the disparity? | Per-segment threshold policies (global, FPR cap, per-segment cost) scored on cost, recall and disparity, so the trade is explicit. | `reports/threshold_policy.md` |
| Is there a guarantee behind "not sure"? | Class-conditional conformal prediction sets with a per-class coverage guarantee, compared to the isotonic band on review-rate vs cost. | `reports/conformal.md` |
| How do you watch it without labels? | A frozen reference of score and feature distributions; new batches get PSI checks and an alert-rate z-test with an ok/warn/alert verdict. | `fraud-monitor` |
| Are the safety mechanisms themselves tested? | A red-team corpus against the narrative gate (seven fabrication styles), a deletion test for the SHAP explanations, and a prompt-injection corpus planted in the input fields (isolation from the prompt, containment by the gate, rejection by the schema). The evals found three holes in the gate across two rounds; each is fixed and the report shows before and after. | `reports/safety_evals.md` |
| Is it documented honestly? | A model card generated from the artifacts, with sections that say "not run" rather than disappearing. | `MODEL_CARD.md` |
| What does a decision cost in milliseconds? | An in-process benchmark of the API: latency percentiles with and without SHAP reasons, batch throughput, with the attachments present named so runs can be compared. | `reports/bench.md` |
| Who can hurt it, and what is left? | A threat model generated from the artifacts: seven adversaries, each with capability, surface, the measured number, mitigations and residual risk. | `THREAT_MODEL.md` |
| Can it be served? | FastAPI with pydantic validation, optional API-key auth, three-way decisions, an evasion-risk flag from ensemble disagreement, SHAP reasons on request, a privacy-safe request log, and a `/monitor` endpoint that runs the drift check on recent traffic. Dockerfile. | `fraud_detection/api.py` |
| Can a reviewer read it in one sitting? | `fraud-report` compiles an executive summary from every artifact plus all reports into one file. | `REPORT.md` |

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

## What the synthetic smoke run shows

These numbers are from the synthetic data and exist to show the shape of the results, not to claim performance.
Real PaySim numbers land in the reports once `make data` has been run.

- **Accuracy is a lie here.** Every model scores 99.6%+ accuracy. Logistic Regression's PR-AUC is 0.35.
- **Balance arithmetic is the backbone.** Removing the balance-error features drops test PR-AUC from
  0.85 to 0.47. Account-history features are the next most valuable group (0.08 PR-AUC).
- **The model is evadable.** Combining two cheap tricks (leave some balance behind, keep the destination's
  books consistent) drops the booster's recall from 0.84 to 0.21. Adversarial training lifts it back to 0.59,
  at the price of about 50% more false positives.
- **Deferring helps.** Sending 0.15% of traffic to a human reviewer cuts the cost of automatic mistakes by a third.
- **Time-based evaluation holds.** PR-AUC on the temporal split matches the random split, and no feature
  drifts, which is what you expect from a stationary simulator and what you should verify on real data.
- **Weighting and thresholding are different levers.** Cost-ratio sample weights plus a tuned threshold
  give the lowest test cost (99 vs 117 for balanced weights). Using 0.5 as the threshold costs up to 24 units.
- **The ensemble knows when it is being fooled.** Five bootstrap members agree on legitimate traffic and
  disagree sharply on attacked frauds: 55% of combined-attack frauds exceed the disagreement cutoff versus 0.1% of legit.
- **Guarantees cost coverage.** Conformal sets at alpha 0.2 send 1.1% of traffic to review and cut
  auto-decision cost to 43; the cost-tuned isotonic band sends 0.15% at cost 91. The report plots the curve.
- **The gate needed testing.** The first red-team run caught 71% of fabricated case notes: invented
  small counts and number-free fabricated context slipped through. After the fix it catches 100% and
  still rejects no faithful note. Explanations pass a deletion test (top feature: 5.6x a random one).
- **Errors are not spread evenly.** False positives concentrate on large TRANSFERs (3.9x the overall
  false-positive rate), which is where fraud lives, but also where legitimate customers get frozen.
- **Novelty is a risk signal.** The OOD detector flags 0.9% of test traffic; those rows are 50x as likely
  to be fraud as the rest. It catches a 100x currency rescale and dates past the training window outright, and
  mostly misses a payment-to-customer pattern, which the report says.
- **The boundary is close.** Half of the detected frauds can be hidden by a single consistent edit under 10%
  (usually how the destination books the balance). Adversarial training nearly triples the median edit needed.
- **Trees memorise frauds.** Membership inference identifies the random forest's training frauds with AUC 0.75;
  the booster leaks far less (0.54), and larger forest leaves remove most of the leak at no PR-AUC cost.
- **The gate holds the hardened model.** It is more robust (attack recall 0.55 -> 0.66) but loses 5 points of
  PR-AUC and widens the false-positive disparity, so the release gate says hold, with reasons.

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
  threat_model.py  THREAT_MODEL.md generator
  bench.py         API latency and throughput benchmark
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
notebooks/         01_eda, 02_features, 03_modeling, 04_trust, 05_trust_layer (reads the artifacts)
tests/             58 tests: features, splits, end-to-end pipeline, every trust module, the API
reports/           markdown reports; figures/ is generated and git-ignored
```

## Resume summary

Built an end-to-end fraud-detection system in Python (pandas, scikit-learn, XGBoost, SHAP, FastAPI) on 6M
PaySim transactions with 0.13% fraud, with leakage-safe account-history features and a feature ablation.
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
