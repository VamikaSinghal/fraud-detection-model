"""The defense registry: what each defense is for and what it needs, before any experiment runs.

Questions 1-4 of the evaluation (threat addressed, assumptions, information required, availability at inference
time) are answered here from the design of each defense. Questions 5-12 (latency, operational cost, false positives,
recall, adaptive adversaries, other datasets, distribution shift, a defense-aware attacker) are measured by the runner
and answered in the reports from results, never written by hand.

Decision-time defenses are factors of the factorial design (`factor` is the letter). Process defenses protect how the
model is trained, monitored and released; each has its own experiment in `process.py`.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Defense:
    key: str
    title: str
    layer: str  # decision | process
    factor: str | None
    threat: str  # Q1
    assumptions: str  # Q2
    information: str  # Q3
    at_inference: str  # Q4
    mechanism: str

    def to_dict(self) -> dict:
        return asdict(self)


DEFENSES: dict[str, Defense] = {d.key: d for d in (
    Defense("adversarial_training", "Adversarial training", "decision", "A",
            threat="Evasion: frauds edited to look legitimate.",
            assumptions="The red team's action space covers the attacker's; one round of augmentation is enough; the "
                        "attacker does not adapt to the retrained model (tested: it does).",
            information="Training frauds, the attack surface, and the model itself (white-box red team).",
            at_inference="Yes: nothing extra at inference; the cost is at training time.",
            mechanism="Per training fraud, the best realistic plan (effort within the realistic budget) against the "
                      "defender's own model; its pieces are added as frauds and the model is refit."),
    Defense("robust_features", "Robust feature engineering", "decision", "R",
            threat="Evasion through features the attacker sets cheaply.",
            assumptions="The judgement of which features are attacker-controlled is right; the removed signal is "
                        "replaced by aggregates the attacker cannot game cheaply.",
            information="Feature provenance (who controls each field) and history aggregates.",
            at_inference="Yes: the added aggregates come from the same account-history store as the native ones.",
            mechanism="Drop time-of-day (history datasets), the amount (ULB, its only lever), or the self-reported "
                      "application fields (BAF); add split- and mule-revealing aggregates (24h amount totals, 1h "
                      "velocity, amount relative to the account's history)."),
    Defense("calibration", "Calibration", "decision", "C",
            threat="Miscalibrated scores leading to cost-suboptimal decisions.",
            assumptions="The calibration partition is exchangeable with deployment traffic.",
            information="A labelled calibration partition.",
            at_inference="Yes: one monotone lookup.",
            mechanism="Isotonic regression on the calibration partition; block at the Bayes threshold "
                      "c_fp / (c_fn + c_fp) instead of a threshold tuned on validation."),
    Defense("segment_thresholds", "Segment-specific thresholds", "decision", "S",
            threat="One threshold that is wrong for heterogeneous segments.",
            assumptions="Each segment has enough labelled frauds to tune its own threshold; segments are stable.",
            information="A segment label at inference (payment type, or amount quintile).",
            at_inference="Yes.",
            mechanism="Per-segment cost-tuned thresholds on validation where a segment has at least 10 frauds; "
                      "per-segment conformal tables when combined with conformal sets."),
    Defense("abstention", "Abstention", "decision", "B",
            threat="Errors concentrated near the decision boundary.",
            assumptions="Uncertain scores carry most errors; something better than the model resolves deferred "
                        "cases (here a step-up challenge, or analysts with human review).",
            information="The model score.",
            at_inference="Yes, but deferred transactions wait for their resolution.",
            mechanism="Defer the highest raw scores below the block rule, up to the deferral budget."),
    Defense("conformal", "Conformal prediction", "decision", "Q",
            threat="Overconfident automatic decisions.",
            assumptions="Calibration and deployment data are exchangeable (false under drift and under attack).",
            information="A labelled calibration partition.",
            at_inference="Yes.",
            mechanism="Class-conditional conformal sets; set {1} blocks, {0} allows, ambiguous or empty sets defer; "
                      "the miscoverage level is chosen on validation for cost within the deferral budget."),
    Defense("ensemble_disagreement", "Ensemble disagreement", "decision", "E",
            threat="Inputs where the model's knowledge is thin (epistemic uncertainty).",
            assumptions="Disagreement among bootstrap members marks errors beyond what the score already says.",
            information="Five bootstrap members (50% subsamples).",
            at_inference="Yes; five extra model evaluations.",
            mechanism="Defer the transactions with the highest standard deviation across members, up to budget."),
    Defense("ood_detection", "OOD detection", "decision", "O",
            threat="Inputs unlike the training data: novel attacks, drift.",
            assumptions="Attacks and shifts look unusual in feature space; time and cumulative counters are excluded "
                        "because they drift by construction.",
            information="The training distribution (isolation forest and per-feature training ranges).",
            at_inference="Yes; one isolation-forest evaluation.",
            mechanism="Defer the most anomalous transactions, ranking any feature outside its training range first."),
    Defense("human_review", "Human review", "decision", "H",
            threat="Model errors on the transactions the system defers.",
            assumptions="Analysts catch 90% of deferred fraud and clear 98% of deferred legitimate transactions, even "
                        "for adapted frauds; capacity equals the deferral budget.",
            information="Analyst capacity.",
            at_inference="Partly: decisions arrive minutes to hours later; the transaction is held meanwhile.",
            mechanism="Deferred transactions go to analysts instead of an automated step-up challenge."),
    Defense("data_cleaning", "Data cleaning", "process", None,
            threat="Poisoned or mislabelled training data (unreported frauds planted as legitimate).",
            assumptions="Poison looks fraudulent to an out-of-fold model; legitimate rows rarely do.",
            information="The training data and out-of-fold scores.",
            at_inference="Not applicable: runs before training.",
            mechanism="Drop training rows labelled legitimate whose out-of-fold score is above the 99.9th "
                      "percentile of out-of-fold scores of legitimate rows."),
    Defense("targeted_audits", "Targeted audits", "process", None,
            threat="Selective labels: only flagged transactions are investigated, so missed frauds return as "
                   "legitimate training labels and the model never learns them.",
            assumptions="Audit labels are correct; the audit budget is spent before retraining.",
            information="An audit budget (share of allowed transactions investigated).",
            at_inference="Not applicable: between deployment and retraining.",
            mechanism="Investigate a share of allowed transactions, at random or the highest-scoring ones, and "
                      "retrain with the true labels of the audited rows."),
    Defense("drift_detection", "Drift detection", "process", None,
            threat="Distribution shift or an attack campaign going unnoticed.",
            assumptions="The shift moves the monitored statistics; null windows give the false-alarm rate.",
            information="A reference window and live traffic; no labels.",
            at_inference="Monitoring time: alerts over windows, not per transaction.",
            mechanism="PSI of the score and of the top features between the reference window and each monitoring "
                      "window; the alarm threshold is the 99th percentile over null windows."),
    Defense("release_gates", "Release gates", "process", None,
            threat="Deploying a worse model: degraded, mislabelled or poisoned.",
            assumptions="The gate partition represents deployment; the red-team suite overlaps real attacks.",
            information="A labelled gate partition (calibration rows, never test) and a red-team suite.",
            at_inference="Deployment time.",
            mechanism="Promote a challenger only if its cost is non-inferior on the gate partition (paired "
                      "bootstrap) and its red-team catch rate is not worse than the champion's."),
)}

DECISION = tuple(d for d in DEFENSES.values() if d.layer == "decision")
PROCESS = tuple(d for d in DEFENSES.values() if d.layer == "process")
BY_FACTOR = {d.factor: d for d in DECISION}
