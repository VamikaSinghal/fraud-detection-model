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
                      "velocity, amount relative to the account's history). Where it drops every field a realistic "
                      "attacker controls (ULB, BAF) it is attack-proof by construction against the realistic "
                      "attacker, and the price is whatever signal those fields carried on clean traffic."),
    Defense("calibration", "Calibration", "decision", "C",
            threat="Miscalibrated scores leading to cost-suboptimal decisions.",
            assumptions="The calibration partition is exchangeable with deployment traffic.",
            information="A labelled calibration partition.",
            at_inference="Yes: one monotone lookup.",
            mechanism="Isotonic regression on the calibration partition; block at the Bayes threshold "
                      "c_fp / (c_fn + c_fp) instead of a threshold tuned on validation. With segment thresholds, "
                      "each segment with at least 10 calibration frauds gets its own isotonic map and Bayes "
                      "threshold. The recency control (the baseline tuned on the same, more recent partition) "
                      "separates calibration from recency."),
    Defense("segment_thresholds", "Segment-specific thresholds", "decision", "S",
            threat="One threshold that is wrong for heterogeneous segments.",
            assumptions="Each segment has enough labelled frauds to tune its own threshold; segments are stable.",
            information="A segment label at inference (payment type, or amount quintile).",
            at_inference="Yes.",
            mechanism="Per-segment cost-tuned thresholds on validation where a segment has at least 10 frauds "
                      "(with calibration: per-segment calibration instead); per-segment conformal tables when "
                      "combined with conformal sets."),
    Defense("abstention", "Abstention", "decision", "B",
            threat="Errors concentrated near the decision boundary.",
            assumptions="Uncertain scores carry most errors; something better than the model resolves deferred "
                        "cases (here a step-up challenge, or analysts with human review).",
            information="The model score.",
            at_inference="Yes, but deferred transactions wait for their resolution.",
            mechanism="Defer the most suspicious would-be allows and, at a band position chosen on validation, the "
                      "least suspicious would-be blocks, within the shared review capacity (1% of traffic by "
                      "default): deferral is added in sixths of the capacity only while it lowers validation cost, "
                      "so the band can be empty."),
    Defense("conformal", "Conformal prediction", "decision", "Q",
            threat="Overconfident automatic decisions.",
            assumptions="Calibration and deployment data are exchangeable (false under drift and under attack).",
            information="A labelled calibration partition.",
            at_inference="Yes.",
            mechanism="Class-conditional conformal sets with one miscoverage level per class (chosen together on "
                      "validation for cost); set {1} blocks, {0} allows, and an ambiguous or empty set falls to the "
                      "threshold rule, except that the most suspicious of them are deferred within conformal's share "
                      "of the review capacity."),
    Defense("ensemble_disagreement", "Ensemble disagreement", "decision", "E",
            threat="Inputs where the model's knowledge is thin (epistemic uncertainty).",
            assumptions="Disagreement among ensemble members marks errors beyond what the score already says.",
            information="Five ensemble members, each fitted on a 50% subsample of the training rows drawn without "
                        "replacement.",
            at_inference="Yes; five extra model evaluations.",
            mechanism="Defer the would-be allows with the highest standard deviation across members, within its share "
                      "of the review capacity (added only while it lowers validation cost)."),
    Defense("ood_detection", "OOD detection", "decision", "O",
            threat="Inputs unlike the training data: novel attacks, drift.",
            assumptions="Attacks and shifts look unusual in feature space; time and cumulative counters are excluded "
                        "because they drift by construction.",
            information="The training distribution (isolation forest and per-feature training ranges).",
            at_inference="Yes; one isolation-forest evaluation.",
            mechanism="Defer the most anomalous would-be allows, ranking any feature outside its training range "
                      "first, within its share of the review capacity (added only while it lowers validation cost)."),
    Defense("human_review", "Human review", "decision", "H",
            threat="Model errors on the transactions the system defers.",
            assumptions="Analysts catch 90% of deferred fraud and clear 98% of deferred legitimate transactions, even "
                        "for adapted frauds; their capacity is the shared review capacity.",
            information="Analyst capacity.",
            at_inference="Partly: decisions arrive minutes to hours later; the transaction is held meanwhile.",
            mechanism="Deferred transactions go to analysts instead of an automated step-up challenge."),
    Defense("data_cleaning", "Data cleaning", "process", None,
            threat="Poisoned or mislabelled training data (unreported frauds planted as legitimate).",
            assumptions="Poison looks fraudulent to a model that did not train on it; legitimate rows rarely do; a "
                        "small audited sample with true labels exists to set the cut-off.",
            information="The labelled training and validation data, out-of-fold or production-model scores, and "
                        "the audited sample's legitimate rows.",
            at_inference="Not applicable: runs before training.",
            mechanism="Drop rows labelled legitimate, in the training and the validation window, whose out-of-fold "
                      "score exceeds the fold model's 99.9th percentile on the audited sample's legitimate rows; "
                      "reference cleaning screens with the production model, trained before the poison arrived, "
                      "under the same cut-off rule."),
    Defense("targeted_audits", "Targeted audits", "process", None,
            threat="Selective labels: only flagged transactions are investigated, so missed frauds return as "
                   "legitimate training labels and the model never learns them.",
            assumptions="Audit labels are correct; the audit budget is spent before retraining, in the training and "
                        "the validation window alike; an attacker who knows the audit rule can keep its frauds' "
                        "scores below the audit cut-off (tested).",
            information="An audit budget (share of allowed transactions investigated).",
            at_inference="Not applicable: between deployment and retraining.",
            mechanism="Investigate a share of allowed transactions, at random or the highest-scoring ones, and "
                      "retrain, and re-tune the threshold, with the true labels of the audited rows."),
    Defense("drift_detection", "Drift detection", "process", None,
            threat="Distribution shift or an attack campaign going unnoticed.",
            assumptions="The shift moves the monitored statistics more than natural drift does; null windows from "
                        "recent traffic disjoint from the reference give the false-alarm rate; someone acts on an "
                        "alarm (nothing does in these experiments).",
            information="A reference window and live traffic; no labels.",
            at_inference="Monitoring time: alerts over windows, not per transaction.",
            mechanism="PSI of the score, and the largest PSI over features, between a reference histogram (recent "
                      "clean traffic) and each monitoring window; the alarm threshold is the 99th percentile over "
                      "null windows drawn from recent traffic disjoint from the reference."),
    Defense("release_gates", "Release gates", "process", None,
            threat="Deploying a worse model: degraded, mislabelled or poisoned.",
            assumptions="The gate partition is an audited sample that represents deployment; the scripted red-team "
                        "suite overlaps real attacks.",
            information="An audited gate partition (calibration rows, never test) and a red-team grid of its frauds.",
            at_inference="Deployment time.",
            mechanism="Strict: promote a challenger only if, on the gate partition, its cost increase and its "
                      "scripted-playbook value-moved increase are shown within their margins (paired bootstrap upper "
                      "bounds). Lenient: hold it only if either is shown beyond its margin (lower bound)."),
)}

DECISION = tuple(d for d in DEFENSES.values() if d.layer == "decision")
PROCESS = tuple(d for d in DEFENSES.values() if d.layer == "process")
BY_FACTOR = {d.factor: d for d in DECISION}
