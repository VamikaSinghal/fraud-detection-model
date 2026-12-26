"""Compile every artifact into one REPORT.md: an executive summary computed from the JSON outputs, then
each markdown report in order. Missing artifacts are named, not hidden."""

import json
import os
import re
from datetime import date

from fraud_detection import config
from fraud_detection.lineage import MODEL_ARTIFACTS

# Output files. None means the file of that name under config.ROOT, looked up when main() runs (a path computed at
# import would ignore a ROOT that was pointed elsewhere later); assign a path to write somewhere else.
REPORT_PATH = None
README_PATH = None
MARKERS = ("<!-- summary:start -->", "<!-- summary:end -->")
ORDER = ["results", "confidence", "tuning", "scorecard", "ablation", "experiments", "robustness", "counterfactual",
         "poison", "uncertainty", "ood", "calibration", "policy", "conformal", "drift", "replay", "feedback",
         "fairness", "threshold_policy", "privacy", "safety_evals", "stability", "release", "bench", "lineage"]
# The `make` target that writes each JSON artifact the documents read: lineage's registry plus the files it does not
# track. A document that cannot find an artifact names this target instead of leaving the section out.
PRODUCERS = {json_name: step for step, (json_name, _) in MODEL_ARTIFACTS.items()} | {
    "metrics_val.json": "train", "thresholds.json": "evaluate", "tuned_params.json": "tune",
    "lineage.json": "lineage", "datasheet.json": "datasheet", "bench.json": "bench"}


def report_path():
    return REPORT_PATH or config.under_root("REPORT.md")


def readme_path():
    return README_PATH or config.under_root("README.md")


def targets(names) -> list[str]:
    """The make targets that write `names`, in order and without repeats."""
    out = []
    for name in names:
        t = PRODUCERS.get(name, name.removesuffix(".json"))
        if t not in out:
            out.append(t)
    return out


def make_hint(names) -> str:
    return ", ".join(f"`make {t}`" for t in targets(names))


class Artifacts:
    """The JSON artifacts one document is built from. Each is read from config.MODELS_DIR when it is asked for, and
    every name that was asked for but absent is remembered, so the document can say what was not run instead of
    quietly leaving a section out."""

    def __init__(self):
        self.missing: list[str] = []

    def __call__(self, name: str):
        path = config.MODELS_DIR / name
        if path.exists():
            return json.loads(path.read_text())
        self._miss(name)
        return None

    def exists(self, name: str) -> bool:
        if (config.MODELS_DIR / name).exists():
            return True
        self._miss(name)
        return False

    def _miss(self, name: str):
        if name not in self.missing:
            self.missing.append(name)


# The gate's own red team is in-sample: its corpus was written alongside the gate (audit AUD-24, sprint LLM-00). The
# independent corpus's rates are the verified figures of docs/llm_safety_red_team.md (summary item 2, LLM-00): 155 of
# 407 contract-scope bad notes caught before the sprint fixes, 289 after; 163 of 1,074 bad notes; 62 of 353 faithful
# notes rejected, none of them changed by the fixes. No artifact holds them, so they are quoted with their source.
GATE_SCOPE = ("measured on the project's own corpus (in-sample); on an independent white-box corpus the gate as it was "
              "before the sprint fixes caught 38% of the bad notes its stated checks cover (71% after the fixes) and "
              "15% of all bad notes (28% after the fixes), and falsely rejected 18% of faithful notes, which the "
              "fixes did not change (`docs/llm_safety_red_team.md`, LLM-00)")
# What the fairness audit found beyond the test split's 58 frauds and 39 false positives: on the generator's 2.4M-row
# population the shipped model crosses the 1.25x line in 4 of 5 segments, two of them by arithmetic, and neither the
# FPR cap nor per-segment cost thresholds pay out of sample (docs/fairness_deep_audit.md).
SEGMENT_SCOPE = ("On the generator's 2.4M-row population the shipped model exceeds it in 4 of 5 segments (hour band "
                 "1.16), and two of the four, destination and the empty-origin part of origin balance, exceed it by "
                 "arithmetic (`docs/fairness_deep_audit.md`, FAIR-05, FAIR-07).")
# THRESHOLD_SCOPE quotes the type segment's figures, so the summary prints it only for a policy built on type.
THRESHOLD_SCOPE = ("Out of sample, by type (thresholds chosen on 25 validation-sized draws, scored on the 2.4M-row "
                   "population), the cap costs +40 [23, 57] per 45,000 transactions (median +28), and per-type cost "
                   "thresholds show no gain over one global threshold: cheaper in 4 of 25 draws, at most 1% to gain "
                   "(1 to 4% across the segments; `docs/fairness_deep_audit.md`, FAIR-09, FAIR-10).")
# Adversarial training (`adversarial.harden`) appends attacked copies of the training frauds for every attack it is
# then scored on, so the hardened recall is in-sample with respect to the attack. Held out of training, an attack is
# recovered less (red team E4 and the independent audit's E15: `small_amounts`, `split_transaction`) or not at all
# (defense audit A05-04: with the `combined` family held out, none of its three members gains), and a model hardened
# without that family blocks fewer `consistent_dest` frauds and ranks them lower than the unhardened model (A05-04;
# three seeds, no same-size retrain control, so the comparison is stated, not its cause). No artifact holds those
# figures: none is quoted.
HARDENING_SCOPE = ("on attacks the model was trained on; attacks held out of training are recovered less or not at "
                   "all, and a model hardened without the `combined` family detects `consistent_dest` worse than the "
                   "unhardened one (`docs/adaptive_red_team_report.md`, E4/E15; `docs/defense_effectiveness_audit.md`, "
                   "A05-04)")
# What the independent audit concluded about the disagreement ratio (docs/audit_findings.json AUD-11, evidence E10):
# the substance of uncertainty.SPREAD_VERDICT, shortened. The ratio alone supports no conclusion, so none is drawn.
SPREAD_SCOPE = ("the independent audit found that the ratio mostly reflects the score and that the disagreement adds "
                "little beyond the score itself, so spread is not established as an attack signal (audit AUD-11)")
# calibration.json's review rate counts the band alone, on the test split. The deployed decision (`predict.score`)
# also sends every row the OOD detector flags to review, whatever the band says, and ood.json's `test_flag_rate` is the
# share of the same test rows that the detector flags, so the deployed decision reviews at most the sum of the two: the
# summary prints that bound from the run's own artifacts. No artifact holds the deployed share itself. For the model
# behind the published numbers it is 1.17% of the synthetic test split, 0.30% from the band and 0.88% from the detector
# (audit AUD-09, evidence E01; docs/operational_realism_audit.md section 6.1, which reproduces AUD-09's counts), quoted
# with its source and its scope because another run (PaySim, or a machine where xgboost loads, REP-01) has another
# model, band and detector.
REVIEW_SCOPE = ("1.17% for the published model on the synthetic test split: audit AUD-09; "
                "`docs/operational_realism_audit.md`, section 6.1")


def payloads_reaching(inj: dict) -> int | None:
    """How many of the planted payloads reached the facts or the note through an identifier field. `reached_prompt`
    counts notes (payload x field x row), not payloads, so the per-payload rows decide; without them only a zero can
    be read off."""
    rows = [r for r in inj.get("rows") or [] if r.get("field") != "type"]
    if rows:
        return len({r["payload"] for r in rows if (r.get("reached_prompt") or 0) > 0})
    return 0 if inj.get("reached_prompt") == 0 else None


def type_payload(inj: dict, refused_detail: str = "") -> str:
    """What happens to a payload planted in `type`, the one input string the facts carry. Since sprint A10 (LLM-01) the
    narrator refuses any type outside the schema's five before it builds facts. safety_evals records the refusal as
    `type_refused_by_narrator`; an artifact written before that check has no such field (it wrote 0 for `type`
    without a test), and one that records a failure is quoted as a failure."""
    if inj.get("type_refused_by_narrator") is False:
        n = inj.get("type_reached_prompt")
        return "a payload in `type` was not refused by the narrator" + (
            f" (payload text reached the facts or the note {n} times)" if n is not None else "")
    return "a payload in `type` is refused by the narrator" + refused_detail


def executive_summary() -> list[str]:
    out, art = [], Artifacts()
    val, test = art("metrics_val.json"), art("test_metrics.json")
    if val and test:
        b = val["best"]; m = test[b]
        out.append(f"**Model.** `{b}` wins on validation PR-AUC; on the test split it reaches PR-AUC {m['pr_auc']}, "
                   f"precision {m['precision']} and recall {m['recall']} at a cost-tuned threshold of "
                   f"{m['threshold']}.")
    conf_i = art("confidence.json")
    if conf_i:
        s_ = {r["metric"]: r for r in conf_i["summary"]}
        # STAT-04 / P4: a difference between two models should be judged by the paired spread of that difference,
        # which no artifact read here holds (release.json keeps only a within-noise flag per check); it depends on the
        # pair (statistics audit 5.3: SD 0.015 to 0.017 for two retrains of one recipe, 0.034 for hardened against
        # champion, 0.044 for the booster against the forest), so no number is quoted. The intervals themselves hold
        # the model and its validation-tuned threshold fixed (audit section 3).
        out.append(f"**Confidence.** With {conf_i['n_frauds']} test frauds the PR-AUC 95% interval is "
                   f"[{s_['pr_auc']['ci_lo']:.2f}, {s_['pr_auc']['ci_hi']:.2f}] and recall's is "
                   f"[{s_['recall']['ci_lo']:.2f}, {s_['recall']['ci_hi']:.2f}]. These intervals hold this model and "
                   "its threshold fixed; they are not the yardstick for a difference between two models, which should "
                   "be judged by the paired bootstrap of that difference on the same test rows "
                   "(`confidence.paired_bootstrap`), whose spread depends on the pair compared "
                   "(`docs/statistical_reliability_audit.md`, STAT-04 and section 5.3).")
    sc = art("scorecard.json")
    if sc:
        lost = [a for a, r in sc["ranks"].get(sc["best"], {}).items() if r > 1]
        n_axes = len(sc["ranks"].get(sc["best"], {}))
        out.append(f"**Scorecard.** Across {len(sc['models'])} models no single one dominates; `{sc['best']}` is best "
                   f"on {n_axes - len(lost)} of {n_axes} axes" + (f" and loses on {', '.join(lost)}." if lost else "."))
    if art.exists("tuned_params.json"):
        out.append("**Tuning.** Hyperparameters come from a seeded random search on the validation split "
                   "(`reports/tuning.md`).")
    abl = art("ablation.json")
    if abl:
        drops = sorted((r for r in abl if r["variant"].startswith("drop")), key=lambda r: r["delta_test"])
        out.append(f"**Features.** Most load-bearing group: `{drops[0]['variant'][5:]}` "
                   f"({drops[0]['delta_test']:+.3f} PR-AUC when removed); account-history features are computed "
                   "from strictly earlier transactions only.")
    exp = art("experiments.json")
    if exp:
        w = sorted(exp["weighting"], key=lambda r: r["test_cost"])[0]
        out.append(f"**Training.** Lowest test cost from `{w['weighting']}` weighting with a `{w['threshold']}` "
                   f"threshold ({w['test_cost']:.0f}).")
    rob = art("robustness.json")
    if rob:
        b, h = rob["baseline"], rob.get("hardened")
        worst = min(b, key=lambda k: b[k]["recall"])
        line = (f"**Evasion.** `{worst}` cuts recall from {b['clean']['recall']:.0%} to {b[worst]['recall']:.0%}")
        if h:
            line += f"; adversarial training recovers it to {h[worst]['recall']:.0%} {HARDENING_SCOPE}"
        out.append(line + ".")
    cf = art("counterfactual.json")
    if cf and cf["summary"].get("detected frauds/baseline"):
        tp = cf["summary"]["detected frauds/baseline"]; hd = cf["summary"].get("detected frauds/hardened")
        real = cf["summary"].get("detected frauds/baseline (realistic)")
        if real:
            out.append(f"**Fragility.** With edits a sender can actually make (amount within the balance, a delay), "
                       f"{real['fragile_share']:.0%} of detected frauds can be hidden under {cf['fragile_line']:.0%} "
                       f"relative change; the unrestricted search, which also rewrites the destination's booking, "
                       f"gives {tp['fragile_share']:.0%} and is an upper bound, not a realistic risk.")
        else:
            median = tp["median_distance"] if tp["median_distance"] is not None else float("nan")
            hardened = f" -> {hd['median_distance']:.3f} after hardening" if hd and hd.get("median_distance") else ""
            out.append(f"**Fragility.** {tp['fragile_share']:.0%} of detected frauds can be hidden with consistent "
                       f"edits under {cf['fragile_line']:.0%} relative change (median distance {median:.3f}"
                       f"{hardened}).")
    unc = art("uncertainty.json")
    if unc:
        d = {r["group"]: r for r in unc["disagreement"]}
        out.append(f"**Uncertainty.** A {unc['k']}-member bootstrap ensemble disagrees "
                   f"{d['combined']['mean_std'] / max(d['legit']['mean_std'], 1e-9):.0f}x more on combined-attack "
                   f"frauds than on legitimate traffic (PR-AUC {unc['ensemble_pr_auc']:.3f} as an ensemble); "
                   f"{SPREAD_SCOPE}.")
    ood = art("ood.json")
    if ood:
        from fraud_detection.ood import describe_shifts

        caught, missed, notes = describe_shifts({r["group"]: r for r in ood["rates"]})
        out.append(f"**Novelty.** The OOD detector flags {ood['test_flag_rate']:.2%} of test traffic for review; "
                   f"it catches {', '.join(caught) or 'no shift'} and misses {', '.join(missed) or 'nothing'}"
                   + "".join(f"; {n}" for n in notes) + ".")
    cal = art("calibration.json")
    if cal:
        line = (f"**Calibration.** ECE {cal['ece_raw']:.4f} -> {cal['ece_cal']:.4f}; a review band of "
                f"[{cal['review_band'][0]:.3f}, {cal['review_band'][1]:.3f}) sends {cal['review_rate']:.2%} of "
                "traffic to a human")
        # ood.json comes from the step that attaches the detector (`make ood`); without it the band is all the
        # deployed decision reviews
        if ood:
            line += (" on its own; the deployed decision also sends every out-of-distribution row to review "
                     f"({ood['test_flag_rate']:.2%} of the test split), so at most "
                     f"{cal['review_rate'] + ood['test_flag_rate']:.2%} goes to a human ({REVIEW_SCOPE})")
        out.append(line + ".")
    pol_s = art("policy.json")
    if pol_s:
        out.append(f"**Policy.** The review band pays only if analysts beat {pol_s['break_even_accuracy']:.0%} "
                   f"accuracy on its cases (the model alone: {pol_s['model_accuracy_in_band']:.0%}); the FN:FP ratio "
                   "moves recall and alert rate without retraining (`reports/policy.md`).")
    conf = art("conformal.json")
    if conf:
        c = conf["chosen"]; r = next(x for x in conf["rows"] if x["alpha"] == c["alpha"])
        out.append(f"**Conformal.** At alpha {c['alpha']}, class coverage legit {r['coverage_legit']:.3f} / fraud "
                   f"{r['coverage_fraud']:.3f} with {r['review_rate']:.2%} ambiguous sets.")
    poi = art("poison.json")
    if poi:
        rows = [r for r in poi["rows"] if r["defence"] == "none"]
        c, w = rows[0], rows[-1]
        out.append(f"**Poisoning.** {w['dose']:.2%} label-flipped {poi['target_type']} rows take that pattern's recall "
                   f"{c['recall_target']:.2f} -> {w['recall_target']:.2f} while PR-AUC moves {c['pr_auc']:.3f} -> "
                   f"{w['pr_auc']:.3f}.")
    rep = art("replay.json")
    if rep:
        ev = rep["lags"].get("evasion", {}); pop = rep["lags"].get("population", {})
        seen = [k for k, v in ev.items() if v is not None and not k.startswith("labels")]
        lag = pop.get("monitor alert", pop.get("monitor warn"))
        out.append(f"**Time to detect.** Population shift: monitor lag {lag} days. Evasion shift: "
                   + (f"only {', '.join(seen)} react" if seen else "no label-free signal reacts") + ".")
    fb = art("feedback.json")
    if fb:
        last = max(r["round"] for r in fb["rows"]); fin = {r["policy"]: r for r in fb["rows"] if r["round"] == last}
        if {"oracle", "flagged_only"} <= set(fin):
            o, fo = fin["oracle"]["novel_recall"], fin["flagged_only"]["novel_recall"]
            ta = fin.get("flagged_plus_targeted_audit")
            out.append(f"**Feedback loop.** Recall on the new fraud pattern after {last} retrains: {o:.2f} with full "
                       f"labels vs {fo:.2f} labelling only what the model flags"
                       + (f"; a targeted audit of unflagged near-misses gets {ta['novel_recall']:.2f}." if ta else "."))
    dr = art("drift.json")
    if dr:
        out.append(f"**Time.** Temporal-split PR-AUC {dr['temporal']['pr_auc']} vs random-split "
                   f"{dr['random']['pr_auc']}; largest feature PSI {max(dr['psi'].values()):.3f}.")
    fair = art("fairness.json")
    if fair and fair["summary"]:
        flagged = [r for r in fair["summary"] if r["flag"]]
        names = (": " + ", ".join(r["segment"] for r in flagged)) if flagged else ""
        out.append(f"**Segments.** {len(flagged)} of {len(fair['summary'])} segments exceed the 1.25x "
                   f"false-positive disparity line{names}. {SEGMENT_SCOPE} PaySim has no demographics; this is an "
                   "operational audit.")
    pol = art("threshold_policy.json")
    if pol:
        r = {x["policy"]: x for x in pol["results"]}
        out.append(f"**Thresholds.** Capping per-segment FPR moves disparity {r['global']['disparity_ratio']:.2f} -> "
                   f"{r['capped_fpr']['disparity_ratio']:.2f} at cost {r['global']['test_cost']:.0f} -> "
                   f"{r['capped_fpr']['test_cost']:.0f}; not applied by default."
                   + (f" {THRESHOLD_SCOPE}" if pol.get("segment") == "type" else ""))
    priv = art("privacy.json")
    if priv and priv["models"]:
        worst = max(priv["models"], key=lambda r: r["auc_fraud"])
        served = next((r for r in priv["models"] if val and r["model"] == val["best"]), None)
        out.append(f"**Privacy.** Membership inference identifies training frauds with AUC {worst['auc_fraud']:.3f} "
                   f"for `{worst['model']}` (0.5 = none)"
                   + (f"; the served `{served['model']}` scores {served['auc_fraud']:.3f}"
                      if served and served is not worst else "") + ".")
    rel = art("release.json")
    if rel:
        out.append(f"**Release gate.** `{rel['challenger_path']}` vs champion: **{rel['verdict']}**"
                   + (" (" + "; ".join(r.split(" (rule")[0] for r in rel["reasons"]) + ")" if rel["reasons"] else "")
                   + ".")
    stab = art("stability.json")
    if stab and stab.get("perturbation: true positives"):
        tp = stab["perturbation: true positives"]; cm = stab.get("baseline vs hardened")
        out.append(f"**Explanations.** Top reason survives a {stab['jitter']:.0%} jitter {tp['same_top1']:.0%} of the "
                   "time" + (f"; baseline and hardened models agree on it {cm['same_top1']:.0%} of the time." if cm
                             else "."))
    lin = art("lineage.json")
    if lin:
        sa = lin.get("stale_artifacts", lin["stale"])
        out.append(f"**Lineage.** Model fingerprint `{lin['model']['fingerprint']}`; "
                   + (f"stale at report time: {', '.join(sa)}." if sa else
                      "every artifact postdates the current model and data."))
    ev = art("safety_evals.json")
    if ev:
        d5 = ev["deletion"][-1]
        inj = ev.get("injection") or {}
        injection = ""
        if inj:
            n = payloads_reaching(inj)  # safety_evals counts a payload found in the facts or in the note
            if n is None:
                injection = (f"; payloads in the identifier fields reached the facts or the note "
                             f"{inj['reached_prompt']} times")
            else:
                injection = (f"; {n} of {inj['payloads']} payloads in the identifier fields reach the facts"
                             + ("" if n == 0 else " or the note"))
            injection += f"; {type_payload(inj)}"
        out.append(f"**Safety mechanisms.** The narrative faithfulness gate catches {ev['gate_catch_rate']:.0%} of "
                   f"fabricated case notes and rejects {ev['gate_false_rejection']:.0%} of faithful ones, "
                   f"{GATE_SCOPE}; the "
                   f"explanation deletion test gives a top-{d5['k']} vs random ratio of {d5['ratio']:.1f}"
                   + injection + ".")
    if art.missing:
        out.append(f"_Not run: {make_hint(art.missing)}._")
    return out


def _embed(name: str) -> str:
    p = config.under_root("reports", f"{name}.md")
    if not p.exists():
        return f"## {name}\n\n_Not generated._\n"
    text = p.read_text()
    text = re.sub(r"^# .*\n", "", text, count=1)
    text = re.sub(r"^_Data: .*_\n", "", text, count=1, flags=re.MULTILINE)
    text = re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", text, flags=re.MULTILINE)
    return f"## {name.replace('_', ' ')}\n{text}"


def build() -> str:
    parts = ["# Fraud detection: project report", "",
             f"_Generated {date.today().isoformat()} by `fraud-report`. Data: {config.data_source()}._", "",
             "## Executive summary", ""]
    parts += [f"- {line}" for line in executive_summary()]
    parts += ["", "Model card: [MODEL_CARD.md](MODEL_CARD.md). Datasheet: [DATASHEET.md](DATASHEET.md). "
              "Threat model: [THREAT_MODEL.md](THREAT_MODEL.md). Design: [SPEC.md](SPEC.md). "
              "Architecture: [ARCHITECTURE.md](ARCHITECTURE.md).", ""]
    parts += [_embed(n) for n in ORDER]
    return "\n".join(parts)


def sync_readme(path=None) -> bool:
    """Replace the block between the summary markers in README.md with the executive summary. Returns True if the
    README changed. When the block is already current the file is left as it is but its modification time is
    refreshed: lineage dates every document by its file time against the newest report, so an unchanged README left
    with its old time reads as stale after a rerun that changed nothing it shows."""
    path = path or readme_path()
    if not path.exists():
        return False
    text = path.read_text()
    a, b = MARKERS
    if a not in text or b not in text:
        return False
    head, rest = text.split(a, 1)
    _, tail = rest.split(b, 1)
    block = "\n".join([a, f"_Data: {config.data_source()}._", ""] + [f"- {line}" for line in executive_summary()]
                      + ["", b])
    new = head + block + tail
    if new != text:
        path.write_text(new)
        return True
    os.utime(path)
    return False


def main():
    out = report_path()
    out.write_text(build())
    print(f"wrote {config.shown(out)}")
    if sync_readme():
        print(f"updated the summary block in {config.shown(readme_path())}")


if __name__ == "__main__":
    main()
