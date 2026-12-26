"""Generate THREAT_MODEL.md: who can hurt this system, how, what we measured, and what is left.

A threat model written once in prose goes stale the moment a number changes. This one is assembled from the
artifacts: each adversary section names the capability assumed, the attack surface, the measurement that exists
for it (with the current number pulled from the JSON the measuring module wrote), the mitigation in place, and the
residual risk. Where an artifact is missing the section says so and names the `make` target that writes it.
"""

from datetime import date

from fraud_detection import config
from fraud_detection.report import GATE_SCOPE, HARDENING_SCOPE, Artifacts, make_hint, type_payload

THREAT_MODEL_PATH = None  # output file; None means <config.ROOT>/THREAT_MODEL.md, looked up when main() runs


def threat_model_path():
    return THREAT_MODEL_PATH or config.under_root("THREAT_MODEL.md")


def _evasion(rob, cf, unc) -> dict:
    m = []
    if rob:
        b, h = rob["baseline"], rob.get("hardened")
        worst = min(b, key=lambda k: b[k]["recall"])
        line = f"Five scripted attacks: `{worst}` cuts recall {b['clean']['recall']:.2f} -> {b[worst]['recall']:.2f}"
        if h:
            line += f"; adversarial training recovers it to {h[worst]['recall']:.2f} {HARDENING_SCOPE}"
        m.append(line + ".")
    if cf and cf["summary"].get("detected frauds/baseline"):
        tp = cf["summary"]["detected frauds/baseline"]
        fs = cf["summary"].get("detected frauds/full stack")
        line = (f"Per-transaction search: {tp['fragile_share']:.0%} of detected frauds flip the model with a "
                f"consistent edit under {cf['fragile_line']:.0%}")
        if fs:
            line += f"; against the full stack (review band + OOD) {fs['fragile_share']:.0%}"
        m.append(line + ".")
    if unc:
        d = {r["group"]: r for r in unc["disagreement"]}
        ratio = d["combined"]["mean_std"] / max(d["legit"]["mean_std"], 1e-9)
        m.append(f"Ensemble disagreement is {ratio:.0f}x higher on attacked frauds than on legitimate traffic and is "
                 "served as `evasion_risk`.")
    return {"title": "Evasion: a fraudster who understands the features",
            "capability": "Controls the amount, how much to leave in the account, how the destination books the "
                          "balance, timing and splitting. Can probe the API.",
            "surface": "Balance-arithmetic features; the fixed threshold; any score exposed to the attacker.",
            "measured": m,
            "mitigations": ["Adversarial training (`hardened.joblib`), gated by `fraud-release` before promotion.",
                            "Evasion-risk flag from ensemble disagreement; OOD detector forcing review on novel "
                            "inputs.",
                            "API keys: with `FRAUD_API_KEY` set, scoring needs `X-API-Key`; the Docker image sets "
                            "`FRAUD_REQUIRE_API_KEY=1`, so it refuses to score without a key; otherwise the API is "
                            "open. Not mitigated: every accepted caller gets the raw probability, the calibrated "
                            "probability, the ensemble spread and the OOD score when those components are loaded, "
                            "and SHAP reasons on request, and there is no rate or concurrency limit "
                            "(`docs/security_audit.md`, SEC-02, SEC-10)."],
            "residual": "The strongest signals are accounting artefacts an informed adversary can remove. Recall on "
                        "clean data is not the operating recall; see `reports/robustness.md`."}


def _poisoning(poi) -> dict:
    m = []
    if poi:
        rows = [r for r in poi["rows"] if r["defence"] == "none"]
        san = [r for r in poi["rows"] if r["defence"] != "none"]
        c, w = rows[0], rows[-1]
        m.append(f"Label-flipped copies of {poi['target_type']} frauds at {w['dose']:.2%} of training: that pattern's "
                 f"recall {c['recall_target']:.2f} -> {w['recall_target']:.2f}, PR-AUC {c['pr_auc']:.3f} -> "
                 f"{w['pr_auc']:.3f}.")
        if san:
            m.append(f"Cross-fitted sanitisation removes {san[-1]['poison_removed']} of {san[-1]['poison_rows']} "
                     f"planted rows at the top dose and {san[-1]['genuine_removed']} genuine ones.")
    return {"title": "Poisoning: an attacker who can write to the training labels",
            "capability": "Inserts or relabels rows through disputes, analyst tooling or a merchant feed; no access "
                          "to the training code.",
            "surface": "The label pipeline; retraining on implicit negatives.",
            "measured": m,
            "mitigations": ["Per-pattern recall in every evaluation (headline PR-AUC can hide a targeted drop).",
                            "Loss-based sanitisation as a statistical backstop; label provenance as the real control.",
                            "Release gate compares the retrain with the champion on recall and attack recall."],
            "residual": "Poison that outnumbers the genuine pattern defeats statistical sanitisation; provenance and "
                        "audit of label sources are outside this codebase."}


def _feedback(fb) -> dict:
    m = []
    if fb:
        last = max(r["round"] for r in fb["rows"])
        fin = {r["policy"]: r for r in fb["rows"] if r["round"] == last}
        if {"oracle", "flagged_only"} <= set(fin):
            line = (f"After {last} retrains with {fb['novel_share']:.0%} of new frauds using the evasion pattern: "
                    f"recall on that pattern {fin['oracle']['novel_recall']:.2f} with full labels, "
                    f"{fin['flagged_only']['novel_recall']:.2f} labelling only flagged rows")
            if "implicit_negative" in fin:
                line += f", {fin['implicit_negative']['novel_recall']:.2f} assuming unflagged rows legitimate"
            if "flagged_plus_targeted_audit" in fin:
                line += f", {fin['flagged_plus_targeted_audit']['novel_recall']:.2f} with a targeted audit"
            m.append(line + ".")
    return {"title": "Feedback loop: the review queue as an unintentional adversary",
            "capability": "None required; this is the system harming itself. An adversary who knows it can rely on "
                          "unflagged frauds never becoming training labels.",
            "surface": "Retraining on labels produced by the model's own flags.",
            "measured": m,
            "mitigations": ["Audit a share of unflagged traffic, targeted at the model's near-misses, and label it.",
                            "Never treat unflagged rows as labelled legitimate."],
            "residual": "Audit budgets are a cost; the replay shows label latency bounds how fast any of this helps."}


def _privacy(priv) -> dict:
    m = []
    if priv and priv["models"]:
        m.append("Loss-threshold attack AUC on training frauds: "
                 + ", ".join(f"`{r['model']}` {r['auc_fraud']:.2f}" for r in priv["models"]) + " (0.5 = no leakage).")
        if priv["sweep"]:
            m.append(f"Larger random-forest leaves move the attack AUC {priv['sweep'][0]['attack_auc_fraud']:.2f} -> "
                     f"{priv['sweep'][-1]['attack_auc_fraud']:.2f}.")
    return {"title": "Privacy: an attacker who queries the model about known transactions",
            "capability": "Holds a transaction and its label; can query scores (API or leaked model).",
            "surface": "Memorised rare-class rows; unlimited scoring access.",
            "measured": m,
            "mitigations": ["Prefer the less leaky model class when accuracy is close (`reports/scorecard.md`).",
                            "An API key, if `FRAUD_API_KEY` is set (the API is open otherwise)."],
            "residual": "The attack here is the weakest standard one; stronger attacks leak more. No formal "
                        "differential-privacy guarantee. The request log is not anonymous: it keeps each request's "
                        "features and score and its request id (the caller's own, if it sent one, which can carry an "
                        "account id), and in the privacy audit 97.7% of 300 logged rows matched exactly one row of the "
                        "300,000-row synthetic ledger on (step, amount) (`docs/privacy_deep_audit.md`, P-12)."}


def _llm(ev) -> dict:
    m = []
    if ev:
        m.append(f"Narrative gate red team: catches {ev['gate_catch_rate']:.0%} of fabricated notes, rejects "
                 f"{ev['gate_false_rejection']:.0%} of faithful ones, {GATE_SCOPE}.")
        inj = ev.get("injection")
        if inj:
            m.append(f"{inj['payloads']} injection payloads planted in identifier fields reached the LLM's facts "
                     f"{inj['reached_prompt']} times; a complying writer is rejected "
                     + ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in inj["containment"].items()) + ".")
            if inj.get("type_refused_by_narrator") is not None:  # measured only by artifacts written since LLM-01
                t = type_payload(inj)
                m.append(t[0].upper() + t[1:] + ".")
    return {"title": "Prompt injection and fabrication: the language model as a decision surface",
            "capability": "Plants text in any free field an upstream system passes through; or the model itself "
                          "invents evidence.",
            "surface": "The case-note writer and what an analyst reads.",
            "measured": m,
            "mitigations": ["Facts built from an allow-list of numeric fields plus `type`, restricted to the schema's "
                            "five values (refused otherwise); identifiers never reach the prompt.",
                            "Faithfulness gate: numbers, signals, action, meta-text, structured text; template "
                            "fallback.",
                            "The LLM never decides; it writes prose about a decision already made."],
            "residual": "A fluent, faithful but misleading emphasis is not caught by any rule; analysts are told the "
                        "note is a summary of the evidence, not an assessment."}


def _novelty(ood, rep) -> dict:
    m = []
    if ood:
        from fraud_detection.ood import describe_shifts

        caught, _, notes = describe_shifts({r["group"]: r for r in ood["rates"]})
        m.append(f"OOD detector flags {ood['test_flag_rate']:.2%} of test traffic; catches "
                 f"{', '.join(caught) or 'nothing'}" + "".join(f"; {n}" for n in notes) + ".")
    if rep:
        ev_l = rep["lags"].get("evasion", {})
        pop = rep["lags"].get("population", {})
        seen = [k for k, v in ev_l.items() if v is not None and not k.startswith("labels")]
        lag = pop.get("monitor alert", pop.get("monitor warn"))
        m.append(f"Replay: a population shift is caught by the monitor on day {lag}; an evasion shift is "
                 + (f"seen only by {', '.join(seen)}." if seen else "seen by no label-free signal."))
    return {"title": "Novelty and drift: the world moves and nobody is watching",
            "capability": "None; time, a product change, a new fraud ring.",
            "surface": "Any input the training data did not cover; any day without labels.",
            "measured": m,
            "mitigations": ["OOD detector forces review on novel inputs; label-free monitor on scores, features and "
                            "alert rate.",
                            "Time-based evaluation; windowed history features; `/monitor` on the request log."],
            "residual": "Label-free monitoring does not see adaptive evasion. Label latency is the real "
                        "time-to-detect."}


def _process(rel, lin) -> dict:
    m = []
    if rel:
        reasons = "; ".join(r.split(" (rule")[0] for r in rel["reasons"])
        m.append(f"Last gate run: `{rel['challenger_path']}` -> {rel['verdict']}"
                 + (f" ({reasons})." if reasons else "."))
    if lin:
        sa = lin.get("stale_artifacts", lin["stale"])
        m.append(f"Lineage: model fingerprint `{lin['model']['fingerprint']}`; "
                 + (f"stale artifacts: {', '.join(sa)}." if sa else "every artifact postdates the model and data."))
    return {"title": "Process: a retrain or a report that is not what it claims",
            "capability": "An honest mistake: promoting a worse model, quoting a stale number, loosening a "
                          "tolerance.",
            "surface": "Deployment and documentation.",
            "measured": m,
            "mitigations": ["Release gate with stated tolerances and a rollback copy; run log with git sha.",
                            "Lineage check with `--strict`; model card and report built only from artifacts.",
                            "`/version` and `X-Model-Fingerprint` serve the decision fingerprint, a hash of the "
                            "estimator's content, its columns and the decision rule, so a decision can be tied to "
                            "the model and rule that made it; it is not a file integrity check (that is "
                            "`FRAUD_MODEL_SHA256`)."],
            "residual": "Tolerances are policy; the gate is only as honest as the people who set them."}


SECTIONS = [(_evasion, ("robustness.json", "counterfactual.json", "uncertainty.json")),
            (_poisoning, ("poison.json",)), (_feedback, ("feedback.json",)), (_privacy, ("privacy.json",)),
            (_llm, ("safety_evals.json",)), (_novelty, ("ood.json", "replay.json")),
            (_process, ("release.json", "lineage.json"))]


def sections() -> list[dict]:
    """Each adversary section, with `missing` listing the artifacts it needed but could not find."""
    out = []
    for build_section, names in SECTIONS:
        art = Artifacts()
        s = build_section(*(art(n) for n in names))
        s["missing"] = art.missing
        out.append(s)
    return out


def _measured(s: dict) -> str:
    if s["measured"]:
        return " ".join(s["measured"]) + (f" _Not run: {make_hint(s['missing'])}._" if s["missing"] else "")
    return f"_No artifact yet; run {make_hint(s['missing']) if s['missing'] else '`make trust`'}._"


def build() -> str:
    L = ["# Threat model", "",
         f"_Generated {date.today().isoformat()} by `fraud-threat-model` from the current artifacts. "
         f"Data: {config.data_source()}._", "",
         "Assets: the customers' money and access to it; the customers' transaction data; the analysts' time; the "
         "integrity of the model and its documentation. Trust boundary: everything that reaches the model from "
         "outside (transactions, labels, free text) is untrusted; everything the model emits (scores, reasons, notes) "
         "is checked before it reaches a person.", ""]
    for s in sections():
        measured = _measured(s)
        L += [f"## {s['title']}", "",
              f"- **Capability assumed.** {s['capability']}",
              f"- **Attack surface.** {s['surface']}",
              f"- **Measured.** {measured}",
              "- **Mitigations in place.** " + " ".join(s["mitigations"]),
              f"- **Residual risk.** {s['residual']}", ""]
    L += ["## Out of scope", "",
          "- Account takeover upstream of the transaction (credential theft, SIM swap): the model sees only the "
          "transaction.",
          "- Collusion inside the review team.",
          "- Infrastructure security of the serving host.", ""]
    return "\n".join(L)


def main():
    out = threat_model_path()
    out.write_text(build())
    print(f"wrote {config.shown(out)}")


if __name__ == "__main__":
    main()
