"""Generate MODEL_CARD.md from the artifacts the pipeline has written.

Follows the structure of Mitchell et al., "Model Cards for Model Reporting" (2019). Every artifact the card needs
but cannot find is named at the top, with the `make` target that writes it, and the larger sections also say so in
place, so the card is honest about what was run.
"""

from datetime import date

from fraud_detection import config
from fraud_detection.report import (
    GATE_SCOPE,
    HARDENING_SCOPE,
    REVIEW_SCOPE,
    SPREAD_SCOPE,
    Artifacts,
    make_hint,
    type_payload,
)

CARD_PATH = None  # output file; None means <config.ROOT>/MODEL_CARD.md, looked up when main() runs


def card_path():
    return CARD_PATH or config.under_root("MODEL_CARD.md")


def _row(m):
    return (f"| {m['pr_auc']} | {m['roc_auc']} | {m['precision']} | {m['recall']} | {m['f1']} | "
            f"{m['accuracy']} | {m['threshold']} |")


def build() -> str:
    art = Artifacts()
    val, test = art("metrics_val.json"), art("test_metrics.json")
    rob, cal, drift = art("robustness.json"), art("calibration.json"), art("drift.json")
    fair, conf, evals = art("fairness.json"), art("conformal.json"), art("safety_evals.json")
    abl = art("ablation.json")
    unc, exp, pol = art("uncertainty.json"), art("experiments.json"), art("threshold_policy.json")
    ood, cf, priv, rel = art("ood.json"), art("counterfactual.json"), art("privacy.json"), art("release.json")
    rep, fb, poi = art("replay.json"), art("feedback.json"), art("poison.json")
    pol_s, stab, lin = art("policy.json"), art("stability.json"), art("lineage.json")
    sc = art("scorecard.json"); conf_i = art("confidence.json")
    best = val["best"] if val else "unknown"
    data_note = config.data_source()

    L = [f"# Model card: fraud detection ({best})", "",
         f"_Generated {date.today().isoformat()} by `fraud-model-card`._", ""]
    L += ["## Model details", "",
          "- Task: binary classification of mobile-money transactions as fraud / legitimate.",
          f"- Best model: `{best}`, selected by validation PR-AUC among "
          + (", ".join(k for k in val if k != "best") if val else "the trained models") + ".",
          "- Features: balance deltas and errors, amount ratios, transaction type, hour of day, the absolute time "
          "index (step, day; see audit AUD-07), merchant flag, and per-account history from strictly earlier "
          "transactions (`src/fraud_detection/features.py`, `sequence.py`). No customer identifiers. Serving computes "
          "history from the request only (audit AUD-25).",
          "- Decision rule: calibrated probability thresholded by business cost "
          f"(FN costs {config.COST_FALSE_NEGATIVE:g}x a FP), with an abstain band routed to human review.", ""]
    L += ["## Intended use", "",
          "- Primary: rank and flag transactions for a human fraud-review team; auto-block only above the high band.",
          "- Users: fraud analysts and the engineers who monitor the model.",
          "- Out of scope: credit decisions, account closure, or any use where the flag alone is the final action; "
          "any population or payment system other than the one it was trained on.", ""]
    L += ["## Training data", "", f"- Source: {data_note}. Datasheet: `DATASHEET.md`.",
          "- Split: stratified 70/15/15 random split for model selection; a time-based split is reported separately.",
          "- Leakage: the simulator's own `isFlaggedFraud` column is dropped.", ""]
    L += ["## Evaluation (held-out test set)", ""]
    if test:
        L += ["| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {k} {_row(m)}" for k, m in test.items()]
        L += ["", "Accuracy is reported for completeness only; the base rate makes it uninformative.", ""]
    else:
        L += ["_Not available: run `make evaluate`._", ""]
    if conf_i:
        s_ = {r["metric"]: r for r in conf_i["summary"]}
        seeds = conf_i.get("seeds") or []
        L += [f"- Confidence ({conf_i['n_frauds']} test frauds, {conf_i['boot']} bootstrap resamples): PR-AUC 95% CI "
              f"[{s_['pr_auc']['ci_lo']:.3f}, {s_['pr_auc']['ci_hi']:.3f}], recall [{s_['recall']['ci_lo']:.3f}, "
              f"{s_['recall']['ci_hi']:.3f}]"
              + (f"; test PR-AUC across {len(seeds)} training seeds {min(x['test_pr_auc'] for x in seeds):.3f}-"
                 f"{max(x['test_pr_auc'] for x in seeds):.3f}" if seeds else "")
              + ". Read every figure in this card to two decimals (`reports/confidence.md`).", ""]
    if sc:
        ranks = sc["ranks"]
        wins = {m: [a for a, r in rk.items() if r == 1] for m, rk in ranks.items()}
        lost = [a for a, r in ranks.get(sc["best"], {}).items() if r > 1]
        L += ["- Trust scorecard across all saved models (`reports/scorecard.md`): "
              + "; ".join(f"`{m}` best on {', '.join(w) if w else 'no axis'}" for m, w in wins.items()) + ". "
              + (f"The selected `{sc['best']}` is not best on {', '.join(lost)}." if lost else
                 f"`{sc['best']}` is best on every axis."), ""]
    L += ["## What the features buy (ablation)", ""]
    if abl:
        full = next(r for r in abl if r["variant"] == "full")["test_pr_auc"]
        drops = sorted((r for r in abl if r["variant"].startswith("drop")), key=lambda r: r["delta_test"])
        L += [f"Full model test PR-AUC {full:.4f}. Removing a feature group changes it by:", ""]
        L += [f"- `{r['variant'][5:]}`: {r['delta_test']:+.4f}" for r in drops]
        L += ["", "Account-history features are computed from strictly earlier transactions only "
              "(`sequence.py`); they need a feature store at inference time.", ""]
    else:
        L += ["_Not available: run `make ablation`._", ""]
    if exp:
        w = sorted(exp["weighting"], key=lambda r: r["test_cost"])[0]
        lc = exp["learning_curve"]
        L += [f"- Training experiments: lowest test cost from `{w['weighting']}` weighting with a `{w['threshold']}` "
              f"threshold ({w['test_cost']:.0f}). Learning curve: test PR-AUC {lc[0]['test_pr_auc']:.3f} at "
              f"{lc[0]['n_train']:,} rows -> {lc[-1]['test_pr_auc']:.3f} at {lc[-1]['n_train']:,}.", ""]
    L += ["## Robustness to evasion", ""]
    if rob:
        b, h = rob["baseline"], rob.get("hardened")
        L += ["| Attack | Baseline recall |" + (" Hardened recall |" if h else ""), "|---|---|" + ("---|" if h else "")]
        L += [f"| {k} | {v['recall']:.3f} |" + (f" {h[k]['recall']:.3f} |" if h else "") for k, v in b.items()]
        worst = min(b, key=lambda k: b[k]["recall"])
        L += ["", f"Weakest point: `{worst}` drops baseline recall to {b[worst]['recall']:.0%}. "
              + (f"Adversarial training (`models/hardened.joblib`) is the mitigation; its recall above is measured "
                 f"{HARDENING_SCOPE}. See `reports/robustness.md` for the false-positive cost of hardening." if h else
                 "Run `fraud-attack --harden` to mitigate."), ""]
    else:
        L += ["_Not available: run `make attack`._", ""]
    if cf:
        tp = cf["summary"].get("detected frauds/baseline"); hd = cf["summary"].get("detected frauds/hardened")
        if tp:
            line = (f"- Per-transaction fragility (counterfactual search, books kept consistent): "
                    f"{tp['fragile_share']:.0%} of detected frauds can be hidden with edits totalling under "
                    f"{cf['fragile_line']:.0%} relative change; median distance to the boundary "
                    f"{tp['median_distance'] if tp['median_distance'] is not None else float('nan'):.3f}")
            if hd and hd.get("median_distance") is not None:
                line += f", {hd['median_distance']:.3f} for the hardened model"
            fs = cf["summary"].get("detected frauds/full stack")
            if fs and fs.get("median_distance") is not None:
                line += f", {fs['median_distance']:.3f} against the full stack (review band + OOD)"
            L += [line + f". Most common edit: `{next(iter(tp['fields']), '-')}`.", ""]
    if poi:
        rows = [r for r in poi["rows"] if r["defence"] == "none"]
        clean, worst = rows[0], rows[-1]
        san = [r for r in poi["rows"] if r["defence"] == "sanitised"]
        L += [f"- Training-data poisoning (label-flipped copies of {poi['target_type']} frauds): at "
              f"{worst['dose']:.2%} of the training set, recall on that pattern goes {clean['recall_target']:.2f} -> "
              f"{worst['recall_target']:.2f} while test PR-AUC goes {clean['pr_auc']:.3f} -> {worst['pr_auc']:.3f}"
              + (f"; loss-based sanitisation removes {san[-1]['poison_removed']} of {san[-1]['poison_rows']} planted "
                 f"rows at that dose and brings the pattern's recall to {san[-1]['recall_target']:.2f}" if san else "")
              + ". Per-pattern recall belongs in every evaluation; label provenance is the real control.", ""]
    L += ["## Calibration and human review", ""]
    if cal:
        L += [f"- Brier {cal['brier_raw']:.5f} -> {cal['brier_cal']:.5f}, "
              f"ECE {cal['ece_raw']:.4f} -> {cal['ece_cal']:.4f} after isotonic calibration.",
              f"- Cost-derived threshold on calibrated probability: {cal['cost_threshold']:.4f}.",
              f"- Review band [{cal['review_band'][0]:.4f}, {cal['review_band'][1]:.4f}) sends "
              f"{cal['review_rate']:.2%} of traffic to a human instead of deciding automatically."
              # the band alone: the deployed decision also reviews every row the OOD detector flags (below)
              + (f" That is the band alone: the deployed decision also sends every row the OOD detector flags to "
                 f"review ({ood['test_flag_rate']:.2%} of the test split), so at most "
                 f"{cal['review_rate'] + ood['test_flag_rate']:.2%} goes to a human ({REVIEW_SCOPE})." if ood else ""),
              ""]
    else:
        L += ["_Not available: run `make calibrate`._", ""]
    if pol_s:
        sw = pol_s["sweep"]
        L += [f"- Policy sensitivity: moving the FN:FP cost ratio from {sw[0]['ratio']} to {sw[-1]['ratio']} moves "
              f"recall {sw[0]['recall']:.2f} -> {sw[-1]['recall']:.2f} and the alert rate {sw[0]['alert_rate']:.2%} -> "
              f"{sw[-1]['alert_rate']:.2%} with no retraining. The review band pays only if analysts decide its cases "
              f"correctly at least {pol_s['break_even_accuracy']:.0%} of the time (the model alone: "
              f"{pol_s['model_accuracy_in_band']:.0%}); see `reports/policy.md`.", ""]
    if conf:
        c = conf["chosen"]
        row = next(r for r in conf["rows"] if r["alpha"] == c["alpha"])
        L += [f"- Conformal prediction sets (alpha {c['alpha']}): test coverage legit {row['coverage_legit']:.4f}, "
              f"fraud {row['coverage_fraud']:.3f}; {row['review_rate']:.2%} of traffic gets an ambiguous set "
              "and goes to review. This is a distribution-free guarantee, independent of calibration.", ""]
    if unc:
        d = {r["group"]: r for r in unc["disagreement"]}
        ratio = d["combined"]["mean_std"] / max(d["legit"]["mean_std"], 1e-9)
        L += [f"- Bootstrap ensemble ({unc['k']} members): PR-AUC {unc['single_pr_auc']:.4f} -> "
              f"{unc['ensemble_pr_auc']:.4f}. "
              f"Members disagree {ratio:.0f}x more on combined-attack frauds than on legitimate traffic "
              f"({d['combined']['share_std_over_0.1']:.0%} vs {d['legit']['share_std_over_0.1']:.1%} with std > 0.1); "
              f"{SPREAD_SCOPE}.", ""]
    if pol:
        r = {x["policy"]: x for x in pol["results"]}
        g, c = r["global"], r["capped_fpr"]
        L += [f"- Threshold policy (segment `{pol['segment']}`): capping each segment's FPR at the overall rate "
              f"moves disparity {g['disparity_ratio']:.2f} -> {c['disparity_ratio']:.2f}, recall "
              f"{g['recall']:.3f} -> {c['recall']:.3f}, cost {g['test_cost']:.0f} -> {c['test_cost']:.0f}. "
              "Not applied by default; see `reports/threshold_policy.md`.", ""]
    L += ["## Inputs the model has never seen", ""]
    if ood:
        from fraud_detection.ood import describe_shifts

        caught, missed, notes = describe_shifts({r["group"]: r for r in ood["rates"]})
        q = {r["subset"]: r for r in ood["quality"]}
        L += [f"- Out-of-distribution detector (isolation forest + per-feature training envelope) flags "
              f"{ood['test_flag_rate']:.2%} of test traffic and routes it to review regardless of score.",
              "- Shifts it catches: " + (", ".join(caught) or "none") + ". Shifts it mostly misses: "
              + (", ".join(missed) or "none") + "." + "".join(f" Evasion: {n}." for n in notes),
              f"- Attack-detection ROC-AUC: OOD score {ood['attack_auc']['ood_score']:.3f}"
              + (f", ensemble disagreement {ood['attack_auc']['ensemble_std']:.3f}"
                 if "ensemble_std" in ood["attack_auc"] else "") + ".",
              f"- Fraud rate among flagged rows {q['out-of-distribution']['fraud_rate']:.2%} vs "
              f"{q['in-distribution']['fraud_rate']:.2%} in-distribution.", ""]
    else:
        L += ["_Not available: run `make ood`._", ""]
    L += ["## Temporal validity and drift", ""]
    if drift:
        r, t = drift["random"], drift["temporal"]
        top_psi = sorted(drift["psi"].items(), key=lambda kv: -kv[1])[:3]
        L += [f"- PR-AUC: random split {r['pr_auc']} vs time-based split {t['pr_auc']}; "
              f"recall {r['recall']} vs {t['recall']}.",
              "- Largest feature PSI (early vs late): " + ", ".join(f"{k} {v:.3f}" for k, v in top_psi) + ".",
              "- Monitoring signals that need no labels: daily alert rate and mean score (`reports/drift.md`).", ""]
    else:
        L += ["_Not available: run `make drift`._", ""]
    if rep:
        lg = rep["lags"]
        pop = lg.get("population", {}); ev = lg.get("evasion", {})
        seen_ev = [k for k, v in ev.items() if v is not None and not k.startswith("labels")]
        L += [f"- Streaming replay (shift on day {rep['shift_day']} of the test period): a population shift is caught "
              f"by the monitor {pop.get('monitor alert', pop.get('monitor warn'))} day(s) after it starts. An evasion "
              "shift, where only the frauds change, is "
              + (f"seen only by {', '.join(seen_ev)}" if seen_ev else "seen by no label-free signal")
              + "; label latency is the real time-to-detect for an adaptive adversary (`reports/replay.md`).", ""]
    if fb:
        last = max(r["round"] for r in fb["rows"])
        fin = {r["policy"]: r for r in fb["rows"] if r["round"] == last}
        if {"oracle", "flagged_only", "flagged_plus_audit"} <= set(fin):
            ta = fin.get("flagged_plus_targeted_audit")
            L += [f"- Retraining feedback loop ({fb['novel_share']:.0%} of new frauds use the evasion pattern): after "
                  f"{last} rounds, recall on that pattern is {fin['oracle']['novel_recall']:.2f} with full labels, "
                  f"{fin['flagged_only']['novel_recall']:.2f} when only flagged rows are labelled, "
                  f"{fin['flagged_plus_audit']['novel_recall']:.2f} with a {fb['audit_rate']:.0%} random audit"
                  + (f", {ta['novel_recall']:.2f} when that budget goes to the highest-scoring unflagged rows" if ta
                     else "")
                  + ". The review queue must include unflagged traffic or the model never learns what it misses "
                  "(`reports/feedback.md`).", ""]
    L += ["## Segment audit (who bears the errors)", ""]
    if fair and fair["summary"]:
        flagged = [r for r in fair["summary"] if r["flag"]]
        L += ["| Segment | Worst group (FPR) | Overall FPR | Ratio | Flag |", "|---|---|---|---|---|"]
        L += [f"| {r['segment']} | {r['fpr_worst_group']} ({r['fpr_worst']:.3%}) | {r['fpr_overall']:.3%} | "
              f"{r['disparity_ratio']:.2f} | {'yes' if r['flag'] else 'no'} |" for r in fair["summary"]]
        L += ["", ("Flagged segments: " + ", ".join(r["segment"] for r in flagged) + ". These groups receive "
                   "disproportionately many false positives; review the threshold or features before deployment."
                   if flagged else "No segment exceeds the 1.25x false-positive disparity line."),
              " PaySim has no demographic fields, so this is an operational audit, not a protected-class one.", ""]
        par = fair.get("parity") or []
        if par:
            off = [r for r in par if r["over_or_under"] != "about right"]
            worst = max(par, key=lambda r: r["ece"])
            named = ", ".join(f"{r['segment']} = {r['group']} ({r['over_or_under']})" for r in off[:4])
            L += [f"- Calibration parity: worst-calibrated group {worst['segment']} = {worst['group']} (ECE "
                  f"{worst['ece']:.4f}); {len(off)} of {len(par)} groups have their risk over- or understated by more "
                  "than 1.5x" + (f": {named}" + ("..." if len(off) > 4 else "") if off else "") + ".", ""]
    else:
        L += ["_Not available: run `make fairness`._", ""]
    L += ["## Privacy of the training data", ""]
    if priv and priv["models"]:
        worst = max(priv["models"], key=lambda r: r["auc_fraud"])
        L += ["- Membership inference (loss-threshold attack), AUC for identifying training frauds: "
              + ", ".join(f"`{r['model']}` {r['auc_fraud']:.3f}" for r in priv["models"]) + " (0.5 = no leakage).",
              f"- `{worst['model']}` memorises its training frauds most"
              + (f"; larger random-forest leaves lower the attack AUC to {priv['sweep'][-1]['attack_auc_fraud']:.3f} "
                 f"at test PR-AUC {priv['sweep'][-1]['test_pr_auc']:.4f} (`reports/privacy.md`)." if priv["sweep"]
                 else "."),
              "- The served model should not be exposed to unlimited untrusted queries; the API supports keys and "
              "logs no identifiers.", ""]
    else:
        L += ["_Not available: run `make privacy`._", ""]
    L += ["## Explainability", "",
          "- Global: SHAP mean |contribution| and summary plots (`reports/figures/shap_*.png`).",
          "- Local: `fraud-explain` returns the top signed log-odds contributions per transaction.",
          "- Analyst notes: `fraud-narrate` writes case notes from those reasons; LLM-written notes are checked "
          "against the facts and discarded if they cite numbers or signals that are not in the evidence.",
          "- Recourse: `fraud-counterfactual` finds the smallest consistent edit that would have passed a flagged "
          "transaction (`reports/counterfactual.md`).", ""]
    if stab:
        tp = stab.get("perturbation: true positives"); cm = stab.get("baseline vs hardened")
        if tp:
            L += [f"- Stability: under a {stab['jitter']:.0%} jitter of the money fields the top reason survives "
                  f"{tp['same_top1']:.0%} of the time (top-{stab['top_k']} overlap {tp['mean_jaccard']:.2f})"
                  + (f"; the baseline and hardened models share the top reason only {cm['same_top1']:.0%} of the time, "
                     "so case notes must be regenerated after a promotion" if cm else "")
                  + " (`reports/stability.md`).", ""]
    L += ["## Are the safety mechanisms themselves tested?", ""]
    if evals:
        d5 = next((r for r in evals["deletion"] if r["k"] == 5), evals["deletion"][-1])
        L += [f"- Narrative gate red team: catches {evals['gate_catch_rate']:.0%} of adversarial case notes "
              f"(invented amounts and counts, borrowed numbers, near-miss features, overridden decisions, "
              f"unsupported context), rejects {evals['gate_false_rejection']:.0%} of faithful ones"
              + (f"; remaining holes: {', '.join(evals['holes'])}." if evals["holes"] else ".")
              + f" These rates are {GATE_SCOPE}.",
              f"- Explanation deletion test: replacing the top-{d5['k']} attributed features with legitimate-traffic "
              f"medians drops fraud log-odds {d5['ratio']:.1f}x more than replacing {d5['k']} random features."]
        inj = evals.get("injection") or {}
        if inj:
            L += [f"- Prompt injection: {inj['payloads']} payloads planted in the identifier fields reached the LLM's "
                  f"facts {inj['reached_prompt']} times; had a writer complied, the gate rejects "
                  + ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in inj["containment"].items())
                  + "; " + type_payload(inj, " before any facts are built (the facts carry `type` from a closed set "
                                             "of five)") + "."]
        L.append("")
    else:
        L += ["_Not available: run `make safety-evals`._", ""]
    L += ["## Limitations and ethical considerations", "",
          "- Adversaries, measurements, mitigations and residual risks are laid out in `THREAT_MODEL.md`, generated "
          "from the same artifacts as this card.",
          "- The strongest signals are accounting inconsistencies that an informed adversary can remove; "
          "the robustness section quantifies this. Do not treat recall on clean data as the operating recall.",
          "- The data is a simulation (PaySim) calibrated to one mobile-money provider; "
          "fraud patterns elsewhere differ.",
          "- No demographic attributes exist in the data, so group fairness could not be measured. If deployed on "
          "real accounts, measure false-positive rates by customer segment before relying on the auto-block band.",
          "- False positives freeze legitimate customers' money. The review band and the cost weights encode a "
          "specific tradeoff; they are policy choices and should be owned by the business, not the model.",
          "- Scores are calibrated on the validation period only; recalibrate when the alert rate drifts.",
          "- Cumulative account-history counts are non-stationary by construction (they grow as history accumulates); "
          "prefer the windowed 24h variants in a long-lived deployment, or retrain on a rolling window.", ""]
    L += ["## Maintenance", ""]
    if lin:
        sa = lin.get("stale_artifacts", lin["stale"])
        stale = (f"stale artifacts at card time: {', '.join(sa)}" if sa
                 else "every artifact postdates the model and data")
        L += [f"- Artifact lineage: model fingerprint `{lin['model']['fingerprint']}`, data fingerprint "
              f"`{lin['data']['fingerprint']}`; " + stale
              + (f"; not run: {', '.join(lin['missing'])}" if lin["missing"] else "")
              + ". `fraud-lineage --strict` fails when any report predates the model (`reports/lineage.md`)."]
    L += [
          "- Retrain and recalibrate on a schedule or when daily alert rate moves outside its historical band.",
          "- Re-run `make trust` (every trust module, then this card and REPORT.md) after every retrain.",
          "- Promotion goes through `fraud-release`: a challenger replaces the champion only if feature contract, "
          "PR-AUC, recall, recall under attack, calibration error and FPR disparity all hold within stated tolerances; "
          "the previous champion is kept for rollback."
          + (f" Last run: `{rel['challenger_path']}` -> **{rel['verdict']}**"
             + (" (" + "; ".join(rel["reasons"]) + ")" if rel["reasons"] else "") + "." if rel else ""), ""]
    if art.missing:  # after the title and date line, before the first section
        L[4:4] = ["_Missing artifacts; the parts of this card that need them are left out: "
                  + ", ".join(f"`{n}` ({make_hint([n])})" for n in art.missing) + "._", ""]
    return "\n".join(L)


def main():
    out = card_path()
    out.write_text(build())
    print(f"wrote {config.shown(out)}")


if __name__ == "__main__":
    main()
