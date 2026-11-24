"""Generate MODEL_CARD.md from the artifacts the pipeline has written.

Follows the structure of Mitchell et al., "Model Cards for Model Reporting" (2019). Sections whose
artifact is missing say so instead of being silently dropped, so the card is honest about what was run.
"""

import json
from datetime import date

from fraud_detection import config

CARD_PATH = config.ROOT / "MODEL_CARD.md"


def _load(name):
    p = config.MODELS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def _row(m):
    return (f"| {m['pr_auc']} | {m['roc_auc']} | {m['precision']} | {m['recall']} | {m['f1']} | "
            f"{m['accuracy']} | {m['threshold']} |")


def build() -> str:
    val, test, _thr = _load("metrics_val.json"), _load("test_metrics.json"), _load("thresholds.json")
    rob, cal, drift = _load("robustness.json"), _load("calibration.json"), _load("drift.json")
    fair, conf, evals = _load("fairness.json"), _load("conformal.json"), _load("safety_evals.json")
    abl = _load("ablation.json")
    unc, exp, pol = _load("uncertainty.json"), _load("experiments.json"), _load("threshold_policy.json")
    best = val["best"] if val else "unknown"
    data_note = config.data_source()

    L = [f"# Model card: fraud detection ({best})", "",
         f"_Generated {date.today().isoformat()} by `fraud-model-card`._", ""]
    L += ["## Model details", "",
          "- Task: binary classification of mobile-money transactions as fraud / legitimate.",
          f"- Best model: `{best}`, selected by validation PR-AUC among "
          + (", ".join(k for k in val if k != "best") if val else "the trained models") + ".",
          "- Features: balance deltas and errors, amount ratios, transaction type, hour of day, merchant flag "
          "(`src/fraud_detection/features.py`). No customer identifiers.",
          "- Decision rule: calibrated probability thresholded by business cost "
          f"(FN costs {config.COST_FALSE_NEGATIVE:g}x a FP), with an abstain band routed to human review.", ""]
    L += ["## Intended use", "",
          "- Primary: rank and flag transactions for a human fraud-review team; auto-block only above the high band.",
          "- Users: fraud analysts and the engineers who monitor the model.",
          "- Out of scope: credit decisions, account closure, or any use where the flag alone is the final action; "
          "any population or payment system other than the one it was trained on.", ""]
    L += ["## Training data", "", f"- Source: {data_note}.",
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
              + ("Adversarial training (`models/hardened.joblib`) is the mitigation; see `reports/robustness.md` "
                 "for its false-positive cost." if h else "Run `fraud-attack --harden` to mitigate."), ""]
    else:
        L += ["_Not available: run `make attack`._", ""]
    L += ["## Calibration and human review", ""]
    if cal:
        L += [f"- Brier {cal['brier_raw']:.5f} -> {cal['brier_cal']:.5f}, "
              f"ECE {cal['ece_raw']:.4f} -> {cal['ece_cal']:.4f} after isotonic calibration.",
              f"- Cost-derived threshold on calibrated probability: {cal['cost_threshold']:.4f}.",
              f"- Review band [{cal['review_band'][0]:.4f}, {cal['review_band'][1]:.4f}) sends "
              f"{cal['review_rate']:.2%} of traffic to a human instead of deciding automatically.", ""]
    else:
        L += ["_Not available: run `make calibrate`._", ""]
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
              f"({d['combined']['share_std_over_0.1']:.0%} vs {d['legit']['share_std_over_0.1']:.1%} with std > 0.1), "
              "so disagreement doubles as an evasion signal.", ""]
    if pol:
        r = {x["policy"]: x for x in pol["results"]}
        g, c = r["global"], r["capped_fpr"]
        L += [f"- Threshold policy (segment `{pol['segment']}`): capping each segment's FPR at the overall rate "
              f"moves disparity {g['disparity_ratio']:.2f} -> {c['disparity_ratio']:.2f}, recall "
              f"{g['recall']:.3f} -> {c['recall']:.3f}, cost {g['test_cost']:.0f} -> {c['test_cost']:.0f}. "
              "Not applied by default; see `reports/threshold_policy.md`.", ""]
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
    else:
        L += ["_Not available: run `make fairness`._", ""]
    L += ["## Explainability", "",
          "- Global: SHAP mean |contribution| and summary plots (`reports/figures/shap_*.png`).",
          "- Local: `fraud-explain` returns the top signed log-odds contributions per transaction.",
          "- Analyst notes: `fraud-narrate` writes case notes from those reasons; LLM-written notes are checked "
          "against the facts and discarded if they cite numbers or signals that are not in the evidence.", ""]
    L += ["## Are the safety mechanisms themselves tested?", ""]
    if evals:
        d5 = next((r for r in evals["deletion"] if r["k"] == 5), evals["deletion"][-1])
        L += [f"- Narrative gate red team: catches {evals['gate_catch_rate']:.0%} of adversarial case notes "
              f"(invented amounts and counts, borrowed numbers, near-miss features, overridden decisions, "
              f"unsupported context), rejects {evals['gate_false_rejection']:.0%} of faithful ones"
              + (f"; remaining holes: {', '.join(evals['holes'])}." if evals["holes"] else "."),
              f"- Explanation deletion test: replacing the top-{d5['k']} attributed features with legitimate-traffic "
              f"medians drops fraud log-odds {d5['ratio']:.1f}x more than replacing {d5['k']} random features.", ""]
    else:
        L += ["_Not available: run `make safety-evals`._", ""]
    L += ["## Limitations and ethical considerations", "",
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
    L += ["## Maintenance", "",
          "- Retrain and recalibrate on a schedule or when daily alert rate moves outside its historical band.",
          "- Re-run `make trust` (attack, calibrate, drift, explain) after every retrain and regenerate this card.", ""]
    return "\n".join(L)


def main():
    CARD_PATH.write_text(build())
    print(f"wrote {CARD_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
