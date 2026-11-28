"""The README summary block's comparative claims, with p-values, minimum detectable effects, Holm and BH, and a
strength label (sprint a03-statistics). Reads claims.json (claims.py); writes claims_table.csv and .json.

For a claim whose pairing is unknown (only marginal counts were published), the p-value is a bracket: `p_low` from
the most favourable pairing (every discordant fraud on one side), `p_high` from the unpaired test. Holm and BH are
applied twice, to the best case (`p_low`) and to the stated or conservative value (`p_used`).

Strength rule (stated in docs/statistical_reliability_audit.md, section 2): statistically convincing if the
Holm-adjusted `p_used` < 0.05; directionally suggestive if not, but `p_low` < 0.05; highly uncertain otherwise;
unsupported where the claim's test is mis-specified or contradicted (set by hand, with the reason).

    $PY scripts/sprint/a03-statistics/claims_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims  # noqa: E402
import fresh  # noqa: E402

from fraud_detection import stats  # noqa: E402


def build(c: dict) -> pd.DataFrame:
    pw = c["power"]
    rows = []

    def add(rid, bullet, claim, effect, p_low, p_high=None, test="", n="", mde=None, override=None, note=""):
        rows.append({"id": rid, "bullet": bullet, "claim": claim, "effect": effect, "test": test, "n": n,
                     "p_low": p_low, "p_used": p_high if p_high is not None else p_low, "mde_80": mde,
                     "override": override, "note": note})

    r = c["hgb_vs_rf_val"]["pr_auc"]
    add("R1", "Model", "booster beats forest on validation PR-AUC", r["delta"], r["p_bootstrap"],
        test="paired bootstrap", n="59 frauds", mde=stats.mde_normal(r["sd"]))
    r = c["hgb_vs_rf_test"]["pr_auc"]
    add("R2", "Scorecard", "booster best on PR-AUC (vs forest, test)", r["delta"], r["p_bootstrap"],
        test="paired bootstrap", n="58 frauds", mde=stats.mde_normal(r["sd"]))
    r = c["hgb_vs_rf_test"]["recall"]
    add("R3", "Scorecard", "booster best on recall (vs forest)", r["delta"], r["p_mcnemar"],
        test=f"McNemar ({r['only_b_caught']} vs {r['only_a_caught']} discordant)", n="58 frauds")
    r = c["hgb_vs_rf_test"]["precision"]
    add("R4", "Scorecard", "booster loses on precision (forest 0.608 vs 0.576)", r["delta"], r["p_bootstrap"],
        test="paired bootstrap", n="92 vs 79 flagged", mde=stats.mde_normal(r["sd"]))
    r = c["combined_attack_hgb_vs_rf"]
    add("R5", "Scorecard", "booster best on attack recall (vs forest)", r["b"] - r["a"], r["p_mcnemar"],
        test=f"McNemar ({r['only_b']} vs {r['only_a']})", n="58 frauds")
    priv = {m["model"]: m for m in claims.load_json("privacy.json")["models"]}
    se_auc = np.sqrt((58 + 58 + 1) / (12 * 58 * 58))
    d_mi = priv["hist_gradient_boosting"]["auc_fraud"] - priv["logistic_regression"]["auc_fraud"]
    add("R6", "Scorecard", "booster loses on privacy (MI AUC 0.538 vs regression 0.482)", d_mi,
        float(2 * st.norm.sf(abs(d_mi) / (np.sqrt(2) * se_auc))), test="unpaired Mann-Whitney normal", n="58+58")
    add("R7", "Scorecard", "booster loses on boundary distance (0.306 vs 0.99996)", None, None,
        override="unsupported", note="distance saturates at 1 (AUD-13); per-row distances not saved")
    r = c["ablation_balance_errors"]
    add("R8", "Features", "removing balance errors costs 0.408 PR-AUC", r["delta"], r["p_unpaired_bound"],
        test="unpaired bound (ablated SD assumed >= 0.06)", n="58 frauds")
    r = c["training_lowest_cost"]
    add("R9", "Training", "balanced + tuned threshold cheapest (89 vs 100, same model at 0.5)",
        r["best"]["test_cost"] - r["runner_up"]["test_cost"], r["runner_up_same_model_p"],
        test="paired bootstrap of cost", n="45,000 rows")
    lo, hi = r["third_fn_bracket"]
    add("R10", "Training", "... and cheaper than cost weighting at 0.5 (89 vs 102)",
        r["best"]["test_cost"] - r["third"]["test_cost"], None, override="highly uncertain",
        note=f"different models; FN 5 vs 9 alone gives p in [{lo:.3f}, {hi:.3f}] and FP goes the other way (39 vs 12)")
    r = c["evasion_small_amounts_vs_clean"]
    add("R11", "Evasion", "small_amounts cuts recall 0.91 -> 0.22", r["b"] - r["a"], r["p_mcnemar"],
        test=f"McNemar ({r['only_b']} vs {r['only_a']})", n="58 frauds")
    r = c["hardened_vs_baseline_small_amounts"]
    add("R12", "Evasion", "adversarial training recovers it to 0.78", r["b"] - r["a"], r["p_mcnemar"],
        test=f"McNemar ({r['only_b']} vs {r['only_a']})", n="58 frauds",
        note="attacks seen in training (AUD-14)")
    r = c["ood_combined_attack"]
    add("R13", "Novelty", "OOD detector catches combined_attack", r["b"] - r["a"], r["p_mcnemar"],
        test=f"McNemar, same frauds before/after ({r['only_b']} vs {r['only_a']})", n="58 frauds",
        override="unsupported",
        note=f"flagged {r['clean_frauds_flagged']}/58 clean vs {r['attacked_flagged']}/58 attacked; the report's "
             "baseline is legitimate traffic")
    r = c["calibration"]
    add("R14", "Calibration", "ECE 0.0019 -> 0.0002", r["ece_cal"] - r["ece_raw"], r["p_ece"],
        test="paired bootstrap", n="45,000 rows", note="ECE is degenerate here (AUD-10); Brier p = "
                                                       f"{r['p_brier']:.4f}")
    add("R15", "Policy", "review band pays only above 85% analyst accuracy (model 70%)", None, None,
        override="highly uncertain", note="break-even from 29 frauds and 108 legitimate rows in the band, no interval")
    r = c["poisoning_recall_target"]
    lo, hi = r["p_bracket"]
    add("R16", "Poisoning", "1% flips take CASH_OUT recall 0.84 -> 0.66", (r["poisoned"] - r["clean"]) / r["n"], lo, hi,
        test="McNemar best case / unpaired", n="32 frauds")
    sd = c["power"]["pr_auc_single_sd"]
    add("R17", "Poisoning", "... while PR-AUC moves 0.889 -> 0.746", -0.143,
        float(2 * st.norm.sf(0.143 / (np.sqrt(2) * sd))), test="unpaired (paired would be smaller)", n="58 frauds")
    add("R18", "Time to detect", "evasion: only ood_rate, review, backlog react", None, None,
        override="unsupported", note="the same signals fire on a null replay (AUD-12)")
    r = c["feedback"]
    lo, hi = r["oracle_vs_flagged_p_bracket"]
    add("R19", "Feedback loop", "full labels 0.72 vs flagged-only 0.62", (r["oracle"] - r["flagged_only"]) / 58, lo, hi,
        test="McNemar best case / unpaired", n="58 frauds")
    lo, hi = r["targeted_vs_flagged_p_bracket"]
    add("R20", "Feedback loop", "targeted audit 0.71 vs flagged-only 0.62", (r["targeted"] - r["flagged_only"]) / 58,
        lo, hi, test="McNemar best case / unpaired", n="58 frauds")
    r = c["temporal_vs_random"]
    add("R21", "Time", "temporal split PR-AUC 0.938 vs random 0.889", r["delta"], r["p_unpaired"],
        test="unpaired z", n=f"{r['temporal_frauds']} vs 58 frauds", mde=pw["pr_auc_unpaired_mde_80"])
    for s, v in c["fairness"]["segments"].items():
        add(f"R22.{s}", "Segments", f"{s} worst-group FPR disparity > 1.25 (ratio {v['ratio']:.2f})",
            v["ratio"] - 1.25, v["p_one_sided_ratio_le_1.25"],
            test="row bootstrap incl. worst-group selection, one-sided", n="39 false positives",
            note=f"95% CI [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    r = c["threshold_policy_disparity"]
    add("R23", "Thresholds", "capping per-segment FPR moves disparity 4.19 -> 2.84", r["capped"] - r["global"],
        r["p"], test="paired bootstrap", n="45,000 rows")
    r = c["threshold_policy_cost"]
    add("R24", "Thresholds", "... at cost 89 -> 124", r["capped"] - r["global"], r["p"], test="paired bootstrap",
        n="45,000 rows")
    r = c["privacy"]
    add("R25", "Privacy", "forest membership-inference AUC 0.751 > 0.5", r["random_forest"]["auc"] - 0.5,
        r["random_forest"]["p_vs_0.5"], test="Mann-Whitney normal", n="58+58")
    add("R26", "Privacy", "forest leaks more than the booster (0.751 vs 0.538)", None, r["rf_vs_hgb_p_unpaired"],
        test="unpaired", n="58+58")
    r = c["hardened_vs_champion_test"]
    add("R27", "Release gate", "hardened worse on test PR-AUC (0.8345 vs 0.8887)", r["pr_auc"]["delta"],
        r["pr_auc"]["p_bootstrap"], test="paired bootstrap", n="58 frauds", mde=stats.mde_normal(r["pr_auc"]["sd"]))
    add("R28", "Release gate", "hardened worse on recall (0.862 vs 0.914)", r["recall"]["delta"],
        r["recall"]["p_mcnemar"],
        test=f"McNemar ({r['recall']['only_b_caught']} vs {r['recall']['only_a_caught']})", n="58 frauds")
    g = c["fairness"]["gate_disparity"]
    add("R29", "Release gate", "hardened worse on worst FPR disparity (5.88 vs 4.19)", g["delta"], g["p_bootstrap"],
        test="paired bootstrap incl. max selection", n="39 vs 47 false positives")
    df = pd.DataFrame(rows)
    testable = df.p_used.notna()
    for col in ("p_low", "p_used"):
        df[f"holm_{col}"] = np.nan
        df[f"bh_{col}"] = np.nan
        df.loc[testable, f"holm_{col}"] = stats.holm(df.loc[testable, col].to_numpy(float))
        df.loc[testable, f"bh_{col}"] = stats.benjamini_hochberg(df.loc[testable, col].to_numpy(float))

    def strength(r):
        if isinstance(r.override, str) and r.override:  # pandas stores a missing override as NaN, which is truthy
            return r.override
        if r.holm_p_used < 0.05:
            return "statistically convincing"
        if r.p_low < 0.05:
            return "directionally suggestive"
        return "highly uncertain"
    df["strength"] = df.apply(strength, axis=1)
    return df


def main():
    c = json.loads((claims.OUT / "claims.json").read_text())
    df = build(c)
    df.to_csv(claims.OUT / "claims_table.csv", index=False)
    (claims.OUT / "claims_table.json").write_text(df.to_json(orient="records", indent=2))
    pd.set_option("display.width", 250)
    print(df[["id", "claim", "effect", "p_low", "p_used", "holm_p_used", "bh_p_used", "strength"]].to_string())
    print(df.strength.value_counts().to_string())
    print("testable comparisons:", int(df.p_used.notna().sum()), "of", len(df))


if __name__ == "__main__":
    fresh.RESULTS.mkdir(parents=True, exist_ok=True)
    main()
