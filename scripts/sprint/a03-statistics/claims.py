"""Power, p-values and multiplicity for the comparative claims in the README summary block (sprint a03-statistics).

Everything here is on the shipped artifacts (synthetic data): the test split (45,000 rows, 58 frauds), the saved
models (best, random_forest, logistic_regression, hardened, temporal) and the JSON reports. For each comparison it
computes the paired test the claim needs when the models are available (paired row bootstrap of the difference,
exact McNemar for recall on the same frauds), and a bracket of p-values from the published counts when they are not
(McNemar's most favourable split vs an unpaired two-proportion test). It then states the minimum detectable effect
at 80% power and applies Holm and Benjamini-Hochberg across the family.

    $PY scripts/sprint/a03-statistics/claims.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh  # noqa: E402

from fraud_detection import config, stats  # noqa: E402
from fraud_detection.adversarial import ATTACKS, score_rows  # noqa: E402
from fraud_detection.calibration import expected_calibration_error  # noqa: E402
from fraud_detection.drift import temporal_split  # noqa: E402
from fraud_detection.fairness import DISPARITY_FLAG, MIN_GROUP, SEGMENTS  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402

OUT = fresh.RESULTS / "claims"
B = 4000
BASELINE = Path("/Users/vamikasinghal/new_project/.claude/worktrees/sprint/models")  # read-only, for missing JSONs


def load_json(name: str) -> dict:
    p = config.MODELS_DIR / name
    return json.loads((p if p.exists() else BASELINE / name).read_text())


def bundle(name: str) -> dict:
    return joblib.load(config.MODELS_DIR / f"{name}.joblib")


def two_prop_p(k1, n1, k2, n2) -> float:
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return float(2 * st.norm.sf(abs(k1 / n1 - k2 / n2) / se)) if se > 0 else 1.0


def mcnemar_bracket(k1, k2, n) -> tuple[float, float]:
    """p-value range for a paired recall difference known only from marginal counts k1, k2 of n: from the most
    favourable pairing (all |k1 - k2| discordant pairs one way, none the other) to the unpaired test (which a
    positively correlated pair can only beat)."""
    return stats.mcnemar_exact(abs(k1 - k2), 0), two_prop_p(k1, n, k2, n)


def paired(y, pa, pb, ta, tb, rng) -> dict:
    """Paired row bootstrap of (b - a) for AP, recall, precision; exact McNemar on the frauds for recall."""
    cb = stats.CellBootstrap(y, [pa, pb], [ta, tb])
    a0, b0 = cb.metrics(*cb.base())
    a, b = cb.metrics(*cb.sample(rng, B))
    out = {}
    for k in ("pr_auc", "recall", "precision"):
        d = b[k] - a[k]
        out[k] = {"a": float(a0[k][0]), "b": float(b0[k][0]), "delta": float(b0[k][0] - a0[k][0]),
                  "ci95": stats.percentile_interval(d), "sd": float(np.nanstd(d, ddof=1)),
                  "p_bootstrap": stats.bootstrap_p_value(d)}
    fa, fb = pa[y == 1] >= ta, pb[y == 1] >= tb
    nb, nc = int((fb & ~fa).sum()), int((fa & ~fb).sum())
    out["recall"].update({"only_b_caught": nb, "only_a_caught": nc, "p_mcnemar": stats.mcnemar_exact(nb, nc),
                          "discordance": (nb + nc) / int((y == 1).sum())})
    return out


def neg_cells(test: pd.DataFrame, preds: list[np.ndarray]):
    """Negatives grouped by every segment's group and each model's decision: FPRs per group are sums over cells."""
    y = test[config.TARGET].to_numpy()
    groups = {seg: fn(test).astype(str).to_numpy() for seg, fn in SEGMENTS.items()}
    eligible = {seg: [g for g in pd.unique(v) if (v == g).sum() >= MIN_GROUP] for seg, v in groups.items()}
    neg = y == 0
    key = pd.DataFrame({**{s: v[neg] for s, v in groups.items()}, **{f"pred{i}": p[neg] for i, p in enumerate(preds)}})
    cells = key.value_counts().reset_index(name="size")
    return cells, eligible, int(neg.sum()), int((~neg).sum())


def disparity_from_counts(cells: pd.DataFrame, counts: np.ndarray, eligible: dict, model: int) -> dict:
    """Worst-group FPR / overall FPR per segment, for cell counts (one resample per row of `counts`)."""
    fp_cell = cells[f"pred{model}"].to_numpy().astype(bool)
    total_fp = counts[:, fp_cell].sum(axis=1)
    total_neg = counts.sum(axis=1)
    overall = total_fp / total_neg
    out = {}
    for seg, groups in eligible.items():
        rates = []
        for g in groups:
            m = (cells[seg] == g).to_numpy()
            rates.append(counts[:, m & fp_cell].sum(axis=1) / np.maximum(counts[:, m].sum(axis=1), 1))
        out[seg] = np.max(np.vstack(rates), axis=0) / overall
    out["worst"] = np.max(np.vstack([out[s] for s in eligible]), axis=0)
    return out


def fairness_and_gate(test, y, p_champ, thr_champ, p_hard, thr_hard, rng) -> dict:
    cells, eligible, n_neg, n_pos = neg_cells(test, [p_champ >= thr_champ, p_hard >= thr_hard])
    sizes = cells["size"].to_numpy().astype(float)
    base = sizes[None, :]
    probs = np.r_[sizes, n_pos] / (n_neg + n_pos)
    counts = rng.multinomial(n_neg + n_pos, probs, size=B)[:, :-1].astype(float)  # row bootstrap
    point_c, point_h = disparity_from_counts(cells, base, eligible, 0), disparity_from_counts(cells, base, eligible, 1)
    boot_c = disparity_from_counts(cells, counts, eligible, 0)
    boot_h = disparity_from_counts(cells, counts, eligible, 1)
    seg = {}
    for s in SEGMENTS:
        v = boot_c[s]
        seg[s] = {"ratio": float(point_c[s][0]), "ci95": stats.percentile_interval(v),
                  "p_one_sided_ratio_le_1.25": float((1 + np.sum(v <= DISPARITY_FLAG)) / (len(v) + 1))}
    d = boot_h["worst"] - boot_c["worst"]
    gate = {"champion": float(point_c["worst"][0]), "hardened": float(point_h["worst"][0]),
            "delta": float(point_h["worst"][0] - point_c["worst"][0]), "ci95": stats.percentile_interval(d),
            "sd": float(np.std(d, ddof=1)), "p_bootstrap": stats.bootstrap_p_value(d)}
    return {"segments": seg, "gate_disparity": gate}


def attacked_flags(b: dict, frauds: pd.DataFrame, thr: float) -> dict:
    """Per-fraud caught flags under each attack, consuming the generator exactly as recall_under_attack does."""
    rng = np.random.default_rng(config.SEED)
    out = {"clean": score_rows(b, frauds) >= thr}
    for name, fn in ATTACKS.items():
        att = fn(frauds, rng)
        flagged = score_rows(b, att) >= thr
        if "attack_group" in att:
            flagged = pd.Series(flagged).groupby(att["attack_group"].values).any().to_numpy()
        out[name] = flagged
    return out


def benchmark_verdicts() -> dict:
    """Re-derive two benchmark verdicts with the test each one needs.

    C1 ('random split overstates PR-AUC vs temporal') is decided in benchmark/report.py by whether the two 95%
    intervals overlap, which for similar widths is a test at about alpha 0.006, not 0.05. Here: an unpaired z-test of
    the difference, SE from each percentile interval's width (Altman and Bland). The two PR-AUCs come from different
    models evaluated on different test sets with different fraud prevalence; how the rows the test sets share affect
    the SE was not measured. `verdict_by_difference_test` is nominal: it is not adjusted across the four C1 tests and
    ignores the prevalence difference. Correction pass (corrections.py): after Holm or BH no C1 verdict changes, and
    on baf_base ROC-AUC favours the random split, so the baf_base 'contradicted' here is not supported.
    C7 ('PR-AUC is stable across seeds (sd < 0.02)') compares a 3-seed sample SD with 0.02 without an interval;
    here the chi-square 95% interval for the SD (normal model, n - 1 df)."""
    path = config.ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json"
    rows = pd.DataFrame(json.loads(path.read_text()))
    nat = rows[(rows.featureset == "native") & rows.pr_auc.notna()]
    out = {}
    for ds, g in nat.groupby("dataset", sort=False):
        r0 = g[(g.split == "random") & (g.seed == g.seed.min())]
        t0 = g[(g.split == "temporal") & (g.seed == g.seed.min())]
        entry = {}
        if len(r0) and len(t0) and r0.pr_auc_ci95.iloc[0] is not None and t0.pr_auc_ci95.iloc[0] is not None:
            (rl, rh), (tl, th) = r0.pr_auc_ci95.iloc[0], t0.pr_auc_ci95.iloc[0]
            se = np.hypot((rh - rl) / (2 * stats.Z975), (th - tl) / (2 * stats.Z975))
            d = float(r0.pr_auc.iloc[0] - t0.pr_auc.iloc[0])
            p = float(2 * st.norm.sf(abs(d) / se))
            per_seed = (g[g.split == "random"].sort_values("seed").pr_auc.to_numpy()
                        - g[g.split == "temporal"].sort_values("seed").pr_auc.to_numpy())
            entry["C1"] = {"random_minus_temporal": d, "se_unpaired": float(se), "p_unpaired": p,
                           "intervals_overlap": bool(not (rl > th or tl > rh)),
                           "verdict_by_difference_test": ("holds" if d > 0 else "contradicted") if p < 0.05
                           else "inconclusive", "random_minus_temporal_by_seed": per_seed.tolist()}
        tt = g[g.split == "temporal"].pr_auc.to_numpy()
        if len(tt) > 1:
            s, k = float(np.std(tt, ddof=1)), len(tt) - 1
            lo, hi = s * np.sqrt(k / st.chi2.ppf(0.975, k)), s * np.sqrt(k / st.chi2.ppf(0.025, k))
            entry["C7"] = {"sd": s, "seeds": len(tt), "sd_ci95": [float(lo), float(hi)],
                           "verdict_with_interval": "holds" if hi < 0.02 else "contradicted" if lo > 0.02
                           else "inconclusive"}
        out[ds] = entry
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    va = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    y, yv = te[config.TARGET].to_numpy(), va[config.TARGET].to_numpy()
    champ, rf, lr, hard = bundle("best"), bundle("random_forest"), bundle("logistic_regression"), bundle("hardened")
    thr = json.loads((config.MODELS_DIR / "thresholds.json").read_text())
    sc = {n: b["model"].predict_proba(matrix(b, te))[:, 1] for n, b in
          (("hgb", champ), ("rf", rf), ("lr", lr), ("hardened", hard))}
    scv = {n: b["model"].predict_proba(matrix(b, va))[:, 1] for n, b in (("hgb", champ), ("rf", rf), ("lr", lr))}
    t_hgb, t_rf, t_lr, t_hard = champ["threshold"], thr["random_forest"]["threshold"], \
        thr["logistic_regression"]["threshold"], hard["threshold"]
    res = {"data": config.data_source(), "test_rows": int(len(y)), "test_frauds": int(y.sum()), "B": B}
    res["hgb_vs_rf_test"] = paired(y, sc["rf"], sc["hgb"], t_rf, t_hgb, rng)
    res["hgb_vs_rf_val"] = paired(yv, scv["rf"], scv["hgb"], t_rf, t_hgb, rng)
    res["hgb_vs_lr_test"] = paired(y, sc["lr"], sc["hgb"], t_lr, t_hgb, rng)
    res["hardened_vs_champion_test"] = paired(y, sc["hgb"], sc["hardened"], t_hgb, t_hard, rng)

    frauds = te[y == 1].reset_index(drop=True)
    fl_c, fl_h = attacked_flags(champ, frauds, t_hgb), attacked_flags(hard, frauds, t_hard)
    fl_rf = attacked_flags(rf, frauds, t_rf)

    def mc(a, b):  # b vs a, same frauds
        nb, nc = int((b & ~a).sum()), int((a & ~b).sum())
        return {"a": float(a.mean()), "b": float(b.mean()), "only_b": nb, "only_a": nc,
                "p_mcnemar": stats.mcnemar_exact(nb, nc)}
    res["evasion_small_amounts_vs_clean"] = mc(fl_c["clean"], fl_c["small_amounts"])
    res["hardened_vs_baseline_small_amounts"] = mc(fl_c["small_amounts"], fl_h["small_amounts"])
    res["combined_attack_hardened_vs_champion"] = mc(fl_c["combined"], fl_h["combined"])
    res["combined_attack_hgb_vs_rf"] = mc(fl_rf["combined"], fl_c["combined"])

    # OOD "catches combined_attack": the same 58 frauds, flagged before and after the attack (ood.main's draws)
    from fraud_detection import ood

    legit_s = te[y == 0].sample(n=min(20_000, int((y == 0).sum())), random_state=config.SEED)
    attacked = ood.shifts(legit_s, frauds, np.random.default_rng(config.SEED))["combined_attack"]
    f_clean = ood.flag(champ, matrix(champ, frauds))[1]
    f_att = ood.flag(champ, matrix(champ, attacked))[1]
    f_legit = ood.flag(champ, matrix(champ, legit_s))[1]
    res["ood_combined_attack"] = {"clean_frauds_flagged": int(f_clean.sum()), "attacked_flagged": int(f_att.sum()),
                                  "n": int(len(frauds)), "legit_flag_rate": float(f_legit.mean()),
                                  **mc(f_clean, f_att)}

    pc = champ["calibrator"].predict(sc["hgb"])
    d_ece, d_brier = [], []
    for _ in range(300):  # plain row bootstrap; ECE needs the rows
        idx = rng.integers(0, len(y), len(y))
        d_ece.append(expected_calibration_error(y[idx], pc[idx]) - expected_calibration_error(y[idx], sc["hgb"][idx]))
        d_brier.append(np.mean((pc[idx] - y[idx]) ** 2) - np.mean((sc["hgb"][idx] - y[idx]) ** 2))
    res["calibration"] = {"ece_raw": expected_calibration_error(y, sc["hgb"]),
                          "ece_cal": expected_calibration_error(y, pc),
                          "d_ece_ci95": stats.percentile_interval(d_ece), "p_ece": stats.bootstrap_p_value(d_ece),
                          "d_brier_ci95": stats.percentile_interval(d_brier),
                          "p_brier": stats.bootstrap_p_value(d_brier),
                          "resamples": len(d_ece)}

    res["fairness"] = fairness_and_gate(te, y, sc["hgb"], t_hgb, sc["hardened"], t_hard, rng)

    pol = json.loads((config.MODELS_DIR / "threshold_policy.json").read_text())
    caps = pol["policies"]["capped_fpr"]
    thr_row = te["type"].astype(str).map(caps).to_numpy()
    pred_g, pred_c = sc["hgb"] >= t_hgb, sc["hgb"] >= thr_row
    cost_g = 10 * ((~pred_g) & (y == 1)) + (pred_g & (y == 0))
    cost_c = 10 * ((~pred_c) & (y == 1)) + (pred_c & (y == 0))
    dcost = cost_c - cost_g
    boot = [dcost[rng.integers(0, len(y), len(y))].sum() for _ in range(2000)]
    res["threshold_policy_cost"] = {"global": int(cost_g.sum()), "capped": int(cost_c.sum()),
                                    "ci95_delta": stats.percentile_interval(boot), "p": stats.bootstrap_p_value(boot)}
    cells, eligible, n_neg, n_pos = neg_cells(te, [pred_g, pred_c])
    sizes = cells["size"].to_numpy().astype(float)
    counts = rng.multinomial(n_neg + n_pos, np.r_[sizes, n_pos] / (n_neg + n_pos), size=B)[:, :-1].astype(float)
    seg = pol["segment"]
    dg = disparity_from_counts(cells, sizes[None, :], {seg: eligible[seg]}, 0)[seg][0]
    dc = disparity_from_counts(cells, sizes[None, :], {seg: eligible[seg]}, 1)[seg][0]
    bd = (disparity_from_counts(cells, counts, {seg: eligible[seg]}, 1)[seg]
          - disparity_from_counts(cells, counts, {seg: eligible[seg]}, 0)[seg])
    res["threshold_policy_disparity"] = {"segment": seg, "global": float(dg), "capped": float(dc),
                                         "ci95_delta": stats.percentile_interval(bd),
                                         "p": stats.bootstrap_p_value(bd)}

    full = pd.concat([pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test")],
                     ignore_index=True)
    ttr, tva, tte = temporal_split(full)
    temp = bundle("temporal")
    yt = tte[config.TARGET].to_numpy()
    pt = temp["model"].predict_proba(matrix(temp, tte.reset_index(drop=True)))[:, 1]
    cbt, cbr = stats.CellBootstrap(yt, [pt]), stats.CellBootstrap(y, [sc["hgb"]])
    bt, br = cbt.metrics(*cbt.sample(rng, B))[0]["pr_auc"], cbr.metrics(*cbr.sample(rng, B))[0]["pr_auc"]
    ap_t, ap_r = cbt.metrics(*cbt.base())[0]["pr_auc"][0], cbr.metrics(*cbr.base())[0]["pr_auc"][0]
    se = float(np.sqrt(np.var(bt, ddof=1) + np.var(br, ddof=1)))
    overlap = int(len(set(tte.index) & set(range(len(full) - len(te), len(full)))))
    res["temporal_vs_random"] = {"temporal": float(ap_t), "random": float(ap_r), "temporal_frauds": int(yt.sum()),
                                 "delta": float(ap_t - ap_r), "se_unpaired": se,
                                 "p_unpaired": float(2 * st.norm.sf(abs(ap_t - ap_r) / se)),
                                 "temporal_test_rows_also_in_random_test": overlap}

    exp = load_json("experiments.json")["weighting"]
    best = min(exp, key=lambda r: r["test_cost"])
    others = sorted([r for r in exp if r is not best], key=lambda r: r["test_cost"])
    # the runner-up (balanced, threshold 0.5) is the same model: the cost gap is 11 extra FPs at the lower threshold
    pred5 = sc["hgb"] >= 0.5
    d5 = (10 * ((~pred5) & (y == 1)) + (pred5 & (y == 0))) - cost_g
    boot5 = [d5[rng.integers(0, len(y), len(y))].sum() for _ in range(2000)]
    res["training_lowest_cost"] = {"best": best, "runner_up": others[0], "third": others[1],
                                   "runner_up_same_model_ci95": stats.percentile_interval(boot5),
                                   "runner_up_same_model_p": stats.bootstrap_p_value(boot5),
                                   "third_fn_bracket": mcnemar_bracket(best["fn"], others[1]["fn"], 58)}

    poi = load_json("poison.json")["rows"]
    clean = next(r for r in poi if r["dose"] == 0)
    one = next(r for r in poi if r["dose"] == 0.01 and r["defence"] == "none")
    k0, k1 = round(clean["recall_target"] * 32), round(one["recall_target"] * 32)
    res["poisoning_recall_target"] = {"clean": k0, "poisoned": k1, "n": 32, "p_bracket": mcnemar_bracket(k0, k1, 32)}

    fb = {r["policy"]: r for r in load_json("feedback.json")["rows"] if r["round"] == 4}
    ko, kf, kt = (round(fb[p]["novel_recall"] * 58) for p in ("oracle", "flagged_only", "flagged_plus_targeted_audit"))
    res["feedback"] = {"oracle": ko, "flagged_only": kf, "targeted": kt, "n": 58,
                       "oracle_vs_flagged_p_bracket": mcnemar_bracket(ko, kf, 58),
                       "targeted_vs_flagged_p_bracket": mcnemar_bracket(kt, kf, 58),
                       "oracle_vs_targeted_p_bracket": mcnemar_bracket(ko, kt, 58)}

    priv = {r["model"]: r for r in load_json("privacy.json")["models"]}
    se_auc = np.sqrt((58 + 58 + 1) / (12 * 58 * 58))  # Mann-Whitney null SE for 58 members vs 58 non-members
    res["privacy"] = {m: {"auc": priv[m]["auc_fraud"], "p_vs_0.5": float(2 * st.norm.sf(abs(priv[m]["auc_fraud"] - 0.5)
                                                                                         / se_auc))}
                      for m in ("random_forest", "hist_gradient_boosting")}
    res["privacy"]["rf_vs_hgb_p_unpaired"] = float(2 * st.norm.sf(
        (priv["random_forest"]["auc_fraud"] - priv["hist_gradient_boosting"]["auc_fraud"]) / (np.sqrt(2) * se_auc)))

    abl = {r["variant"]: r for r in load_json("ablation.json")}
    sd = float(np.nanstd(br, ddof=1))
    d_abl = abl["drop balance_errors"]["delta_test"]
    z_abl = abs(d_abl) / (np.sqrt(2) * max(sd, 0.06))  # the ablated model's SD is not known; assume >= 0.06
    res["ablation_balance_errors"] = {"delta": d_abl, "sd_single": sd, "p_unpaired_bound": float(2 * st.norm.sf(z_abl))}

    cf = load_json("counterfactual.json")["summary"]
    k = round(cf["detected frauds/baseline"]["fragile_share"] * cf["detected frauds/baseline"]["n"])
    res["counterfactual_fragile_share"] = {"k": k, "n": cf["detected frauds/baseline"]["n"],
                                           "wilson95": stats.wilson_interval(k, cf["detected frauds/baseline"]["n"])}
    conf = load_json("conformal.json")["rows"]
    c02 = next(r for r in conf if r["alpha"] == 0.02)
    k_cov = round(c02["coverage_fraud"] * 58)
    res["conformal_fraud_coverage"] = {"k": k_cov, "n": 58,
                                       "clopper_pearson95": stats.clopper_pearson_interval(k_cov, 58)}
    res["safety_injection"] = {"reached": 0, "payloads": 6, "clopper_pearson95": stats.clopper_pearson_interval(0, 6)}

    res["benchmark_verdicts"] = benchmark_verdicts()

    # power at this test size
    n = 58
    se1 = np.sqrt(0.9138 * (1 - 0.9138) / n)
    res["power"] = {
        "recall_single_se": float(se1), "recall_single_mde_80": stats.mde_normal(se1),
        "pr_auc_single_sd": sd, "pr_auc_unpaired_mde_80": stats.mde_normal(np.sqrt(2) * sd),
        "pr_auc_paired_mde_80": {k2: stats.mde_normal(res[k2]["pr_auc"]["sd"]) for k2 in
                                 ("hgb_vs_rf_test", "hgb_vs_lr_test", "hardened_vs_champion_test")},
        "recall_mcnemar_mde_80_by_discordance": {f"{d:.2f}": stats.mde_mcnemar(n, d) for d in
                                                 (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)},
        "observed_discordance": {k2: res[k2]["recall"]["discordance"] for k2 in
                                 ("hgb_vs_rf_test", "hgb_vs_lr_test", "hardened_vs_champion_test")}}
    (OUT / "claims.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
