"""Independent reproductions for the audit (docs/independent_audit.md).

Every number quoted in the audit comes from this script. It reads the saved models and the processed splits, never
writes to models/ or reports/, and stores its results in docs/audit_evidence.json under one key per experiment.

    uv run python scripts/audit_reproduce.py              # everything (about 10 minutes on the 300k workspace)
    uv run python scripts/audit_reproduce.py --only E01 E02
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from fraud_detection import (
    adversarial,
    calibration,
    config,
    conformal,
    counterfactual,
    fairness,
    narrate,
    poison,
    privacy,
    replay,
)
from fraud_detection.confidence import paired_bootstrap
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, matrix, to_matrix
from fraud_detection.predict import score
from fraud_detection.train import build_models, fit

OUT = config.ROOT / "docs" / "audit_evidence.json"
RNG = np.random.default_rng(20261127)
EXPERIMENTS = {}


def experiment(key):
    def wrap(fn):
        EXPERIMENTS[key] = fn
        return fn
    return wrap


def load():
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet").reset_index(drop=True)
    va = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    return b, tr, va, te


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def cost(y, pred, auto=None):
    auto = np.ones(len(y), bool) if auto is None else auto
    fn = int((auto & ~pred & (y == 1)).sum()); fp = int((auto & pred & (y == 0)).sum())
    return {"fn": fn, "fp": fp, "cost": config.COST_FALSE_NEGATIVE * fn + config.COST_FALSE_POSITIVE * fp}


# ------------------------------------------------------------------------------------------------ data & split
@experiment("E01")
def deployed_decision():
    """Headline precision/recall use the raw threshold; the deployed rule is the calibrated three-way decision."""
    b, tr, va, te = load()
    y = te[config.TARGET].to_numpy()
    s = score(te.drop(columns=[config.TARGET]), b)
    dec = s["decision"].to_numpy()
    raw = s["fraud_probability"].to_numpy() >= b["threshold"]
    out = {"n_frauds": int(y.sum()), "raw_threshold": float(b["threshold"]), "band": b["review_band"],
           "cost_threshold": float(b["cost_threshold"]),
           "raw_rule": {"recall": float(raw[y == 1].mean()), "precision": float(y[raw].mean()),
                        "flagged": int(raw.sum())}}
    for d in ("fraud", "review", "legit"):
        m = dec == d
        out[d] = {"n": int(m.sum()), "frauds": int((m & (y == 1)).sum()), "share": float(m.mean())}
    blk = dec == "fraud"
    out["auto_block_recall"] = float(blk[y == 1].mean())
    out["auto_block_precision"] = float(y[blk].mean()) if blk.any() else float("nan")
    out["frauds_auto_allowed"] = int(((dec == "legit") & (y == 1)).sum())
    out["ood_forced_review"] = int(s["is_ood"].sum()) if "is_ood" in s else None
    return out


@experiment("E02")
def band_selection():
    """calibration.main chooses the review band with test labels; choose it on validation instead and compare."""
    b, tr, va, te = load()
    pv = b["calibrator"].predict(matrix(b, va).pipe(lambda X: b["model"].predict_proba(X)[:, 1]))
    pt = b["calibrator"].predict(b["model"].predict_proba(matrix(b, te))[:, 1])
    yv, yt = va[config.TARGET].to_numpy(), te[config.TARGET].to_numpy()
    t = calibration.cost_threshold()
    tab_val = calibration.selective_table(yv, pv, t)
    tab_te = calibration.selective_table(yt, pt, t)
    out = {}
    for name, tab in (("chosen_on_test (current code)", tab_te), ("chosen_on_validation", tab_val)):
        c = calibration.choose_band(tab, 0.005)
        lo, hi = float(c.lo), float(c.hi)
        review = (pt >= lo) & (pt < hi)
        out[name] = {"band": [lo, hi], "test_review_rate": float(review.mean()),
                     **cost(yt, pt >= t, ~review)}
    out["no_review_test"] = cost(yt, pt >= t)
    out["saved_bundle_band"] = b["review_band"]
    return out


@experiment("E03")
def conformal_exchangeability():
    """Scores come from an isotonic calibrator fitted on the same validation rows the quantiles use."""
    b, tr, va, te = load()
    yv, yt = va[config.TARGET].to_numpy(), te[config.TARGET].to_numpy()
    rv = b["model"].predict_proba(matrix(b, va))[:, 1]; rt = b["model"].predict_proba(matrix(b, te))[:, 1]
    rows = {}
    # current: calibrator (fitted on all of val) applied to val, quantiles on val
    cur_v, cur_t = b["calibrator"].predict(rv), b["calibrator"].predict(rt)
    # proper: calibrator on half A of val, quantiles on half B
    idx = RNG.permutation(len(yv)); a, bb = idx[: len(idx) // 2], idx[len(idx) // 2:]
    cal_a = calibration.fit_calibrator(rv[a], yv[a])
    for alpha in conformal.ALPHAS:
        q_cur = conformal.fit_quantiles(cur_v, yv, alpha)
        q_ok = conformal.fit_quantiles(cal_a.predict(rv[bb]), yv[bb], alpha)
        e_cur = conformal.evaluate(cur_t, yt, q_cur)
        e_ok = conformal.evaluate(cal_a.predict(rt), yt, q_ok)
        n_f = int(yv.sum())
        rows[str(alpha)] = {"nominal": 1 - alpha,
                            "current_coverage_fraud": e_cur["coverage_fraud"],
                            "split_coverage_fraud": e_ok["coverage_fraud"],
                            "current_coverage_legit": e_cur["coverage_legit"],
                            "quantile_index_clamped": int(np.ceil((n_f + 1) * (1 - alpha))) > n_f,
                            "test_frauds": int(yt.sum())}
    rows["val_fraud_scores_mean_calibrated"] = float(cur_v[yv == 1].mean())
    rows["test_fraud_scores_mean_calibrated"] = float(cur_t[yt == 1].mean())
    return rows


@experiment("E04")
def time_index_features():
    """`step` and `dayOfMonth` are model inputs and part of the OOD envelope; replay test rows one week and one
    month after the training window."""
    b, tr, va, te = load()
    out = {"train_step_range": [int(tr.step.min()), int(tr.step.max())]}
    base = score(te.drop(columns=[config.TARGET]), b)
    y = te[config.TARGET].to_numpy()
    for label, shift in (("next_week", 168), ("next_month", 744)):
        moved = te.copy(); moved["step"] = moved["step"] + shift
        s = score(moved.drop(columns=[config.TARGET]), b)
        out[label] = {"ood_rate": float(s["is_ood"].mean()) if "is_ood" in s else None,
                      "review_share": float((s["decision"] == "review").mean()),
                      "mean_abs_score_change": float((s["fraud_probability"] - base["fraud_probability"]).abs().mean()),
                      "recall_raw": float((s["fraud_probability"].to_numpy() >= b["threshold"])[y == 1].mean())}
    out["baseline_ood_rate"] = float(base["is_ood"].mean()) if "is_ood" in base else None
    out["baseline_review_share"] = float((base["decision"] == "review").mean())
    viol = []
    bounds = b["ood"]["bounds"]
    moved = te.head(2000).copy(); moved["step"] += 744
    X = matrix(b, moved)
    for c in X.columns:
        lo, hi = bounds[c]
        if ((X[c] < lo) | (X[c] > hi)).mean() > 0.5:
            viol.append(c)
    out["features_out_of_envelope_next_month"] = viol
    return out


@experiment("E05")
def drop_time_features():
    """Retrain the selected model class without the absolute time index."""
    b, tr, va, te = load()
    Xtr, ytr = to_matrix(engineer(tr)); Xva, yva = to_matrix(engineer(va)); Xte, yte = to_matrix(engineer(te))
    cols = list(b["columns"])
    res = {}
    for label, drop in (("as_shipped", []), ("without_step_dayOfMonth", ["step", "dayOfMonth"])):
        c = [x for x in cols if x not in drop]
        m = clone(b["model"]); fit(m, b["name"], Xtr[c], ytr, Xva[c], yva)
        p = m.predict_proba(Xte[c])[:, 1]
        thr, _ = tune_threshold(yva, m.predict_proba(Xva[c])[:, 1])
        res[label] = {"test_pr_auc": float(average_precision_score(yte, p)),
                      "recall": float((p >= thr)[yte == 1].mean()),
                      "_p": p, "_thr": thr}
    d = paired_bootstrap(yte.to_numpy(), res["as_shipped"]["_p"], res["without_step_dayOfMonth"]["_p"],
                         res["as_shipped"]["_thr"], res["without_step_dayOfMonth"]["_thr"], 300)
    for r in res.values():
        r.pop("_p"); r.pop("_thr")
    res["pr_auc_difference_bootstrap_std"] = float(d.pr_auc.std())
    return res


@experiment("E06")
def destination_overlap():
    """Random split: do test frauds go to destination accounts that also received training frauds?"""
    b, tr, va, te = load()
    seen_any = set(tr.nameDest); seen_fraud = set(tr.loc[tr[config.TARGET] == 1, "nameDest"])
    f = te[te[config.TARGET] == 1].copy()
    p = b["model"].predict_proba(matrix(b, f))[:, 1]
    f["caught"] = p >= b["threshold"]
    f["dest_seen_fraud"] = f.nameDest.isin(seen_fraud); f["dest_seen_any"] = f.nameDest.isin(seen_any)
    out = {"test_frauds": int(len(f)), "share_dest_received_training_fraud": float(f.dest_seen_fraud.mean())}
    for k, g in f.groupby("dest_seen_fraud"):
        out[f"dest_seen_in_training_fraud={bool(k)}"] = {"n": int(len(g)), "recall": float(g.caught.mean()),
                                                         "recall_ci95": wilson(int(g.caught.sum()), len(g)),
                                                         "mean_dest_prior_txns": float(g.dest_prior_txns.mean())}
    return out


@experiment("E07")
def duplicates_across_splits():
    b, tr, va, te = load()
    cols = list(b["columns"])
    a = matrix(b, tr).round(6); c = matrix(b, te).round(6)
    key = lambda X: pd.util.hash_pandas_object(X[cols], index=False)  # noqa: E731
    ktr = set(key(a)); kte = key(c)
    dup = kte.isin(ktr).to_numpy()
    y = te[config.TARGET].to_numpy()
    return {"test_rows_with_identical_train_feature_vector": int(dup.sum()),
            "of_which_frauds": int((dup & (y == 1)).sum()),
            "share": float(dup.mean())}


# ------------------------------------------------------------------------------------------------ statistics
@experiment("E08")
def cluster_bootstrap():
    """Rows are not independent: frauds share mule destinations. Resample destinations instead of rows."""
    b, tr, va, te = load()
    y = te[config.TARGET].to_numpy(); p = b["model"].predict_proba(matrix(b, te))[:, 1]; thr = b["threshold"]
    groups = te.nameDest.astype(str).to_numpy()
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rec_row, rec_clu, ap_row, ap_clu = [], [], [], []
    for _ in range(300):
        i = RNG.integers(0, len(y), len(y))
        rec_row.append((p[i] >= thr)[y[i] == 1].mean()); ap_row.append(average_precision_score(y[i], p[i]))
        g = RNG.integers(0, len(uniq), len(uniq))
        j = np.concatenate([members[k] for k in g])
        if y[j].sum() > 0:
            rec_clu.append((p[j] >= thr)[y[j] == 1].mean()); ap_clu.append(average_precision_score(y[j], p[j]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    fr = te[y == 1]
    return {"fraud_destinations": int(fr.nameDest.nunique()), "frauds": int(len(fr)),
            "largest_cluster": int(fr.nameDest.value_counts().max()),
            "recall_ci_rows": q(rec_row), "recall_ci_clusters": q(rec_clu),
            "pr_auc_ci_rows": q(ap_row), "pr_auc_ci_clusters": q(ap_clu)}


@experiment("E09")
def tuning_significance():
    """Is the tuned model better than the default one on test, beyond noise?"""
    b, tr, va, te = load()
    Xtr, ytr = to_matrix(engineer(tr)); Xva, yva = to_matrix(engineer(va)); Xte, yte = to_matrix(engineer(te))
    cols = list(b["columns"])
    default = build_models(pos_weight=float((ytr == 0).sum() / max((ytr == 1).sum(), 1)))[b["name"]]
    fit(default, b["name"], Xtr[cols], ytr, Xva[cols], yva)
    pd_te = default.predict_proba(Xte[cols])[:, 1]; pt_te = b["model"].predict_proba(Xte[cols])[:, 1]
    thr_d, _ = tune_threshold(yva, default.predict_proba(Xva[cols])[:, 1])
    d = paired_bootstrap(yte.to_numpy(), pd_te, pt_te, thr_d, b["threshold"], 300)
    tuning_md = (config.ROOT / "reports" / "tuning.md").read_text()
    n_trials = tuning_md.count("\n| ") - 1
    return {"default_test_pr_auc": float(average_precision_score(yte, pd_te)),
            "tuned_test_pr_auc": float(average_precision_score(yte, pt_te)),
            "difference_mean": float(d.pr_auc.mean()), "difference_ci95": [float(d.pr_auc.quantile(.025)),
                                                                           float(d.pr_auc.quantile(.975))],
            "val_trials_reported": int(n_trials)}


@experiment("E10")
def disagreement_confound():
    """Is ensemble disagreement an attack signal, or just a proxy for an intermediate score?"""
    b, tr, va, te = load()
    ens = joblib.load(config.MODELS_DIR / "ensemble.joblib")
    legit = te[te[config.TARGET] == 0].sample(n=20000, random_state=1)
    frauds = te[te[config.TARGET] == 1]
    att = adversarial.ATTACKS["combined"](frauds, np.random.default_rng(config.SEED))

    def stats(df):
        X = matrix(b, df).reindex(columns=ens["columns"], fill_value=0)
        P = np.column_stack([m.predict_proba(X)[:, 1] for m in ens["members"]])
        return P.mean(1), P.std(1)
    ml, sl = stats(legit); ma, sa = stats(att)
    y = np.r_[np.zeros(len(ml)), np.ones(len(ma))]
    mid = lambda m: -np.abs(m - 0.5)  # noqa: E731  closeness of the mean score to 0.5
    out = {"auc_std": float(roc_auc_score(y, np.r_[sl, sa])), "auc_mean_score": float(roc_auc_score(y, np.r_[ml, ma])),
           "auc_closeness_to_half": float(roc_auc_score(y, np.r_[mid(ml), mid(ma)]))}
    # within score-matched strata: among rows with mean score in the same decile band, does std still separate?
    allm, alls = np.r_[ml, ma], np.r_[sl, sa]
    bins = np.quantile(ma, [0, .25, .5, .75, 1.0])
    strata = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (allm >= lo) & (allm <= hi)
        if y[m].min() != y[m].max():
            strata.append({"score_range": [float(lo), float(hi)], "n_legit": int((m & (y == 0)).sum()),
                           "auc_std_within": float(roc_auc_score(y[m], alls[m]))})
    out["score_matched_strata"] = strata
    out["std_mean_correlation_spearman"] = float(pd.Series(alls).corr(pd.Series(np.minimum(allm, 1 - allm)),
                                                                     method="spearman"))
    return out


@experiment("E11")
def replay_null():
    """Replay with no shift at all: how many signals 'detect' a shift that never happened?"""
    b, tr, va, te = load()
    ref = json.loads((config.MODELS_DIR / "monitor_reference.json").read_text())
    ens = joblib.load(config.MODELS_DIR / "ensemble.joblib")
    df = replay.replay(b, te, ref, "evasion", shift_day=10**6, ens=ens)
    lags = replay.detection(df, 15, 14)
    frauds_per_day = df.frauds.describe()[["mean", "min", "max"]].to_dict()
    days = int(df.day.max() - df.day.min() + 1)
    return {"false_alarms_without_any_shift": {k: v for k, v in lags.items() if v is not None},
            "signals_checked": len(lags), "days": days, "frauds_per_test_day": frauds_per_day,
            "post_shift_days_with_labels_available_at_lag_14": max(0, days - 15 - 14),
            "label_detector_needs_frauds": 10}


@experiment("E12")
def mi_ci():
    """Bootstrap intervals for the membership-inference AUC on fraud rows."""
    b, tr, va, te = load()
    Xtr, ytr = to_matrix(engineer(tr)); Xte, yte = to_matrix(engineer(te))
    out = {}
    for name in ("random_forest", "hist_gradient_boosting", "logistic_regression"):
        mb = joblib.load(config.MODELS_DIR / f"{name}.joblib"); c = mb["columns"]
        li = privacy.per_example_loss(mb["model"], Xtr[c][ytr == 1], ytr[ytr == 1])
        lo = privacy.per_example_loss(mb["model"], Xte[c][yte == 1], yte[yte == 1])
        aucs = []
        for _ in range(300):
            a = RNG.choice(li, len(lo)); z = RNG.choice(lo, len(lo))
            aucs.append(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(z))], -np.r_[a, z]))
        out[name] = {"n_per_side": int(len(lo)), "auc_ci95": [float(np.percentile(aucs, 2.5)),
                                                             float(np.percentile(aucs, 97.5))]}
    return out


@experiment("E13")
def feedback_noise():
    d = json.loads((config.MODELS_DIR / "feedback.json").read_text())
    df = pd.DataFrame(d["rows"])
    n = int(json.loads((config.MODELS_DIR / "confidence.json").read_text())["n_frauds"])
    piv = df.pivot(index="round", columns="policy", values="novel_recall")
    nonmono = {p: bool((piv[p].diff().dropna() < -1e-9).any()) for p in piv.columns}
    final = piv.iloc[-1]
    return {"test_frauds": n, "one_fraud_in_recall_points": 1 / n, "final_novel_recall": final.round(3).to_dict(),
            "final_ci95": {p: wilson(int(round(v * n)), n) for p, v in final.items()},
            "non_monotonic_across_rounds": nonmono, "seeds_run": 1}


@experiment("E14")
def poison_sanitiser_composition():
    """At 0.1% poison, which genuine rows does the sanitiser remove: legit or fraud?"""
    b, tr, va, te = load()
    Xtr, ytr = to_matrix(engineer(tr)); Xva, yva = to_matrix(engineer(va))
    c = list(b["columns"]); Xtr, Xva = Xtr[c].reset_index(drop=True), Xva[c]; ytr = ytr.reset_index(drop=True)
    n = int(round(0.001 * len(Xtr)))
    px, py = poison.craft_poison(Xtr, ytr, n, np.random.default_rng(config.SEED))
    X, yy = pd.concat([Xtr, px]), pd.concat([ytr, py])
    keep = poison.sanitise(b["model"], b["name"], X, yy, Xva, yva)
    gen = np.r_[np.ones(len(Xtr), bool), np.zeros(n, bool)]
    return {"poison_rows": n, "poison_removed": int((~keep & ~gen).sum()),
            "genuine_removed": int((~keep & gen).sum()),
            "genuine_frauds_removed": int((~keep & gen & (yy.to_numpy() == 1)).sum()),
            "genuine_frauds_in_training": int(ytr.sum())}


@experiment("E15")
def hardening_holdout():
    """Adversarial training is evaluated on the same attack families it was trained on. Hold one out."""
    b, tr, va, te = load()
    frauds_te = te[te[config.TARGET] == 1].reset_index(drop=True)
    out = {}
    for held in ("small_amounts", "split_transaction"):
        rng = np.random.default_rng(config.SEED)
        fr = tr[tr[config.TARGET] == 1]
        parts = [tr] + [fn(fr, rng).drop(columns=["attack_group"], errors="ignore")
                        for k, fn in adversarial.ATTACKS.items() if k != held]
        aug = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=config.SEED)
        Xa, ya = to_matrix(engineer(aug)); Xv, yv = to_matrix(engineer(va))
        Xa, Xv = Xa.reindex(columns=b["columns"], fill_value=0), Xv.reindex(columns=b["columns"], fill_value=0)
        m = clone(b["model"]); fit(m, b["name"], Xa, ya, Xv, yv)
        thr, _ = tune_threshold(yv, m.predict_proba(Xv)[:, 1])
        hb = {"name": b["name"], "model": m, "columns": b["columns"]}
        r = adversarial.recall_under_attack(hb, frauds_te, thr)
        out[f"held_out={held}"] = {k: round(v["recall"], 3) for k, v in r.items()}
    rob = json.loads((config.MODELS_DIR / "robustness.json").read_text())
    out["baseline"] = {k: round(v["recall"], 3) for k, v in rob["baseline"].items()}
    out["hardened_on_all"] = {k: round(v["recall"], 3) for k, v in rob["hardened"].items()}
    return out


@experiment("E16")
def counterfactual_fair_target():
    """The full-stack target (auto-allow: calibrated p below the band's lower edge) is a stricter goal than the raw
    target (raw p below the tuned threshold). Search the model alone with the equivalent raw cutoff."""
    b, tr, va, te = load()
    raw_te = b["model"].predict_proba(matrix(b, te))[:, 1]
    rows = te[(raw_te >= b["threshold"]) & (te[config.TARGET] == 1)].sample(n=40, random_state=config.SEED)
    lo = b["review_band"][0]
    grid = np.linspace(0, 1, 20001)
    cut = float(grid[np.argmax(b["calibrator"].predict(grid) >= lo)])  # smallest raw score that is not auto-allowed
    res = {"band_lower_edge_calibrated": lo, "equivalent_raw_cutoff": cut, "tuned_raw_threshold": float(b["threshold"])}
    for label, kwargs in (("model_alone_tuned_threshold", {"threshold": b["threshold"]}),
                          ("model_alone_auto_allow_cutoff", {"threshold": cut}),
                          ("full_stack", {"threshold": b["threshold"], "full_stack": True})):
        r = counterfactual.search(b, rows, max_steps=3, grid=24, **kwargs)
        zeroing = [any(e["to"] == 0.0 for e in es) for es, f in zip(r.edits, r.flipped, strict=True) if f]
        res[label] = {"flipped": float(r.flipped.mean()), "median_distance": float(r.distance.median()),
                      "share_of_flips_that_zero_a_field": float(np.mean(zeroing)) if zeroing else None}
    return res


@experiment("E17")
def stability_perturbation():
    """The 1% jitter perturbs each money field independently, which breaks the balance identities the model reads."""
    b, tr, va, te = load()
    from fraud_detection.stability import perturb
    sample = te.sample(n=5000, random_state=2)
    pert = perturb(sample, 0.01, np.random.default_rng(0))
    e0, e1 = engineer(sample), engineer(pert)
    out = {}
    for col in ("errorBalanceOrig", "errorBalanceDest"):
        out[f"{col}_exactly_zero_before"] = float((e0[col].abs() < 1e-6).mean())
        out[f"{col}_exactly_zero_after"] = float((e1[col].abs() < 1e-6).mean())
    p0 = b["model"].predict_proba(matrix(b, sample))[:, 1]; p1 = b["model"].predict_proba(matrix(b, pert))[:, 1]
    y = sample[config.TARGET].to_numpy()
    out["legit_flagged_before"] = int(((p0 >= b["threshold"]) & (y == 0)).sum())
    out["legit_flagged_after_jitter"] = int(((p1 >= b["threshold"]) & (y == 0)).sum())
    out["mean_abs_score_change_legit"] = float(np.abs(p1 - p0)[y == 0].mean())
    # a consistent 1% change: scale amount and the balances together so identities hold
    cons = sample.copy()
    k = np.random.default_rng(0).uniform(0.99, 1.01, len(cons))
    for c in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        cons[c] = cons[c] * k
    p2 = b["model"].predict_proba(matrix(b, cons))[:, 1]
    out["mean_abs_score_change_consistent_scaling_all"] = float(np.abs(p2 - p0).mean())
    out["mean_abs_score_change_independent_jitter_all"] = float(np.abs(p1 - p0).mean())
    return out


# ------------------------------------------------------------------------------------------------ fairness, calibration
@experiment("E18")
def fairness_counts():
    b, tr, va, te = load()
    y = te[config.TARGET].to_numpy()
    pred = (b["model"].predict_proba(matrix(b, te))[:, 1] >= b["threshold"]).astype(int)
    table, summary = fairness.audit(te, pred)
    out = {"total_false_positives": int(((pred == 1) & (y == 0)).sum())}
    for r in summary.itertuples():
        g = table[(table.segment == r.segment) & (table.group == r.fpr_worst_group)].iloc[0]
        fp = int(round(g.fpr * (g.n - round(g.fraud_rate * g.n))))
        neg = int(g.n - round(g.fraud_rate * g.n))
        lo, hi = wilson(fp, neg)
        out[r.segment] = {"worst_group": r.fpr_worst_group, "false_positives_in_group": fp, "negatives": neg,
                          "fpr_ci95": [lo, hi], "overall_fpr": r.fpr_overall,
                          "ratio_ci95_from_group_ci": [lo / r.fpr_overall, hi / r.fpr_overall], "flag": bool(r.flag)}
    fj = json.loads((config.MODELS_DIR / "fairness.json").read_text())
    par = pd.DataFrame(fj.get("parity", []))
    if len(par):
        over = par[par.over_or_under == "overstates"]
        out["parity_overstated_groups_with_zero_observed_frauds"] = int((over.observed == 0).sum())
        out["parity_overstated_groups"] = int(len(over))
    return out


@experiment("E19")
def ece_degeneracy():
    b, tr, va, te = load()
    y = te[config.TARGET].to_numpy(); p = b["model"].predict_proba(matrix(b, te))[:, 1]
    pc = b["calibrator"].predict(p)
    first = float((p < 1 / 15).mean())
    return {"share_of_test_in_first_ece_bin_raw": first, "ece_raw": calibration.expected_calibration_error(y, p),
            "ece_cal": calibration.expected_calibration_error(y, pc), "ece_constant_base_rate":
            calibration.expected_calibration_error(y, np.full(len(y), y.mean())),
            "brier_raw": float(brier_score_loss(y, p)), "brier_cal": float(brier_score_loss(y, pc)),
            "logloss_raw": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
            "logloss_cal": float(log_loss(y, np.clip(pc, 1e-7, 1 - 1e-7))),
            "distinct_calibrated_values": int(len(np.unique(pc)))}


# ------------------------------------------------------------------------------------------------ LLM gate
@experiment("E20")
def gate_false_rejections():
    """Faithful notes the gate rejects."""
    b, tr, va, te = load()
    raw = te.drop(columns=[config.TARGET])
    s = score(raw, b)
    flagged = raw[s["decision"] != "legit"].head(60)
    cases = narrate.narrate(flagged, b, top=8)
    hist = {"dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h"}
    with_hist = [c for c in cases if hist & {e["feature"] for e in c["facts"]["evidence"]}]
    out = {"cases": len(cases), "cases_with_history_evidence": len(with_hist)}
    rej_template_24h, rej_history_words = 0, 0
    for c in cases:
        f = c["facts"]
        ev24 = [e for e in f["evidence"] if e["feature"].endswith("_24h")]
        if ev24:
            note = narrate.CaseNarrative(summary=f"{ev24[0]['feature']} is {ev24[0]['value']:,.2f}.",
                                         key_signals=[ev24[0]["feature"]],
                                         recommended_action=narrate.ACTION_FOR_DECISION[f["decision"]],
                                         confidence="low")
            rej_template_24h += bool(narrate.faithfulness_check(note, f))
    for c in with_hist:
        f = c["facts"]; e = next(e for e in f["evidence"] if e["feature"] in hist)
        note = narrate.CaseNarrative(summary=f"The destination account's prior activity ({e['feature']} = "
                                             f"{e['value']:,.2f}) pushed the score up.",
                                     key_signals=[e["feature"]],
                                     recommended_action=narrate.ACTION_FOR_DECISION[f["decision"]], confidence="medium")
        rej_history_words += bool(narrate.faithfulness_check(note, f))
    out["faithful_24h_feature_notes_rejected"] = rej_template_24h
    out["cases_with_24h_feature_in_evidence"] = sum(any(e["feature"].endswith("_24h") for e in c["facts"]["evidence"])
                                                    for c in cases)
    out["faithful_history_notes_rejected"] = rej_history_words
    return out


@experiment("E21")
def synthetic_rule_baseline():
    """How much of the task is the generator's own rule? A two-line hand rule on raw fields."""
    b, tr, va, te = load()
    y = te[config.TARGET].to_numpy()
    out_types = te.type.astype(str).isin(["TRANSFER", "CASH_OUT"])
    rule = (out_types & (te.oldbalanceOrg > 0) & (te.amount >= 0.5 * te.oldbalanceOrg)
            & ((te.newbalanceDest == te.oldbalanceDest) | (te.newbalanceOrig == 0))).to_numpy()
    p = b["model"].predict_proba(matrix(b, te))[:, 1]; mp = p >= b["threshold"]
    return {"rule": "type in (TRANSFER, CASH_OUT) and oldbalanceOrg > 0 and amount >= 0.5*oldbalanceOrg and "
                    "(destination balance unchanged or origin emptied)",
            "rule_recall": float(rule[y == 1].mean()), "rule_precision": float(y[rule].mean()),
            "model_recall": float(mp[y == 1].mean()), "model_precision": float(y[mp].mean()),
            "fraud_origin_balance_zero_share": float((te.oldbalanceOrg[y == 1] == 0).mean()),
            "legit_origin_balance_zero_share": float((te.oldbalanceOrg[y == 0] == 0).mean())}


@experiment("E22")
def ood_downgrade():
    """Novelty overrides an auto-block: can a fraudster turn a block into a review by making the row unusual?"""
    b, tr, va, te = load()
    raw = te.drop(columns=[config.TARGET]); s = score(raw, b)
    blocked = raw[(s["decision"] == "fraud").to_numpy() & (te[config.TARGET] == 1).to_numpy()]
    if blocked.empty:
        return {"blocked_frauds": 0}
    moved = blocked.copy(); moved["step"] = moved["step"] + 168
    s2 = score(moved, b)
    return {"blocked_frauds": int(len(blocked)),
            "decision_after_moving_one_week_later": s2["decision"].value_counts().to_dict(),
            "raw_score_still_above_threshold": float((s2["fraud_probability"] >= b["threshold"]).mean())}


@experiment("E23")
def serving_history_skew():
    """Training rows carry account history computed over the full file; the API computes it only within the request,
    so a lone transaction always looks like a first-time destination."""
    b, tr, va, te = load()
    from fraud_detection.sequence import history_columns
    hist = history_columns("dest") + history_columns("orig")
    f = te[te[config.TARGET] == 1]
    y_all = te[config.TARGET].to_numpy()
    p_ctx = b["model"].predict_proba(matrix(b, te))[:, 1]
    alone = te.drop(columns=hist)  # what /predict sees for one transaction: no history columns
    p_alone = np.array([b["model"].predict_proba(matrix(b, alone.iloc[[i]]))[:, 1][0] for i in np.where(y_all == 1)[0]])
    legit_idx = np.where(y_all == 0)[0][:3000]
    p_alone_legit = np.array([b["model"].predict_proba(matrix(b, alone.iloc[[i]]))[:, 1][0] for i in legit_idx])
    thr = b["threshold"]
    return {"frauds": int(len(f)), "recall_with_history": float((p_ctx[y_all == 1] >= thr).mean()),
            "recall_scored_one_at_a_time": float((p_alone >= thr).mean()),
            "frauds_with_nonzero_dest_history": int((f.dest_prior_txns > 0).sum()),
            "legit_fpr_with_history_first3000": float((p_ctx[legit_idx] >= thr).mean()),
            "legit_fpr_one_at_a_time_first3000": float((p_alone_legit >= thr).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for key, fn in EXPERIMENTS.items():
        if a.only and key not in a.only:
            continue
        t0 = time.time()
        print(f"{key} {fn.__name__} ...", flush=True)
        try:
            results[key] = {"name": fn.__name__, "doc": (fn.__doc__ or "").strip(), "result": fn(),
                            "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001 - record the failure, keep going
            results[key] = {"name": fn.__name__, "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(results[key].get("result", results[key]), default=float)[:600], flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2, default=float, sort_keys=True))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
