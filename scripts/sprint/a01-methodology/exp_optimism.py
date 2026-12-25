"""Check 5: how optimistic is the validation split after it has chosen the configuration, threshold and band?

The validation split (45,000 rows, 59 frauds) picks the model class (train.py:157), the best of 13 hyperparameter
trials (tune.py:50), the cost threshold (evaluate.py:157), the isotonic calibrator and review band (calibration.py:150,
160), the conformal alpha and the OOD cutoff. This script replays the search exactly (same sampler, same seed, same
train split) and scores every trial three ways:

- val:   the shipped validation split, the data that chose;
- test:  the shipped test split (58 frauds);
- fresh: three fresh draws from the same generator (seeds 101-103; 900,000 rows, about 1,170 frauds), data that
         nobody looked at. It also has new accounts, so it is a new-mule evaluation too (see exp_splits.py).

Then: winner's curse (val of the chosen trial minus its fresh score, against the same gap averaged over all trials),
rank agreement between val and fresh, regret, the tuning gain on fresh data, and the same in-sample-versus-fresh
comparison for the threshold's cost and for the calibrated review band. SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_optimism.py
"""

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import APBoot, fresh_draw, hgb, load_splits, matrix, point, write
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss

from fraud_detection import config, tune
from fraud_detection.evaluate import tune_threshold

FRESH = (101, 102, 103)


def trials():
    """tune.search's configurations, sampled exactly as it samples them (seeded, duplicates skipped)."""
    rng = np.random.default_rng(config.SEED)
    out, seen = [("default", {})], set()
    for _ in range(12):
        params = tune.sample(tune.SPACES["hist_gradient_boosting"], rng)
        key = json.dumps(params, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append((key, params))
    return out


def main():
    t0 = time.time()
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    c = b["columns"]
    tr, va, te = load_splits()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(d, c) for d in (tr, va, te))
    fresh = [matrix(fresh_draw(s), c) for s in FRESH]
    Xf = pd.concat([x for x, _ in fresh], ignore_index=True); yf = np.concatenate([y for _, y in fresh])
    draw = np.concatenate([np.full(len(y), i) for i, (_, y) in enumerate(fresh)])

    rows, scores = [], {}
    for key, params in trials():
        m = hgb(config.SEED, params={} if key == "default" else params)
        if key == "default":  # train.py's hand-set default, no tuned params
            from fraud_detection.train import build_models

            m = build_models(pos_weight=1.0)["hist_gradient_boosting"]
        m.fit(Xtr, ytr)
        pv, pt, pf = (m.predict_proba(X)[:, 1] for X in (Xva, Xte, Xf))
        thr, vcost = tune_threshold(yva, pv)
        scores[key] = (pv, pt, pf, thr)
        r = {"params": key, "val_pr_auc": average_precision_score(yva, pv),
             "test_pr_auc": average_precision_score(yte, pt), "fresh_pr_auc": average_precision_score(yf, pf),
             **{f"fresh{i}_pr_auc": average_precision_score(yf[draw == i], pf[draw == i]) for i in range(len(FRESH))},
             "threshold": thr, "val_cost": vcost, "test_cost": point(yte, pt, thr)["cost"],
             "fresh_cost_per_45k": point(yf, pf, thr)["cost"] * 45_000 / len(yf),
             "val_recall": point(yva, pv, thr)["recall"], "test_recall": point(yte, pt, thr)["recall"],
             "fresh_recall": point(yf, pf, thr)["recall"], "fresh_precision": point(yf, pf, thr)["precision"]}
        rows.append(r)
        print(f"{key[:70]:70s} val {r['val_pr_auc']:.4f} test {r['test_pr_auc']:.4f} fresh {r['fresh_pr_auc']:.4f}",
              flush=True)
    df = pd.DataFrame(rows)
    chosen = df.loc[df.val_pr_auc.idxmax()]
    default = df[df.params == "default"].iloc[0]
    best_fresh = df.loc[df.fresh_pr_auc.idxmax()]
    gap_all = (df.val_pr_auc - df.fresh_pr_auc)
    out = {"data": "synthetic PaySim-shaped: shipped splits + fresh draws 101-103",
           "val_frauds": int(yva.sum()), "test_frauds": int(yte.sum()), "fresh_frauds": int(yf.sum()),
           "fresh_rows": int(len(yf)), "trials": rows,
           "chosen_params": chosen.params,
           "chosen_matches_shipped_tuned_params": json.loads(chosen.params) == json.loads(
               (config.MODELS_DIR / "tuned_params.json").read_text())["hist_gradient_boosting"]
           if chosen.params != "default" else False,
           "chosen": {k: float(chosen[k]) for k in ("val_pr_auc", "test_pr_auc", "fresh_pr_auc")},
           "default": {k: float(default[k]) for k in ("val_pr_auc", "test_pr_auc", "fresh_pr_auc")},
           "winners_curse": {"val_minus_fresh_chosen": float(chosen.val_pr_auc - chosen.fresh_pr_auc),
                             "val_minus_fresh_mean_over_trials": float(gap_all.mean()),
                             "val_minus_fresh_sd_over_trials": float(gap_all.std()),
                             "selection_excess": float(chosen.val_pr_auc - chosen.fresh_pr_auc - gap_all.mean()),
                             "test_minus_fresh_chosen": float(chosen.test_pr_auc - chosen.fresh_pr_auc),
                             "test_minus_fresh_mean_over_trials": float((df.test_pr_auc - df.fresh_pr_auc).mean())},
           "tuning_gain": {"val": float(chosen.val_pr_auc - default.val_pr_auc),
                           "test": float(chosen.test_pr_auc - default.test_pr_auc),
                           "fresh": float(chosen.fresh_pr_auc - default.fresh_pr_auc)},
           "rank_agreement": {"spearman_val_fresh": float(stats.spearmanr(df.val_pr_auc, df.fresh_pr_auc)[0]),
                              "spearman_test_fresh": float(stats.spearmanr(df.test_pr_auc, df.fresh_pr_auc)[0]),
                              "spearman_val_test": float(stats.spearmanr(df.val_pr_auc, df.test_pr_auc)[0]),
                              "chosen_rank_on_fresh": int((df.fresh_pr_auc > chosen.fresh_pr_auc).sum() + 1),
                              "n_trials": int(len(df)),
                              "regret_fresh": float(best_fresh.fresh_pr_auc - chosen.fresh_pr_auc),
                              "best_on_fresh": best_fresh.params},
           "threshold": {k: float(chosen[k]) for k in ("threshold", "val_cost", "test_cost", "fresh_cost_per_45k",
                                                       "val_recall", "test_recall", "fresh_recall",
                                                       "fresh_precision")}}
    # bootstrap the fresh gain chosen - default (paired on fresh rows)
    pv_c, pt_c, pf_c, _ = scores[chosen.params]; _, _, pf_d, _ = scores["default"]
    rng = np.random.default_rng(0)
    A, Bb = APBoot(yf, pf_d), APBoot(yf, pf_c)
    gains = []
    for _ in range(300):
        w = np.bincount(rng.integers(0, len(yf), len(yf)), minlength=len(yf)).astype(float)
        gains.append(Bb.ap(Bb.weights(w)) - A.ap(A.weights(w)))
    out["tuning_gain"]["fresh_ci95"] = [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]
    # the oracle threshold on fresh data for the chosen model
    thr_fresh, cost_fresh = tune_threshold(yf, pf_c)
    out["threshold"]["fresh_optimal_threshold"] = float(thr_fresh)
    out["threshold"]["fresh_optimal_cost_per_45k"] = float(cost_fresh * 45_000 / len(yf))

    # the shipped bundle's calibrator and band: in-sample (val) vs test vs fresh
    p_v = b["model"].predict_proba(Xva)[:, 1]; p_t = b["model"].predict_proba(Xte)[:, 1]
    p_f = b["model"].predict_proba(Xf)[:, 1]
    band, t = b["review_band"], b["cost_threshold"]
    cal = {}
    for name, (yy, pp) in {"val (in-sample)": (yva, p_v), "test": (yte, p_t), "fresh": (yf, p_f)}.items():
        pc = b["calibrator"].predict(pp)
        review = (pc >= band[0]) & (pc < band[1])
        dec = np.where(review, "review", np.where(pc >= t, "fraud", "legit"))
        fn = int(((dec == "legit") & (yy == 1)).sum()); fp = int(((dec == "fraud") & (yy == 0)).sum())
        scale = 45_000 / len(yy)
        cal[name] = {"brier_raw": float(brier_score_loss(yy, pp)), "brier_cal": float(brier_score_loss(yy, pc)),
                     "review_rate": float(review.mean()), "auto_cost_per_45k": (10 * fn + fp) * scale,
                     "auto_block_recall": float((dec == "fraud")[yy == 1].mean()),
                     "frauds_auto_allowed_share": float((dec == "legit")[yy == 1].mean()),
                     "mean_calibrated_p_of_frauds": float(pc[yy == 1].mean()),
                     "raw_rule_recall": float((pp >= b["threshold"])[yy == 1].mean()),
                     "raw_rule_precision": float(yy[pp >= b["threshold"]].mean())}
    out["calibration_and_band"] = cal
    # conformal quantiles and the OOD cutoff, both estimated on validation: what they deliver elsewhere
    from fraud_detection import conformal, ood

    conf, oods = {}, {}
    sub = np.random.default_rng(1).choice(len(yf), 200_000, replace=False)
    for name, (X_, yy, pp) in {"val (in-sample)": (Xva, yva, p_v), "test": (Xte, yte, p_t),
                               "fresh": (Xf, yf, p_f)}.items():
        e = conformal.evaluate(pp, yy, b["conformal"])
        conf[name] = {k: e[k] for k in ("coverage_legit", "coverage_fraud", "review_rate")}
        Xo = X_.iloc[sub] if name == "fresh" else X_
        _, is_ood = ood.flag(b, Xo)
        oods[name] = {"flag_rate": float(is_ood.mean()), "rows": int(len(Xo))}
    out["conformal_alpha"] = b["conformal"]["alpha"]
    out["conformal"] = conf
    out["ood"] = oods
    # model class selection: the saved models
    sel = {}
    for name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        mb = joblib.load(config.MODELS_DIR / f"{name}.joblib")
        sel[name] = {"val_pr_auc": float(average_precision_score(yva, mb["model"].predict_proba(Xva)[:, 1])),
                     "fresh_pr_auc": float(average_precision_score(yf, mb["model"].predict_proba(Xf)[:, 1]))}
    out["model_class_selection"] = sel
    # is the shipped seed (42) a lucky draw? the chosen configuration with other model seeds, same split
    # The release gate (release.py) compares a challenger with the champion on test with tolerances. A retrain of the
    # identical configuration with another seed is not automatically an equally good challenger: on fresh data some
    # seeds are indistinguishable from the champion and some are worse (seeds 2 and 3 here), so a hold is a false hold
    # only for the former. The tuning gain below compares one seed per configuration; see exp_tuning_gain_seeds.py.
    from fraud_detection import release

    seeds = []
    champion = release.measure(b, te)
    gate = []
    for s in (0, 1, 2, 3, 4, config.SEED):
        m = hgb(s, params=None if chosen.params == "default" else json.loads(chosen.params))
        m.fit(Xtr, ytr)
        pv, pt, pf = (m.predict_proba(X)[:, 1] for X in (Xva, Xte, Xf))
        thr_s, _ = tune_threshold(yva, pv)
        seeds.append({"seed": s, "val_pr_auc": float(average_precision_score(yva, pv)),
                      "test_pr_auc": float(average_precision_score(yte, pt)),
                      "fresh_pr_auc": float(average_precision_score(yf, pf)), "n_iter": int(m.n_iter_),
                      "threshold": float(thr_s), "fresh_recall": point(yf, pf, thr_s)["recall"],
                      "test_recall": point(yte, pt, thr_s)["recall"]})
        print("seed", seeds[-1], flush=True)
        if s != config.SEED:
            chal = release.measure({"name": b["name"], "model": m, "columns": c, "threshold": thr_s}, te)
            tab = release.checks(champion, chal, noise_std=release.noise(champion, chal, yte))
            verdict, reasons = release.decide(tab)
            gate.append({"seed": s, "verdict": verdict, "failed_checks": tab.loc[~tab.passed, "check"].tolist(),
                         "within_noise": tab.loc[~tab.passed & tab.within_noise, "check"].tolist()})
    sd = pd.DataFrame(seeds)
    out["seed_sweep_chosen_config"] = {"rows": seeds, "spearman_val_fresh": float(stats.spearmanr(
        sd.val_pr_auc, sd.fresh_pr_auc)[0]), "spearman_test_fresh": float(stats.spearmanr(sd.test_pr_auc,
                                                                                            sd.fresh_pr_auc)[0])}
    out["release_gate_on_equivalent_challengers"] = {"challengers": gate,
                                                     "holds": int(sum(g["verdict"] == "hold" for g in gate))}
    out["runtime_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: out[k] for k in ("chosen", "default", "winners_curse", "tuning_gain", "rank_agreement",
                                          "threshold")}, indent=1))
    print(pd.DataFrame(cal).T.round(5).to_string())
    print("wrote", write("validation_optimism", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
