"""Audit of the published membership-inference numbers on the SHIPPED artifacts (models/*.joblib, seed 42).

Run: $PY scripts/sprint/a08-privacy/shipped_audit.py                    (everything, about 9 minutes)
     $PY scripts/sprint/a08-privacy/shipped_audit.py --only-published   (reproduce, subsample, full and advantage
                                                                         only; the other sections of the existing
                                                                         result file are kept; under a minute)
Writes experiments/results/a08-privacy/shipped_audit.json. Synthetic PaySim-shaped data.

Sections
  fidelity      world 42 rebuilt by mi_lib equals the shipped split, and refits equal the shipped models
  reproduce     the attack as published (58 members drawn to match 58 non-members; `as_found_attack`) on the
                artifacts, next to models/privacy.json and to privacy.attack as it is now (every member)
  subsample     how much the published fraud AUC depends on which 58 of the 273 training frauds `_balanced` drew
  full          all 273 member frauds against the 58 test (and 116 validation+test) frauds, row-bootstrap intervals
  advantage     the null distribution of max(TPR - FPR) at 58 vs 58 (the published "advantage")
  es_holdout    training frauds the booster held out for early stopping are not members of any tree
  artifacts     hardened, temporal and the five bootstrap-ensemble members (in-bag vs out-of-bag)
  train_seeds   the same split, ten training seeds
  api_path      what a caller sees for a lone transaction (history features are zero at serving time)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

from fraud_detection import config, privacy  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402
from fraud_detection.train import load_split  # noqa: E402

RNG = np.random.default_rng(8)
NAMES = {"lr": "logistic_regression", "rf": "random_forest", "hgb": "hist_gradient_boosting"}


def as_found_attack(model, X_in, y_in, X_out, y_out, seed: int = config.SEED, n_max: int = 5000) -> dict:
    """`privacy.attack` as this study found it (commit c94feb0), copied so the published numbers stay reproducible
    now that the module uses every member: as many members as non-members are drawn without replacement with one
    seed, and the advantage is the best TPR - FPR on those same rows."""
    rng = np.random.default_rng(seed)
    l_in, l_out = privacy.per_example_loss(model, X_in, y_in), privacy.per_example_loss(model, X_out, y_out)
    y_in, y_out = np.asarray(y_in), np.asarray(y_out)
    out = {"train_loss": float(l_in.mean()), "test_loss": float(l_out.mean())}
    for name, m_in, m_out in (("all", np.ones(len(l_in), bool), np.ones(len(l_out), bool)),
                              ("fraud", y_in == 1, y_out == 1), ("legit", y_in == 0, y_out == 0)):
        n = min(int(m_in.sum()), int(m_out.sum()), n_max)
        a = rng.choice(l_in[m_in], n, replace=False); b = rng.choice(l_out[m_out], n, replace=False)
        member, score = np.r_[np.ones(n), np.zeros(n)], -np.r_[a, b]
        fpr, tpr, _ = roc_curve(member, score)
        out[f"auc_{name}"] = float(roc_auc_score(member, score))
        out[f"advantage_{name}"] = float(np.max(tpr - fpr))
        out[f"n_{name}"] = n
    return out


def frauds(phi_tr, y_tr, phi_va, y_va, phi_te, y_te):
    return phi_tr[y_tr == 1], phi_va[y_va == 1], phi_te[y_te == 1]


def main(only_published: bool = False):
    t0 = time.time()
    out = {"data": "synthetic PaySim-shaped (shipped run, seed 42)"}
    X_tr, y_tr = load_split("train"); X_va, y_va = load_split("val"); X_te, y_te = load_split("test")
    y_tr, y_va, y_te = (np.asarray(v).astype(int) for v in (y_tr, y_va, y_te))
    X_tr, X_va, X_te = (x.reindex(columns=L.COLUMNS, fill_value=0).astype(float).reset_index(drop=True)
                        for x in (X_tr, X_va, X_te))
    out["counts"] = {"train_frauds": int(y_tr.sum()), "val_frauds": int(y_va.sum()), "test_frauds": int(y_te.sum())}

    bundles = {k: joblib.load(config.MODELS_DIR / f"{n}.joblib") for k, n in NAMES.items()}
    for k, b in bundles.items():
        assert list(b["columns"]) == L.COLUMNS, k

    # ---- fidelity
    if not only_published:
        w = L.make_world(L.SHIPPED_SEED)
        diff = np.abs(w["train"][0].to_numpy() - X_tr.to_numpy()).max(0)
        # the shipped parquet predates the running-sum fix in sequence.add_history: two history-amount columns differ in
        # their last bits and nothing else does
        fid = {"labels_identical": bool(np.array_equal(w["train"][1], y_tr) and np.array_equal(w["test"][1], y_te)),
               "columns_not_bit_identical_max_abs_diff": {c: float(d) for c, d in zip(L.COLUMNS, diff, strict=True)
                                                          if d > 0}}
        for k, b in bundles.items():
            m = L.build(k, L.SHIPPED_SEED).fit(X_tr, y_tr)
            fid[f"{k}_refit_max_abs_diff"] = float(np.abs(m.predict_proba(X_te)[:, 1]
                                                          - b["model"].predict_proba(X_te)[:, 1]).max())
        del w
        out["fidelity"] = fid
        print("fidelity", fid, flush=True)

    # ---- reproduce the published numbers
    rep = {}
    pub_path = config.MODELS_DIR / "privacy.json"
    pub = {r["model"]: r for r in json.loads(pub_path.read_text())["models"]} if pub_path.exists() else {}
    for k, b in bundles.items():
        r = as_found_attack(b["model"], X_tr, pd.Series(y_tr), X_te, pd.Series(y_te))
        rep[NAMES[k]] = {x: r[x] for x in ("auc_fraud", "advantage_fraud", "auc_legit", "auc_all", "train_loss",
                                           "test_loss", "n_fraud")}
        # models/privacy.json of the shipped run (written by the module before the fix), when it is that file
        p = pub.get(NAMES[k])
        if p is not None and "n_in_fraud" not in p:
            rep[NAMES[k]]["models_privacy_json"] = {x: p[x] for x in ("auc_fraud", "advantage_fraud", "n_fraud")}
        now = privacy.attack(b["model"], X_tr, pd.Series(y_tr), X_te, pd.Series(y_te))
        rep[NAMES[k]]["privacy_attack_now"] = {x: now[x] for x in (
            "auc_fraud", "auc_lo_fraud", "auc_hi_fraud", "advantage_fraud", "advantage_null95_fraud", "n_in_fraud",
            "n_out_fraud", "auc_legit", "auc_lo_legit", "auc_hi_legit", "auc_all")}
    out["reproduce"] = rep
    print("reproduce", {k: round(v["auc_fraud"], 4) for k, v in rep.items()}, flush=True)

    P = {k: tuple(L.phi(b["model"], X, y) for X, y in ((X_tr, y_tr), (X_va, y_va), (X_te, y_te)))
         for k, b in bundles.items()}

    # ---- which 58 of 273
    sub, full = {}, {}
    for k in NAMES:
        f_tr, f_va, f_te = frauds(P[k][0], y_tr, P[k][1], y_va, P[k][2], y_te)
        aucs = np.array([L.auc(RNG.choice(f_tr, len(f_te), replace=False), f_te) for _ in range(1000)])
        sub[NAMES[k]] = {"published": rep[NAMES[k]]["auc_fraud"], "mean": float(aucs.mean()),
                         "sd": float(aucs.std(ddof=1)), "min": float(aucs.min()), "max": float(aucs.max()),
                         "p2.5": float(np.percentile(aucs, 2.5)), "p97.5": float(np.percentile(aucs, 97.5)),
                         "n_draws": 1000}
        full[NAMES[k]] = {"train_vs_test": L.row_bootstrap(f_tr, f_te, seed=1),
                          "train_vs_val_and_test": L.row_bootstrap(f_tr, np.r_[f_va, f_te], seed=2),
                          "val_vs_test_placebo": L.row_bootstrap(f_va, f_te, seed=3),
                          "legit_train_vs_test": L.summarize(P[k][0][y_tr == 0], P[k][2][y_te == 0]),
                          "loss": {"train_fraud": float(L.loss_from_phi(f_tr).mean()),
                                   "test_fraud": float(L.loss_from_phi(f_te).mean()),
                                   "val_fraud": float(L.loss_from_phi(f_va).mean()),
                                   "train_legit": float(L.loss_from_phi(P[k][0][y_tr == 0]).mean()),
                                   "test_legit": float(L.loss_from_phi(P[k][2][y_te == 0]).mean())}}
    out["subsample"], out["full"] = sub, full
    print("full AUC", {k: (round(v["train_vs_val_and_test"]["point"]["auc"], 3),
                           [round(x, 3) for x in v["train_vs_val_and_test"]["ci95"]["auc"]])
                       for k, v in full.items()}, flush=True)

    # ---- the published "advantage" under the null (member and non-member scores from one distribution)
    n = int(y_te.sum())
    null = []
    for _ in range(5000):
        a, b = RNG.normal(size=n), RNG.normal(size=n)
        z = np.sort(np.r_[a, b])
        null.append(np.max((a[None, :] >= z[:, None]).mean(1) - (b[None, :] >= z[:, None]).mean(1)))
    null = np.array(null)
    out["advantage_null"] = {"n_per_side": n, "mean": float(null.mean()), "p95": float(np.percentile(null, 95)),
                             "published": {k: v["advantage_fraud"] for k, v in rep.items()},
                             "p_value": {k: float((null >= v["advantage_fraud"] - 1e-12).mean())
                                         for k, v in rep.items()}}
    print("advantage null", out["advantage_null"], flush=True)
    if only_published:
        # same random stream as a full run up to here, so these sections equal what a full run writes; the stored
        # subsample draws must come out again or the replay is not faithful
        path = L.RESULTS / "shipped_audit.json"
        kept = json.loads(path.read_text())
        for k in sub:
            for stat in ("mean", "sd", "min", "max"):
                assert abs(kept["subsample"][k][stat] - sub[k][stat]) < 1e-6, (k, stat)
        for k in ("reproduce", "subsample", "full", "advantage_null"):
            kept[k] = out[k]
        kept["sections_recomputed_separately"] = {"sections": ["reproduce", "subsample", "full", "advantage_null"],
                                                  "seconds": round(time.time() - t0, 1)}
        print("wrote", L.write_json("shipped_audit.json", kept))
        return

    # ---- early-stopping hold-out of the booster
    hgb = bundles["hgb"]["model"]
    held = L.es_holdout_mask(hgb, y_tr)
    f = P["hgb"][0]
    f_te, f_va = P["hgb"][2][y_te == 1], P["hgb"][1][y_va == 1]
    fit_f, held_f = f[(y_tr == 1) & ~held], f[(y_tr == 1) & held]
    non = np.r_[f_va, f_te]
    # check the reconstruction: a refit on exactly the fitted rows (same class weights, same number of trees, no
    # early stopping) must reproduce the shipped model; a refit without a different 10% must not
    from sklearn.utils import compute_sample_weight

    sw = compute_sample_weight("balanced", y_tr)
    plain = clone(hgb).set_params(class_weight=None, early_stopping=False, max_iter=int(hgb.n_iter_))
    chk = clone(plain).fit(X_tr[~held], y_tr[~held], sample_weight=sw[~held])
    other = np.zeros(len(y_tr), bool)
    other[np.random.default_rng(0).choice(len(y_tr), int(held.sum()), replace=False)] = True
    ctl = clone(plain).fit(X_tr[~other], y_tr[~other], sample_weight=sw[~other])
    shipped_p = hgb.predict_proba(X_te)[:, 1]
    d_chk = float(np.abs(chk.predict_proba(X_te)[:, 1] - shipped_p).max())
    d_ctl = float(np.abs(ctl.predict_proba(X_te)[:, 1] - shipped_p).max())
    es = {"n_fit_frauds": int(len(fit_f)), "n_held_frauds": int(len(held_f)), "n_held_rows": int(held.sum()),
          "reconstruction_check": {"max_abs_diff_refit_on_reconstructed_rows": d_chk,
                                   "max_abs_diff_control_other_10pct_removed": d_ctl},
          "loss_fit_frauds": float(L.loss_from_phi(fit_f).mean()),
          "loss_held_frauds": float(L.loss_from_phi(held_f).mean()),
          "loss_nonmember_frauds": float(L.loss_from_phi(non).mean()),
          "fit_vs_nonmembers": L.row_bootstrap(fit_f, non, seed=4),
          "held_vs_nonmembers": L.row_bootstrap(held_f, non, seed=5),
          "all_train_vs_nonmembers": L.row_bootstrap(f[y_tr == 1], non, seed=6)}
    out["es_holdout"] = es
    print("es_holdout", {k: (v["point"]["auc"], v["ci95"]["auc"]) for k, v in es.items()
                         if isinstance(v, dict) and "point" in v}, es["reconstruction_check"], flush=True)

    # ---- other artifacts
    art = {}
    for name in ("hardened", "temporal"):
        b = joblib.load(config.MODELS_DIR / f"{name}.joblib")
        ftr, fte = (L.phi(b["model"], X.reindex(columns=b["columns"], fill_value=0), y)
                    for X, y in ((X_tr, y_tr), (X_te, y_te)))
        art[name] = {"n_iter": int(b["model"].n_iter_),
                     "note": "members = the shipped training split's frauds; the artifact's own training set differs "
                             "(adversarially augmented / time-ordered), so this is only what privacy.py would print",
                     "train_vs_test": L.row_bootstrap(ftr[y_tr == 1], fte[y_te == 1], seed=7)}
    ens = joblib.load(config.MODELS_DIR / "ensemble.joblib")
    rng = np.random.default_rng(config.SEED)
    members = []
    Xc = X_tr.reindex(columns=ens["columns"], fill_value=0)
    pooled_in, pooled_oob, pooled_te = [], [], []
    for i, m in enumerate(ens["members"]):
        idx = rng.integers(0, len(X_tr), len(X_tr))
        count = np.bincount(idx, minlength=len(X_tr))
        f = L.phi(m, Xc, y_tr)
        fte = L.phi(m, X_te.reindex(columns=ens["columns"], fill_value=0), y_te)[y_te == 1]
        fin, foob = f[(y_tr == 1) & (count > 0)], f[(y_tr == 1) & (count == 0)]
        # the member's early-stopping hold-out is a tenth of a bootstrap sample: rows drawn twice can sit on both
        # sides, so the "validation" loss that decides when to stop is partly measured on rows the trees were fitted to
        es = L.es_holdout_mask(m, y_tr[idx])
        dup = np.isin(idx[es], idx[~es])
        pooled_in.append(fin); pooled_oob.append(foob); pooled_te.append(fte)
        members.append({"member": i, "n_in_bag_frauds": int(len(fin)), "n_oob_frauds": int(len(foob)),
                        "auc_in_vs_oob": L.auc(fin, foob), "auc_in_vs_test": L.auc(fin, fte),
                        "auc_oob_vs_test_placebo": L.auc(foob, fte),
                        "loss_in": float(L.loss_from_phi(fin).mean()), "loss_oob": float(L.loss_from_phi(foob).mean()),
                        "loss_test": float(L.loss_from_phi(fte).mean()), "n_iter": int(m.n_iter_),
                        "share_of_early_stopping_holdout_also_in_fitted_rows": float(dup.mean()),
                        "share_of_holdout_frauds_also_in_fitted_rows": float(dup[y_tr[idx[es]] == 1].mean()),
                        "auc_drawn_twice_or_more_vs_oob": L.auc(f[(y_tr == 1) & (count > 1)], foob),
                        "auc_drawn_once_vs_oob": L.auc(f[(y_tr == 1) & (count == 1)], foob)})
    sc = np.r_[np.concatenate(pooled_in), np.concatenate(pooled_oob)]
    mem = np.r_[np.ones(sum(map(len, pooled_in)), bool), np.zeros(sum(map(len, pooled_oob)), bool)]
    cl = np.r_[np.repeat(np.arange(5), [len(x) for x in pooled_in]),
               np.repeat(np.arange(5), [len(x) for x in pooled_oob])]
    art["single_model_n_iter"] = int(bundles["hgb"]["model"].n_iter_)
    art["ensemble_members"] = {
        "note": "in-bag = drawn at least once into the member's bootstrap sample (it also contains the member's own "
                "10% early-stopping hold-out); out-of-bag training frauds are non-members from the same split",
        "members": members,
        "pooled_in_vs_oob": L.cluster_bootstrap(sc, mem, cl, n_boot=1000, seed=9)}
    # /predict returns `ensemble_std`, the spread of the five members' probabilities. A training fraud the single
    # model would miss is scored high by the members that drew it and low by the others, so the spread itself may
    # tell members of the TRAINING SPLIT from unseen frauds without any label or loss.
    def spread(X):
        P = np.column_stack([m.predict_proba(X.reindex(columns=ens["columns"], fill_value=0))[:, 1]
                             for m in ens["members"]])
        return P.std(1)

    s_tr, s_va, s_te = (spread(X)[y == 1] for X, y in ((X_tr, y_tr), (X_va, y_va), (X_te, y_te)))
    art["ensemble_std_as_membership_signal"] = {
        "note": "score = ensemble_std as the API returns it; members = training-split frauds",
        "train_vs_val_and_test": L.row_bootstrap(s_tr, np.r_[s_va, s_te], seed=13),
        "train_vs_test": L.row_bootstrap(s_tr, s_te, seed=14),
        "mean_std": {"train": float(s_tr.mean()), "val": float(s_va.mean()), "test": float(s_te.mean())},
        "share_elevated_or_high_0.05": {"train": float((s_tr >= 0.05).mean()),
                                        "val_and_test": float((np.r_[s_va, s_te] >= 0.05).mean())}}
    out["artifacts"] = art
    print("ensemble_std MI", art["ensemble_std_as_membership_signal"]["train_vs_val_and_test"]["point"]["auc"],
          art["ensemble_std_as_membership_signal"]["train_vs_val_and_test"]["ci95"]["auc"], flush=True)
    print("ensemble in-vs-oob", art["ensemble_members"]["pooled_in_vs_oob"]["point"],
          art["ensemble_members"]["pooled_in_vs_oob"]["ci95"]["auc"], flush=True)

    # ---- training seeds on the shipped split
    seeds = {}
    for k in ("rf", "hgb"):
        rows = []
        for s in range(10):
            m = L.build(k, 100 + s).fit(X_tr, y_tr)
            ftr, fva, fte = (L.phi(m, X, y)[y == 1] for X, y in ((X_tr, y_tr), (X_va, y_va), (X_te, y_te)))
            row = {"seed": 100 + s, "auc_train_vs_test": L.auc(ftr, fte),
                   "auc_train_vs_val_test": L.auc(ftr, np.r_[fva, fte])}
            if k == "hgb":
                h = L.es_holdout_mask(m, y_tr)[y_tr == 1]
                row |= {"auc_fit_vs_val_test": L.auc(ftr[~h], np.r_[fva, fte]), "n_iter": int(m.n_iter_)}
            rows.append(row)
        df = pd.DataFrame(rows)
        seeds[NAMES[k]] = {"rows": rows, "mean": df.drop(columns="seed").mean().to_dict(),
                           "sd": df.drop(columns="seed").std(ddof=1).to_dict(),
                           "min": df.drop(columns="seed").min().to_dict(),
                           "max": df.drop(columns="seed").max().to_dict()}
        print("train seeds", k, {a: round(b, 3) for a, b in seeds[NAMES[k]]["mean"].items()},
              {a: round(b, 3) for a, b in seeds[NAMES[k]]["sd"].items()}, flush=True)
    out["train_seeds"] = seeds

    # ---- what a caller of /predict gets for a lone transaction: no account history
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    raw_tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    raw_te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    hist = [c for c in raw_tr.columns if c.startswith(("dest_prior", "orig_prior"))]
    api = {}
    ftr_raw, fte_raw = raw_tr[raw_tr.isFraud == 1], raw_te[raw_te.isFraud == 1]
    lone = []
    for part in (ftr_raw, fte_raw):
        # each row scored as its own request, as /predict does: features.matrix recomputes history inside the batch
        lone.append(np.concatenate([best["model"].decision_function(matrix(best, part.iloc[[i]].drop(columns=hist)))
                                    for i in range(len(part))]))
    with_hist = [best["model"].decision_function(matrix(best, part)) for part in (ftr_raw, fte_raw)]
    api["n_train_frauds"], api["n_test_frauds"] = int(len(ftr_raw)), int(len(fte_raw))
    api["share_of_train_frauds_with_any_history"] = float((ftr_raw[hist].to_numpy() != 0).any(1).mean())
    api["mean_abs_logit_shift_lone_vs_history"] = float(np.abs(lone[0] - with_hist[0]).mean())
    api["with_history_raw_score"] = L.row_bootstrap(with_hist[0], with_hist[1], seed=10)
    api["lone_transaction_raw_score"] = L.row_bootstrap(lone[0], lone[1], seed=11)
    cal = [best["calibrator"].predict(1 / (1 + np.exp(-x))) for x in lone]
    api["lone_transaction_calibrated_probability"] = L.row_bootstrap(cal[0], cal[1], seed=12)
    api["calibrated_distinct_values"] = int(len(np.unique(np.r_[cal[0], cal[1]])))
    out["api_path"] = api
    print("api", {k: (v["point"]["auc"], v["ci95"]["auc"]) for k, v in api.items() if isinstance(v, dict)}, flush=True)

    out["runtime_s"] = round(time.time() - t0, 1)
    print("wrote", L.write_json("shipped_audit.json", out), out["runtime_s"], "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only-published", action="store_true")
    main(ap.parse_args().only_published)
