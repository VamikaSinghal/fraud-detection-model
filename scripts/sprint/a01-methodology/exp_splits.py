"""Check 3: account overlap in the random split, and what it is worth (extends AUD-08 with numbers and intervals).

Parts (SYNTHETIC data only; model = the shipped HistGradientBoosting configuration, threshold tuned on each design's
own validation split):

overlap   origin / destination overlap between the shipped train and test splits.
unpaired  three designs x three independent datasets (the shipped file and two fresh draws, seeds 101 and 102):
          random stratified 70/15/15, grouped by destination (each destination id in exactly one split, 70/15/15),
          and forward in time (steps <= q70 / <= q85 / later). Test sets differ between designs: not paired.
paired    the same evaluation rows scored by two models trained on equally many rows:
          - destination exposure: 30% of destination ids are held out; half of their rows form the evaluation set E.
            Model R trains on a random sample of everything except E (so it sees the other half of those accounts'
            rows, as a random split does); model G trains on the same number of rows drawn only from the other 70%
            of destinations (as a grouped split does). R - G on E is the value of having seen the account before.
          - time interleaving: E is half of the rows after step q85. Model T trains on steps <= q70 (validation to q85);
            model R trains on equally many rows drawn at random from everything except E. R - T on E is what the
            random split gains from training on data interleaved in time with the test rows.
          Paired bootstrap (rows, and destinations as clusters) of the differences; three seeds each.
gradient  is the shipped model better on late-month rows? (history accumulates, so late rows carry more history.)
          Scored on three fresh draws, by step tercile.

    $PY scripts/sprint/a01-methodology/exp_splits.py --part overlap unpaired
    $PY scripts/sprint/a01-methodology/exp_splits.py --part paired gradient
"""

import argparse
import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import (
    boot_ci,
    fit_predict,
    fresh_draw,
    load_splits,
    matrix,
    mean_ci,
    paired_boot,
    point,
    pooled,
    processed_full,
    write,
)

from fraud_detection import config, data

SEEDS = (0, 1, 2)


def cols():
    return joblib.load(config.MODELS_DIR / "best.joblib")["columns"]


def run_design(train, val, test, seed, c):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(d, c) for d in (train, val, test))
    r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte}, seed=seed)
    p = r["p"]["test"]
    out = {"n_train": len(train), "train_frauds": int(ytr.sum()), "val_frauds": int(yva.sum()),
           **point(yte, p, r["threshold"]), "threshold": r["threshold"], "val_pr_auc": r["val_pr_auc"]}
    out["ci_rows"] = boot_ci(yte, p, r["threshold"], B=500, seed=seed)
    out["ci_dest_clusters"] = boot_ci(yte, p, r["threshold"], B=500, seed=seed,
                                      groups=test["nameDest"].astype(str).to_numpy())
    return out


def grouped_split(df, seed):
    rng = np.random.default_rng(seed)
    dests = df.nameDest.astype(str).unique()
    u = pd.Series(rng.random(len(dests)), index=dests)
    r = df.nameDest.astype(str).map(u).to_numpy()
    return df[r < 0.70], df[(r >= 0.70) & (r < 0.85)], df[r >= 0.85]


def temporal_split(df):
    q70, q85 = df["step"].quantile([0.70, 0.85])
    return df[df.step <= q70], df[(df.step > q70) & (df.step <= q85)], df[df.step > q85]


def part_overlap():
    tr, va, te = load_splits()
    o_tr, d_tr = set(tr.nameOrig), set(tr.nameDest)
    fd_tr = set(tr.loc[tr[config.TARGET] == 1, "nameDest"])
    full = processed_full()
    g = full.groupby("nameDest")[config.TARGET].agg(["sum", "count"])
    out = {"destinations_with_a_fraud": int((g["sum"] > 0).sum()),
           "destinations_with_mixed_labels": int(((g["sum"] > 0) & (g["sum"] < g["count"])).sum()),
           "fraud_destination_sizes": {str(k): int(v) for k, v in
                                       g[g["sum"] > 0]["count"].value_counts().sort_index().items()}}
    for name, df in (("val", va), ("test", te)):
        f = df[df[config.TARGET] == 1]
        out[name] = {"rows": len(df), "frauds": len(f),
                     "rows_origin_in_train": float(df.nameOrig.isin(o_tr).mean()),
                     "frauds_origin_in_train": float(f.nameOrig.isin(o_tr).mean()),
                     "rows_destination_in_train": float(df.nameDest.isin(d_tr).mean()),
                     "legit_rows_destination_in_train": float(df[df[config.TARGET] == 0].nameDest.isin(d_tr).mean()),
                     "frauds_destination_in_train": float(f.nameDest.isin(d_tr).mean()),
                     "frauds_destination_received_train_fraud": int(f.nameDest.isin(fd_tr).sum())}
    return out


def part_unpaired():
    c = cols()
    datasets = {"shipped_seed42": processed_full().drop(columns=["split"]), "fresh101": fresh_draw(101),
                "fresh102": fresh_draw(102)}
    rows = []
    for i, (dname, df) in enumerate(datasets.items()):
        designs = {"random": data.split(df, seed=SEEDS[i]), "dest_grouped": grouped_split(df, SEEDS[i]),
                   "temporal": temporal_split(df)}
        for design, (tr, va, te) in designs.items():
            t0 = time.time()
            r = run_design(tr, va, te, SEEDS[i], c)
            rows.append({"dataset": dname, "design": design, "seed": SEEDS[i], **r})
            print(f"{dname:15s} {design:12s} test frauds {r['frauds']:3d} PR-AUC {r['pr_auc']:.4f} "
                  f"{np.round(r['ci_rows']['pr_auc'], 3)} recall {r['recall']:.3f} "
                  f"{np.round(r['ci_rows']['recall'], 3)} prec {r['precision']:.3f} ({time.time() - t0:.0f}s)",
                  flush=True)
    df = pd.DataFrame(rows)
    summary = {d: {k: mean_ci(df[df.design == d][k]) for k in ("pr_auc", "recall", "precision", "frauds")}
               for d in df.design.unique()}
    return {"rows": rows, "summary": summary}


def _sample(idx, n, rng):
    return rng.choice(idx, size=n, replace=False)


def paired_dest(df, seed, c):
    rng = np.random.default_rng(seed)
    dest = df.nameDest.astype(str).to_numpy()
    uniq = np.unique(dest)
    held = set(rng.choice(uniq, size=int(0.30 * len(uniq)), replace=False))
    in_held = np.isin(dest, list(held))
    held_idx = np.flatnonzero(in_held)
    E = rng.choice(held_idx, size=len(held_idx) // 2, replace=False)
    pool_r = np.setdiff1d(np.arange(len(df)), E)
    pool_g = np.flatnonzero(~in_held)
    n_train, n_val = int(0.55 * len(df)), int(0.15 * len(df))
    tr_r = _sample(pool_r, n_train, rng); va_r = _sample(np.setdiff1d(pool_r, tr_r), n_val, rng)
    tr_g = _sample(pool_g, n_train, rng); va_g = np.setdiff1d(pool_g, tr_g)
    return E, (tr_r, va_r), (tr_g, va_g)


def paired_time(df, seed, c):
    rng = np.random.default_rng(seed)
    q70, q85 = df["step"].quantile([0.70, 0.85])
    late = np.flatnonzero(df.step.to_numpy() > q85)
    E = rng.choice(late, size=len(late) // 2, replace=False)
    tr_t = np.flatnonzero(df.step.to_numpy() <= q70)
    va_t = np.flatnonzero((df.step.to_numpy() > q70) & (df.step.to_numpy() <= q85))
    pool_r = np.setdiff1d(np.arange(len(df)), E)
    tr_r = _sample(pool_r, len(tr_t), rng); va_r = _sample(np.setdiff1d(pool_r, tr_r), len(va_t), rng)
    return E, (tr_r, va_r), (tr_t, va_t)


REPLICATES = (("shipped_seed42", None, 0), ("fresh101", 101, 1), ("fresh102", 102, 2))


def part_paired():
    """One replicate = one independent dataset (shipped file, fresh draws 101 and 102) with its own seed."""
    c = cols()
    data_ = {}
    for name, draw, _ in REPLICATES:
        df = (processed_full().drop(columns=["split"]) if draw is None else fresh_draw(draw)).reset_index(drop=True)
        X, y = matrix(df, c)
        data_[name] = (df, X, y)
    out = {}
    for label, design, names in (("destination_exposure", paired_dest, ("R_random", "G_grouped")),
                                 ("time_interleaving", paired_time, ("R_random", "T_forward"))):
        per_seed = []
        for dname, _, s in REPLICATES:
            df, X, y = data_[dname]
            dest = df.nameDest.astype(str).to_numpy()
            E, (tr_a, va_a), (tr_b, va_b) = design(df, s, c)
            ra = fit_predict(X.iloc[tr_a], y[tr_a], X.iloc[va_a], y[va_a], {"E": X.iloc[E]}, seed=s)
            rb = fit_predict(X.iloc[tr_b], y[tr_b], X.iloc[va_b], y[va_b], {"E": X.iloc[E]}, seed=s)
            yE = y[E]
            pa, pb = ra["p"]["E"], rb["p"]["E"]
            # which E frauds go to a destination that has a fraud in model a's training rows
            seen = set(dest[tr_a][y[tr_a] == 1])
            fE = np.flatnonzero(yE == 1)
            seen_mask = np.isin(dest[E][fE], list(seen))
            rec = {}
            for nm, rr, p in ((names[0], ra, pa), (names[1], rb, pb)):
                caught = p[fE] >= rr["threshold"]
                rec[nm] = {"all": float(caught.mean()), "dest_with_fraud_in_R_train": float(caught[seen_mask].mean())
                           if seen_mask.any() else None,
                           "dest_without": float(caught[~seen_mask].mean()) if (~seen_mask).any() else None}
            key_rows = f"diff_{names[0]}_minus_{names[1]}_rows"
            key_clu = f"diff_{names[0]}_minus_{names[1]}_dest_clusters"
            r = {"dataset": dname, "seed": s, "E_rows": int(len(E)), "E_frauds": int(yE.sum()),
                 "E_frauds_dest_with_fraud_in_R_train": int(seen_mask.sum()),
                 "train_frauds": {names[0]: int(y[tr_a].sum()), names[1]: int(y[tr_b].sum())},
                 "n_train": {names[0]: int(len(tr_a)), names[1]: int(len(tr_b))},
                 names[0]: point(yE, pa, ra["threshold"]), names[1]: point(yE, pb, rb["threshold"]),
                 "recall_by_exposure": rec,
                 key_rows: paired_boot(yE, pb, pa, rb["threshold"], ra["threshold"], B=1000, seed=s,
                                       keep_draws=True),
                 key_clu: paired_boot(yE, pb, pa, rb["threshold"], ra["threshold"], B=1000, seed=s, groups=dest[E],
                                      keep_draws=True)}
            per_seed.append(r)
            d = r[key_rows]
            print(f"{label} {dname}: E frauds {r['E_frauds']} ({r['E_frauds_dest_with_fraud_in_R_train']} to seen "
                  f"dest) | {names[0]} PR-AUC {r[names[0]]['pr_auc']:.4f} rec {r[names[0]]['recall']:.3f} | "
                  f"{names[1]} PR-AUC {r[names[1]]['pr_auc']:.4f} rec {r[names[1]]['recall']:.3f} | dPR-AUC "
                  f"{d['pr_auc']['mean']:+.4f} {np.round(d['pr_auc']['ci95'], 3)} drec {d['recall']['mean']:+.3f} "
                  f"{np.round(d['recall']['ci95'], 3)}", flush=True)
        out[label] = {"pooled_rows": pooled([r[key_rows] for r in per_seed]),
                      "pooled_dest_clusters": pooled([r[key_clu] for r in per_seed]),
                      "pooled_E_frauds": int(sum(r["E_frauds"] for r in per_seed))}
        for r in per_seed:
            for k in (key_rows, key_clu):
                r[k].pop("_draws")
        out[label]["per_replicate"] = per_seed
        print(label, "pooled", out[label]["pooled_rows"], flush=True)
    return out


def part_gradient():
    import joblib as jl

    b = jl.load(config.MODELS_DIR / "best.joblib")
    rows = []
    for s in (101, 102, 103):
        df = fresh_draw(s)
        X, y = matrix(df, b["columns"])
        p = b["model"].predict_proba(X)[:, 1]
        terc = pd.qcut(df.step, 3, labels=["early", "middle", "late"]).to_numpy()
        for t in ("early", "middle", "late"):
            m = terc == t
            r = point(y[m], p[m], b["threshold"])
            r["mean_dest_prior_txns_frauds"] = float(df.dest_prior_txns.to_numpy()[m & (y == 1)].mean())
            rows.append({"draw": s, "tercile": t, **r})
    df = pd.DataFrame(rows)
    agg = df.groupby("tercile")[["pr_auc", "recall", "precision", "frauds", "mean_dest_prior_txns_frauds"]].mean()
    print(agg.round(4).to_string())
    return {"rows": rows, "mean_by_tercile": agg.reset_index().to_dict(orient="records")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["overlap", "unpaired", "paired", "gradient"])
    a = ap.parse_args()
    for part in a.part:
        t0 = time.time()
        res = {"overlap": part_overlap, "unpaired": part_unpaired, "paired": part_paired,
               "gradient": part_gradient}[part]()
        res["runtime_s"] = round(time.time() - t0, 1)
        res["data"] = "synthetic PaySim-shaped"
        print("wrote", write(f"splits_{part}", res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
