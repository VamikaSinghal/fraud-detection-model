"""Is this project's generator a stand-in for PaySim? Both are SYNTHETIC; neither says anything about real fraud.

The main pipeline's data (`synthetic_paysim`, `fraud_detection.synth`) was written to imitate PaySim while PaySim
itself needed a Kaggle account. With the verified open copy (`paysim_mirror`) the two can be compared directly, on
the same schema and the same native features (the benchmark's `_native_paysim`: 26 columns, no absolute time).

S  Fraud signature: the statistics the generator was designed to copy (fraud types, emptied origins, balance
   arithmetic, untouched destination balances, mule concentration, timing), measured on both.
W  Within each dataset: the benchmark's HistGradientBoosting configuration, temporal 60/10/10/20 split of the
   TRANSFER and CASH_OUT rows (every fraud in both datasets is one of those types), threshold on validation,
   isotonic calibrator on the calibration partition. Ablations: without the balance-error group of the main
   ablation (`ablation.py`), and without every balance-derived column (the PaySim author says the balance columns
   must not be used).
T  Transfer: the model trained on the generator scored on PaySim's test window, zero-shot (its own threshold and
   calibrator) and target-adapted (threshold and calibrator re-fitted on PaySim's validation and calibration
   partitions); and the reverse direction.

Reserved holdout: the audit's proposal 8 (docs/proposed_methodology_changes.md) calls a frozen evaluation on PaySim
"the most valuable single step". To keep one clean, no model here is fitted or scored on the last 20% of PaySim rows
by time (rows with a step at or after the 0.8 quantile of `step`); every PaySim number below, including the fraud
signature, comes from the earlier 80%. (The integrity counts in verify_provenance.py did read every row.)

Memory: history features use all rows of the 80% prefix (only earlier rows matter, so they equal the full-data
values); matrices are built only for the rows used. The PaySim training partition keeps every fraud and a fixed 20%
sample of legitimate rows (sample seed 12345; model seeds vary); validation, calibration and test partitions are
complete. Class weighting is "balanced" in every model.
Intervals: 95% Poisson-bootstrap percentile intervals over test rows, the same weights for every model compared.

    $PY scripts/sprint/a16-datasets/paysim_vs_generator.py [--seeds 0 1 2] [--boot 500]
"""

import argparse
import gc
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.benchmark import loaders, runner, splits

OUT = config.ROOT / "experiments" / "results" / "a16-datasets"
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("a16_paysim_features", HERE / "paysim_features.py")
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)
TC = ("TRANSFER", "CASH_OUT")
SUBSAMPLE_LEGIT, SUBSAMPLE_SEED = 0.20, 12345
RESERVE_FROM = 0.8  # PaySim rows from this time quantile on are never used by a model here


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


# ------------------------------------------------------------------------------------------------ fraud signature
def signature(df: pd.DataFrame) -> dict:
    """Pandas operations on the (Arrow-backed) string columns throughout: converting 6.4M ids to NumPy unicode
    arrays would cost about 280 MB each."""
    y = df["label"].to_numpy().astype(bool)
    t = df["raw__type"]
    a = df["amount"].to_numpy()
    ob_o, nb_o = df["raw__oldbalanceOrg"].to_numpy(), df["raw__newbalanceOrig"].to_numpy()
    ob_d, nb_d = df["raw__oldbalanceDest"].to_numpy(), df["raw__newbalanceDest"].to_numpy()
    step = df["raw__step"].to_numpy().astype(int)
    tc = t.isin(TC).to_numpy()
    legit_tc = tc & ~y
    err_o = np.abs(nb_o + a - ob_o)
    err_d = np.abs(ob_d + a - nb_d)

    def share(mask, within):
        return float(mask[within].mean()) if within.any() else float("nan")

    fraud_dst = df["dst_id"][y].value_counts()
    src_counts = np.bincount(pd.factorize(df["src_id"])[0])
    per_step_f = np.bincount(step[y], minlength=step.max() + 1)[1:]
    per_step_all = np.bincount(step, minlength=step.max() + 1)[1:]
    half = (step.min() + step.max()) / 2
    return {
        "rows": int(len(df)), "frauds": int(y.sum()), "fraud_rate": float(y.mean()),
        "fraud_rate_transfer_cashout": float(y[tc].mean()),
        "fraud_types": {str(k): int(v) for k, v in t[y].value_counts().items()},
        "type_shares": {str(k): float(v) for k, v in t.value_counts(normalize=True).items()},
        "fraud_amount_median": float(np.median(a[y])), "legit_tc_amount_median": float(np.median(a[legit_tc])),
        "fraud_amount_max": float(a[y].max()), "fraud_amount_eq_10M": int((a[y] == 1e7).sum()),
        "amount_eq_oldbalance": {"fraud": share(a == ob_o, y), "legit_tc": share(a == ob_o, legit_tc)},
        "origin_emptied": {"fraud": share((nb_o == 0) & (ob_o > 0), y),
                           "legit_tc": share((nb_o == 0) & (ob_o > 0), legit_tc)},
        "origin_balance_zero_before": {"fraud": share(ob_o == 0, y), "legit_tc": share(ob_o == 0, legit_tc)},
        "error_orig_zero": {"fraud": share(err_o < 0.01, y), "legit_tc": share(err_o < 0.01, legit_tc)},
        "error_dest_zero": {"fraud": share(err_d < 0.01, y), "legit_tc": share(err_d < 0.01, legit_tc)},
        "dest_balances_both_zero": {"fraud": share((ob_d == 0) & (nb_d == 0), y),
                                    "legit_tc": share((ob_d == 0) & (nb_d == 0), legit_tc)},
        "dest_balance_unchanged": {"fraud": share(ob_d == nb_d, y), "legit_tc": share(ob_d == nb_d, legit_tc)},
        "fraud_to_top60_destinations": float(fraud_dst.iloc[:60].sum() / max(y.sum(), 1)),
        "fraud_destinations_receiving_2plus_frauds": float((fraud_dst >= 2).sum() / max(len(fraud_dst), 1)),
        "origins_seen_more_than_once": float((src_counts > 1).mean()),
        "steps": int(len(np.unique(step))), "step_max": int(step.max()),
        "fraud_share_in_later_half_of_step_range": float((step[y] > half).mean()),
        "rows_share_in_later_half_of_step_range": float((step > half).mean()),
        "fraud_per_step_cv": float(per_step_f[per_step_all > 0].std() / max(per_step_f[per_step_all > 0].mean(),
                                                                            1e-9)),
    }


# ------------------------------------------------------------------------------------------------ fast paired AP
def ap_groups(score: np.ndarray):
    _, gid = np.unique(-np.asarray(score, float), return_inverse=True)  # group rows by score, highest first
    return gid.ravel(), int(gid.max()) + 1


def weighted_ap(g, y, w) -> float:
    gid, ng = g
    tp = np.bincount(gid, weights=w * y, minlength=ng)
    fp = np.bincount(gid, weights=w * (1 - y), minlength=ng)
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    return float(np.sum(tp / ctp[-1] * ctp / np.maximum(ctp + cfp, 1e-300)))


def paired_ci(y, scores_a, scores_b, n_boot, seed=0) -> dict:
    """Seed-averaged PR-AUC(a) - PR-AUC(b) on the same rows, Poisson-bootstrap 95% interval."""
    y = np.asarray(y, float)
    ga, gb = [ap_groups(s) for s in scores_a], [ap_groups(s) for s in scores_b]
    one = np.ones_like(y)
    for g, s in zip(ga + gb, list(scores_a) + list(scores_b), strict=True):  # identical to sklearn at unit weights
        assert abs(weighted_ap(g, y, one) - average_precision_score(y, s)) < 1e-9
    point = float(np.mean([weighted_ap(g, y, one) for g in ga]) - np.mean([weighted_ap(g, y, one) for g in gb]))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        w = rng.poisson(1.0, len(y)).astype(float)
        vals.append(np.mean([weighted_ap(g, y, w) for g in ga]) - np.mean([weighted_ap(g, y, w) for g in gb]))
    return {"a_minus_b": point, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def ap_ci(y, scores, n_boot, seed=0) -> list[float]:
    y = np.asarray(y, float)
    gs = [ap_groups(s) for s in scores]
    rng = np.random.default_rng(seed)
    vals = [np.mean([weighted_ap(g, y, rng.poisson(1.0, len(y)).astype(float)) for g in gs]) for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ------------------------------------------------------------------------------------------------ data preparation
def prepare(df: pd.DataFrame, subsample: bool) -> dict:
    """Temporal split of the TRANSFER / CASH_OUT rows, feature matrices for the rows used, labels and partitions."""
    tc = np.flatnonzero(df["raw__type"].isin(TC).to_numpy())
    sub = df.iloc[tc][["row_id", "event_time", "label"]].reset_index(drop=True)
    parts = splits.make_split(sub, splits.SplitSpec("temporal", "temporal"))
    splits.assert_disjoint(parts)
    desc = splits.describe(sub, parts)
    y_sub = sub["label"].to_numpy()
    if subsample:
        rng = np.random.default_rng(SUBSAMPLE_SEED)
        tr = parts["train"]
        legit = tr[y_sub[tr] == 0]
        parts["train"] = np.sort(np.concatenate([tr[y_sub[tr] == 1],
                                                 rng.choice(legit, int(SUBSAMPLE_LEGIT * len(legit)), replace=False)]))
    used = np.sort(np.concatenate(list(parts.values())))
    pos = {p: np.searchsorted(used, idx) for p, idx in parts.items()}  # positions inside the matrix
    c = pf.compact(df, tc[used])
    return {"c": c, "pos": pos, "describe": desc, "rows_tc": int(len(tc)), "train_rows_used": int(len(parts["train"])),
            "train_frauds": int(y_sub[parts["train"]].sum())}


def matrices(prep: dict) -> tuple[pd.DataFrame, np.ndarray]:
    X = pf.native_from_compact(prep["c"])
    return X, prep["c"]["label"].astype(int)


def partitions(X: pd.DataFrame, y: np.ndarray, pos: dict, cols: list[str]) -> dict:
    """(matrix, labels) per partition for the given columns; one copy of each partition's rows only."""
    idx = [X.columns.get_loc(c) for c in cols]
    return {p: (X.iloc[pos[p], idx].to_numpy(dtype=np.float64), y[pos[p]]) for p in ("train", "val", "cal", "test")}


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = runner.load_config(config.ROOT / "benchmarks" / "configs" / "benchmark.toml")
    cost = cfg["cost"]
    res = {"seeds": a.seeds, "bootstrap": a.boot, "subsample": {"legit_train_share": SUBSAMPLE_LEGIT,
                                                                 "seed": SUBSAMPLE_SEED},
           "data": "both SYNTHETIC: synthetic_paysim (this project's generator) and paysim_mirror (PaySim, Kaggle)"}

    syn = loaders.load("synthetic_paysim")
    res["signature"] = {"synthetic_paysim": signature(syn)}
    sp = prepare(syn, subsample=False)
    del syn
    pay = loaders.load("paysim_mirror")
    t_all = pay["event_time"].to_numpy()
    cut = float(np.quantile(t_all, RESERVE_FROM))
    research = t_all < cut  # rows at the cut step belong to the reserved part
    res["reserved_holdout"] = {"rule": f"event_time >= quantile {RESERVE_FROM} of event_time (all PaySim rows)",
                               "from_step": int(cut // 3600), "rows": int((~research).sum()),
                               "frauds": int(pay["label"].to_numpy()[~research].sum()),
                               "used_rows": int(research.sum())}
    assert pay["event_time"].is_monotonic_increasing  # the canonical frame is time-ordered, so this is a prefix
    pay = pay.iloc[:int(research.sum())]  # a view of the prefix, not a 600 MB copy
    del t_all, research
    gc.collect()
    res["load"] = {"paysim_rows_used": int(len(pay)), "peak_rss_mb_after_load": round(rss_mb())}
    res["signature"]["paysim"] = signature(pay)
    print("signatures done", round(time.time() - t0), "s, peak RSS", round(rss_mb()), "MB", flush=True)
    pp = prepare(pay, subsample=True)
    del pay
    gc.collect()
    Xs, ys = matrices(sp)
    Xp, yp = matrices(pp)
    del sp["c"], pp["c"]
    gc.collect()
    res["splits"] = {"synthetic_paysim": {"describe": sp["describe"], "rows_tc": sp["rows_tc"]},
                     "paysim": {"describe": pp["describe"], "rows_tc": pp["rows_tc"],
                                "train_rows_used": pp["train_rows_used"], "train_frauds": pp["train_frauds"]}}
    print("matrices", Xs.shape, Xp.shape, "peak RSS", round(rss_mb()), "MB", flush=True)

    all_cols = list(Xs.columns)
    fsets = {"native": all_cols, "minus balance errors": [c for c in all_cols if c not in pf.BALANCE_ERRORS],
             "minus all balance columns": [c for c in all_cols if c not in pf.BALANCE_FEATURES]}
    data = {"synthetic_paysim": (Xs, ys, sp["pos"]), "paysim": (Xp, yp, pp["pos"])}
    scores = {}  # (train dataset, eval dataset, featureset, mode) -> list of test scores per seed
    rows = []
    for fs, cols in fsets.items():
        P = {d: partitions(X, y, pos, cols) for d, (X, y, pos) in data.items()}
        for seed in a.seeds:
            models = {}
            for d in data:
                m = runner.make_model(cfg, seed)
                own = runner.fit_and_score(m, *P[d]["train"], *P[d]["val"], *P[d]["cal"], *P[d]["test"], cost)
                models[d] = (m, own)
                scores.setdefault((d, d, fs, "within"), []).append(own["_p"])
                rows.append({"train": d, "eval": d, "features": fs, "mode": "within", "seed": seed,
                             **{k: v for k, v in own.items() if not k.startswith("_")}})
            if fs != "native":
                continue
            for src, tgt in (("synthetic_paysim", "paysim"), ("paysim", "synthetic_paysim")):
                m, own = models[src]
                for mode, kw in (("zero-shot", {"threshold": own["_threshold"], "calibrator": own["_calibrator"]}),
                                 ("target-adapted", {})):
                    r = runner.adapt_and_score(m, *P[tgt]["val"], *P[tgt]["cal"], *P[tgt]["test"], cost, **kw)
                    scores.setdefault((src, tgt, fs, mode), []).append(r["_p"])
                    rows.append({"train": src, "eval": tgt, "features": fs, "mode": mode, "seed": seed,
                                 **{k: v for k, v in r.items() if not k.startswith("_")}})
            print(f"{fs} seed {seed} done ({round(time.time() - t0)}s, peak RSS {round(rss_mb())} MB)", flush=True)
        del P
        gc.collect()
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "paysim_vs_generator_runs.csv", index=False)
    keys = ["pr_auc", "roc_auc", "precision", "recall", "f1", "threshold", "fp_per_1000", "brier_raw", "brier_cal",
            "prevalence", "n", "frauds"]
    res["summary"] = (table.groupby(["train", "eval", "features", "mode"])[keys].agg(["mean", "std"])
                      .round(6).reset_index().to_dict(orient="records"))
    res["summary"] = [{(k if isinstance(k, str) else "_".join(x for x in k if x)): v for k, v in r.items()}
                      for r in res["summary"]]
    yt = {d: data[d][1][data[d][2]["test"]] for d in data}
    ci = {}
    for d in data:
        ci[f"{d}: PR-AUC native (seed-avg)"] = ap_ci(yt[d], scores[(d, d, "native", "within")], a.boot)
        for fs in ("minus balance errors", "minus all balance columns"):
            ci[f"{d}: native - {fs}"] = paired_ci(yt[d], scores[(d, d, "native", "within")],
                                                   scores[(d, d, fs, "within")], a.boot)
    for src, tgt in (("synthetic_paysim", "paysim"), ("paysim", "synthetic_paysim")):
        ci[f"{tgt}: within - transfer from {src}"] = paired_ci(yt[tgt], scores[(tgt, tgt, "native", "within")],
                                                              scores[(src, tgt, "native", "target-adapted")], a.boot)
    res["intervals"] = ci
    res["peak_rss_mb"] = round(rss_mb())
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "paysim_vs_generator.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(ci, indent=1))
    print(f"wrote {OUT / 'paysim_vs_generator.json'} in {res['runtime_s']}s, peak RSS {res['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
