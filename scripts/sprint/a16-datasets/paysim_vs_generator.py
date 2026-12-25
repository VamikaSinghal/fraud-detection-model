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
signature, comes from the earlier 80%. The holdout's row and fraud counts are reported; nothing else about it is.
The holdout is unscored, not unexamined: verify_provenance.py reads every row, so its counts and label statistics
(amount == oldbalanceOrg, isFlaggedFraud, merchant balances) include the holdout.

Memory (the machine is shared and swapping): PaySim is read straight from the checksum-verified archive in two
passes of a few columns each, with the loader's own dtypes (`loaders.PAYSIM_COLUMNS`), instead of building the
766 MB canonical frame; ids become integer codes at once. `arrays_from_frame` gives the same arrays from a canonical
frame, which is how `synthetic_paysim` enters; `tests/test_sprint_datasets.py` checks the two paths agree, and this
script checks on `synthetic_paysim` that its features equal `benchmark.features.native`. History features use every
row of the 80% prefix (only earlier rows matter, so they equal the full-data values). The PaySim training partition
keeps every fraud and a fixed 20% sample of legitimate rows (sample seed 12345; model seeds vary); validation,
calibration and test partitions are complete. Class weighting is "balanced" in every model.
Intervals: 95% Poisson-bootstrap percentile intervals over test rows, the same weights for every model compared.
The model seeds are fixed inside the bootstrap, so the intervals leave out seed-to-seed variance, which dominates the
generator-to-PaySim transfer (independent verification); seed_gaps.py gives the per-seed differences.

    $PY scripts/sprint/a16-datasets/paysim_vs_generator.py [--seeds 0 1 2] [--boot 500]
"""

import argparse
import gc
import importlib.util
import json
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.benchmark import features, loaders, registry, runner, splits

OUT = config.ROOT / "experiments" / "results" / "a16-datasets"
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("a16_paysim_features", HERE / "paysim_features.py")
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)
TC = ("TRANSFER", "CASH_OUT")
TC_CODES = tuple(pf.TYPES.index(t) for t in TC)
SUBSAMPLE_LEGIT, SUBSAMPLE_SEED = 0.20, 12345
RESERVE_FROM = 0.8  # PaySim rows from this time quantile on are never used by a model here
BALANCES = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


# ------------------------------------------------------------------------------------------------ data as arrays
def _codes(names: pd.Series) -> np.ndarray:
    return pd.factorize(names.astype(str))[0].astype(np.int32)  # the grouping (and order) add_history() uses


def arrays_from_frame(df: pd.DataFrame) -> dict:
    """Every array the experiment needs, one entry per row, from a canonical PaySim-schema frame."""
    a = {"step": df["raw__step"].to_numpy().astype(np.int64), "amount": df["amount"].to_numpy(dtype=np.float64),
         "type": pd.Categorical(df["raw__type"], categories=pf.TYPES).codes.astype(np.int8),
         "orig": _codes(df["src_id"]), "dest": _codes(df["dst_id"]),
         "merchant": df["dst_id"].astype(str).str.startswith("M").to_numpy(dtype=bool),
         "label": df["label"].to_numpy().astype(np.int8)}
    for b in BALANCES:
        a[b] = df[f"raw__{b}"].to_numpy(dtype=np.float64)
    return a


def arrays_from_paysim_zip(path, reserve_from: float = RESERVE_FROM) -> tuple[dict, dict]:
    """The same arrays for the time-ordered prefix of the PaySim file before the `reserve_from` quantile of `step`,
    read in two passes of a few columns. Returns (arrays, holdout description)."""
    dt = loaders.PAYSIM_COLUMNS

    def read(cols):
        with zipfile.ZipFile(path) as zf, zf.open("paysim.csv") as f:
            return pd.read_csv(f, usecols=list(cols), dtype={c: dt[c] for c in cols}, engine="pyarrow")

    first = read(("step", "type", "amount", "nameOrig", "nameDest"))
    step = first["step"].to_numpy().astype(np.int64)
    if not (np.diff(step) >= 0).all():
        raise ValueError("PaySim file is not ordered by step")
    t = step * 3600.0
    n = int((t < np.quantile(t, reserve_from)).sum()) if reserve_from < 1 else len(t)
    head = first.iloc[:n]
    a = {"step": step[:n].copy(), "amount": head["amount"].to_numpy(dtype=np.float64).copy(),
         "type": pd.Categorical(head["type"], categories=pf.TYPES).codes.astype(np.int8),
         "orig": _codes(head["nameOrig"]), "dest": _codes(head["nameDest"]),
         "merchant": head["nameDest"].astype(str).str.startswith("M").to_numpy(dtype=bool)}
    total = len(step)
    from_step = int(step[n]) if n < total else None
    del first, head, step, t
    gc.collect()
    second = read((*BALANCES, "isFraud"))
    for b in BALANCES:
        a[b] = second[b].to_numpy(dtype=np.float64)[:n].copy()
    label = second["isFraud"].to_numpy().astype(np.int8)
    a["label"] = label[:n].copy()
    holdout = {"rule": f"rows at or after the {reserve_from} quantile of step (file order is time order)",
               "from_step": from_step, "rows": int(total - n), "frauds": int(label[n:].sum()), "used_rows": n,
               "total_rows": int(total)}
    del second, label
    gc.collect()
    return a, holdout


# ------------------------------------------------------------------------------------------------ fraud signature
def signature(a: dict) -> dict:
    y = a["label"].astype(bool)
    amt, step = a["amount"], a["step"]
    ob_o, nb_o, ob_d, nb_d = (a[b] for b in BALANCES)
    tc = np.isin(a["type"], TC_CODES)
    legit_tc = tc & ~y
    err_o, err_d = np.abs(nb_o + amt - ob_o), np.abs(ob_d + amt - nb_d)

    def share(mask, within):
        return float(mask[within].mean()) if within.any() else float("nan")

    fraud_dst = np.sort(np.bincount(a["dest"][y]))[::-1]
    fraud_dst = fraud_dst[fraud_dst > 0]
    origin_counts = np.bincount(a["orig"])
    per_step_f = np.bincount(step[y], minlength=step.max() + 1)[1:]
    per_step_all = np.bincount(step, minlength=step.max() + 1)[1:]
    mid = (step.min() + step.max()) / 2
    types = np.array(pf.TYPES)
    return {
        "rows": int(len(y)), "frauds": int(y.sum()), "fraud_rate": float(y.mean()),
        "fraud_rate_transfer_cashout": float(y[tc].mean()),
        "fraud_types": {str(types[k]): int(v) for k, v in enumerate(np.bincount(a["type"][y], minlength=5)) if v},
        "type_shares": {str(types[k]): float(v) for k, v in enumerate(np.bincount(a["type"], minlength=5) / len(y))},
        "fraud_amount_median": float(np.median(amt[y])), "legit_tc_amount_median": float(np.median(amt[legit_tc])),
        "fraud_amount_max": float(amt[y].max()), "fraud_amount_eq_10M": int((amt[y] == 1e7).sum()),
        "amount_eq_oldbalance": {"fraud": share(amt == ob_o, y), "legit_tc": share(amt == ob_o, legit_tc)},
        "origin_emptied": {"fraud": share((nb_o == 0) & (ob_o > 0), y),
                           "legit_tc": share((nb_o == 0) & (ob_o > 0), legit_tc)},
        "origin_balance_zero_before": {"fraud": share(ob_o == 0, y), "legit_tc": share(ob_o == 0, legit_tc)},
        "error_orig_zero": {"fraud": share(err_o < 0.01, y), "legit_tc": share(err_o < 0.01, legit_tc)},
        "error_dest_zero": {"fraud": share(err_d < 0.01, y), "legit_tc": share(err_d < 0.01, legit_tc)},
        "dest_balances_both_zero": {"fraud": share((ob_d == 0) & (nb_d == 0), y),
                                    "legit_tc": share((ob_d == 0) & (nb_d == 0), legit_tc)},
        "dest_balance_unchanged": {"fraud": share(ob_d == nb_d, y), "legit_tc": share(ob_d == nb_d, legit_tc)},
        "fraud_to_top60_destinations": float(fraud_dst[:60].sum() / max(y.sum(), 1)),
        "fraud_destinations_receiving_2plus_frauds": float((fraud_dst >= 2).mean()) if len(fraud_dst) else 0.0,
        "origins_seen_more_than_once": float((origin_counts[origin_counts > 0] > 1).mean()),
        "steps": int(len(np.unique(step))), "step_max": int(step.max()),
        "fraud_share_in_later_half_of_step_range": float((step[y] > mid).mean()),
        "rows_share_in_later_half_of_step_range": float((step > mid).mean()),
        "fraud_per_step_cv": float(per_step_f[per_step_all > 0].std() /
                                   max(per_step_f[per_step_all > 0].mean(), 1e-9)),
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
    """Seed-averaged PR-AUC(a) - PR-AUC(b) on the same rows, Poisson-bootstrap 95% interval over rows with the
    models (and so their seeds) fixed: seed-to-seed variance is not in the interval."""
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
def prepare(a: dict, subsample: bool) -> dict:
    """Temporal split of the TRANSFER / CASH_OUT rows; the compact inputs of the native features for the rows used."""
    tc = np.flatnonzero(np.isin(a["type"], TC_CODES))
    sub = pd.DataFrame({"row_id": tc, "event_time": a["step"][tc] * 3600.0, "label": a["label"][tc].astype(int)})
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
    keep = tc[used]
    c = {"keep": keep, "step": a["step"], "amount": a["amount"], "dest_codes": a["dest"], "orig_codes": a["orig"],
         "type_code": a["type"][keep], "dest_is_merchant": a["merchant"][keep].astype(np.float64),
         "label": a["label"][keep]}
    for b in BALANCES:
        c[b] = a[b][keep]
    return {"c": c, "pos": {p: np.searchsorted(used, idx) for p, idx in parts.items()}, "describe": desc,
            "rows_tc": int(len(tc)), "train_rows_used": int(len(parts["train"])),
            "train_frauds": int(y_sub[parts["train"]].sum()), "keep": keep}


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
    sa = arrays_from_frame(syn)
    res["signature"] = {"synthetic_paysim": signature(sa)}
    sp = prepare(sa, subsample=False)
    Xs = pf.native_from_compact(sp["c"])
    ref, _ = features.native(syn, registry.get("paysim"))  # self-check: the array path is the benchmark's features
    pd.testing.assert_frame_equal(Xs.reset_index(drop=True), ref.iloc[sp["keep"]].reset_index(drop=True))
    res["self_check"] = "synthetic_paysim: array-path features equal benchmark.features.native exactly"
    del syn, sa, ref
    gc.collect()

    spec = registry.get("paysim_mirror")
    loaders.verify("paysim_mirror")  # checksum against the committed lock before reading
    pa, holdout = arrays_from_paysim_zip(spec._file(spec.files[0]))
    res["reserved_holdout"] = holdout
    res["signature"]["paysim"] = signature(pa)
    print("signatures done", round(time.time() - t0), "s, peak RSS", round(rss_mb()), "MB", flush=True)
    pp = prepare(pa, subsample=True)
    del pa
    gc.collect()
    Xp = pf.native_from_compact(pp["c"])
    ys, yp = sp["c"]["label"].astype(int), pp["c"]["label"].astype(int)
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
            if fs == "native":
                for src, tgt in (("synthetic_paysim", "paysim"), ("paysim", "synthetic_paysim")):
                    m, own = models[src]
                    for mode, kw in (("zero-shot", {"threshold": own["_threshold"],
                                                    "calibrator": own["_calibrator"]}), ("target-adapted", {})):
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
    summary = table.groupby(["train", "eval", "features", "mode"])[keys].agg(["mean", "std"]).round(6).reset_index()
    res["summary"] = [{(k if isinstance(k, str) else "_".join(x for x in k if x)): v for k, v in r.items()}
                      for r in summary.to_dict(orient="records")]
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
