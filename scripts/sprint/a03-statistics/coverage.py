"""Coverage of the project's 95% intervals, checked against the truth on fresh data (sprint a03-statistics).

The shipped model (models/best.joblib) and its threshold are held fixed. Fresh 300k-row files from the project's own
generator, processed as the pipeline processes its data (fresh.py), are scored; every row feeds a "truth" summary of
the model's population metrics (exact, from per-score counts), and each file is cut into six disjoint 45,000-row test
sets with 58 frauds, the composition of the shipped test split. On each test set the intervals are computed:

- project: confidence.bootstrap's procedure reproduced draw for draw (row bootstrap, B=300, seed 42, the attacked-fraud
  draws interleaved as in `fraud-confidence`), 95% percentile;
- row2000: the same with B=2000 (separates the effect of B from that of the method);
- strat2000: label-stratified bootstrap (58 frauds in every resample), B=2000, percentile;
- bca: BCa on the stratified replicates with an exact jackknife;
- wilson, clopper_pearson: binomial intervals for recall (k of 58 at the fixed threshold).

    $PY scripts/sprint/a03-statistics/coverage.py run --start 1001 --stop 1021     # one batch of 20 files
    $PY scripts/sprint/a03-statistics/coverage.py analyse                          # merge batches, write summary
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh  # noqa: E402

from fraud_detection import config, stats  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402

OUT = fresh.RESULTS / "coverage"
METRICS = ("pr_auc", "recall", "precision")
B_PROJECT, B_BIG = 300, 2000


def project_intervals(cb: stats.CellBootstrap, n_attacked: int = 58) -> dict:
    """confidence.bootstrap + summarise, draw for draw: rng.integers(0, n, n) per resample, then the attacked-fraud
    resample that `fraud-confidence` interleaves, all from default_rng(config.SEED); percentile 2.5 / 97.5."""
    rng = np.random.default_rng(config.SEED)
    vals = {m: [] for m in METRICS}
    for _ in range(B_PROJECT):
        w = np.bincount(rng.integers(0, cb.n, cb.n), minlength=cb.n).astype(float)
        rng.integers(0, n_attacked, n_attacked)
        m = cb.metrics(*cb.aggregate(w))[0]
        for k in METRICS:
            vals[k].append(m[k][0])
    return {k: stats.percentile_interval(v) for k, v in vals.items()}


def chunk_record(y: np.ndarray, p: np.ndarray, thr: float, rng: np.random.Generator) -> dict:
    cb = stats.CellBootstrap(y, [p], [thr])
    point = {k: float(v[0]) for k, v in cb.metrics(*cb.base())[0].items()}
    rec = {"n": int(len(y)), "n_frauds": int(y.sum()), **{f"{k}_point": v for k, v in point.items()}}
    ivals = {"project": project_intervals(cb)}
    row = cb.metrics(*cb.sample(rng, B_BIG))[0]
    strat = cb.metrics(*cb.sample(rng, B_BIG, stratified=True))[0]
    ivals["row2000"] = {k: stats.percentile_interval(row[k]) for k in METRICS}
    ivals["strat2000"] = {k: stats.percentile_interval(strat[k]) for k in METRICS}
    pj, nj, mult = cb.jackknife()
    jack = cb.metrics(pj, nj)[0]
    ivals["bca"] = {k: stats.bca_interval(point[k], strat[k], jack[k], jack_counts=mult) for k in METRICS}
    k_caught = int(round(point["recall"] * y.sum()))
    ivals["wilson"] = {"recall": stats.wilson_interval(k_caught, int(y.sum()))}
    ivals["clopper_pearson"] = {"recall": stats.clopper_pearson_interval(k_caught, int(y.sum()))}
    for method, d in ivals.items():
        for metric, (lo, hi) in d.items():
            rec[f"{method}.{metric}.lo"], rec[f"{method}.{metric}.hi"] = lo, hi
    for k in METRICS:
        rec[f"row_sd.{k}"] = float(np.nanstd(row[k], ddof=1))
        rec[f"strat_sd.{k}"] = float(np.nanstd(strat[k], ddof=1))
    return rec


def run(start: int, stop: int):
    OUT.mkdir(parents=True, exist_ok=True)
    fresh.CACHE.mkdir(exist_ok=True)
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    thr = float(bundle["threshold"])
    rng = np.random.default_rng(start)
    rows, truth = [], None
    t0 = time.time()
    for seed in range(start, stop):
        df = fresh.processed(seed)
        y = df[config.TARGET].to_numpy()
        p = bundle["model"].predict_proba(matrix(bundle, df))[:, 1]
        counts = stats.score_counts(y, p)
        truth = counts if truth is None else stats.merge_score_counts(truth, counts)
        for c, idx in enumerate(fresh.chunks(df, seed)):
            rows.append({"dataset_seed": seed, "chunk": c, **chunk_record(y[idx], p[idx], thr, rng)})
        print(f"seed {seed}: {len(rows)} test sets, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"chunks_{start}_{stop}.csv", index=False)
    np.savez_compressed(fresh.CACHE / f"truth_{start}_{stop}.npz", scores=truth[0], pos=truth[1], neg=truth[2])


def truth_metrics(scores, pos, neg, thr) -> dict:
    flagged = scores >= thr
    tp, fp = pos[flagged].sum(), neg[flagged].sum()
    rows = float(pos.sum() + neg.sum())
    return {"pr_auc": stats.average_precision_from_counts(scores, pos, neg), "recall": float(tp / pos.sum()),
            "precision": float(tp / (tp + fp)), "fpr": float(fp / neg.sum()),
            "rows": rows, "frauds": float(pos.sum()), "prevalence": float(pos.sum() / rows)}


def truth_se(scores, pos, neg, thr, rng, n_boot=200) -> dict:
    """Bootstrap SE of the truth itself (multinomial over the distinct-score cells, positives and negatives)."""
    vals = {"pr_auc": [], "recall": []}
    n_p, n_n = int(pos.sum()), int(neg.sum())
    for _ in range(n_boot):
        bp = rng.multinomial(n_p, pos / n_p).astype(float)
        bn = rng.multinomial(n_n, neg / n_n).astype(float)
        m = truth_metrics(scores, bp, bn, thr)
        vals["pr_auc"].append(m["pr_auc"])
        vals["recall"].append(m["recall"])
    return {k: float(np.std(v, ddof=1)) for k, v in vals.items()}


def analyse():
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    thr = float(bundle["threshold"])
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("chunks_*.csv"))], ignore_index=True)
    truth = None
    for f in sorted(fresh.CACHE.glob("truth_*.npz")):
        z = np.load(f)
        t = (z["scores"], z["pos"], z["neg"])
        truth = t if truth is None else stats.merge_score_counts(truth, t)
    tm = truth_metrics(*truth, thr)
    tse = truth_se(*truth, thr, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    seeds = df.dataset_seed.unique()
    summary = {"truth": tm, "truth_se": tse, "test_sets": int(len(df)), "files": int(len(seeds)),
               "threshold": thr, "coverage": {}, "estimator": {}}
    for metric in METRICS:
        truth_v = tm[metric]
        pts = df[f"{metric}_point"]
        summary["estimator"][metric] = {
            "mean": float(pts.mean()), "bias": float(pts.mean() - truth_v),
            "bias_se": float(pts.std(ddof=1) / np.sqrt(len(pts))), "sd_across_test_sets": float(pts.std(ddof=1)),
            "mean_row_bootstrap_sd": float(df[f"row_sd.{metric}"].mean()),
            "mean_strat_bootstrap_sd": float(df[f"strat_sd.{metric}"].mean()),
            "rmse": float(np.sqrt(((pts - truth_v) ** 2).mean()))}
        for method in ("project", "row2000", "strat2000", "bca", "wilson", "clopper_pearson"):
            lo_c, hi_c = f"{method}.{metric}.lo", f"{method}.{metric}.hi"
            if lo_c not in df:
                continue
            lo, hi = df[lo_c], df[hi_c]
            hit = (lo <= truth_v) & (truth_v <= hi)
            k = int(hit.sum())
            per_file = hit.groupby(df.dataset_seed).mean()
            clus = [per_file.sample(len(per_file), replace=True, random_state=int(rng.integers(1 << 31))).mean()
                    for _ in range(1000)]
            summary["coverage"][f"{metric}/{method}"] = {
                "coverage": k / len(df), "wilson95": stats.wilson_interval(k, len(df)),
                "cluster_bootstrap95": [float(np.percentile(clus, 2.5)), float(np.percentile(clus, 97.5))],
                "miss_truth_below_interval": float((truth_v < lo).mean()),
                "miss_truth_above_interval": float((truth_v > hi).mean()),
                "mean_width": float((hi - lo).mean())}
    shipped = json.loads((config.MODELS_DIR / "confidence.json").read_text())
    s = {r["metric"]: r for r in shipped["summary"]}
    summary["shipped_test_split"] = {m: {"point": s[m]["point"], "ci": [s[m]["ci_lo"], s[m]["ci_hi"]],
                                         "covers_truth": s[m]["ci_lo"] <= tm[m] <= s[m]["ci_hi"],
                                         "point_minus_truth": s[m]["point"] - tm[m]} for m in METRICS}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start", type=int, required=True)
    r.add_argument("--stop", type=int, required=True)
    sub.add_parser("analyse")
    a = ap.parse_args()
    run(a.start, a.stop) if a.cmd == "run" else analyse()
