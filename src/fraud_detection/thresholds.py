"""Threshold policies as a fairness lever.

The segment audit shows false positives concentrating in some groups. One global threshold cannot fix that;
a threshold per segment can. We compare three policies, each chosen on validation and scored on test:

- global: one cost-tuned threshold (the default pipeline).
- capped FPR: each segment's threshold raised (never lowered) until its validation false-positive rate is at
  most the global model's overall FPR. No group bears more than its share of false alarms.
- per-segment cost: each segment's threshold tuned to minimise cost within that segment.

Every policy is reported with its cost, recall, and worst-group disparity so the trade is explicit. This is
a policy artifact: it is not wired into `predict.py`, because choosing it is a business decision.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.evaluate import tune_threshold
from fraud_detection.fairness import SEGMENTS, audit, fit_edges
from fraud_detection.features import proba

THRESHOLDS_PATH = config.ROOT / "reports" / "threshold_policy.md"


def _scores(bundle, df):
    return proba(bundle, df)


def threshold_for_fpr(p_legit: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold t such that the share of these legit scores with p >= t is <= target.

    At most k = floor(target * n) legit rows may be flagged, so t must lie just above the (k+1)-th largest score.
    (`np.quantile(p, 1 - target, method="higher")`, used before, flagged 1 + floor(target * (n - 1)) rows, one more
    than allowed for almost every n: 11 of 101 at a 10% target, and 3 of 3,654 validation TRANSFERs where 2 were
    allowed.) With no legit scores every threshold meets the target, so the smallest one, 0.0, is returned (it used to
    be 1.0, which made a capped group that had no legit validation rows unflaggable)."""
    p_legit = np.asarray(p_legit, dtype=float)
    if len(p_legit) == 0:
        return 0.0
    k = int(np.floor(max(target_fpr, 0.0) * len(p_legit) + 1e-9))  # false positives allowed
    if k >= len(p_legit):
        return float(p_legit.min())
    kth = np.sort(p_legit)[::-1][k]  # the largest score that must not be flagged
    return float(np.nextafter(kth, np.inf))


def policies(val: pd.DataFrame, p_val: np.ndarray, segment: str, edges: dict | None = None) -> dict:
    """Thresholds of each policy, chosen on validation. The segment's cut points (`edges`, from `fairness.fit_edges`;
    by default fitted on `val` itself) are returned under "_edges" so `evaluate` groups test rows by the same bins
    the thresholds were chosen on (audit AUD-37)."""
    edges = fit_edges(val) if edges is None else edges
    y = val[config.TARGET].to_numpy()
    groups = SEGMENTS[segment](val, edges).astype(str).to_numpy()
    global_thr, _ = tune_threshold(y, p_val)
    global_fpr = float(((p_val >= global_thr) & (y == 0)).mean() / max((y == 0).mean(), 1e-9))
    cap, cost = {}, {}
    for g in np.unique(groups):
        m = groups == g
        cap[g] = max(global_thr, threshold_for_fpr(p_val[m & (y == 0)], global_fpr))
        cost[g] = tune_threshold(y[m], p_val[m])[0] if (y[m] == 1).sum() >= 5 else global_thr
    return {"global": {"__all__": global_thr}, "capped_fpr": cap, "per_segment_cost": cost,
            "_global_fpr": global_fpr, "_edges": edges}


def apply(policy: dict, groups: np.ndarray, p: np.ndarray, default: float | None = None) -> np.ndarray:
    """Flags under a policy. A group the policy has no threshold for gets `default` (the global threshold); without a
    default it is an error. It used to get 1.0, so transactions of a group absent from validation were never flagged
    whatever their score."""
    if "__all__" in policy:
        return (p >= policy["__all__"]).astype(int)
    groups = np.asarray(groups)
    unseen = sorted({str(g) for g in pd.unique(groups)} - set(policy))
    if unseen and default is None:
        raise ValueError(f"policy has no threshold for group(s) {unseen} and no default was given")
    thr = np.array([policy.get(g, default) for g in groups], dtype=float)
    return (p >= thr).astype(int)


def evaluate(test: pd.DataFrame, p_te: np.ndarray, segment: str, pols: dict) -> pd.DataFrame:
    y = test[config.TARGET].to_numpy()
    edges = pols.get("_edges")
    groups = SEGMENTS[segment](test, edges).astype(str).to_numpy()
    default = pols["global"]["__all__"]
    rows = []
    for name in ("global", "capped_fpr", "per_segment_cost"):
        pred = apply(pols[name], groups, p_te, default=default)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        _, summary = audit(test, pred, edges=edges)
        # a policy that flags no legitimate row leaves the audit without a disparity summary (it has no columns)
        seg = summary[summary.segment == segment] if len(summary) else summary
        rows.append({"policy": name, "test_cost": config.COST_FALSE_NEGATIVE * fn + config.COST_FALSE_POSITIVE * fp,
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "fp": fp, "fn": fn,
                     "disparity_ratio": float(seg.disparity_ratio.iloc[0]) if len(seg) else float("nan"),
                     "worst_group": str(seg.fpr_worst_group.iloc[0]) if len(seg) else ""})
    return pd.DataFrame(rows)


def write_report(res: pd.DataFrame, pols: dict, segment: str, path=None):
    path = path or THRESHOLDS_PATH
    lines = ["# Threshold policy as a fairness lever", "", f"_Data: {config.data_source()}._", "",
             f"Segment: `{segment}`. Thresholds chosen on validation, scored on test. Disparity is the worst "
             "group's false-positive rate over the overall rate (flag line 1.25).", "",
             "| Policy | Test cost | Precision | Recall | FP | FN | Disparity | Worst group |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.policy} | {r.test_cost:.0f} | {r.precision:.3f} | {r.recall:.3f} | {r.fp} | {r.fn} | "
              f"{r.disparity_ratio:.2f} | {r.worst_group} |" for r in res.itertuples()]
    g, e = res.set_index("policy").loc["global"], res.set_index("policy").loc["capped_fpr"]
    lines += ["", f"Capping each segment's FPR moves disparity from {g.disparity_ratio:.2f} to {e.disparity_ratio:.2f} "
              f"and cost from {g.test_cost:.0f} to {e.test_cost:.0f} (recall {g.recall:.3f} -> {e.recall:.3f}). "
              "Whether that trade is worth it is a policy decision, which is why this is a report, not a default.", "",
              "## Thresholds", "", "| Group | Capped FPR | Per-segment cost |", "|---|---|---|"]
    lines += [f"| {g_} | {pols['capped_fpr'][g_]:.4f} | {pols['per_segment_cost'][g_]:.4f} |"
              for g_ in sorted(pols["capped_fpr"])]
    lines += ["", f"Global threshold {pols['global']['__all__']:.4f} (validation FPR {pols['_global_fpr']:.4%}).", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--segment", default="type", choices=list(SEGMENTS))
    a = p.parse_args()
    bundle = joblib.load(a.model)
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    edges = fit_edges(pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["amount", "oldbalanceOrg"]))
    pols = policies(val, _scores(bundle, val), a.segment, edges=edges)
    res = evaluate(test, _scores(bundle, test), a.segment, pols)
    print(res.round(4).to_string(index=False))
    write_report(res, pols, a.segment)
    (config.MODELS_DIR / "threshold_policy.json").write_text(json.dumps(
        {"segment": a.segment, "policies": {k: v for k, v in pols.items() if not k.startswith("_")},
         "segment_edges": {"fitted_on": "train", **edges}, "results": res.to_dict(orient="records")}, indent=2))
    print(f"wrote {THRESHOLDS_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
