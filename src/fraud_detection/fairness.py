"""Segment audit: does the model's error burden fall evenly across groups of transactions?

PaySim has no demographic attributes, so this is not a protected-class audit and does not claim to be.
It is the operational form of the same question: which customers bear the false positives? A model whose
false-positive rate is five times higher for small CASH_OUTs than for large TRANSFERs is freezing the
money of a specific group of people, and that should be visible before deployment. Groups are defined by
transaction type, amount band, origin balance (empty accounts behave like new customers), destination
kind, and time of day. Disparity is reported as the ratio of the worst group's false-positive rate to the overall rate,
with 1.25 as the flag line (the operational analogue of the four-fifths rule).
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.features import engineer, to_matrix

FAIRNESS_PATH = config.ROOT / "reports" / "fairness.md"
DISPARITY_FLAG = 1.25
MIN_GROUP = 200


def _amount_band(df):
    return pd.qcut(df["amount"], 5, labels=["q1 smallest", "q2", "q3", "q4", "q5 largest"], duplicates="drop")


def _origin_balance(df):
    med = df.loc[df["oldbalanceOrg"] > 0, "oldbalanceOrg"].median()
    return pd.Series(np.where(df["oldbalanceOrg"] == 0, "empty", np.where(df["oldbalanceOrg"] < med, "low", "high")),
                     index=df.index)


def _hour_band(df):
    h = df["step"] % 24
    return pd.cut(h, bins=[-1, 5, 11, 17, 23], labels=["night 0-5", "morning 6-11", "afternoon 12-17", "evening 18-23"])


SEGMENTS = {
    "type": lambda df: df["type"].astype(str),
    "amount_band": _amount_band,
    "origin_balance": _origin_balance,
    "destination": lambda df: pd.Series(
        np.where(df["nameDest"].astype(str).str.startswith("M"), "merchant", "customer"), index=df.index),
    "hour_band": _hour_band,
}


def group_rates(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "n": int(len(y)), "fraud_rate": float(y.mean()), "alert_rate": float(pred.mean()),
        "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "fp": fp, "fn": fn,
    }


def audit(df: pd.DataFrame, pred: np.ndarray, min_group: int = MIN_GROUP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-group rates for every segment, and a disparity summary (worst-group FPR / overall FPR)."""
    y = df[config.TARGET].to_numpy()
    overall_fpr = group_rates(y, pred)["fpr"]
    rows, summary = [], []
    for seg, fn in SEGMENTS.items():
        groups = fn(df)
        for g in pd.unique(groups.dropna()):
            m = (groups == g).to_numpy()
            rows.append({"segment": seg, "group": str(g), **group_rates(y[m], pred[m])})
        part = pd.DataFrame([r for r in rows if r["segment"] == seg])
        big = part[part.n >= min_group]
        if len(big) >= 2 and overall_fpr > 0:
            ratio = big.fpr.max() / overall_fpr
            summary.append({"segment": seg, "fpr_worst_group": big.loc[big.fpr.idxmax(), "group"],
                            "fpr_worst": float(big.fpr.max()), "fpr_overall": float(overall_fpr),
                            "disparity_ratio": float(ratio), "flag": bool(ratio > DISPARITY_FLAG)})
    return pd.DataFrame(rows), pd.DataFrame(summary)


def calibration_parity(df: pd.DataFrame, p: np.ndarray, min_group: int = MIN_GROUP, n_bins: int = 10) -> pd.DataFrame:
    """Is the probability equally honest for every group? ECE and mean predicted vs observed fraud rate per group.
    A score that is calibrated overall can still overstate risk for one segment and understate it for another, and
    a single threshold then treats those segments differently however the error rates look."""
    from fraud_detection.calibration import expected_calibration_error

    y = df[config.TARGET].to_numpy()
    rows = []
    for seg, fn in SEGMENTS.items():
        groups = fn(df)
        for g in pd.unique(groups.dropna()):
            m = (groups == g).to_numpy()
            if m.sum() < min_group:
                continue
            rows.append({"segment": seg, "group": str(g), "n": int(m.sum()),
                         "mean_predicted": float(p[m].mean()), "observed": float(y[m].mean()),
                         "ece": expected_calibration_error(y[m], p[m], n_bins)})
    out = pd.DataFrame(rows)
    if len(out):
        out["over_or_under"] = np.where(out.mean_predicted > out.observed * 1.5, "overstates",
                                        np.where(out.mean_predicted < out.observed / 1.5, "understates", "about right"))
    return out


def plot(table: pd.DataFrame, path):
    segs = list(SEGMENTS)
    fig, axes = plt.subplots(1, len(segs), figsize=(3.3 * len(segs), 4), sharey=True)
    for ax, seg in zip(axes, segs, strict=True):
        part = table[table.segment == seg]
        colors = ["salmon" if n < MIN_GROUP else "steelblue" for n in part.n]
        ax.bar(part.group, part.fpr * 100, color=colors)
        ax.set(title=seg, xlabel="")
        ax.tick_params(axis="x", rotation=60, labelsize=8)
    axes[0].set(ylabel="false-positive rate (%)")
    fig.suptitle("False-positive rate by segment (red = group too small to judge)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(table, summary, threshold, parity=None, path=None):
    path = path or FAIRNESS_PATH
    flagged = summary[summary.flag] if len(summary) else summary
    lines = ["# Segment audit", "", f"_Data: {config.data_source()}._", "",
             "PaySim carries no demographic attributes, so this is an operational audit of who bears the model's "
             "errors, not a protected-class fairness audit. Rates are on the test split at the tuned threshold "
             f"({threshold:.4f}). Groups under {MIN_GROUP} rows are shown but not used for disparity.", "",
             "## Disparity summary (worst group's false-positive rate / overall false-positive rate)", ""]
    if len(summary):
        lines += ["| Segment | Worst group | FPR worst | FPR overall | Ratio | Flag (>1.25) |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {r.segment} | {r.fpr_worst_group} | {r.fpr_worst:.4%} | {r.fpr_overall:.4%} | "
                  f"{r.disparity_ratio:.2f} | {'yes' if r.flag else 'no'} |" for r in summary.itertuples()]
        lines += ["", (f"{len(flagged)} segment(s) flagged: " + ", ".join(flagged.segment)
                       if len(flagged) else "No segment crosses the disparity line.") + "", ""]
    for seg in SEGMENTS:
        part = table[table.segment == seg]
        lines += [f"## {seg}", "", "| Group | n | Fraud rate | Alert rate | FPR | FNR | Precision | Recall |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r.group} | {r.n:,} | {r.fraud_rate:.3%} | {r.alert_rate:.3%} | {r.fpr:.4%} | {r.fnr:.2%} | "
                  f"{r.precision:.3f} | {r.recall:.3f} |" for r in part.itertuples()]
        lines.append("")
    if parity is not None and len(parity):
        lines += ["## Calibration parity (is the probability equally honest for every group?)", "",
                  "Expected calibration error and mean predicted vs observed fraud rate per group, on the calibrated "
                  "probability where a calibrator exists. A group whose risk is overstated gets more false alarms than "
                  "its error rates alone explain; one whose risk is understated gets missed frauds.", "",
                  "| Segment | Group | n | Mean predicted | Observed | ECE | Verdict |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.segment} | {r.group} | {r.n:,} | {r.mean_predicted:.4%} | {r.observed:.4%} | {r.ece:.4f} | "
                  f"{r.over_or_under} |" for r in parity.itertuples()]
        worst = parity.loc[parity.ece.idxmax()]
        off = parity[parity.over_or_under != "about right"]
        lines += ["", f"Worst-calibrated group: {worst.segment} = {worst.group} (ECE {worst.ece:.4f}). "
                  + (f"{len(off)} group(s) have their risk over- or understated by more than 1.5x: "
                     + ", ".join(f"{r.segment} = {r.group} ({r.over_or_under})" for r in off.itertuples()) + "."
                     if len(off) else "Every group's mean predicted rate is within 1.5x of its observed rate."), ""]
    lines += ["Figure: `reports/figures/fairness.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    a = p.parse_args()
    bundle = joblib.load(a.model)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    X, _ = to_matrix(engineer(test))
    proba = bundle["model"].predict_proba(X.reindex(columns=bundle["columns"], fill_value=0))[:, 1]
    thr = bundle.get("threshold", 0.5)
    table, summary = audit(test, (proba >= thr).astype(int))
    print(summary.to_string(index=False) if len(summary) else "no segment had two groups large enough to compare")
    p_cal = bundle["calibrator"].predict(proba) if "calibrator" in bundle else proba
    parity = calibration_parity(test, p_cal)
    if len(parity):
        print(parity.sort_values("ece", ascending=False).head(5).to_string(index=False))
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(table, config.FIGURES_DIR / "fairness.png")
    write_report(table, summary, thr, parity)
    (config.MODELS_DIR / "fairness.json").write_text(json.dumps(
        {"threshold": thr, "summary": summary.to_dict(orient="records"), "groups": table.to_dict(orient="records"),
         "calibrated": "calibrator" in bundle, "parity": parity.to_dict(orient="records")}, indent=2))
    print(f"wrote {FAIRNESS_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
