"""Score a CSV of raw PaySim-format transactions with the saved best model.

Usage: fraud-predict input.csv output.csv [--model models/best.joblib] [--threshold 0.5]
"""

import argparse

import joblib
import pandas as pd

from fraud_detection import config
from fraud_detection.features import matrix


def score_with_matrix(df: pd.DataFrame, bundle: dict,
                      threshold: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`score(df, bundle, threshold)` together with the feature matrix it was computed from.

    A caller that also needs the model's input (the API logs it and feeds it to the ensemble) used to call
    `features.matrix` a second time, which engineers the request again: 2.6 ms of a 21 ms single decision
    (docs/performance_audit.md, PERF-04). The matrix returned here is that same object's value, so nothing has to be
    recomputed.

    The new columns are computed as arrays and attached at the end. The frame is identical to the one the earlier
    column-by-column version built (values, dtypes, column order and index; tests/test_sprint_perf.py compares the
    two on the whole test split); what goes away is a boolean-mask `.loc` write and several Series round trips,
    about 0.5 ms a call."""
    thr = bundle.get("threshold", 0.5) if threshold is None else threshold
    X = matrix(bundle, df)
    raw = bundle["model"].predict_proba(X)[:, 1]
    new = {"fraud_probability": raw, "is_fraud_pred": (raw >= thr).astype(int)}
    if "calibrator" in bundle:
        from fraud_detection.calibration import decide

        new["calibrated_probability"] = bundle["calibrator"].predict(raw)
        new["decision"] = decide(new["calibrated_probability"], bundle["cost_threshold"], bundle["review_band"])
    is_ood = None
    if "ood" in bundle:
        from fraud_detection.ood import flag

        new["ood_score"], is_ood = flag(bundle, X)
        new["is_ood"] = is_ood
        if "decision" in new:  # novelty overrides either automatic decision
            new["decision"][is_ood] = "review"
    out = df.copy()
    for name, values in new.items():
        out[name] = values
    if is_ood is not None and "decision" not in new and "decision" in out:
        out.loc[is_ood, "decision"] = "review"  # a decision column the caller brought, as before
    return out, X


def score(df: pd.DataFrame, bundle: dict, threshold: float | None = None) -> pd.DataFrame:
    return score_with_matrix(df, bundle, threshold)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--threshold", type=float, default=None, help="override the tuned threshold")
    a = p.parse_args()
    from fraud_detection.schema import validate_or_raise

    bundle = joblib.load(a.model)
    df = pd.read_csv(a.input)
    validate_or_raise(df)
    out = score(df, bundle, a.threshold)
    out.to_csv(a.output, index=False)
    print(f"{bundle['name']} scored {len(out):,} rows -> {out['is_fraud_pred'].sum():,} flagged "
          f"(threshold {bundle.get('threshold', 0.5) if a.threshold is None else a.threshold:.4f})")
    if "decision" in out:
        print("decisions:", out["decision"].value_counts().to_dict())
    if "is_ood" in out:
        print(f"out-of-distribution (routed to review): {int(out['is_ood'].sum()):,}")


if __name__ == "__main__":
    main()
