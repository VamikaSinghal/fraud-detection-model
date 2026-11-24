"""Score a CSV of raw PaySim-format transactions with the saved best model.

Usage: fraud-predict input.csv output.csv [--model models/best.joblib] [--threshold 0.5]
"""

import argparse

import joblib
import pandas as pd

from fraud_detection import config
from fraud_detection.features import engineer, to_matrix


def score(df: pd.DataFrame, bundle: dict, threshold: float | None = None) -> pd.DataFrame:
    thr = bundle.get("threshold", 0.5) if threshold is None else threshold
    X, _ = to_matrix(engineer(df.drop(columns=config.LEAKAGE_COLS, errors="ignore")))
    X = X.reindex(columns=bundle["columns"], fill_value=0)
    out = df.copy()
    out["fraud_probability"] = bundle["model"].predict_proba(X)[:, 1]
    out["is_fraud_pred"] = (out["fraud_probability"] >= thr).astype(int)
    if "calibrator" in bundle:
        from fraud_detection.calibration import decide

        out["calibrated_probability"] = bundle["calibrator"].predict(out["fraud_probability"].to_numpy())
        out["decision"] = decide(out["calibrated_probability"].to_numpy(), bundle["cost_threshold"],
                                 bundle["review_band"])
    if "ood" in bundle:
        from fraud_detection.ood import flag

        out["ood_score"], out["is_ood"] = flag(bundle, X.astype(float))
        if "decision" in out:  # novelty overrides either automatic decision
            out.loc[out["is_ood"], "decision"] = "review"
    return out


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
