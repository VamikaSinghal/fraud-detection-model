"""`predict.score` exactly as it was on the sprint branch before specialist A14 touched it (commit c94feb0).

Kept so that "before" in every comparison is the code that shipped, and so the rewritten `predict.score` can be
compared with it on the full test split."""

import pandas as pd

from fraud_detection.features import matrix


def legacy_score(df: pd.DataFrame, bundle: dict, threshold: float | None = None) -> pd.DataFrame:
    thr = bundle.get("threshold", 0.5) if threshold is None else threshold
    X = matrix(bundle, df)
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

        out["ood_score"], out["is_ood"] = flag(bundle, X)
        if "decision" in out:  # novelty overrides either automatic decision
            out.loc[out["is_ood"], "decision"] = "review"
    return out
