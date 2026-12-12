"""What fairness.py and thresholds.py report on the shipped splits after the fixes (sprint a09-fairness).

Synthetic PaySim-shaped data only. Calls the library functions directly, so no tracked report is rewritten, and puts
the numbers next to the ones the committed reports quote (models/fairness.json and models/threshold_policy.json,
written by the code before the fixes). Also re-runs the three contract probes of probe_contracts.py as numbers.
Writes experiments/results/a09-fairness/shipped/fixed_module_outputs.json.

    $PY scripts/sprint/a09-fairness/shipped_fixed_outputs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config, fairness, thresholds
from fraud_detection.features import proba

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def old_threshold_for_fpr(p_legit: np.ndarray, target_fpr: float) -> float:
    """thresholds.threshold_for_fpr as it was before the fix (commit 31ce390), kept here to count its effect."""
    if len(p_legit) == 0 or target_fpr <= 0:
        return 1.0
    return float(np.quantile(p_legit, 1 - target_fpr, method="higher"))


def main():
    b = common.load_shipped()
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    edges = common.shipped_edges()
    p_val, p_te = proba(b, val), proba(b, test)
    thr = float(b["threshold"])
    out = {"threshold": thr, "segment_edges_train": edges}

    # ---- segment edges per split (AUD-37) and how many rows change band
    out["edges_by_split"] = {name: fairness.fit_edges(d) for name, d in (("val", val), ("test", test))}
    def band(e=None):
        return fairness.SEGMENTS["amount_band"](test, e).astype(str).to_numpy()

    own = band()
    out["test_rows_changing_amount_band"] = {
        "test_bins_vs_train_bins": int((own != band(edges)).sum()),
        "test_bins_vs_validation_bins": int((own != band(out["edges_by_split"]["val"])).sum())}
    own_o = fairness.SEGMENTS["origin_balance"](test).astype(str).to_numpy()
    out["test_rows_changing_origin_group"] = int(
        (own_o != fairness.SEGMENTS["origin_balance"](test, edges).astype(str).to_numpy()).sum())

    # ---- fairness.audit and calibration parity, before (committed json) and after
    pred = (p_te >= thr).astype(int)
    _, s_new = fairness.audit(test, pred, edges=edges)
    _, s_frame = fairness.audit(test, pred)
    old = json.loads((config.MODELS_DIR / "fairness.json").read_text())
    out["audit_summary"] = {"committed_report": old["summary"], "per_frame_bins_now": s_frame.to_dict(orient="records"),
                            "train_bins_now": s_new.to_dict(orient="records")}
    parity = fairness.calibration_parity(test, b["calibrator"].predict(p_te), edges=edges)
    out["parity_verdicts_now"] = parity["over_or_under"].value_counts().to_dict()
    out["parity_verdicts_committed"] = pd.DataFrame(old["parity"])["over_or_under"].value_counts().to_dict()
    out["parity_now"] = parity.to_dict(orient="records")

    # ---- thresholds: the off-by-one on the shipped validation split, and the policy table before / after
    y = val[config.TARGET].to_numpy()
    g = val["type"].astype(str).to_numpy()
    global_fpr = float(((p_val >= thr) & (y == 0)).sum() / (y == 0).sum())
    rows = []
    for k in sorted(pd.unique(g)):
        legit = p_val[(g == k) & (y == 0)]
        allowed = int(np.floor(global_fpr * len(legit) + 1e-9))
        t_old, t_new = old_threshold_for_fpr(legit, global_fpr), thresholds.threshold_for_fpr(legit, global_fpr)
        rows.append({"type": k, "legit_rows": int(len(legit)), "false_positives_allowed": allowed,
                     "flagged_at_old_cap": int((legit >= t_old).sum()),
                     "flagged_at_new_cap": int((legit >= t_new).sum()), "old_cap": t_old, "new_cap": t_new,
                     "flagged_at_global_threshold": int((legit >= thr).sum())})
    out["capped_fpr_on_validation"] = {"global_validation_fpr": global_fpr, "by_type": rows}
    committed = json.loads((config.MODELS_DIR / "threshold_policy.json").read_text())
    out["threshold_policy_committed_report"] = committed["results"]
    for seg in ("type", "amount_band"):
        pols = thresholds.policies(val, p_val, seg, edges=edges)
        res = thresholds.evaluate(test, p_te, seg, pols)
        out[f"threshold_policy_now[{seg}]"] = {
            "results": res.to_dict(orient="records"),
            "policies": {k: v for k, v in pols.items() if k in ("global", "capped_fpr", "per_segment_cost")}}
    common.write_json(common.RESULTS / "shipped" / "fixed_module_outputs.json", out)
    print(json.dumps({k: out[k] for k in ("test_rows_changing_amount_band", "parity_verdicts_now",
                                          "parity_verdicts_committed", "capped_fpr_on_validation")}, indent=1,
                     default=str))
    print(pd.DataFrame(out["threshold_policy_now[type]"]["results"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
