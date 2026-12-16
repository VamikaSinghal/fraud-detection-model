"""Checks on reports/drift.md that need no model (A07).

    $PY scripts/sprint/a07-observability/drift_checks.py

1. Which features the old `drift.psi` silently reported as 0.0 (binary and near-constant columns), and what the fixed
   function gives for them on the shipped temporal split (early 70% of steps vs last 15%).
2. Whether the report's largest "drift", hourOfDay (PSI 0.0148), is an artifact of the split: the step quantiles fall
   in the middle of a day, so the late period over-represents some hours. Recomputed with day-aligned boundaries.
Writes experiments/results/a07-observability/drift_checks.json. Data: synthetic PaySim-shaped only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

from fraud_detection import config, drift  # noqa: E402
from fraud_detection.features import engineer, to_matrix  # noqa: E402


def psi_before_fix(expected, actual, bins=10):
    """drift.psi as shipped before this sprint: 0.0 whenever the quantile edges collapse."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(expected, edges)[0] / len(expected), 1e-6, None)
    a = np.clip(np.histogram(actual, edges)[0] / len(actual), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    full = pd.concat([pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test")],
                     ignore_index=True)
    tr, _, te = drift.temporal_split(full)
    Xe, _ = to_matrix(engineer(tr))
    Xl, _ = to_matrix(engineer(te))
    cols = [c for c in Xe.columns if c not in drift.EXPECTED_SHIFT]
    rows = []
    for c in cols:
        a, b = Xe[c].astype(float).to_numpy(), Xl[c].astype(float).to_numpy()
        rows.append({"feature": c, "psi_before_fix": psi_before_fix(a, b), "psi_fixed": drift.psi(a, b),
                     "share_early": float(a.mean()) if set(np.unique(a)) <= {0.0, 1.0} else None,
                     "share_late": float(b.mean()) if set(np.unique(b)) <= {0.0, 1.0} else None})
    t = pd.DataFrame(rows).sort_values("psi_fixed", ascending=False)
    zeroed = t[(t.psi_before_fix == 0.0)]
    q70, q85 = full["step"].quantile([0.70, 0.85])
    # the same split with whole days only (step 0 does not exist, so day 0 is dropped too)
    d70, d85 = int(q70 // 24) * 24, int(np.ceil(q85 / 24)) * 24
    early_al, late_al = full[(full.step >= 24) & (full.step < d70)], full[full.step >= d85]
    h_shipped = drift.psi((tr.step % 24).to_numpy(float), (te.step % 24).to_numpy(float))
    h_aligned = drift.psi((early_al.step % 24).to_numpy(float), (late_al.step % 24).to_numpy(float))
    late_hours = (te.step % 24).value_counts(normalize=True).sort_index()
    out = {
        "split_steps": {"q70": float(q70), "q85": float(q85), "late_first_step": int(te.step.min()),
                        "late_first_day_rows": int((te.step // 24 == te.step.min() // 24).sum()),
                        "late_rows_per_full_day": float(te.groupby(te.step // 24).size().iloc[1:].mean())},
        "features_reported_as_zero_before_fix": zeroed[["feature", "psi_fixed", "share_early", "share_late"]]
        .to_dict(orient="records"),
        "largest_psi_after_fix": t.head(5)[["feature", "psi_fixed"]].to_dict(orient="records"),
        "hourOfDay_psi": {"shipped_quantile_split": h_shipped, "day_aligned_split": h_aligned,
                          "late_hour_share_min": float(late_hours.min()),
                          "late_hour_share_max": float(late_hours.max())},
        "any_feature_over_0.10_after_fix": bool((t.psi_fixed > 0.10).any()),
    }
    (obs.RESULTS / "drift_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
