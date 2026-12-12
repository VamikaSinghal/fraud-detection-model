"""CAL-B1 on the shipped artifacts: does scoring the stored (four-decimal) band instead of the unrounded one change
any published number, and how far apart are the two at other cost ratios?

For each FN:FP ratio the old behaviour is reproduced here (unrounded masks, rounded names) and compared with
`calibration.selective_table` after the fix, on the shipped validation and test splits with the served isotonic
calibrator and with a Platt calibrator (continuous probabilities, where rounding slivers are not empty by luck).

    $PY scripts/sprint/a19-calibration/check_fix_b1.py
Writes experiments/results/a19-calibration/check_fix_b1.json.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import calibration  # noqa: E402

RATIOS = (1, 2, 5, 10, 20, 50, 100, 1000)


def old_rows(y, p, t):
    """The table as it was computed before the fix: masks from unrounded bounds, bounds reported to 4 decimals."""
    los = [t] + [t * f for f in (0.75, 0.5, 0.25, 0.1, 0.02)]
    his = [t] + [min(1.0, t * f) for f in (2, 4, 8)] + [0.5, 0.7, 0.9]
    out = {}
    for lo in los:
        for hi in his:
            review = (p >= lo) & (p < hi)
            out.setdefault((round(lo, 4), round(hi, 4)), float(review.mean()))
    return out


def main():
    b = lib.bundle()
    tc = lib.train_counts()
    s_val, y_val, _ = lib.shipped_split("val", b)
    s_te, y_te, _ = lib.shipped_split("test", b)
    res = {}
    for name in ("isotonic", "platt"):
        c = lib.fit(name, s_val, y_val, tc)
        p_val, p_te = c.predict(s_val), c.predict(s_te)
        rows = []
        for r in RATIOS:
            t = 1.0 / (1.0 + r)
            new = calibration.selective_table(y_te, p_te, t, c_fn=float(r), c_fp=1.0)
            old = old_rows(y_te, p_te, t)
            deployed = {(row.lo, row.hi): float(np.mean(calibration.decide(p_te, t, (row.lo, row.hi)) == "review"))
                        for row in new.itertuples()}
            gap_old = max(abs(old[k] - deployed[k]) for k in deployed)
            gap_new = max(abs(row.review_rate - deployed[(row.lo, row.hi)]) for row in new.itertuples())
            worst = max(deployed, key=lambda k: abs(old[k] - deployed[k]))
            chosen = calibration.choose_band(calibration.selective_table(y_val, p_val, t, c_fn=float(r), c_fp=1.0),
                                             0.005)
            rows.append({"ratio": r, "threshold": t, "max_abs_review_rate_gap_before_fix": gap_old,
                         "max_abs_review_rate_gap_after_fix": gap_new, "worst_band": list(worst),
                         "table_said_before_fix": old[worst], "deployed_band_reviews": deployed[worst],
                         "band_chosen_on_validation_after_fix": [float(chosen.lo), float(chosen.hi)]})
            print(f"{name:9s} ratio {r:5d}: table vs deployed review-rate gap before fix {gap_old:.4%} "
                  f"(band {worst}: table {old[worst]:.4%}, deployed {deployed[worst]:.4%}); after fix {gap_new:.1e}; "
                  f"band chosen {rows[-1]['band_chosen_on_validation_after_fix']}")
        res[name] = rows
    print("wrote", lib.write_json("check_fix_b1.json", res))


if __name__ == "__main__":
    main()
