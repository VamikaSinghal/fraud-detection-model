"""Derived facts for the A07 document, from the saved world tables and analysis.json (no model needed).

    $PY scripts/sprint/a07-observability/facts.py

1. How pure the auto-block and alert decisions are on fresh null worlds (why their counts are fraud counts).
2. The analytic sample size for detecting an evasion by counting alerts, against the measured shift.
3. Single-signal power at a 1% per-signal false-alarm rate, for the scenarios that matter.
Writes experiments/results/a07-observability/facts.json. Data: synthetic PaySim-shaped only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

W = obs.RESULTS / "worlds"


def main():
    a = json.loads((obs.RESULTS / "analysis.json").read_text())
    fr = pd.concat([pd.read_parquet(f) for f in sorted(W.glob("frauds_scen_*.parquet"))], ignore_index=True)
    daily = pd.concat([pd.read_parquet(f) for f in sorted(W.glob("daily_scen_*.parquet"))], ignore_index=True)
    out = {}
    # 1. purity of decisions on the null versions of the scenario worlds (day 0 excluded)
    nf = fr[(fr.scenario == "null") & (fr.step >= 24)]
    nd = daily[(daily.scenario == "null") & (daily.day >= 1)]
    out["null_decisions"] = {
        "rows": int(nd.n.sum()), "frauds": int(nd.frauds.sum()),
        "alerts": int(nd.alerts.sum()), "alerts_on_frauds": int(nf.alert.sum()),
        "alert_precision": float(nf.alert.sum() / nd.alerts.sum()),
        "blocks": int(nd.block.sum()), "blocks_on_frauds": int(nf.block.sum()),
        "block_precision": float(nf.block.sum() / nd.block.sum()),
        "block_recall": float(nf.block.mean()), "review_share_of_frauds": float(nf.review.mean()),
        "reviews": int(nd.review.sum())}
    # per-scenario fraud-level decision shares
    out["fraud_decisions_by_scenario"] = {
        s: {"frauds": int(len(g)), "alert": float(g.alert.mean()), "block": float(g.block.mean()),
            "review": float(g.review.mean()), "ood": float(g.ood.mean())}
        for s, g in fr[fr.step >= 24].groupby("scenario")}
    # 2. analytic n* for the alert count: z = sqrt(n) * pi * dR / sqrt(a0); 80% power at the battery's c
    rb = a["reference_bias"]
    pi, a0, r0 = 0.0013, rb["fresh_alert_rate"], rb["fresh_recall"]
    prec = out["null_decisions"]["alert_precision"]
    rows = {}
    for s in ("adv_small_amounts", "adv_combined", "adv_split"):
        ra = out["fraud_decisions_by_scenario"][s]["alert"]
        dr = r0 - ra
        for size in ("10000", "45000"):
            c = a["sizes"][size]["battery"]["c"]
            n_star = (c + 0.8416) ** 2 * a0 / (pi * dr) ** 2
            pred_z = np.sqrt(int(size)) * pi * dr / np.sqrt(a0)
            rows[f"{s}@{size}"] = {"delta_recall": dr, "c": c, "n_star_rows_alert_count": float(n_star),
                                   "predicted_alert_z_linear": float(pred_z),
                                   "measured_alert_z_anscombe": a["sizes"][size]["power"][s]["mean_signed_z"][
                                       "alert_rate"]}
    out["alert_count_sample_size"] = {"pi": pi, "a0": a0, "recall0": r0, "alert_precision": prec, "rows": rows,
                                      "formula": "n* = (c + z_0.8)^2 * a0 / (pi * dR)^2 = (c + z_0.8)^2 * R0 / "
                                                 "(pi * precision * dR^2)"}
    # 3. single-signal power at 1% per signal
    keep = ["adv_small_amounts", "adv_combined", "adv_split", "adv_small_amounts_decoys", "fraud_volume_x2",
            "calendar_next_month", "legit_inflation_20", "legit_new_merchants"]
    out["single_signal_power"] = {
        size: {s: {k: round(v, 3) for k, v in a["sizes"][size]["power"][s]["single_signal_power_at_1pct"].items()}
               for s in keep} for size in ("10000", "45000")}
    (obs.RESULTS / "facts.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
