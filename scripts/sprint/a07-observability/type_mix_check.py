"""Does a null-calibrated chi-square on the transaction-type mix see what the PSI lines miss? (A07, OBS-04)

    $PY scripts/sprint/a07-observability/type_mix_check.py

Post-hoc, single-signal analysis of the saved window tables (no world is rescored). The battery's categorical signal
adds the type-mix chi-square to the chi-squares of three binary flags; one of them, destIsNew, drifts within a world
as account history accumulates, which widens the pooled signal's null distribution. This script calibrates each part
on its own, at a 1% per-window false-alarm rate on the calibration worlds' null windows (the battery's rule: the
ceil((M + 1) * 0.99)-th smallest value), and reports the false-alarm rate on the held-out null worlds and the share
of windows over the threshold per scenario. It is not part of the battery and carries no family-wise correction: read
it as "what one extra signal would see", chosen after the battery's results were known. Writes type_mix_check.json.
Data: synthetic PaySim-shaped only.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import obs  # noqa: E402

PARTS = {"type_mix_chi2": "type_chi2", "binary_flags_chi2": "binary_chi2", "pooled_categorical_chi2": "cat_chi2"}
ALPHA = 0.01


def threshold(values: np.ndarray, alpha: float = ALPHA) -> float:
    m = len(values)
    k = math.ceil((m + 1) * (1 - alpha))
    return float(np.sort(values)[k - 1]) if k <= m else float("inf")


def main():
    w = analyse.load_windows()
    even = w[w.kind == "even"]
    res = {"alpha_per_signal": ALPHA, "sizes": {}}
    for size in sorted(even["size"].unique()):
        e = even[even["size"] == size]
        cal = e[(e.role == "calib") & (e.scenario == "null")]
        held = e[e.role.isin(["verify", "scen"]) & (e.scenario == "null")]
        sc = e[(e.role == "scen") & (e.scenario != "null")]
        out = {}
        for name, col in PARTS.items():
            c = threshold(cal[col].to_numpy())
            out[name] = {
                "threshold": c, "calibration_windows": int(len(cal)),
                "null_median": float(cal[col].median()),
                "held_out_false_alarms": analyse.cluster_rate(held[col] > c, held.seed.to_numpy()),
                "power": {s: analyse.cluster_rate(g[col] > c, g.seed.to_numpy()) for s, g in sc.groupby("scenario")},
                "scenario_median": {s: float(g[col].median()) for s, g in sc.groupby("scenario")},
            }
        res["sizes"][int(size)] = out
        for name, v in out.items():
            top = {s: round(p["rate"], 2) for s, p in v["power"].items() if p["rate"] > 0.05}
            print(f"{size:6d} {name:24s} c {v['threshold']:9.1f} (null median {v['null_median']:.1f}) held-out FAR "
                  f"{v['held_out_false_alarms']['rate']:.3f} | over c: {top}")
    (obs.RESULTS / "type_mix_check.json").write_text(json.dumps(res, indent=1, default=float))


def record():
    """Record the saved result (run after committing this script; the record stores the commit)."""
    from fraud_detection import tracking

    d = json.loads((obs.RESULTS / "type_mix_check.json").read_text())
    metrics, ci = {}, {}
    for size, parts in d["sizes"].items():
        for name, v in parts.items():
            metrics[f"{name}@{size}|threshold"] = v["threshold"]
            metrics[f"{name}@{size}|held_out_false_alarm_rate"] = v["held_out_false_alarms"]["rate"]
            ci[f"{name}@{size}|held_out_false_alarm_rate"] = v["held_out_false_alarms"]["ci95"]
            for scen in ("legit_new_merchants", "legit_scale_x2", "adv_split"):
                metrics[f"{name}@{size}|{scen}"] = v["power"][scen]["rate"]
                ci[f"{name}@{size}|{scen}"] = v["power"][scen]["ci95"]
    print(tracking.record(
        "type_mix_chi2_single_signal", study="a07-observability", dataset="synthetic_paysim",
        data_paths=["data/processed/val.parquet"], split="saved window tables: calibration / held-out null / scenario",
        seeds=[], config={"alpha_per_signal": d["alpha_per_signal"], "parts": PARTS,
                          "status": "post hoc, one signal, no family-wise correction"},
        model=None, defense="label-free monitoring", metrics=metrics, ci=ci,
        artifacts=[obs.RESULTS / "type_mix_check.json"],
        notes="The type-mix chi-square calibrated on its own against the pooled categorical signal of the battery."))


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        main()
