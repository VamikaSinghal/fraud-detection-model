"""Section 5.2's shipped-monitor columns at warn-or-worse and at alert level, and the battery's power counted by world.

    $PY scripts/sprint/a07-observability/pack.py --unpack --to <dir>     # or plain --unpack (then omit --worlds)
    $PY scripts/sprint/a07-observability/alert_level_check.py [--worlds <dir>]

Written for the corrections after independent verification (A07). Post hoc, from the saved window tables: no world
is rescored. Two questions:

- Table 5.2 counts a window as an alarm of the shipped monitor when its verdict is warn or worse. This script gives,
  for every scenario and window size, the share of windows at warn or worse and at alert level, for the monitor as
  found and with this sprint's two verdict fixes (analysis.json stores the alert-level rate of the as-found monitor
  only, and for the fixed monitor only on null windows).
- The battery's power with worlds as the unit: per scenario, the number of worlds in which every window alarmed, and
  a 95% Clopper-Pearson interval on that count. Windows of one world are correlated and the 45k windows overlap, so
  a world bootstrap over 6 worlds that all alarm in every window returns the degenerate interval [1, 1].

Per scenario it also stores the range of the hourOfDay PSI (the feature behind the daytime profile's warn verdicts).
The same world count is given for the battery's false alarms on the held-out null windows (where 0 of 522 at 10k
rows is another degenerate [0, 0]) and for the daily check of section 5.4 (analysis.json:trailing already holds
how many worlds alarmed; this adds the Clopper-Pearson interval).

Same window selection as analyse.py (day-0 windows excluded as burn-in). Writes alert_level_check.json.
Data: synthetic PaySim-shaped only.
"""

import argparse
import json
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import obs  # noqa: E402

OUT = obs.RESULTS / "alert_level_check.json"


def clopper_pearson(k: int, n: int, level: float = 0.95) -> list[float]:
    ci = stats.binomtest(k, n).proportion_ci(level, method="exact")
    return [float(ci.low), float(ci.high)]


def levels(d) -> dict:
    g = d.seed.to_numpy()
    return {
        "shipped_warn_or_alert": analyse.cluster_rate(d.shipped_level >= 1, g),
        "shipped_alert": analyse.cluster_rate(d.shipped_level == 2, g),
        "after_fixes_warn_or_alert": analyse.cluster_rate(d.shipped_level_after_fixes >= 1, g),
        "after_fixes_alert": analyse.cluster_rate(d.shipped_level_after_fixes == 2, g),
    }


def by_world(alarm, d) -> dict:
    share = d.assign(alarm=alarm).groupby("seed").alarm.mean()
    k_all, n = int((share == 1.0).sum()), int(len(share))
    k_any = int((share > 0).sum())
    return {"worlds": n, "worlds_every_window_alarmed": k_all, "worlds_any_window_alarmed": k_any,
            "every_window_clopper_pearson_95": clopper_pearson(k_all, n),
            "any_window_clopper_pearson_95": clopper_pearson(k_any, n),
            "alarm_share_per_world": {str(int(s)): float(v) for s, v in share.items()}}


def trailing_by_world(trailing: dict) -> dict:
    """Section 5.4's daily check (analysis.json:trailing) with worlds as the unit: per window size and scenario, the
    number of worlds whose daily check alarmed at least once, with a 95% Clopper-Pearson interval."""
    return {size: {name: {"worlds": v["worlds"], "worlds_alarmed": v["worlds_alarmed"],
                          "clopper_pearson_95": clopper_pearson(v["worlds_alarmed"], v["worlds"])}
                   for name, v in scenarios.items()}
            for size, scenarios in trailing.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", default=None, help="directory with the unpacked per-world tables (default: worlds/)")
    a = p.parse_args()
    if a.worlds:
        analyse.WORLDS = Path(a.worlds)
    w = analyse.load_windows()
    even = w[w.kind == "even"]
    res = {"note": "share of windows; warn_or_alert counts a warn as an alarm, alert counts alert-level verdicts only",
           "sizes": {}}
    for size in sorted(even["size"].unique()):
        e = even[even["size"] == size]
        cal = e[(e.role == "calib") & (e.scenario == "null")]
        held = e[e.role.isin(["verify", "scen"]) & (e.scenario == "null")]
        sc = e[(e.role == "scen") & (e.scenario != "null")]
        bat = analyse.Battery(cal)
        out = {"null_held_out": levels(held) | {"battery_by_world": by_world(bat.alarm(held), held)}}
        for name, d in sc.groupby("scenario"):
            out[name] = levels(d) | {"battery_by_world": by_world(bat.alarm(d), d),
                                     "psi_hourOfDay_min_median_max": [float(d.psi_hourOfDay.min()),
                                                                      float(d.psi_hourOfDay.median()),
                                                                      float(d.psi_hourOfDay.max())]}
        res["sizes"][int(size)] = out
        for name, v in out.items():
            bw = v.get("battery_by_world")
            extra = (f" | battery: every window in {bw['worlds_every_window_alarmed']} of {bw['worlds']} worlds "
                     f"{[round(x, 2) for x in bw['every_window_clopper_pearson_95']]}") if bw else ""
            print(f"{size:6d} {name:26s} shipped warn+ {v['shipped_warn_or_alert']['rate']:.3f} alert "
                  f"{v['shipped_alert']['rate']:.3f} | fixed warn+ {v['after_fixes_warn_or_alert']['rate']:.3f} "
                  f"alert {v['after_fixes_alert']['rate']:.3f}{extra}")
    res["trailing_daily_check_by_world"] = trailing_by_world(
        json.loads((obs.RESULTS / "analysis.json").read_text())["trailing"])
    for size, scenarios in res["trailing_daily_check_by_world"].items():
        for name, v in scenarios.items():
            print(f"daily check, trailing {size:>6s} {name:18s}: {v['worlds_alarmed']} of {v['worlds']} worlds "
                  f"alarmed {[round(x, 3) for x in v['clopper_pearson_95']]}")
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
