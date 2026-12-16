"""What does the monitor see through the nine inputs its reference used to drop? (A07, OBS-04)

    $PY scripts/sprint/a07-observability/coverage_check.py

`monitor.build_reference` used to leave out every input whose decile edges collapse: the five transaction-type
one-hots, origEmptiedOut, destIsMerchant, destIsNew and orig_prior_txns_24h (also pinned as a bug by two other sprint
studies: tests/test_sprint_data_realism.py, tests/test_sprint_redteam.py). It now bins them with `drift.psi_edges`.
The study's worlds were scored before that fix, so this script measures the added inputs on their own: the PSI of
every study window against the validation split, for each of the nine, on

- the 18 held-out null worlds (7001-7012 and the null versions of 6001-6006): do the 0.10 / 0.25 lines fire with no
  change (would the fix add false alarms)?
- every scenario on the six scenario worlds, rebuilt exactly as run_worlds.py builds them (same generators, same
  random streams): does any added input cross a line (would the fix change a verdict, or make a drift visible)?

No model is involved: these inputs are functions of the raw transactions and their account history. Windows are the
study's (same sizes and starts). Windows that overlap day 0 are reported separately, as in analyse.py: a simulated
world starts with no history, so every destination is new there. Writes coverage_check.json. Data: synthetic
PaySim-shaped only.
"""

import json
import resource
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

from fraud_detection import config, drift, monitor  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402

NULL_SEEDS = tuple(range(7001, 7013)) + tuple(range(6001, 6007))
SCEN_SEEDS = tuple(range(6001, 6007))
DAY0_SHARE = 24 / 743  # analyse.py's burn-in rule


def dropped_features(Xv: pd.DataFrame) -> list[str]:
    """Inputs the reference used to leave out although they are not expected to shift (collapsed decile edges)."""
    return [c for c in Xv.columns if c not in drift.EXPECTED_SHIFT and not obs.has_deciles(Xv[c])]


def reference(Xv: pd.DataFrame, feats: list[str]) -> dict:
    ref = {}
    for c in feats:
        v = Xv[c].to_numpy(dtype=float)
        edges = drift.psi_edges(v)
        ref[c] = {"edges": edges, "hist": np.histogram(v, edges)[0] / len(v), "share_nonzero": float((v != 0).mean())}
    return ref


def window_rows(X: pd.DataFrame, ref: dict, meta: dict) -> list[dict]:
    rows, n = [], len(X)
    arr = {c: X[c].to_numpy(dtype=float) for c in ref}
    for size, count in obs.WINDOWS.items():
        for i, a in enumerate(obs.window_starts(n, size, count)):
            r = {**meta, "size": size, "widx": i, "overlaps_day0": bool(a < DAY0_SHARE * n)}
            for c, rf in ref.items():
                hist = np.histogram(arr[c][a:a + size], rf["edges"])[0] / size
                r[c] = monitor._psi_from_hist(rf["hist"], hist)
            rows.append(r)
    return rows


def world_matrix(cols: list[str], df: pd.DataFrame) -> pd.DataFrame:
    return matrix({"columns": cols}, obs.finalize(df))


def summarise(w: pd.DataFrame, feats: list[str]) -> dict:
    out = {}
    for (scen, size), g in w.groupby(["scenario", "size"]):
        top = g[feats].max()
        out[f"{scen}@{size}"] = {
            "windows": int(len(g)), "worlds": int(g.seed.nunique()),
            "windows_with_an_added_input_over_0.10": int((g[feats].max(axis=1) > monitor.PSI_WARN).sum()),
            "windows_with_an_added_input_over_0.25": int((g[feats].max(axis=1) > monitor.PSI_ALERT).sum()),
            "largest_psi": float(top.max()), "input_with_largest_psi": str(top.idxmax()),
            "per_input": {c: {"median": float(g[c].median()), "max": float(g[c].max()),
                              "windows_over_0.10": int((g[c] > monitor.PSI_WARN).sum())} for c in feats},
        }
    return out


def scenario_frames(seed: int, raw: pd.DataFrame):
    """Every scenario of one scenario world, built with run_worlds.py's random streams."""
    for extra, table in ((False, obs.SCENARIOS), (True, obs.EXTRA_SCENARIOS)):
        for j, (name, (_, fn, how)) in enumerate(table.items()):
            rng = np.random.default_rng([seed, j + 1 + (1000 if extra else 0)])
            if how == "world_x2":
                yield name, obs.raw_world(seed + 100_000, rows=2 * obs.WORLD_ROWS)
            else:
                yield name, fn(raw, rng)


def main():
    clock = obs.Clock()
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    cols = bundle["columns"]
    Xv = matrix(bundle, pd.read_parquet(config.PROCESSED_DIR / "val.parquet"))
    feats = dropped_features(Xv)
    ref = reference(Xv, feats)
    shipped = monitor.build_reference(bundle, Xv)["features"]  # the fixed monitor carries exactly these histograms
    for c in feats:
        assert np.array_equal(shipped[c]["edges"], ref[c]["edges"]) and np.allclose(shipped[c]["hist"], ref[c]["hist"])
    clock(f"{len(feats)} added inputs: {feats}")
    rows = []
    for seed in NULL_SEEDS:
        raw = obs.raw_world(seed)
        rows += window_rows(world_matrix(cols, raw), ref, {"seed": seed, "scenario": "null"})
        if seed in SCEN_SEEDS:
            for name, df1 in scenario_frames(seed, raw):
                rows += window_rows(world_matrix(cols, df1), ref, {"seed": seed, "scenario": name})
        clock(f"seed {seed} done")
    w = pd.DataFrame(rows)
    kept, day0 = w[~w.overlaps_day0], w[w.overlaps_day0]
    by = summarise(kept, feats)
    res = {"added_inputs": feats, "reference_share_nonzero": {c: ref[c]["share_nonzero"] for c in feats},
           "monitored_inputs_after_fix": len(shipped), "model_inputs": len(cols),
           "null_seeds": list(NULL_SEEDS), "scenario_seeds": list(SCEN_SEEDS), "psi_lines": [0.10, 0.25],
           "by_scenario_and_size": by,
           "windows_checked": int(len(kept)),
           "windows_with_an_added_input_over_0.10": int(sum(v["windows_with_an_added_input_over_0.10"]
                                                             for v in by.values())),
           "windows_overlapping_day0": summarise(day0[day0.scenario == "null"], feats),
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "runtime_s": time.time() - clock.t0}
    (obs.RESULTS / "coverage_check.json").write_text(json.dumps(res, indent=1, default=float))
    for key, v in by.items():
        print(f"{key:32s} windows {v['windows']:5d} | over 0.10: {v['windows_with_an_added_input_over_0.10']:4d} | "
              f"largest {v['largest_psi']:.4f} ({v['input_with_largest_psi']})")
    for key, v in res["windows_overlapping_day0"].items():
        print(f"day 0, {key:25s} windows {v['windows']:5d} | over 0.10: "
              f"{v['windows_with_an_added_input_over_0.10']:4d} | largest {v['largest_psi']:.4f} "
              f"({v['input_with_largest_psi']})")
    print(f"{res['windows_with_an_added_input_over_0.10']} of {res['windows_checked']} windows cross 0.10 on an added "
          f"input; the reference now carries {len(shipped)} of {len(cols)} model inputs")


def record():
    """Record the saved result (run after committing this script; the record stores the commit)."""
    from fraud_detection import tracking

    d = json.loads((obs.RESULTS / "coverage_check.json").read_text())
    by = d["by_scenario_and_size"]
    metrics = {"added_inputs": len(d["added_inputs"]), "monitored_inputs_after_fix": d["monitored_inputs_after_fix"],
               "model_inputs": d["model_inputs"], "windows_checked": d["windows_checked"],
               "windows_with_an_added_input_over_0.10": d["windows_with_an_added_input_over_0.10"]}
    for key, v in by.items():
        metrics[f"{key}|largest_psi"] = v["largest_psi"]
        metrics[f"{key}|windows_over_0.10"] = v["windows_with_an_added_input_over_0.10"]
    for key, v in d["windows_overlapping_day0"].items():
        metrics[f"day0|{key}|windows"] = v["windows"]
        metrics[f"day0|{key}|windows_over_0.10"] = v["windows_with_an_added_input_over_0.10"]
        metrics[f"day0|{key}|windows_over_0.25"] = v["windows_with_an_added_input_over_0.25"]
    print(tracking.record(
        "monitor_coverage_added_inputs", study="a07-observability", dataset="synthetic_paysim",
        data_paths=["data/processed/val.parquet"], split="fresh synthetic worlds: held-out null and scenario worlds",
        seeds=sorted(set(d["null_seeds"]) | set(d["scenario_seeds"])),
        config={"added_inputs": d["added_inputs"], "psi_lines": d["psi_lines"],
                "reference_share_nonzero": d["reference_share_nonzero"]},
        model=None, defense="label-free monitoring (monitor.build_reference after the coverage fix)",
        metrics=metrics, runtime_s=d["runtime_s"], artifacts=[obs.RESULTS / "coverage_check.json"],
        notes="PSI of the nine inputs the reference used to drop, on every study window (day-0 windows apart). "
              "No model involved; scenario worlds rebuilt with run_worlds.py's random streams."))


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        main()
