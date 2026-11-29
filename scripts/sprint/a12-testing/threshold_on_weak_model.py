"""Does the threshold tuner's miscosting (TST-03) show in the committed benchmark? (sprint a12-testing)

Three within-dataset rows of benchmarks/results/benchmark-v1/within.json report recall 0 and precision 0 at the
"cost-optimal" threshold while flagging legitimate rows: ulb_creditcard, common features, temporal split, seeds 0-2.
This script re-runs those cells exactly as benchmark.runner does (same loader, frozen split, feature set, model
configuration and seeds), and for each one records what `evaluate.tune_threshold` returned on validation next to a
brute-force count over every threshold, including "flag nothing":

  - the true counts and cost at the returned threshold, on validation and on test;
  - the cost of flagging nothing, and the threshold a correct tuner would choose;
  - the threshold and cost stored in within.json, to show the cell is the same one.

Data: ulb_creditcard is REAL (PCA-anonymised European card transactions, OpenML 1597), read from --data-dir and
never copied or modified. The native-feature cells are run as a control (a model with a useful threshold).

    $PY scripts/sprint/a12-testing/threshold_on_weak_model.py [--data-dir /path/to/data/benchmarks]
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from fraud_detection.benchmark import features, registry, runner, schema, splits
from fraud_detection.evaluate import tune_threshold

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "experiments" / "results" / "a12-testing" / "threshold_on_weak_model.json"
MAIN_CHECKOUT_DATA = Path("/Users/vamikasinghal/new_project/data/benchmarks")
KEY = "ulb_creditcard"


def counts(y: np.ndarray, p: np.ndarray, thr: float | None, c_fn: float, c_fp: float) -> dict:
    flagged = p >= thr if thr is not None else np.zeros(len(p), bool)  # None: flag nothing
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn = int((y == 1).sum()) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "cost": c_fn * fn + c_fp * fp}


def brute_force(y: np.ndarray, p: np.ndarray, c_fn: float, c_fp: float) -> dict:
    """The true cost of every threshold (each distinct score, and "flag nothing" = None); the cheapest one."""
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]  # last row of each run of equal scores
    tp, fp = np.cumsum(ys == 1)[last], np.cumsum(ys == 0)[last]
    n_pos = int((y == 1).sum())
    cost = c_fn * (n_pos - tp) + c_fp * fp
    nothing = c_fn * n_pos
    i = int(np.argmin(cost))
    if cost[i] < nothing:
        return {"threshold": float(ps[last][i]), "cost": float(cost[i]), "tp": int(tp[i]), "fp": int(fp[i]),
                "flag_nothing_cost": float(nothing)}
    return {"threshold": None, "cost": float(nothing), "tp": 0, "fp": 0, "flag_nothing_cost": float(nothing)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(MAIN_CHECKOUT_DATA))
    a = p.parse_args()
    registry.DATA_DIR = Path(a.data_dir)
    if not registry.get(KEY).available():
        raise SystemExit(f"{KEY} is not in {a.data_dir}")
    cfg = runner.load_config(REPO / "benchmarks" / "configs" / "benchmark.toml")
    c_fn, c_fp = cfg["cost"]["fn"], cfg["cost"]["fp"]
    stored = {(r["split"], r["featureset"], int(r["seed"])): r
              for r in json.loads((REPO / "benchmarks" / "results" / "benchmark-v1" / "within.json").read_text())
              if r["dataset"] == KEY and not r.get("skipped")}
    with tempfile.TemporaryDirectory() as d:  # prepare() may write the frozen-split file: give it a copy
        frozen = Path(d) / "frozen_splits.json"
        shutil.copy2(splits.FROZEN_PATH, frozen)
        prep = runner.prepare(KEY, cfg["datasets"][KEY], frozen, refreeze=False)
    y = prep["df"]["label"].to_numpy()
    rows = []
    for split_name, s in prep["splits"].items():
        if "skipped" in s:
            continue
        parts = s["parts"]
        common = features.available_common(s["common"])
        sets = [("native", prep["native"][0], prep["native"][1]),
                ("common", s["common"], features.common_schema(common, (KEY,)))]
        for fs_name, X, fschema in sets:
            M = schema.align(X, fschema)
            y_val, y_te = y[parts["val"]], y[parts["test"]]
            for seed in cfg["seeds"]:
                model = runner.make_model(cfg, seed).fit(M[parts["train"]], y[parts["train"]])
                p_val, p_te = model.predict_proba(M[parts["val"]])[:, 1], model.predict_proba(M[parts["test"]])[:, 1]
                thr, reported = tune_threshold(y_val, p_val, c_fn, c_fp)
                best = brute_force(y_val, p_val, c_fn, c_fp)
                old = stored.get((split_name, fs_name, seed), {})
                row = {"split": split_name, "frozen_split": s["frozen"], "featureset": fs_name, "seed": seed,
                       "features": list(fschema.columns) if fs_name == "common" else len(fschema.columns),
                       "val_rows": int(len(y_val)), "val_frauds": int(y_val.sum()),
                       "test_rows": int(len(y_te)), "test_frauds": int(y_te.sum()),
                       "returned_threshold": thr, "reported_val_cost": reported,
                       "val_at_returned": counts(y_val, p_val, thr, c_fn, c_fp),
                       "val_brute_force": best,
                       "test_at_returned": counts(y_te, p_te, thr, c_fn, c_fp),
                       "test_at_brute_force": counts(y_te, p_te, best["threshold"], c_fn, c_fp),
                       "test_flag_nothing_cost": c_fn * int(y_te.sum()),
                       "stored_threshold": old.get("threshold"), "stored_test_cost": old.get("cost"),
                       "stored_recall": old.get("recall")}
                row["miscosted"] = bool(abs(row["reported_val_cost"] - row["val_at_returned"]["cost"]) > 1e-6)
                row["matches_stored"] = bool(old and abs(old["threshold"] - thr) < 1e-9
                                             and abs(old["cost"] - row["test_at_returned"]["cost"]) < 1e-6)
                rows.append(row)
                print(f"{split_name:9s} {fs_name:7s} seed {seed}: returned {thr:.4f} reported val cost "
                      f"{reported:.0f}, true {row['val_at_returned']['cost']:.0f} "
                      f"(tp {row['val_at_returned']['tp']}, fp {row['val_at_returned']['fp']}); flag nothing "
                      f"{best['flag_nothing_cost']:.0f}; test cost {row['test_at_returned']['cost']:.0f} vs "
                      f"{row['test_flag_nothing_cost']:.0f} for flagging nothing; stored match "
                      f"{row['matches_stored']}", flush=True)
    out = {"data": "ulb_creditcard: REAL, PCA-anonymised card transactions (OpenML 1597), frozen benchmark splits",
           "config": "benchmarks/configs/benchmark.toml", "cost": cfg["cost"], "rows": rows,
           "miscosted_cells": sum(r["miscosted"] for r in rows),
           "cells_matching_stored_results": sum(r["matches_stored"] for r in rows), "cells": len(rows)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
