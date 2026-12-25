"""Which PaySim balance columns carry the fraud rule once the balance-error group is gone? (SYNTHETIC: PaySim.)

Section 7.2 of docs/dataset_research.md: on PaySim, dropping the balance-error group of the main ablation
(errorBalanceOrig, errorBalanceDest, deltaOrig, deltaDest, origEmptiedOut) costs almost nothing (PR-AUC 0.998), while
dropping every balance column costs 0.85 (0.154). Five columns separate those two feature sets: amountToOrigBalance
and the four raw balances. The document explained the first result with "because amountToOrigBalance and the raw
balances encode the same rule" (amount == oldbalanceOrg); the independent verification found that no ablation had
isolated those columns, so the clause was untested. This script tests it with the data, split, model, seeds and
reserved holdout of paysim_vs_generator.py (PaySim steps 1-354 only; no model reads steps 355-743):

  minus balance errors            21 columns: the four raw balances and amountToOrigBalance remain (as before)
  raw balances only               20: also without amountToOrigBalance
  amountToOrigBalance only        17: also without the four raw balances
  minus all balance columns       16 (as before)
  rule flag, no balance column    17: the 16 plus one binary column, amount == oldbalanceOrg

If the rule flag alone restores what the balance columns give, their value on PaySim is that one equality. The flag
is also scored on its own, with no model. The two feature sets shared with paysim_vs_generator.py must reproduce its
committed per-seed PR-AUC (`reproduces_committed_runs`).

Intervals: 95% Poisson-bootstrap percentile intervals over test rows with the model seeds fixed, so seed-to-seed
variance is NOT in them; the per-seed values are reported next to every interval.

    $PY scripts/sprint/a16-datasets/paysim_balance_isolation.py [--seeds 0 1 2] [--boot 500]
"""

import argparse
import csv
import gc
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.benchmark import loaders, registry, runner

OUT = config.ROOT / "experiments" / "results" / "a16-datasets"
HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pvg = _load("a16_paysim_vs_generator", "paysim_vs_generator.py")
pf = pvg.pf
RULE = "amountEqualsOldBalance"
RAW = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
REFERENCE = "minus balance errors"
SHARED = {"minus balance errors": "minus balance errors", "minus all balance columns": "minus all balance columns"}


def feature_sets(columns) -> dict[str, list[str]]:
    """The five feature sets, from the 26 native columns (any extra column, such as the rule flag, is ignored)."""
    native = [c for c in columns if c != RULE]
    no_errors = [c for c in native if c not in pf.BALANCE_ERRORS]
    no_balance = [c for c in native if c not in pf.BALANCE_FEATURES]
    return {"minus balance errors": no_errors,
            "raw balances only": [c for c in no_errors if c != "amountToOrigBalance"],
            "amountToOrigBalance only": [c for c in no_errors if c not in RAW],
            "minus all balance columns": no_balance,
            "rule flag, no balance column": sorted([*no_balance, RULE])}


def rule_flag(c: dict) -> np.ndarray:
    """amount == oldbalanceOrg for the rows `prepare()` kept (c["amount"] covers every row, the balances only the
    kept ones)."""
    return (c["amount"][c["keep"]] == c["oldbalanceOrg"]).astype(np.float64)


def committed_runs() -> dict:
    """Per-seed PaySim PR-AUC of the shared feature sets in the committed paysim_vs_generator_runs.csv."""
    out = {}
    with open(OUT / "paysim_vs_generator_runs.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["train"] == r["eval"] == "paysim" and r["mode"] == "within" and r["features"] in SHARED:
                out[(r["features"], int(r["seed"]))] = float(r["pr_auc"])
    return out


def git_head() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--", "src", "scripts/sprint/a16-datasets"))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = runner.load_config(config.ROOT / "benchmarks" / "configs" / "benchmark.toml")
    cost = cfg["cost"]
    res = {"data": "SYNTHETIC: paysim_mirror (PaySim), steps 1-354 only; steps 355-743 are never read by a model",
           "git": git_head(), "seeds": a.seeds, "bootstrap": a.boot,
           "interval_note": "Poisson bootstrap over test rows with the model seeds fixed: seed variance is not in "
                            "the intervals; per-seed values are given next to them"}

    spec = registry.get("paysim_mirror")
    loaders.verify("paysim_mirror")  # checksum against the committed lock before reading
    arrays, holdout = pvg.arrays_from_paysim_zip(spec._file(spec.files[0]))
    res["reserved_holdout"] = holdout
    pp = pvg.prepare(arrays, subsample=True)
    del arrays
    gc.collect()
    X = pf.native_from_compact(pp["c"])
    X[RULE] = rule_flag(pp["c"])
    y = pp["c"]["label"].astype(int)
    del pp["c"]
    gc.collect()
    print("matrix", X.shape, round(time.time() - t0), "s", flush=True)

    fsets = feature_sets(X.columns)
    res["feature_sets"] = {k: {"n": len(v), "balance_columns": [c for c in v if c in (*pf.BALANCE_FEATURES, RULE)]}
                           for k, v in fsets.items()}
    scores, rows = {}, []
    for fs, cols in fsets.items():
        P = pvg.partitions(X, y, pp["pos"], cols)
        for seed in a.seeds:
            r = runner.fit_and_score(runner.make_model(cfg, seed), *P["train"], *P["val"], *P["cal"], *P["test"], cost)
            scores.setdefault(fs, []).append(r["_p"])
            rows.append({"features": fs, "seed": seed, "pr_auc": r["pr_auc"], "recall": r["recall"],
                         "precision": r["precision"], "fp_per_1000": r["fp_per_1000"], "threshold": r["threshold"]})
            print(f"{fs} seed {seed}: PR-AUC {r['pr_auc']:.4f} ({round(time.time() - t0)} s)", flush=True)
        del P
        gc.collect()
    yt = y[pp["pos"]["test"]]
    flag = X[RULE].to_numpy()[pp["pos"]["test"]].astype(bool)
    res["rule_alone_on_test"] = {"pr_auc": float(average_precision_score(yt, flag)),
                                 "precision": float(yt[flag].mean()), "recall": float(flag[yt == 1].mean()),
                                 "flagged": int(flag.sum()), "test_rows": int(len(yt)), "test_frauds": int(yt.sum())}
    res["runs"] = rows
    res["summary"] = {fs: {"pr_auc_per_seed": [r["pr_auc"] for r in rows if r["features"] == fs],
                           "pr_auc_mean": float(np.mean([r["pr_auc"] for r in rows if r["features"] == fs])),
                           "pr_auc_seed_sd": float(np.std([r["pr_auc"] for r in rows if r["features"] == fs], ddof=1))
                           if len(a.seeds) > 1 else None,
                           "recall_mean": float(np.mean([r["recall"] for r in rows if r["features"] == fs])),
                           "precision_mean": float(np.mean([r["precision"] for r in rows if r["features"] == fs]))}
                      for fs in fsets}
    res["paired"] = {}
    for fs in fsets:
        if fs != REFERENCE:
            ci = pvg.paired_ci(yt, scores[REFERENCE], scores[fs], a.boot)
            per_seed = [x - z for x, z in zip(res["summary"][REFERENCE]["pr_auc_per_seed"],
                                              res["summary"][fs]["pr_auc_per_seed"], strict=True)]
            res["paired"][f"{REFERENCE} - {fs}"] = {**ci, "per_seed": per_seed}
    done = committed_runs()
    check = {f"{fs} seed {s}": [r["pr_auc"], done.get((SHARED[fs], s))] for fs in SHARED for s in a.seeds
             for r in rows if r["features"] == fs and r["seed"] == s}
    res["reproduces_committed_runs"] = {"equal": all(v[1] is not None and abs(v[0] - v[1]) < 1e-12
                                                     for v in check.values()), "values": check}
    res["runtime_s"] = round(time.time() - t0, 1)
    res["peak_rss_mb"] = round(pvg.rss_mb())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paysim_balance_isolation.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("summary", "paired", "rule_alone_on_test", "reproduces_committed_runs")},
                     indent=1, default=float))
    print(f"wrote {OUT / 'paysim_balance_isolation.json'} in {res['runtime_s']} s, peak RSS {res['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
