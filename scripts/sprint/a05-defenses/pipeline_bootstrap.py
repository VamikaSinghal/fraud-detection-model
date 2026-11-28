"""How much of each defense's measured effect is the luck of one validation split?

ablation.py's intervals resample test rows with every operating point held fixed. But every operating point (the
threshold, the isotonic map, the review band, the conformal alpha, the OOD cutoff, the segment caps) was chosen on
a validation split with 59 frauds; a different validation draw would have chosen differently. This script resamples
the validation rows too: in each replicate the validation split is drawn with replacement, every operating point is
re-chosen on that draw exactly as ablation.py chooses it, and the test rows are reweighted with an independent
Poisson bootstrap. The spread of the paired cost difference is then the uncertainty of the whole selection-and-
evaluation procedure, not just of the test sample. Classifier, ensemble and OOD forest are held fixed per training
seed (refitting them would need a retrain per replicate); seeds supply that variation.

    $PY scripts/sprint/a05-defenses/pipeline_bootstrap.py [--reps 200] [--conditions clean combined small_amounts]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "experiments" / "results" / "a05-defenses"


def _mod(name):
    key = f"a05_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    spec.loader.exec_module(m)
    return m


A = _mod("ablation")
D = A.D
SYSTEMS = ("S0: threshold 0.5", "B+D2: calibrated Bayes threshold", "B+D2+D3: review band", "B+D4: conformal router",
           "B+D5: ensemble router", "B+D6: OOD router", "B+D7: hardened model", "B+D9: segment caps",
           "DEPLOYED: D2+D3+D6", "DEPLOYED, OOD escalates allows only", "DEPLOYED+D7 (hardened, own calibration)")
REF = "B: tuned threshold (D1)"


def resampled_ops(idx, cache):
    """Operating points of the base and hardened models re-chosen on the validation rows `idx` (with repeats)."""
    val_df, _ = A.frames("random")
    vdf = val_df.iloc[idx].reset_index(drop=True)
    yv = val_df[A.config.TARGET].to_numpy()[idx]
    return D.fit_ops(cache["base"]["val"][idx], yv, vdf), D.fit_ops(cache["hardened"]["val"][idx], yv, vdf)


def decisions(cond, idx, cache, ops, oh):
    """Every system's test decisions under `cond`, with operating points `ops` / `oh` chosen on validation `idx`."""
    split_kind, attack = A.parse(cond)
    _, test_df = A.frames(split_kind)
    y_te = test_df[A.config.TARGET].to_numpy()
    fraud_pos = np.flatnonzero(y_te == 1)
    types = test_df["type"].astype(str).to_numpy()
    out = {}
    base, hard = cache["base"], cache["hardened"]
    p = A.view(base, "test", attack, fraud_pos)
    o = cache["ood"]
    ood_cut = float(np.quantile(o["val_score"][idx], 0.99))  # ood.choose_cutoff on the resampled validation rows
    ood_te = (A.view(o, "test_score", attack, fraud_pos) >= ood_cut) | A.view(o, "test_env", attack, fraud_pos)
    out[REF] = D.compose(p, ops, threshold="D1", band=False)
    out["S0: threshold 0.5"] = D.compose(p, ops, threshold="0.5", band=False)
    out["B+D2: calibrated Bayes threshold"] = D.compose(p, ops, threshold="D2", band=False)
    out["B+D2+D3: review band"] = D.compose(p, ops, threshold="D2", band=True)
    out["B+D4: conformal router"] = D.compose(p, ops, threshold="D1", band=False, conformal_router=True)
    if cache.get("ensemble") is not None:
        std = A.view(cache["ensemble"], "test", attack, fraud_pos).std(1)
        out["B+D5: ensemble router"] = D.compose(p, ops, threshold="D1", band=False, ens_std=std)
    out["B+D6: OOD router"] = D.compose(p, ops, threshold="D1", band=False, ood_flag=ood_te)
    out["B+D9: segment caps"] = D.compose(p, ops, threshold="D1", band=False, types=types)
    out["DEPLOYED: D2+D3+D6"] = D.compose(p, ops, threshold="D2", band=True, ood_flag=ood_te)
    out["DEPLOYED, OOD escalates allows only"] = D.compose(p, ops, threshold="D2", band=True, ood_flag=ood_te,
                                                           ood_only_allowed=True)
    ph = A.view(hard, "test", attack, fraud_pos)
    out["B+D7: hardened model"] = D.compose(ph, oh, threshold="D1", band=False)
    out["DEPLOYED+D7 (hardened, own calibration)"] = D.compose(ph, oh, threshold="D2", band=True, ood_flag=ood_te)
    return out, y_te


def run(seeds, conditions, reps, seed0=11):
    rows, bands = [], []
    for s in seeds:
        cache = {k: A.load(s, k) for k in ("base", "hardened", "ood", "ensemble")}
        if any(cache[k] is None for k in ("base", "hardened", "ood")):
            continue
        n_val = len(cache["base"]["val"])
        rng = np.random.default_rng(seed0 + s)
        for r in range(reps):
            idx = rng.integers(0, n_val, n_val)
            w_seed = int(rng.integers(0, 2**31 - 1))
            ops, oh = resampled_ops(idx, cache)
            for cond in conditions:
                dec, y = decisions(cond, idx, cache, ops, oh)
                w = np.random.default_rng(w_seed).poisson(1.0, len(y)).astype(np.float32)
                cts = {k: w @ D.indicators(v, y) for k, v in dec.items()}
                for k in dec:
                    if k == REF:
                        continue
                    for a in (0.95,):
                        for cr in (0.0, 0.25, 1.0):
                            rows.append({"seed": s, "rep": r, "condition": cond, "system": k, "a": a, "c_r": cr,
                                         "delta_cost": float(D.metrics(cts[k], a, cr)["cost"]
                                                             - D.metrics(cts[REF], a, cr)["cost"])})
                if cond == conditions[0]:
                    bands.append({"seed": s, "rep": r, "t1": ops.t1, "band_lo": ops.band[0], "band_hi": ops.band[1],
                                  "alpha": ops.alpha})
            if r % 25 == 0:
                print(f"seed {s} replicate {r}/{reps}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(bands)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-pooled: the replicate distribution of the seed-averaged difference (replicate r of every seed averaged)."""
    out = []
    for (cond, system, a, cr), g in df.groupby(["condition", "system", "a", "c_r"]):
        per_seed = g.groupby("seed").delta_cost
        pooled = g.groupby("rep").delta_cost.mean()
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        out.append({"condition": cond, "system": system, "a": a, "c_r": cr, "n_seeds": g.seed.nunique(),
                    "reps": int(pooled.size), "mean_delta": float(pooled.mean()), "ci_lo": float(lo),
                    "ci_hi": float(hi), "share_negative": float((pooled < 0).mean()),
                    "per_seed_mean": {int(k): float(v) for k, v in per_seed.mean().items()}})
    return pd.DataFrame(out)


def main():
    """One process per seed (about 2 s per replicate), then `--summarise` pools every seed's raw replicates."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None, help="run one training seed and save its raw replicates")
    ap.add_argument("--summarise", action="store_true", help="pool the saved raw replicates of every seed")
    ap.add_argument("--conditions", nargs="+", default=["clean", "combined", "small_amounts"])
    a = ap.parse_args()
    t0 = time.time()
    raw_dir = A.CACHE / "pipeline_bootstrap"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if a.seed is not None:
        df, bands = run([a.seed], a.conditions, a.reps)
        df.to_csv(raw_dir / f"raw_s{a.seed}.csv", index=False)
        bands.to_csv(raw_dir / f"ops_s{a.seed}.csv", index=False)
        print(f"seed {a.seed}: {a.reps} replicates in {time.time() - t0:.0f} s")
    if a.summarise:
        df = pd.concat([pd.read_csv(p) for p in sorted(raw_dir.glob("raw_s*.csv"))], ignore_index=True)
        bands = pd.concat([pd.read_csv(p) for p in sorted(raw_dir.glob("ops_s*.csv"))], ignore_index=True)
        summ = summarise(df)
        OUT.mkdir(parents=True, exist_ok=True)
        summ.to_csv(OUT / "pipeline_bootstrap.csv", index=False)
        bands.to_csv(OUT / "pipeline_bootstrap_operating_points.csv", index=False)
        (OUT / "pipeline_bootstrap_meta.json").write_text(json.dumps(
            {"reps_per_seed": int(df.rep.nunique()), "seeds": sorted(int(s) for s in df.seed.unique()),
             "conditions": sorted(df.condition.unique().tolist())}))
        print(summ[summ.c_r == 0.25].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
