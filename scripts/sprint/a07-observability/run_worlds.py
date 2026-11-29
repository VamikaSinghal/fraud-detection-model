"""Generate fresh synthetic worlds, apply the scenarios, score them and save window statistics (A07).

    PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
    $PY scripts/sprint/a07-observability/run_worlds.py --role calib --seeds 5001 5002 ...
    $PY scripts/sprint/a07-observability/run_worlds.py --role verify --seeds 7001 ...
    $PY scripts/sprint/a07-observability/run_worlds.py --role scen --seeds 6001

Roles: `calib` worlds (null only) set the thresholds; `verify` worlds (null only) check the false-alarm rate on
worlds never used for calibration; `scen` worlds score the null world and every scenario built from it (paired).
The `sameworld` role scores windows of the shipped test split itself (same world and accounts as training).
Outputs go to experiments/results/a07-observability/worlds/ (one file per world and kind; an existing file is kept,
so an interrupted run resumes). Data: synthetic PaySim-shaped only.
"""

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

OUT = obs.RESULTS / "worlds"
AUDIT_RATES = np.unique(np.r_[np.geomspace(1e-4, 0.2, 40), [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]])
CALENDAR_OFFSET = obs.STEPS_PER_MONTH


def audit_grid(S: pd.DataFrame, seed: int) -> dict:
    """Score and disagreement cut-offs that select a share r of the allowed (not alerted) rows, per audit rate."""
    allowed = S[~S["alert"]]
    p = np.sort(allowed["p"].to_numpy())[::-1]
    s = np.sort(allowed["std"].to_numpy())[::-1]
    k = np.maximum(1, np.round(AUDIT_RATES * len(allowed)).astype(int)) - 1
    return {"seed": seed, "n_allowed": int(len(allowed)), "rates": AUDIT_RATES.tolist(),
            "p_cut": p[k].tolist(), "std_cut": s[k].tolist(),
            "std_zero_share": float((allowed["std"] == 0).mean())}


def fraud_table(S: pd.DataFrame, meta: dict) -> pd.DataFrame:
    f = S[S["y"] == 1][["rid", "step", "p", "pc", "std", "alert", "review", "block", "ood"]].copy()
    for k, v in meta.items():
        f[k] = v
    return f


def run_world(ctx, seed: int, role: str, scenarios: list[str], clock, extra_only: bool = False):
    """Score one world. With `extra_only` (scenario worlds), rebuild the same null world and score only the
    EXTRA_SCENARIOS into separate `*_scenx_*` files; the null windows are not saved a second time."""
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "scenx" if extra_only else role
    table = obs.EXTRA_SCENARIOS if extra_only else obs.SCENARIOS
    win_path = OUT / f"windows_{prefix}_{seed}.parquet"
    if win_path.exists():
        clock(f"seed {seed}: {win_path.name} exists, skipped")
        return
    raw = obs.raw_world(seed)
    df0 = obs.finalize(raw)
    base = obs.score_world(ctx, df0)
    clock(f"seed {seed}: null world scored ({len(df0):,} rows, {int(df0.isFraud.sum())} frauds)")
    meta = {"seed": seed, "role": role, "scenario": "null", "cls": "null"}
    windows, days, frauds, extra = [], [], [], {}
    if not extra_only:
        windows = obs.evenly_spaced(ctx, base.S, meta) + obs.trailing(ctx, base.S, meta)
        days = [obs.daily(base.S, meta)]
        frauds = [fraud_table(base.S, meta)] if role == "scen" else []
    if role == "scen":
        if not extra_only:
            extra["audit_grid"] = audit_grid(base.S, seed)
            X0 = obs.matrix(ctx.bundle, df0.iloc[::25])
            extra["ensemble_shortcut"] = obs.check_ensemble_shortcut(ctx, df0.iloc[::25], X0)
        extra["rescored_rows"] = {}
        for j, name in enumerate(scenarios):
            cls, fn, how = table[name]
            rng = np.random.default_rng([seed, j + 1 + (1000 if extra_only else 0)])
            if how == "world_x2":
                df1 = obs.finalize(obs.raw_world(seed + 100_000, rows=2 * obs.WORLD_ROWS))
                sc = obs.score_world(ctx, df1)
                fresh = len(df1)
            elif how == "full":
                df1 = obs.finalize(fn(raw, rng))
                sc = obs.score_world(ctx, df1)
                fresh = len(df1)
            else:
                df1 = obs.finalize(fn(raw, rng))
                sc, fresh = obs.score_incremental(ctx, df1, base)
            extra["rescored_rows"][name] = int(fresh)
            m = {"seed": seed, "role": role, "scenario": name, "cls": cls}
            windows += obs.evenly_spaced(ctx, sc.S, m)
            if name in obs.TRAILING_SCENARIOS:
                windows += obs.trailing(ctx, sc.S, m)
            days.append(obs.daily(sc.S, m, step_offset=CALENDAR_OFFSET if name == "calendar_next_month" else 0))
            frauds.append(fraud_table(sc.S, m))
            clock(f"seed {seed}: {name} ({how}, {fresh:,} rows scored)")
    pd.DataFrame(windows).to_parquet(win_path, index=False)
    pd.concat(days, ignore_index=True).to_parquet(OUT / f"daily_{prefix}_{seed}.parquet", index=False)
    if frauds:
        pd.concat(frauds, ignore_index=True).to_parquet(OUT / f"frauds_{prefix}_{seed}.parquet", index=False)
    if extra:
        (OUT / f"extra_{prefix}_{seed}.json").write_text(json.dumps(extra, indent=1))
    clock(f"seed {seed}: saved; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB")


def write_reference_summary(ctx):
    """What the shipped reference contains and what it leaves out (written once; the analysis reads it)."""
    path = OUT / "reference.json"
    if path.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ctx.bundle["columns"]
    path.write_text(json.dumps({
        "n": ctx.ref["n"], "threshold": ctx.ref["threshold"], "alert_rate": ctx.ref["alert_rate"],
        "mean_score": ctx.ref["mean_score"], "monitored_features": list(ctx.ref["features"]),
        "model_inputs_not_monitored": [c for c in cols if c not in ctx.ref["features"]],
        "reference_counts": ctx.ref_counts, "reference_shares": ctx.ref_cat}, indent=1))


def same_world(ctx, clock):
    """Windows from the shipped test split itself (same world, same accounts as training; history as shipped)."""
    path = OUT / "windows_sameworld_0.parquet"
    if path.exists():
        return
    te = pd.read_parquet(obs.config.PROCESSED_DIR / "test.parquet")
    te = te.sort_values("step", kind="stable").reset_index(drop=True)
    te["rid"] = np.arange(len(te))
    S = obs.score_frame(ctx, te)
    meta = {"seed": 0, "role": "sameworld", "scenario": "null", "cls": "null"}
    pd.DataFrame(obs.evenly_spaced(ctx, S, meta)).to_parquet(path, index=False)
    clock(f"same-world test split windows saved ({len(te):,} rows)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=["calib", "verify", "scen", "sameworld"], required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=[])
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--extra", action="store_true", help="scenario worlds: score only obs.EXTRA_SCENARIOS")
    p.add_argument("--out-dir", default=None, help="write here instead (e.g. to check that a rerun reproduces)")
    a = p.parse_args()
    if a.out_dir:
        global OUT
        OUT = Path(a.out_dir)
    if a.scenarios is None:
        a.scenarios = list(obs.EXTRA_SCENARIOS if a.extra else obs.SCENARIOS)
    clock = obs.Clock()
    ctx = obs.load_context()
    clock(f"context loaded: reference alert rate {ctx.ref['alert_rate']:.5f}, {len(ctx.ref['features'])} features")
    write_reference_summary(ctx)
    if a.role == "sameworld":
        same_world(ctx, clock)
        return
    for seed in a.seeds:
        run_world(ctx, seed, a.role, a.scenarios if a.role == "scen" else [], clock, extra_only=a.extra)


if __name__ == "__main__":
    main()
