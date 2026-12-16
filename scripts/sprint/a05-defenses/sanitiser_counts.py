"""Re-derive, into a committed file, the sanitiser removal counts that section 4.7 of the audit cites.

The original counts were read from `cache/s<seed>_sanitised_{poison,clean}.json`, which is gitignored and no longer
exists. This script repeats only the sanitiser step of `train_components.py --part sanitised_poison|sanitised_clean`
(same poison draw, same `poison.sanitise` call, same seed) without the refit, and records the counts in
`experiments/results/a05-defenses/sanitiser_counts.json` (one entry per seed and training set, merged on rerun).

    PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
    $PY scripts/sprint/a05-defenses/sanitiser_counts.py --seed 42

`--refit-check` also refits the base model for the seed and records max |p_refit - p_cached| on the test rows against
`models/best.joblib` (seed 42 only), the check behind "seed 42 is models/best.joblib itself".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_components as tc  # noqa: E402

from fraud_detection import poison  # noqa: E402
from fraud_detection.train import fit  # noqa: E402

OUT = tc.ROOT / "experiments" / "results" / "a05-defenses" / "sanitiser_counts.json"


def counts(seed: int, poisoned: bool) -> dict:
    cols, name = tc.canonical()["columns"], tc.canonical()["name"]
    train, val, _ = tc.frames("random")
    X_tr, y_tr = tc.xy(train, cols)
    X_val, y_val = tc.xy(val, cols)
    X_tr0, y_tr0 = X_tr.reset_index(drop=True), y_tr.reset_index(drop=True)
    if poisoned:
        rng = np.random.default_rng(seed)
        n = int(round(tc.POISON_DOSE * len(X_tr)))
        px, py = poison.craft_poison(X_tr0, y_tr0, n, rng)
        X, y = pd.concat([X_tr0, px]), pd.concat([y_tr0, py])
        is_poison = np.r_[np.zeros(len(X_tr0), bool), np.ones(n, bool)]
    else:
        X, y = X_tr0, y_tr0
        is_poison = np.zeros(len(X), bool)
    t0 = time.time()
    keep = poison.sanitise(tc.base_template(seed), name, X, y, X_val, y_val, seed=seed)
    yv = y.to_numpy()
    return {"seed": seed, "training_set": "poisoned" if poisoned else "clean",
            "poison_rows": int(is_poison.sum()),
            "removed_poison": int((~keep & is_poison).sum()),
            "removed_genuine": int((~keep & ~is_poison).sum()),
            "removed_genuine_frauds": int((~keep & ~is_poison & (yv == 1)).sum()),
            "genuine_frauds": int(((yv == 1) & ~is_poison).sum()),
            "seconds": round(time.time() - t0, 1)}


def refit_check(seed: int) -> dict:
    cols, name = tc.canonical()["columns"], tc.canonical()["name"]
    train, val, test = tc.frames("random")
    X_tr, y_tr = tc.xy(train, cols)
    X_val, y_val = tc.xy(val, cols)
    X_te, _ = tc.xy(test, cols)
    model = tc.base_template(seed)
    fit(model, name, X_tr, y_tr, X_val, y_val)
    dp = np.abs(model.predict_proba(X_te)[:, 1] - tc.canonical()["model"].predict_proba(X_te)[:, 1])
    return {"seed": seed, "max_abs_dp_test_vs_best_joblib": float(dp.max())}


def record(key: str, value: dict) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[key] = value
    OUT.write_text(json.dumps(dict(sorted(data.items())), indent=2) + "\n")
    print(key, value, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--only", choices=("poisoned", "clean"), default=None)
    p.add_argument("--refit-check", action="store_true")
    a = p.parse_args()
    if a.refit_check:
        record(f"s{a.seed}_refit_check", refit_check(a.seed))
        return
    for poisoned in (True, False):
        if a.only and a.only != ("poisoned" if poisoned else "clean"):
            continue
        record(f"s{a.seed}_{'poisoned' if poisoned else 'clean'}", counts(a.seed, poisoned))


if __name__ == "__main__":
    main()
