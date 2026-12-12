"""Is adversarial training's (lack of) transfer a threshold effect or a ranking effect?

Hardened models get higher validation thresholds than the undefended model, so recall at "each model's own
threshold" mixes two things. This script removes the threshold: for each training seed, model (undefended, hardened on
all five attacks, hardened without small_amounts, hardened without the combined family) and attack, it computes the
average precision and ROC-AUC of attacked test frauds against the legitimate test rows, and a paired bootstrap of the
difference to the undefended model (frauds and legitimate rows resampled together, 500 replicates).

    $PY scripts/sprint/a05-defenses/loao_ranking.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection import config

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "experiments" / "results" / "a05-defenses" / "cache"
OUT = HERE.parents[2] / "experiments" / "results" / "a05-defenses"
MODELS = ("base", "hardened", "loao_small", "loao_family")
ATTACKS = ("none", "small_amounts", "combined", "partial_drain", "consistent_dest")
N_BOOT = 500


def scores(arr: dict, attack: str, fraud: np.ndarray) -> np.ndarray:
    return arr["test"][fraud] if attack == "none" else arr[f"att_{attack}"]


def main():
    y = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")[config.TARGET].to_numpy()
    fraud, legit = y == 1, y == 0
    rows = []
    for seed in (42, 0, 1, 2, 3):
        arrs = {m: dict(np.load(CACHE / f"s{seed}_{m}.npz")) for m in MODELS if (CACHE / f"s{seed}_{m}.npz").exists()}
        if "base" not in arrs or len(arrs) < 2:
            continue
        rng = np.random.default_rng(seed)
        n_f, n_l = int(fraud.sum()), int(legit.sum())
        idx = [(rng.integers(0, n_f, n_f), rng.integers(0, n_l, n_l)) for _ in range(N_BOOT)]
        for attack in ATTACKS:
            lab = np.r_[np.ones(n_f), np.zeros(n_l)]
            base_s = np.r_[scores(arrs["base"], attack, fraud), arrs["base"]["test"][legit]]
            base_ap = [average_precision_score(np.r_[np.ones(n_f), np.zeros(n_l)],
                                               np.r_[base_s[:n_f][i], base_s[n_f:][j]]) for i, j in idx]
            for m, arr in arrs.items():
                s = np.r_[scores(arr, attack, fraud), arr["test"][legit]]
                r = {"seed": seed, "model": m, "attack": attack, "ap": float(average_precision_score(lab, s)),
                     "auc": float(roc_auc_score(lab, s))}
                if m != "base":
                    d = [average_precision_score(np.r_[np.ones(n_f), np.zeros(n_l)], np.r_[s[:n_f][i], s[n_f:][j]])
                         - b for (i, j), b in zip(idx, base_ap, strict=True)]
                    r["d_ap_vs_base"] = r["ap"] - float(average_precision_score(lab, base_s))
                    r["d_ap_ci"] = np.percentile(d, [2.5, 97.5]).tolist()
                rows.append(r)
            print(f"seed {seed} {attack}: " + ", ".join(f"{r['model']} AP {r['ap']:.3f}" for r in rows[-len(arrs):]),
                  flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "loao_ranking.json").write_text(json.dumps(rows, indent=1))
    df = pd.DataFrame(rows)
    print(df.pivot_table(index=["attack", "seed"], columns="model", values="ap").round(3).to_string())


if __name__ == "__main__":
    main()
