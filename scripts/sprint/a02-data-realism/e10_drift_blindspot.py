"""E10. What drives the residual early-vs-late separability, and which features PSI cannot see.

    $PY scripts/sprint/a02-data-realism/e10_drift_blindspot.py

Synthetic PaySim-shaped data, default generator, seed 42, model features as the pipeline computes them. No model is
fitted.
1. For every "stationary" feature (not in drift.EXPECTED_SHIFT): the univariate ROC-AUC separating the earliest 70% of
   steps from the last 15% (drift.temporal_split), the early and late means, and drift.psi between the two periods.
2. On the shipped validation split (the monitor reference's data), the features whose ten quantile edges collapse to
   fewer than three distinct values: drift.psi returns 0 for them and monitor.build_reference leaves them out.
3. drift.psi on two synthetic binary samples (Bernoulli 0.1 vs 0.9; 0.08 vs 0.5) against the two-bin PSI.
Writes experiments/results/a02-data-realism/e10_drift_blindspot.json.
"""

import time

import common as C
import numpy as np
from sklearn.metrics import roc_auc_score

from fraud_detection import drift


def two_bin_psi(p_e: float, p_a: float) -> float:
    return float((p_a - p_e) * np.log(p_a / p_e) + ((1 - p_a) - (1 - p_e)) * np.log((1 - p_a) / (1 - p_e)))


def main():
    t0 = time.time()
    full, tr, va, te = C.splits("default", 42)
    early, _, late = drift.temporal_split(full)
    (Xe, _), (Xl, _), (Xv, _) = C.matrices(early, late, va)
    stationary = [c for c in Xe.columns if c not in drift.EXPECTED_SHIFT]
    y = np.r_[np.zeros(len(Xe)), np.ones(len(Xl))]
    uni = {}
    for c in stationary:
        e, lt = Xe[c].to_numpy(dtype=float), Xl[c].to_numpy(dtype=float)
        uni[c] = {"auc_early_vs_late": float(roc_auc_score(y, np.r_[e, lt])), "early_mean": float(e.mean()),
                  "late_mean": float(lt.mean()), "drift_psi": float(drift.psi(e, lt))}
    ranked = dict(sorted(uni.items(), key=lambda kv: -abs(kv[1]["auc_early_vs_late"] - 0.5)))
    blind = [c for c in stationary if len(np.unique(np.quantile(Xv[c].astype(float), np.linspace(0, 1, 11)))) < 3]
    rng = np.random.default_rng(0)
    demo = {}
    for name, (pe, pa) in {"0.1_vs_0.9": (0.1, 0.9), "transfer_share_0.08_vs_0.5": (0.08, 0.5)}.items():
        e = (rng.random(20_000) < pe).astype(float)
        a = (rng.random(20_000) < pa).astype(float)
        demo[name] = {"drift_psi": float(drift.psi(e, a)), "two_bin_psi": two_bin_psi(e.mean(), a.mean())}
    res = {"data": "synthetic PaySim-shaped, default generator, seed 42", "n_early": int(len(Xe)),
           "n_late": int(len(Xl)), "univariate_early_vs_late": ranked, "model_features": int(Xe.shape[1]),
           "exempt_by_design": [c for c in Xe.columns if c in drift.EXPECTED_SHIFT],
           "psi_blind_on_validation": blind, "n_psi_blind": len(blind), "n_monitorable": len(stationary),
           "binary_psi_demo": demo, "seconds": round(time.time() - t0, 1)}
    C.save("e10_drift_blindspot.json", res)
    for c, v in list(ranked.items())[:5]:
        print(f"{c:24s} AUC {v['auc_early_vs_late']:.4f} early {v['early_mean']:.4f} late {v['late_mean']:.4f} "
              f"psi {v['drift_psi']:.4f}")
    print(f"{len(blind)} of {len(stationary)} monitorable features invisible to PSI: {blind}")
    print(demo)


if __name__ == "__main__":
    main()
