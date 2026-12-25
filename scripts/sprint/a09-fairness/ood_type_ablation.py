"""Is the rare one-hot type column what makes the OOD detector hold legitimate DEBIT rows? (sprint a09-fairness,
correction pass)

Synthetic PaySim-shaped data only. FAIR-08 found that the deployed decision holds 50 of the 423 legitimate DEBIT rows
of the shipped test split, every one through the isolation forest, and the first version of the audit asserted the
mechanism (a rare one-hot column is isolated in few splits) without testing it. The independent verification tested
it: refitting the isolation forest on the shipped training matrix without the five type one-hot columns drops the
DEBIT rate from 11.82% to 1.18% (experiments/results/orchestrator/agent_reports/a09-fairness.verdict.json). This
script repeats that ablation so the number sits in a committed file:

- "shipped": the detector inside models/best.joblib, as `predict.score` uses it;
- "refit_all_columns": a control, fitted exactly as `fraud-ood` fits the shipped one (ood.attach on the shipped
  training matrix, cutoff at the 99th percentile of the validation scores, 200 trees, seed 42); it should flag the
  same rows as the shipped detector, so that any change in the ablation comes from the columns alone;
- "refit_without_type": the same fit without the type one-hot columns (`type_*`); the range envelope is refitted on
  the same columns.

Each is scored on the shipped test split; the flag is the detector's own (isolation forest or range envelope), so
on legitimate rows it is the OOD-forced part of the deployed hold. Writes
experiments/results/a09-fairness/segments/ood_type_ablation.json. A few seconds of compute (about 5 s here).

    $PY scripts/sprint/a09-fairness/ood_type_ablation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config, ood
from fraud_detection.features import matrix
from fraud_detection.train import load_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.RESULTS / "segments" / "ood_type_ablation.json"


def rates(det: dict, X: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Flag counts and rates of one detector on the test split: legitimate rows overall and per type, frauds."""
    o = det["ood"]
    iso = ood.ood_score(o["detector"], X) >= o["cutoff"]
    env = ood.range_violations(o["bounds"], X).any(axis=1).to_numpy()
    flag = iso | env
    y = test[config.TARGET].to_numpy()
    typ = test["type"].astype(str).to_numpy()
    legit = y == 0
    out = {"legit_rows": int(legit.sum()), "legit_flagged": int(flag[legit].sum()),
           "legit_flag_rate": float(flag[legit].mean()), "legit_flagged_by_isolation_forest": int(iso[legit].sum()),
           "legit_flagged_by_range_envelope": int(env[legit].sum()),
           "fraud_flag_rate": float(flag[~legit].mean()), "by_type": {}}
    for t in sorted(set(typ)):
        m = legit & (typ == t)
        out["by_type"][t] = {"legit_rows": int(m.sum()), "flagged": int(flag[m].sum()),
                             "flag_rate": float(flag[m].mean()),
                             "ratio_to_all_legit": float(flag[m].mean() / max(flag[legit].mean(), 1e-12))}
    out["_flags"] = flag
    return out


def main():
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    cols = list(bundle["columns"])
    dropped = [c for c in cols if c.startswith("type_")]
    kept = [c for c in cols if c not in dropped]
    # fitted as fraud-ood fits the shipped detector (ood.main): load_split matrices reindexed to the bundle's columns
    X_tr, _ = load_split("train")
    X_val, _ = load_split("val")
    X_tr, X_val = (x.reindex(columns=cols, fill_value=0).astype(float) for x in (X_tr, X_val))
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    X_te = matrix(bundle, test)  # the deployed path (predict.score)

    res = {"data": "synthetic PaySim-shaped; shipped test split (data/processed/test.parquet)",
           "fit": {"rows": len(X_tr), "validation_rows_for_cutoff": len(X_val), "flag_rate": ood.FLAG_RATE,
                   "trees": 200, "seed": config.SEED}, "dropped_columns": dropped, "variants": {}}
    res["variants"]["shipped"] = rates(bundle, X_te, test)
    control = ood.attach({"columns": cols}, X_tr, X_val, seed=config.SEED)
    res["variants"]["refit_all_columns"] = rates(control, X_te, test)
    ablated = ood.attach({"columns": kept}, X_tr[kept], X_val[kept], seed=config.SEED)
    res["variants"]["refit_without_type"] = rates(ablated, X_te[kept], test)

    shipped_flags = res["variants"]["shipped"].pop("_flags")
    control_flags = res["variants"]["refit_all_columns"].pop("_flags")
    res["variants"]["refit_without_type"].pop("_flags")
    res["control_reproduces_shipped_flags"] = bool(np.array_equal(shipped_flags, control_flags))
    res["control_rows_differing_from_shipped"] = int((shipped_flags != control_flags).sum())
    OUT.write_text(json.dumps(res, indent=2))
    for name, v in res["variants"].items():
        d = v["by_type"].get("DEBIT", {})
        print(f"{name:20s} legit flagged {v['legit_flagged']:4d} / {v['legit_rows']} = {v['legit_flag_rate']:.4%}  "
              f"DEBIT {d.get('flagged')} / {d.get('legit_rows')} = {d.get('flag_rate', float('nan')):.4%} "
              f"(x{d.get('ratio_to_all_legit', float('nan')):.2f})  "
              f"range envelope {v['legit_flagged_by_range_envelope']}")
    print(f"control reproduces the shipped flags: {res['control_reproduces_shipped_flags']} "
          f"({res['control_rows_differing_from_shipped']} rows differ)")
    print(f"wrote {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
