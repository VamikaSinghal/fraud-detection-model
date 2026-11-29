"""Score fresh files (and the shipped validation/test splits) with every model (sprint a09-fairness).

Synthetic PaySim-shaped data only. Writes compact frames to the cache (see common.py):
- p_m0 .. p_m4: raw scores of the shipped model and the four replicates;
- for the shipped model (unless --light): pc_m0 calibrated probability, ood_m0 the OOD flag, dec_m0 the deployed
  three-way decision (0 allow, 1 review, 2 block; OOD forces review), pf_m0 the raw score with the type flipped
  TRANSFER <-> CASH_OUT (NaN for other types);
- gaming_<name>.parquet (frauds only, unless --light): the shipped model's raw score after the fraud's amount is
  capped at each fitted amount-band edge (it then lands in band k), booked consistently: the origin keeps the rest of
  its balance, the destination is rebooked by the bank's rule of the original (adversarial._rebook_dest).

    $PY scripts/sprint/a09-fairness/score_fresh.py --shipped
    $PY scripts/sprint/a09-fairness/score_fresh.py --seeds 101 102 103 104
    $PY scripts/sprint/a09-fairness/score_fresh.py --seeds 201 202 203 204 --light
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import calibration, config, ood
from fraud_detection.adversarial import _rebook_dest
from fraud_detection.features import DROP_BEFORE_SCORING, engineer, matrix, to_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FLIP = {"TRANSFER": "CASH_OUT", "CASH_OUT": "TRANSFER"}


def amount_capped(frauds: pd.DataFrame, cap: float) -> pd.DataFrame:
    out = frauds.copy()
    cap = np.floor(cap * 100) / 100  # in cents, at or below the edge, so the row lands in the band the edge closes
    out["amount"] = np.minimum(out["amount"].to_numpy(), cap).round(2)
    out["newbalanceOrig"] = (out["oldbalanceOrg"] - out["amount"]).clip(lower=0).round(2)
    return _rebook_dest(frauds, out)


def score(df: pd.DataFrame, models: dict, edges: dict, light: bool) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    out = common.compact(df)
    base, _ = to_matrix(engineer(df.drop(columns=[c for c in DROP_BEFORE_SCORING if c in df.columns])))
    for key, b in models.items():
        X = base.reindex(columns=b["columns"], fill_value=0).astype(float)  # = features.matrix(b, df), built once
        out[f"p_{key}"] = b["model"].predict_proba(X)[:, 1]
        if key != "m0" or light:
            continue
        out["pc_m0"] = b["calibrator"].predict(out["p_m0"].to_numpy())
        _, is_ood = ood.flag(b, X)
        dec = calibration.decide(out["pc_m0"].to_numpy(), b["cost_threshold"], b["review_band"])
        dec = np.where(is_ood, "review", dec)
        out["ood_m0"] = is_ood
        out["dec_m0"] = pd.Series(dec).map(common.DECISION_CODES).to_numpy(dtype=np.int8)
        tc = df["type"].astype(str).isin(FLIP).to_numpy()
        flipped = df.loc[tc].copy()
        flipped["type"] = flipped["type"].astype(str).map(FLIP)
        pf = np.full(len(df), np.nan)
        pf[tc] = b["model"].predict_proba(matrix(b, flipped))[:, 1]
        out["pf_m0"] = pf
    gaming = None
    if not light:
        b = models["m0"]
        fr = df[df[config.TARGET] == 1]
        gaming = pd.DataFrame({"row": fr.index.to_numpy(), "amount": fr["amount"].to_numpy()})
        for k, edge in enumerate(edges["amount_band"], start=1):
            gaming[f"pa{k}_m0"] = b["model"].predict_proba(matrix(b, amount_capped(fr, edge)))[:, 1]
            gaming[f"amount{k}"] = np.minimum(fr["amount"].to_numpy(), np.floor(edge * 100) / 100)
    return out, gaming


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--shipped", action="store_true", help="score data/processed val and test")
    ap.add_argument("--light", action="store_true", help="raw scores only (validation-draw files)")
    a = ap.parse_args()
    t0 = time.time()
    models = {"m0": common.load_shipped(), **{f"m{s}": common.load_replicate(s) for s in common.TRAIN_SEEDS}}
    edges = common.shipped_edges()
    jobs = [(f"shipped_{n}", lambda n=n: pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet").reset_index(drop=True))
            for n in (("val", "test") if a.shipped else ())]
    jobs += [(f"fresh_{s}", lambda s=s: common.processed(s)) for s in a.seeds]
    for name, load in jobs:
        df = load()
        out, gaming = score(df, models, edges, a.light)
        if name.startswith("shipped"):  # the shared feature matrix gives exactly what features.matrix gives
            assert np.array_equal(out["p_m0"].to_numpy(), models["m0"]["model"].predict_proba(
                matrix(models["m0"], df))[:, 1]), name
        out.to_parquet(common.CACHE / f"{name}.parquet", index=False)
        if gaming is not None:
            gaming.to_parquet(common.CACHE / f"gaming_{name}.parquet", index=False)
        print(f"{name}: {len(out):,} rows, {int(out[config.TARGET].sum())} frauds, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
