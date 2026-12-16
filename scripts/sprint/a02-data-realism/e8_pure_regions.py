"""E8. How much fraud sits in a region with no legitimate row at all? A model-free realism measure.

    $PY scripts/sprint/a02-data-realism/e8_pure_regions.py

For each single feature, the largest share of frauds a one-sided threshold isolates with zero false positives on the
whole data set (frauds strictly above the largest legit value, or strictly below the smallest). This describes the
data, not a model: there is no split and nothing is fitted. Compared with the generator's two-column identity
`oldbalanceDest > 0 and newbalanceDest == oldbalanceDest`.

Data: synthetic PaySim-shaped (default and harder generator, seed 42, model features computed as the pipeline does)
and ULB credit card (real anonymized; V1-V28 and Amount), read from the local checksum-locked copy.
Writes experiments/results/a02-data-realism/e8_pure_regions.json.
"""

import time

import common as C
import numpy as np
import pandas as pd


def pure_share(X: pd.DataFrame, y: np.ndarray) -> dict:
    out = {}
    legit, fraud = X[y == 0], X[y == 1]
    for c in X.columns:
        lo, hi = legit[c].min(), legit[c].max()
        f = fraud[c].to_numpy(dtype=float)
        out[c] = float(max((f > hi).mean(), (f < lo).mean()))
    best = max(out, key=out.get)
    return {"best_feature": best, "best_zero_fp_recall": out[best],
            "top5": dict(sorted(out.items(), key=lambda kv: -kv[1])[:5]), "n_frauds": int(y.sum())}


def synthetic(variant: str) -> dict:
    full = C.prepared(variant, 42)
    (X, y), = C.matrices(full)
    res = pure_share(X, y)
    sig = ((full["oldbalanceDest"] > 0) & (full["newbalanceDest"] == full["oldbalanceDest"])).to_numpy()
    res["R_dest"] = {"frauds": int((sig & (y == 1)).sum()), "legit": int((sig & (y == 0)).sum()),
                     "zero_fp_recall": float(sig[y == 1].mean()) if not (sig & (y == 0)).any() else 0.0}
    return res


def main():
    from fraud_detection.benchmark.loaders import load

    t0 = time.time()
    res = {"synthetic_default": synthetic("default"), "synthetic_harder": synthetic("harder")}
    df = load("ulb_creditcard")
    feats = [f"raw__V{i}" for i in range(1, 29)] + ["amount"]
    res["ulb_creditcard_real_anonymized"] = pure_share(df[feats].astype(float), df["label"].to_numpy())
    res["seconds"] = round(time.time() - t0, 1)
    print({k: (v["best_feature"], round(v["best_zero_fp_recall"], 4), v.get("R_dest")) for k, v in res.items()
           if isinstance(v, dict)})
    C.save("e8_pure_regions.json", res)


if __name__ == "__main__":
    main()
