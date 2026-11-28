"""Is PR-AUC on a 58-fraud test split a biased estimate of the model's PR-AUC on new data?

Average precision is a ratio statistic; with few positives its expectation need not equal the large-sample value.
The shipped model scores the pooled fresh draws (seeds 101-103, 900,000 rows, about 1,170 frauds) once; the pool is
then cut into disjoint, random 45,000-row chunks (the test split's size, about 58 frauds each) and AP is computed per
chunk. Mean chunk AP minus pool AP is the small-sample bias of the published estimator; the spread of chunk APs is
its sampling error. Recall at the shipped threshold is a mean, so it is unbiased and serves as a control.
SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_ap_bias.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import fresh_draw, matrix, write
from sklearn.metrics import average_precision_score

from fraud_detection import config

CHUNK = 45_000


def main():
    t0 = time.time()
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    ps, ys = [], []
    for s in (101, 102, 103):
        X, y = matrix(fresh_draw(s), b["columns"])
        ps.append(b["model"].predict_proba(X)[:, 1]); ys.append(y)
    p, y = np.concatenate(ps), np.concatenate(ys)
    pool_ap = float(average_precision_score(y, p))
    pool_rec = float((p >= b["threshold"])[y == 1].mean())
    rows = []
    rng = np.random.default_rng(0)
    for rep in range(5):  # five random partitions of the pool into 20 chunks each
        order = rng.permutation(len(y))
        for k in range(len(y) // CHUNK):
            i = order[k * CHUNK:(k + 1) * CHUNK]
            if y[i].sum() == 0:
                continue
            rows.append({"partition": rep, "chunk": k, "frauds": int(y[i].sum()),
                         "ap": float(average_precision_score(y[i], p[i])),
                         "recall": float((p[i] >= b["threshold"])[y[i] == 1].mean())})
    df = pd.DataFrame(rows)
    out = {"data": "synthetic PaySim-shaped: fresh draws 101-103 scored by the shipped model",
           "pool_rows": int(len(y)), "pool_frauds": int(y.sum()), "pool_pr_auc": pool_ap, "pool_recall": pool_rec,
           "chunks": int(len(df)), "chunk_frauds_mean": float(df.frauds.mean()),
           "chunk_pr_auc_mean": float(df.ap.mean()), "chunk_pr_auc_sd": float(df.ap.std()),
           "chunk_pr_auc_bias": float(df.ap.mean() - pool_ap),
           "chunk_pr_auc_bias_by_partition": [float(v - pool_ap) for v in df.groupby("partition").ap.mean()],
           "chunk_pr_auc_median": float(df.ap.median()),
           "chunk_pr_auc_p2.5_p97.5": [float(df.ap.quantile(0.025)), float(df.ap.quantile(0.975))],
           "share_chunks_below_pool": float((df.ap < pool_ap).mean()),
           "chunk_recall_mean": float(df.recall.mean()), "chunk_recall_bias": float(df.recall.mean() - pool_rec),
           "chunk_recall_sd": float(df.recall.std()), "runtime_s": round(time.time() - t0, 1)}
    print(out)
    print("wrote", write("ap_small_sample_bias", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
