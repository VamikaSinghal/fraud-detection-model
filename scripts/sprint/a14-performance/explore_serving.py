"""First look at where a served decision spends its time (exploratory; `profile_serving.py` is the recorded run).

Run from the worktree root:  $PY scripts/sprint/a14-performance/explore_serving.py
"""

import cProfile
import io
import os
import pstats
import time

os.environ["FRAUD_LOG_REQUESTS"] = "0"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from fraud_detection import api, config, ood  # noqa: E402
from fraud_detection.features import engineer, matrix  # noqa: E402
from fraud_detection.predict import score  # noqa: E402


def med(f, n=30, warm=3):
    for _ in range(warm):
        f()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 3), round(float(np.percentile(t, 95)), 3)


def main():
    bundle = api.get_bundle()
    ens = api.get_ensemble()
    print("model", bundle["name"], type(bundle["model"]).__name__, "keys", list(bundle.keys()))
    det = bundle["ood"]["detector"]
    print("ood detector n_jobs", det.n_jobs, "n_estimators", det.n_estimators)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest"]
    for n in (1, 100, 1000):
        df = test[cols].sample(n=n, random_state=0).reset_index(drop=True)
        df["type"] = df["type"].astype(str)
        X = matrix(bundle, df)
        Xn = X.to_numpy(dtype=float)
        m = bundle["model"]
        raw = np.random.default_rng(0).random(n)
        print(f"--- n={n} (median ms, p95 ms)")
        print("engineer", med(lambda: engineer(df)))
        print("matrix", med(lambda: matrix(bundle, df)))
        print("predict_proba", med(lambda: m.predict_proba(X)))
        print("calibrator", med(lambda: bundle["calibrator"].predict(raw)))
        print("ood.flag", med(lambda: ood.flag(bundle, X)))
        print("  IF score_samples", med(lambda: det.score_samples(Xn)))
        print("  range_violations", med(lambda: ood.range_violations(bundle["ood"]["bounds"], X).any(axis=1)))
        print("score()", med(lambda: score(df, bundle)))
        if ens is not None:
            print("ensemble", len(ens["members"]), med(lambda: np.column_stack(
                [mm.predict_proba(X.reindex(columns=ens["columns"], fill_value=0))[:, 1]
                 for mm in ens["members"]]).std(1)))
        txns = [api.Transaction(**r) for r in df.to_dict(orient="records")]
        print("api._score", med(lambda: api._score(txns, False), n=20))
    client = TestClient(api.app)
    df = test[cols].sample(n=20, random_state=1)
    df["type"] = df["type"].astype(str)
    rows = df.to_dict(orient="records")
    for r in rows:
        r["step"] = int(r["step"])
    print("HTTP /predict", med(lambda: client.post("/predict", json=rows[0]), n=40))
    print("HTTP /health", med(lambda: client.get("/health"), n=40))
    print("HTTP /predict?explain", med(lambda: client.post("/predict?explain=true", json=rows[0]), n=15))
    pr = cProfile.Profile()
    pr.enable()
    for i in range(40):
        client.post("/predict", json=rows[i % 20])
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(60)
    print(s.getvalue()[:9000])


if __name__ == "__main__":
    main()
