"""Can one row in a /predict/batch request change the features and decisions of the other rows?

Run from the worktree root (synthetic PaySim-shaped data, baseline model):
    $PY scripts/sprint/a13-security/batch_contamination.py [--trials 5] [--batch 500]

For each trial a random batch of `--batch` test rows (no labels sent) is scored through the API, then scored again
with one extra row put first. The extra row is otherwise an ordinary transaction (fresh origin and destination
accounts, so it shares no account with the batch) but carries one of:
  - amount=1e400     (valid JSON number syntax; Python parses it to +inf and `ge=0` admits it),
  - amount=1e308     (finite; it swamps the running sum the history features are differences of),
  - step=10**17      (huge but harmless: the int64 sort key wraps, but no two accounts' key ranges meet),
  - step=2**62-2     (sequence.add_history sorts on codes * (max step + 2) + step in int64; with max step + 2 =
                      2**62 every fourth account gets the same key base, so accounts count each other's rows),
  - step=2**63-3     (max step + 2 = 2**63 - 1: even-numbered accounts' key bases are 2 apart; counts go negative),
  - a control row with ordinary values (shows how much history features alone move other rows' decisions).
`step` has no upper bound in the API schema, so all of these are accepted with 200 by the API as found.
The comparison is over the ORIGINAL rows only: how many of their engineered features became non-finite, how many of
their history features changed, and how many decisions changed. Account history is computed from the batch itself
(audit AUD-25), so even the control row may change the history of rows that share its accounts; the control
measures that baseline effect.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection import api, config
from fraud_detection.features import matrix

COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
        "newbalanceDest"]
COUNTS = ["dest_prior_txns", "dest_prior_txns_24h", "orig_prior_txns", "orig_prior_txns_24h", "destIsNew"]
AMOUNTS = ["dest_prior_amount", "orig_prior_amount"]


def _changed_counts(X: pd.DataFrame, X0: pd.DataFrame) -> pd.Series:
    cols = [c for c in COUNTS if c in X.columns]
    return (X[cols].fillna(-1) != X0[cols].fillna(-1)).any(axis=1)


def _changed_amounts(X: pd.DataFrame, X0: pd.DataFrame) -> pd.Series:
    """Beyond float rounding: a different running-sum order moves these by ~1e-10, which is not a change."""
    cols = [c for c in AMOUNTS if c in X.columns]
    a, b = X[cols].to_numpy(dtype=float), X0[cols].to_numpy(dtype=float)
    return pd.Series((~np.isclose(a, b, rtol=1e-6, atol=1e-6)).any(axis=1), index=X.index)


def _post(client, rows: list[dict] | str):
    body = rows if isinstance(rows, str) else json.dumps(rows)
    return client.post("/predict/batch", content=body.encode(), headers={"content-type": "application/json"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--out", default="experiments/results/a13-security/batch_contamination.json")
    a = p.parse_args()
    tmp = Path(tempfile.mkdtemp())
    api.requests_log_path = lambda: tmp / "requests.jsonl"  # keep runs/ untouched
    client = TestClient(api.app, raise_server_exceptions=False)
    bundle = api.get_bundle()
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    poison_rows = {
        "control (ordinary row)": {},
        "amount=1e400": {"amount": "Infinity"},
        "amount=1e308": {"amount": 1e308},
        "step=10**17": {"step": 10**17},
        "step=2**62-2": {"step": 2**62 - 2},
        "step=2**63-3": {"step": 2**63 - 3},
    }
    results = []
    for seed in range(a.trials):
        rng = np.random.default_rng(seed)
        batch = test.iloc[rng.choice(len(test), a.batch, replace=False)][COLS].reset_index(drop=True)
        rows = batch.to_dict(orient="records")
        clean = _post(client, rows)
        assert clean.status_code == 200, clean.text[:300]
        clean_dec = [r["decision"] for r in clean.json()]
        X_clean = matrix(bundle, batch)
        template = dict(rows[0], nameOrig="C999999999", nameDest="C999999998")
        for label, edit in poison_rows.items():
            extra = dict(template, **{k: v for k, v in edit.items() if v != "Infinity"})
            body = json.dumps([extra] + rows)
            if edit.get("amount") == "Infinity":
                body = body.replace('"amount": ' + json.dumps(extra["amount"]), '"amount": 1e400', 1)
            r = _post(client, body)
            row = {"seed": seed, "poison": label, "status": r.status_code}
            if r.status_code == 200:
                dec = [x["decision"] for x in r.json()[1:]]
                df = pd.DataFrame([dict(extra, amount=float("inf")) if edit.get("amount") == "Infinity" else extra]
                                  + rows)
                X = matrix(bundle, df).iloc[1:].reset_index(drop=True)
                row.update({
                    "rows_with_nonfinite_features": int((~np.isfinite(X.to_numpy(dtype=float))).any(axis=1).sum()),
                    "rows_with_changed_history_counts": int(_changed_counts(X, X_clean).sum()),
                    "rows_with_changed_history_amounts": int(_changed_amounts(X, X_clean).sum()),
                    "clean_new_destination_share": float((X_clean["dest_prior_txns"] == 0).mean()),
                    "poisoned_new_destination_share": float((X["dest_prior_txns"] == 0).mean()),
                    "min_dest_prior_txns": float(X["dest_prior_txns"].min()),
                    "decisions_clean": pd.Series(clean_dec).value_counts().to_dict(),
                    "decisions_poisoned": pd.Series(dec).value_counts().to_dict(),
                    "decisions_changed": int(sum(x != y for x, y in zip(dec, clean_dec, strict=True))),
                    "legit_to_other": int(sum(x == "legit" and y != "legit" for x, y in zip(clean_dec, dec,
                                                                                            strict=True))),
                    "other_to_legit": int(sum(x != "legit" and y == "legit" for x, y in zip(clean_dec, dec,
                                                                                            strict=True))),
                })
            results.append(row)
            print(row)
    summary = {}
    for label in poison_rows:
        rs = [r for r in results if r["poison"] == label and r["status"] == 200]
        summary[label] = {
            "trials_ok": len(rs), "trials_total": a.trials,
            "statuses": sorted({r["status"] for r in results if r["poison"] == label}),
            "mean_rows_nonfinite": float(np.mean([r["rows_with_nonfinite_features"] for r in rs])) if rs else None,
            "mean_rows_history_counts_changed": float(np.mean([r["rows_with_changed_history_counts"] for r in rs]))
            if rs else None,
            "mean_rows_history_amounts_changed": float(np.mean([r["rows_with_changed_history_amounts"] for r in rs]))
            if rs else None,
            "mean_new_destination_share_clean": float(np.mean([r["clean_new_destination_share"] for r in rs]))
            if rs else None,
            "mean_new_destination_share_poisoned": float(np.mean([r["poisoned_new_destination_share"] for r in rs]))
            if rs else None,
            "decisions_changed_per_trial": [r["decisions_changed"] for r in rs],
            "decisions_clean_total": {d: int(sum(r["decisions_clean"].get(d, 0) for r in rs))
                                      for d in ("legit", "review", "fraud")},
            "decisions_poisoned_total": {d: int(sum(r["decisions_poisoned"].get(d, 0) for r in rs))
                                         for d in ("legit", "review", "fraud")},
            "legit_to_other_per_trial": [r["legit_to_other"] for r in rs],
            "other_to_legit_per_trial": [r["other_to_legit"] for r in rs],
        }
    out = {"data": config.data_source(), "batch_rows": a.batch, "trials": a.trials, "seeds": list(range(a.trials)),
           "results": results, "summary": summary}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
