"""Do values the API accepts still move the history features of other rows in a batch? (SEC-03 residual)

Run from the worktree root (synthetic PaySim-shaped data, baseline model), against the src/ on PYTHONPATH:
    $PY scripts/sprint/a13-security/residual_check.py --label head \
        --out experiments/results/a13-security/verification/residual_head.json
    bash scripts/sprint/a13-security/at_commit.sh c23c827 scripts/sprint/a13-security/residual_check.py \
        --label c23c827 --out $PWD/experiments/results/a13-security/verification/residual_c23c827.json

The fix bounded money fields at 1e15 (api.MAX_MONEY). The independent verifier found that on the code the review ran
(sequence.add_history took the prior amount as a difference of two entries of one running sum over every account),
amounts within that bound still changed other accounts' prior amounts by floating-point cancellation, without
changing a decision in its three API batches. This script measures that for the code on PYTHONPATH.

For each seed, a random batch of `--batch` test rows (no labels sent) is scored alone and then with `k` extra rows
put first, for each k in `--extra`. Every extra row is an ordinary transaction with amount, oldbalanceOrg and
newbalanceDest of 1e15 (the largest value the fixed API accepts), on its own fresh origin and destination accounts,
so it shares no account with the batch. Over the ORIGINAL rows only, it counts rows whose engineered history
features differ at all (exact comparison: a different rounding is a difference), the largest absolute change of a
prior amount, and the decisions that changed; decisions come from POST /predict/batch when the batch fits in the
API's 1,000 rows, otherwise only features are compared (the CLI scorer has no row limit).
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection import api, config
from fraud_detection.features import engineer

COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
        "newbalanceDest"]
HISTORY = ["dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h", "orig_prior_txns", "orig_prior_amount",
           "orig_prior_txns_24h"]
AMOUNTS = ["dest_prior_amount", "orig_prior_amount"]
BIG = 1e15
API_MAX_ROWS = 1000


def _extra_rows(template: dict, k: int) -> list[dict]:
    return [dict(template, amount=BIG, oldbalanceOrg=BIG, newbalanceOrig=0.0, oldbalanceDest=0.0, newbalanceDest=BIG,
                 nameOrig=f"C9{i:08d}", nameDest=f"C8{i:08d}") for i in range(k)]


def _history(rows: list[dict]) -> pd.DataFrame:
    return engineer(pd.DataFrame(rows))[HISTORY].reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True, help="which code this is (a commit, or 'head')")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch", type=int, nargs="+", default=[300, 500, 999])
    p.add_argument("--extra", type=int, nargs="+", default=[1, 50, 500])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tmp = Path(tempfile.mkdtemp())
    api.requests_log_path = lambda: tmp / "requests.jsonl"  # keep runs/ untouched
    client = TestClient(api.app, raise_server_exceptions=False)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    src = Path(api.__file__).resolve().parents[1]
    results = []
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        for n in a.batch:
            batch = test.iloc[rng.choice(len(test), n, replace=False)][COLS].reset_index(drop=True)
            rows = batch.to_dict(orient="records")
            h0 = _history(rows)
            clean = client.post("/predict/batch", json=rows) if n <= API_MAX_ROWS else None
            for k in a.extra:
                extra = _extra_rows(rows[0], k)
                h = _history(extra + rows).iloc[k:].reset_index(drop=True)
                diff = (h[AMOUNTS] - h0[AMOUNTS]).abs().to_numpy()
                row = {"seed": seed, "batch_rows": n, "extra_rows": k,
                       "rows_with_any_history_change": int((h != h0).any(axis=1).sum()),
                       "rows_with_changed_prior_amount": int((h[AMOUNTS] != h0[AMOUNTS]).any(axis=1).sum()),
                       "rows_with_changed_prior_counts": int((h.drop(columns=AMOUNTS) != h0.drop(columns=AMOUNTS))
                                                             .any(axis=1).sum()),
                       "max_abs_prior_amount_change": float(np.nanmax(diff)) if diff.size else 0.0,
                       "rows_with_nonzero_prior_amount": int((h0[AMOUNTS] != 0).any(axis=1).sum())}
                if clean is not None and n + k <= API_MAX_ROWS:
                    r = client.post("/predict/batch", json=extra + rows)
                    row["api_status"] = r.status_code
                    if r.status_code == 200 and clean.status_code == 200:
                        before = [x["decision"] for x in clean.json()]
                        after = [x["decision"] for x in r.json()[k:]]
                        row["decisions_changed"] = int(sum(x != y for x, y in zip(before, after, strict=True)))
                        row["decisions_clean"] = pd.Series(before).value_counts().to_dict()
                results.append(row)
                print(row, flush=True)
    try:
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except OSError:
        head = None
    # relative to the working directory: "src" both here and inside at_commit.sh's temporary export
    out = {"label": a.label, "src": os.path.relpath(src), "git_head_of_src": head, "data": config.data_source(),
           "extra_row": {"amount": BIG, "oldbalanceOrg": BIG, "newbalanceDest": BIG, "accounts": "fresh, one each"},
           "comparison": "original rows only; exact inequality of engineered history features",
           "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
