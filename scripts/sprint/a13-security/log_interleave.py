"""Do concurrent writers to runs/requests.jsonl interleave and corrupt lines?

Run from the worktree root (synthetic data, baseline model):
    $PY scripts/sprint/a13-security/log_interleave.py [--threads 8] [--rows 2000] [--trials 5]

FastAPI runs the sync /predict handlers in a thread pool, so several requests can be inside `api._log` at once,
each with its own buffered file object in append mode. Each buffer is flushed in pieces of about 8 KiB that need
not end on a line boundary. This script calls `api._log` from `--threads` threads released together by a barrier
and counts log lines that are not valid JSON, and rows lost or duplicated. It also checks whether every line is
valid strict JSON (no NaN / Infinity tokens, which Python writes but RFC 8259 parsers reject).
"""

import argparse
import json
import tempfile
import threading
from pathlib import Path

import pandas as pd

from fraud_detection import api, config
from fraud_detection.features import matrix

COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
        "newbalanceDest"]


def _strict(line: str) -> bool:
    def bad(token):
        raise ValueError(token)

    try:
        json.loads(line, parse_constant=bad)
        return True
    except ValueError:
        return False


def trial(threads: int, rows: int, X: pd.DataFrame, path: Path) -> dict:
    path.unlink(missing_ok=True)
    api.requests_log_path = lambda: path
    scored = [{"fraud_probability": 0.1, "decision": "legit", "ensemble_std": None}] * len(X)
    barrier = threading.Barrier(threads)

    def go():
        barrier.wait()
        api._log(X, scored)

    ts = [threading.Thread(target=go) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    lines = path.read_text().splitlines()
    bad = sum(1 for line in lines if not _parses(line))
    return {"threads": threads, "rows_per_writer": rows, "lines": len(lines), "expected": threads * rows,
            "unparseable": bad, "non_strict_json": sum(1 for line in lines if _parses(line) and not _strict(line))}


def _parses(line: str) -> bool:
    try:
        json.loads(line)
        return True
    except json.JSONDecodeError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--out", default="experiments/results/a13-security/log_interleave.json")
    a = p.parse_args()
    bundle = api.get_bundle()
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(a.rows)[COLS]
    X = matrix(bundle, test)
    tmp = Path(tempfile.mkdtemp()) / "requests.jsonl"
    results = [trial(a.threads, a.rows, X, tmp) for _ in range(a.trials)]
    for r in results:
        print(r)
    out = {"data": config.data_source(), "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
