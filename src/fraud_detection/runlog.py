"""Append-only experiment log. Every `fraud-train` run records what was trained, on what, and how it did."""

import argparse
import json
import subprocess
from datetime import UTC, datetime

from fraud_detection import config


def runs_path():
    return config.ROOT / "runs" / "runs.jsonl"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def record(**fields) -> dict:
    entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "git_sha": git_sha(),
             "data": config.data_source(), **fields}
    runs_path().parent.mkdir(parents=True, exist_ok=True)
    with runs_path().open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load() -> list[dict]:
    if not runs_path().exists():
        return []
    return [json.loads(line) for line in runs_path().read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", type=int, default=10)
    a = p.parse_args()
    runs = load()[-a.n:]
    if not runs:
        print("no runs yet")
        return
    print(f"{'time':20s} {'sha':8s} {'best':24s} {'val PR-AUC':>10s} {'features':>8s} {'train rows':>10s}")
    for r in runs:
        best = r.get("best", "?")
        ap = r.get("models", {}).get(best, {}).get("val_pr_auc", float("nan"))
        print(f"{r['time'][:19]:20s} {r['git_sha']:8s} {best:24s} {ap:10.4f} {r.get('n_features', 0):8d} "
              f"{r.get('n_train', 0):10,d}")


if __name__ == "__main__":
    main()
