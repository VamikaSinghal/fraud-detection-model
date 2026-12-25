"""Run the documented pipeline in a throw-away copy of the repository and collect what it wrote.

A workspace is `git archive HEAD` unpacked into a temporary directory: exactly the tracked files a fresh clone has,
with no data, no models and no `models/tuned_params.json`. Every pipeline step runs as its own process with the
workspace as working directory and `PYTHONPATH=<workspace>/src`, so `config.ROOT` is the workspace and nothing in the
real worktree is read or written. Steps run one at a time.

    $PY scripts/sprint/a15-reproducibility/ws.py --name literal --plan literal --rows 300000 \
        --work /path/to/scratch [--hashseed 123] [--threads 8] [--xgboost] [--keep]

Plans (the Makefile targets, with `uv run` replaced by the interpreter that runs this script):
- `literal`: the README quick start in the order it is printed, with the synthetic-data substitution the README
  gives (`make synth`, `make splits INPUT=data/raw/synthetic.csv`, "continue from make train"): train and evaluate
  BEFORE tune, then everything else.
- `tuned_first`: the same steps with `tune` moved before `train` (the order the baseline used).
- `core`: synth, splits, tune (3 trials), train, evaluate and the cheap trust modules; for determinism checks on a
  small dataset.
`--xgboost` makes xgboost loadable on this Mac by pointing the dynamic loader at the OpenMP runtime that ships inside
the scikit-learn wheel (DYLD_FALLBACK_LIBRARY_PATH); nothing is installed. It stands in for a machine where
`brew install libomp` was run, or for Linux, where the xgboost wheel normally ships its own runtime (not checked).

Output: `experiments/results/a15-reproducibility/runs/<name>/` with `snapshot.json` (sha256 of every file written,
prediction hashes of every saved model on the test split, step timings and exit codes) and copies of the small text
artifacts (models/*.json, reports/*.md, the five generated documents).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
RESULTS = REPO / "experiments" / "results" / "a15-reproducibility" / "runs"

TRUST = [  # `make trust`, in the Makefile's order
    ("attack", ["fraud_detection.adversarial", "--harden"]), ("calibrate", ["fraud_detection.calibration"]),
    ("drift", ["fraud_detection.drift"]), ("explain", ["fraud_detection.explain", "--global"]),
    ("fairness", ["fraud_detection.fairness"]), ("conformal", ["fraud_detection.conformal"]),
    ("safety_evals", ["fraud_detection.safety_evals"]), ("stability", ["fraud_detection.stability"]),
    ("uncertainty", ["fraud_detection.uncertainty"]), ("ood", ["fraud_detection.ood"]),
    ("counterfactual", ["fraud_detection.counterfactual"]), ("privacy", ["fraud_detection.privacy"]),
    ("replay", ["fraud_detection.replay"]), ("thresholds", ["fraud_detection.thresholds"]),
    ("policy", ["fraud_detection.policy"]), ("scorecard", ["fraud_detection.scorecard"]),
    ("confidence", ["fraud_detection.confidence"]), ("datasheet", ["fraud_detection.datasheet"]),
    ("lineage", ["fraud_detection.lineage"]), ("model_card", ["fraud_detection.model_card"]),
    ("threat_model", ["fraud_detection.threat_model"]), ("report", ["fraud_detection.report"]),
    ("site", ["fraud_detection.site"]),
]
AFTER_TRUST = [  # the rest of the quick start, in README order
    ("release", ["fraud_detection.release", "models/hardened.joblib"]),
    ("replay2", ["fraud_detection.replay"]), ("feedback", ["fraud_detection.feedback"]),
    ("poison", ["fraud_detection.poison"]), ("scorecard2", ["fraud_detection.scorecard"]),
    ("threat_model2", ["fraud_detection.threat_model"]), ("bench", ["fraud_detection.bench"]),
    ("site2", ["fraud_detection.site"]), ("lineage_strict", ["fraud_detection.lineage", "--strict"]),
]


def plan(name: str, rows: int) -> list[tuple[str, list[str]]]:
    synth = ("synth", ["fraud_detection.synth", "--rows", str(rows)])
    splits = ("splits", ["fraud_detection.data", "--input", "data/raw/synthetic.csv"])
    train, evaluate = ("train", ["fraud_detection.train"]), ("evaluate", ["fraud_detection.evaluate"])
    tune = ("tune", ["fraud_detection.tune"])
    middle = [("ablation", ["fraud_detection.ablation"]), ("experiments", ["fraud_detection.experiments"]),
              ("runs", ["fraud_detection.runlog"])]
    if name == "literal":
        return [synth, splits, train, evaluate, tune, *middle, *TRUST, *AFTER_TRUST]
    if name == "tuned_first":
        return [synth, splits, tune, train, evaluate, *middle, *TRUST, *AFTER_TRUST]
    if name == "core":
        cheap = {"calibrate", "conformal", "ood", "fairness", "thresholds", "policy", "drift", "attack", "stability",
                 "safety_evals", "counterfactual", "replay", "datasheet", "lineage", "model_card", "threat_model",
                 "report"}
        return [synth, splits, ("tune", ["fraud_detection.tune", "--n-iter", "3"]), train, evaluate,
                *[s for s in TRUST if s[0] in cheap]]
    if name == "reproduce":
        # `make reproduce`: tune before train, the candidate models named explicitly (so an installed OpenMP runtime
        # cannot add xgboost), every study before the documents, lineage (which the documents quote), the documents,
        # then the strict lineage check
        pinned = ("train", ["fraud_detection.train", "--models", "logistic_regression", "random_forest",
                            "hist_gradient_boosting"])
        documents = {"model_card", "threat_model", "report", "site", "lineage"}
        studies = [s for s in TRUST if s[0] not in documents]
        return [synth, splits, tune, pinned, evaluate, *middle[:2], *studies,
                ("release", ["fraud_detection.release", "models/hardened.joblib"]),
                ("feedback", ["fraud_detection.feedback"]), ("poison", ["fraud_detection.poison"]),
                ("bench", ["fraud_detection.bench"]), ("lineage", ["fraud_detection.lineage"]),
                ("model_card", ["fraud_detection.model_card"]), ("threat_model", ["fraud_detection.threat_model"]),
                ("report", ["fraud_detection.report"]), ("site", ["fraud_detection.site"]),
                ("lineage_strict", ["fraud_detection.lineage", "--strict"])]
    if name == "train_only":  # README order up to the first results table: no tuned parameters exist yet
        return [synth, splits, train, evaluate]
    if name == "tune_train_eval":  # the order that produced the committed numbers
        return [synth, splits, tune, train, evaluate]
    raise SystemExit(f"unknown plan {name}")


def make_workspace(dest: Path, ref: str = "HEAD") -> None:
    dest.mkdir(parents=True, exist_ok=False)
    archive = subprocess.run(["git", "archive", ref], cwd=REPO, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)


def child_env(ws: Path, hashseed: str | None, threads: str | None, xgboost: bool) -> dict:
    env = dict(os.environ, PYTHONPATH=str(ws / "src"), MPLBACKEND="Agg")
    if hashseed is not None:
        env["PYTHONHASHSEED"] = hashseed
    if threads is not None:
        env["OMP_NUM_THREADS"] = env["LOKY_MAX_CPU_COUNT"] = threads
    if xgboost:
        import sklearn

        env["DYLD_FALLBACK_LIBRARY_PATH"] = str(Path(sklearn.__file__).parent / ".dylibs")
    return env


def run_step(ws: Path, args: list[str], env: dict, log: Path) -> tuple[int, float]:
    t0 = time.time()
    with log.open("w") as f:
        rc = subprocess.run([sys.executable, "-m", *args], cwd=ws, env=env, stdout=f, stderr=subprocess.STDOUT)
    return rc.returncode, round(time.time() - t0, 1)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PREDICT = """
import hashlib, json, sys
from pathlib import Path
import joblib, pandas as pd
from fraud_detection import config, lineage
from fraud_detection.features import matrix
test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
out = {}
for p in sorted(config.MODELS_DIR.glob("*.joblib")):
    try:
        b = joblib.load(p)
        if not (isinstance(b, dict) and "model" in b and "columns" in b):
            out[p.name] = {"note": "not a model bundle"}
            continue
        proba = b["model"].predict_proba(matrix(b, test))[:, 1]
        out[p.name] = {"name": b.get("name"), "pred_sha256": hashlib.sha256(proba.tobytes()).hexdigest(),
                       "pred_mean": float(proba.mean()), "joblib_hash": joblib.hash(b["model"]),
                       "pickle_fingerprint": getattr(lineage, "pickle_fingerprint", lineage.model_fingerprint)(b),
                       "estimator_fingerprint": lineage.estimator_fingerprint(b),
                       "decision_fingerprint": lineage.decision_fingerprint(b),
                       "keys": sorted(b), "threshold": b.get("threshold")}
    except Exception as e:  # a bundle this code cannot score is recorded, not fatal
        out[p.name] = {"error": f"{type(e).__name__}: {e}"[:200]}
print(json.dumps(out))
"""


def collect(ws: Path, out: Path, env: dict, meta: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    patterns = ["data/raw/*.csv", "data/processed/*.parquet", "models/*", "reports/*.md", "reports/figures/*",
                "README.md", "REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md", "DATASHEET.md", "site/index.html",
                "runs/runs.jsonl"]
    for pat in patterns:
        for p in sorted(ws.glob(pat)):
            if p.is_file() and p.name != ".gitkeep":
                files[str(p.relative_to(ws))] = {"sha256": sha(p), "bytes": p.stat().st_size}
    for pat in ("models/*.json", "reports/*.md", "README.md", "REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md",
                "DATASHEET.md", "runs/runs.jsonl"):
        for p in ws.glob(pat):
            dest = out / p.relative_to(ws)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    preds = {}
    if (ws / "data/processed/test.parquet").exists():
        r = subprocess.run([sys.executable, "-c", PREDICT], cwd=ws, env=env, capture_output=True, text=True)
        preds = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-400:]}
    snap = {**meta, "files": files, "predictions": preds}
    (out / "snapshot.json").write_text(json.dumps(snap, indent=1))
    return snap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--rows", type=int, default=300_000)
    p.add_argument("--work", required=True, help="scratch directory for workspaces (outside the repository)")
    p.add_argument("--hashseed", default=None)
    p.add_argument("--threads", default=None)
    p.add_argument("--xgboost", action="store_true")
    p.add_argument("--keep", action="store_true", help="keep the workspace afterwards")
    p.add_argument("--stop-on-error", action="store_true")
    a = p.parse_args()
    ws = Path(a.work) / a.name
    if ws.exists():
        shutil.rmtree(ws)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    make_workspace(ws, head)  # the commit is read once, so the recorded commit is the one that was unpacked
    env = child_env(ws, a.hashseed, a.threads, a.xgboost)
    logs = RESULTS / a.name / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    steps = []
    for name, args in plan(a.plan, a.rows):
        rc, secs = run_step(ws, args, env, logs / f"{name}.log")
        steps.append({"step": name, "args": args, "rc": rc, "seconds": secs})
        print(f"{time.strftime('%H:%M:%S')} {a.name}: {name} rc={rc} {secs}s", flush=True)
        if rc != 0 and a.stop_on_error:
            break
    meta = {"name": a.name, "plan": a.plan, "rows": a.rows, "git_commit": head,
            "env": {k: env.get(k) for k in ("PYTHONHASHSEED", "OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT",
                                            "OPENBLAS_NUM_THREADS")},
            "xgboost_enabled": a.xgboost, "python": sys.version.split()[0], "steps": steps}
    collect(ws, RESULTS / a.name, env, meta)
    for f in logs.glob("*.log"):  # keep logs small
        text = f.read_text(errors="replace")
        if len(text) > 6000:
            f.write_text(text[:2000] + "\n...[truncated]...\n" + text[-3500:])
    if not a.keep:
        shutil.rmtree(ws)
    print(f"collected into {(RESULTS / a.name).relative_to(REPO)}")


if __name__ == "__main__":
    main()
