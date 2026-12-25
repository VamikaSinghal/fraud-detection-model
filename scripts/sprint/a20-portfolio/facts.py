"""Facts the portfolio review cites, re-measured from this worktree's artifacts and source tree.

1. The deployed decision on the test split: `predict.score` (isotonic calibrator -> cost threshold + review band ->
   legit / review / fraud, OOD forces review) with models/best.joblib, by class. AUD-09 reported these numbers at the
   audit commit; this re-measures them with the current code.
2. The generator's bookkeeping signature (A02): `oldbalanceDest > 0 and newbalanceDest == oldbalanceDest`, counted
   on the raw synthetic CSV by class.
3. How big the project is: source, test and document lines, modules, console scripts, Makefile targets, reports,
   README length and its hand-written claims table. Counted from git at a sprint commit, so the documents, tests and
   records this branch adds are not counted: --size-at, default 94907c2, the sprint head this branch had merged when
   the committed facts.json was measured (measure.sh then passed SIZE_AT=worktree-sprint, which was 94907c2). The
   branch itself started from 31ce390.

Synthetic PaySim-shaped data only. Writes experiments/results/a20-portfolio/facts.json (or --out) and prints it.
Running it without --out overwrites the committed record; give --out a scratch path to compare with it.

Usage (from the worktree root): $PY scripts/sprint/a20-portfolio/facts.py [--size-at COMMIT] [--out PATH]
"""

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection import config
from fraud_detection.predict import score

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments" / "results" / "a20-portfolio" / "facts.json"
BASE = "94907c2"  # the sprint head whose tracked files the committed facts.json counts


def deployed_decision() -> dict:
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    s = score(test, bundle)
    y = test[config.TARGET].to_numpy()
    tab = pd.crosstab(pd.Series(y, name="isFraud"), s["decision"]).reindex(columns=["fraud", "review", "legit"],
                                                                             fill_value=0)
    frauds = int((y == 1).sum())
    blocked_fraud = int(tab.loc[1, "fraud"])
    raw_flag = s["is_fraud_pred"].to_numpy() == 1
    by_class = {("fraud" if k == 1 else "legit"): {c: int(v) for c, v in row.items()} for k, row in tab.iterrows()}
    return {
        "rows": len(test), "frauds": frauds, "by_class": by_class,
        "auto_block_recall": round(blocked_fraud / frauds, 4),
        "auto_block_precision": round(blocked_fraud / max(int(tab["fraud"].sum()), 1), 4),
        "review_share": round(float((s["decision"] == "review").mean()), 4),
        "review_rows": int((s["decision"] == "review").sum()),
        "ood_review_rows": int(s["is_ood"].sum()) if "is_ood" in s else None,
        "fraud_allowed": int(tab.loc[1, "legit"]),
        "raw_threshold": {"threshold": round(float(bundle["threshold"]), 4),
                          "recall": round(float(raw_flag[y == 1].mean()), 4),
                          "precision": round(float(y[raw_flag].mean()), 4),
                          "flagged": int(raw_flag.sum())},
        "review_band": [round(float(b), 4) for b in bundle.get("review_band", [])],
        "model_bundle": "models/best.joblib",
    }


def bookkeeping_signature() -> dict:
    raw = pd.read_csv(config.RAW_DIR / "synthetic.csv")
    rule = (raw["oldbalanceDest"] > 0) & (raw["newbalanceDest"] == raw["oldbalanceDest"])
    y = raw[config.TARGET] == 1
    return {"rule": "oldbalanceDest > 0 and newbalanceDest == oldbalanceDest", "file": "data/raw/synthetic.csv",
            "rows": len(raw), "frauds": int(y.sum()), "legit": int((~y).sum()),
            "fires_on_frauds": int((rule & y).sum()), "fires_on_legit": int((rule & ~y).sum())}


def tracked(commit: str) -> dict[str, int]:
    """Line count of every text file tracked at `commit` (read from git, so files added later do not count)."""
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    keep = [n for n in names if n.endswith((".py", ".md", ".json")) or n in ("Makefile", "pyproject.toml")]
    out = {}
    for n in keep:
        if n.endswith(".json") and not n.startswith("experiments/registry/"):
            continue
        blob = subprocess.run(["git", "show", f"{commit}:{n}"], cwd=ROOT, capture_output=True, check=True).stdout
        out[n] = len(blob.decode(errors="replace").splitlines())
    return out


def show(commit: str, name: str) -> str:
    return subprocess.run(["git", "show", f"{commit}:{name}"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout


def size(commit: str) -> dict:
    """The size of the project at `commit` (default: the commit this branch started from), so that this branch's own
    documents, tests and records are not counted."""
    files = tracked(commit)
    total = lambda names: sum(files[n] for n in names)  # noqa: E731
    src = [n for n in files if n.startswith("src/fraud_detection/") and n.endswith(".py")]
    tests = [n for n in files if re.fullmatch(r"tests/[^/]+\.py", n)]
    docs = [n for n in files if n.startswith("docs/") and n.endswith(".md")]
    top_docs = [n for n in ("README.md", "REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md", "DATASHEET.md",
                            "ARCHITECTURE.md", "SPEC.md") if n in files]
    reports = [n for n in files if re.fullmatch(r"reports/[^/]+\.md", n)]
    py = tomllib.loads(show(commit, "pyproject.toml"))
    targets = sorted(set(re.findall(r"^([a-z][a-z-]*):", show(commit, "Makefile"), flags=re.M)))
    readme = show(commit, "README.md").splitlines()
    table_rows = [ln for ln in readme if ln.startswith("| ") and not ln.startswith("| Question") and
                  not ln.startswith("|---") and not ln.startswith("| Dataset")]
    sprint_tests = [t for t in tests if Path(t).name.startswith("test_sprint_") or
                    Path(t).name == "test_audit_regressions.py"]
    return {
        "commit": subprocess.run(["git", "rev-parse", "--short=7", commit], cwd=ROOT, capture_output=True, text=True,
                                 check=True).stdout.strip(),
        "src_modules": len([n for n in src if Path(n).name != "__init__.py"]),
        "src_top_level_modules": len([n for n in src if n.count("/") == 2 and Path(n).name != "__init__.py"]),
        "src_lines": total(src),
        "test_files": len(tests), "test_lines": total(tests),
        "audit_and_sprint_test_files": len(sprint_tests),
        "docs_markdown_files": len(docs), "docs_lines": total(docs),
        "top_level_document_lines": total(top_docs),
        "reports_markdown_files": len(reports),
        "console_scripts": len(py["project"]["scripts"]),
        "makefile_targets": len(targets),
        "readme_lines": len(readme),
        "readme_table_rows": len(table_rows),
        "adr_files": len([n for n in docs if re.fullmatch(r"docs/adr/0[^/]*\.md", n)]),
        "registry_records": len([n for n in files if re.fullmatch(r"experiments/registry/[^/]+/[^/]+\.json", n)]),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size-at", default=BASE, help="commit whose tracked files are counted for the size section")
    p.add_argument("--out", type=Path, default=OUT, help="where to write the JSON (default: the committed record)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    res = {"data": "synthetic PaySim-shaped (fraud_detection.synth, 300,000 rows, seed 42); random 70/15/15 split",
           "deployed_decision": deployed_decision(), "bookkeeping_signature": bookkeeping_signature(),
           "size": size(a.size_at)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
