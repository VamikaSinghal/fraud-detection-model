"""Compare two collected runs (or a run with the committed reports) file by file and number by number.

    $PY scripts/sprint/a15-reproducibility/compare_runs.py RUN_A RUN_B [--out FILE.json]

RUN_A / RUN_B are names under experiments/results/a15-reproducibility/runs/ (written by ws.py), a directory with the
same layout, or `ref:<commit>` for the documents and reports committed at a git ref (those have no models/*.json and
no snapshot, so only the Markdown is compared).

For every file both runs have: byte-identical or not. For JSON, the key paths whose values differ, with both
values; for Markdown, the number of differing lines and the first few. Differences are split into "timing"
(wall-clock seconds, timestamps, latency, throughput, file mtimes: expected to differ) and "substantive" (anything
else). Model files are compared by their test-split predictions (bit for bit) and by `joblib.hash` of the estimator,
because the pickle bytes legitimately contain training timestamps for some bundles.
"""

import argparse
import difflib
import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "experiments" / "results" / "a15-reproducibility" / "runs"
# JSON keys that hold wall-clock measurements or timestamps, matched exactly so a metric is never mistaken for one
TIMING_KEYS = {"fit_seconds", "seconds", "checked_at", "written", "promoted_at", "time", "runtime_s", "generated"}
TIMING_FILE = {"models/bench.json", "reports/bench.md", "runs/runs.jsonl"}
TIMING_LINE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}|seconds|\bms\b|rows/s|req/s|Checked |fit_seconds|"
                         r"Generated \d{4}-\d\d-\d\d|^[+-]\| predict( \+ reasons)? \||"
                         r"^[+-]\| \d+ \| \d+ \| \d+\.\d+ \| \d+ \|$)")
TUNING_ROW = re.compile(r"^(\| \d+ \| \d\.\d{4} \| )\d+\.\d+( \| )")  # trial, val PR-AUC, SECONDS, params


def normalise(line: str) -> str:
    """Drop the wall-clock column of a tuning-table row so only the score and the parameters are compared."""
    return TUNING_ROW.sub(r"\1<seconds>\2", line)
DOCS = ["README.md", "REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md", "DATASHEET.md"]


def load_tree(spec: str) -> dict[str, str]:
    """relative path -> text, for the small text artifacts of a run."""
    if spec.startswith("ref:"):
        ref = spec[4:]
        names = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "reports", *DOCS], cwd=REPO, check=True,
                               capture_output=True, text=True).stdout.split()
        return {n: subprocess.run(["git", "show", f"{ref}:{n}"], cwd=REPO, check=True, capture_output=True,
                                  text=True).stdout for n in names if n.endswith(".md")}
    root = Path(spec) if Path(spec).is_dir() else RUNS / spec
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in {".json", ".md", ".jsonl"} and "logs" not in p.parts \
                and p.name != "snapshot.json":
            out[str(p.relative_to(root))] = p.read_text()
    return out


def snapshot(spec: str) -> dict | None:
    root = Path(spec) if Path(spec).is_dir() else RUNS / spec
    p = root / "snapshot.json"
    return json.loads(p.read_text()) if p.exists() else None


def walk(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                yield f"{path}/{k}", a.get(k, "<absent>"), b.get(k, "<absent>")
            else:
                yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield f"{path}[len]", len(a), len(b)
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            yield from walk(x, y, f"{path}[{i}]")
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):
        yield path, a, b


def short(v):
    s = json.dumps(v) if not isinstance(v, str) else v
    return s if len(s) <= 80 else s[:77] + "..."


def is_timing_path(path: str) -> bool:
    return re.split(r"[/\[]", path.rstrip("]"))[-1] in TIMING_KEYS or path.rsplit("/", 1)[-1] in TIMING_KEYS


def compare(a_spec: str, b_spec: str, examples: int = 14) -> dict:
    A, B = load_tree(a_spec), load_tree(b_spec)
    res = {"a": a_spec, "b": b_spec, "only_in_a": sorted(set(A) - set(B)), "only_in_b": sorted(set(B) - set(A)),
           "identical": [], "timing_only": [], "substantive": {}}
    for name in sorted(set(A) & set(B)):
        if A[name] == B[name]:
            res["identical"].append(name)
            continue
        if name.endswith(".jsonl"):
            res["timing_only"].append(name)
            continue
        if name.endswith(".json"):
            diffs = list(walk(json.loads(A[name]), json.loads(B[name])))
            sub = [(p, x, y) for p, x, y in diffs if not is_timing_path(p) and name not in TIMING_FILE]
            entry = {"differing_values": len(diffs), "substantive_values": len(sub),
                     "examples": [{"path": p, "a": short(x), "b": short(y)} for p, x, y in sub[:examples]]}
        else:
            la = [normalise(ln) for ln in A[name].splitlines()]
            lb = [normalise(ln) for ln in B[name].splitlines()]
            changed = [ln for ln in difflib.unified_diff(la, lb, lineterm="", n=0)
                       if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
            sub = [ln for ln in changed if not TIMING_LINE.search(ln) and name not in TIMING_FILE]
            entry = {"differing_lines": len(changed), "substantive_lines": len(sub),
                     "examples": [ln[:260] for ln in sub[:examples]]}
        if entry.get("substantive_values") or entry.get("substantive_lines"):
            res["substantive"][name] = entry
        else:
            res["timing_only"].append(name)
    sa, sb = snapshot(a_spec), snapshot(b_spec)
    if sa and sb:
        fa, fb = sa["files"], sb["files"]
        res["binary_files_identical"] = {n: fa[n]["sha256"] == fb[n]["sha256"] for n in sorted(set(fa) & set(fb))
                                         if n.startswith(("data/", "models/")) and not n.endswith(".json")}
        figs = {n: fa[n]["sha256"] == fb[n]["sha256"] for n in sorted(set(fa) & set(fb))
                if n.startswith("reports/figures/")}
        res["figures"] = {"compared": len(figs), "identical": sum(figs.values()),
                          "different": sorted(n for n, same in figs.items() if not same)}
        pa, pb = sa.get("predictions", {}), sb.get("predictions", {})
        res["models"] = {n: {"predictions_bit_identical": pa[n].get("pred_sha256") == pb[n].get("pred_sha256"),
                             "estimator_joblib_hash_equal": pa[n].get("joblib_hash") == pb[n].get("joblib_hash"),
                             "pickle_fingerprint_equal": (pa[n].get("pickle_fingerprint")
                                                          == pb[n].get("pickle_fingerprint")
                                                          if "pickle_fingerprint" in pa[n] else None),
                             "estimator_fingerprint_equal": (pa[n].get("estimator_fingerprint")
                                                             == pb[n].get("estimator_fingerprint")
                                                             if "estimator_fingerprint" in pa[n] else None),
                             "decision_fingerprint_equal": (pa[n].get("decision_fingerprint")
                                                            == pb[n].get("decision_fingerprint")
                                                            if "decision_fingerprint" in pa[n] else None),
                             "threshold": [pa[n].get("threshold"), pb[n].get("threshold")]}
                         for n in sorted(set(pa) & set(pb)) if "pred_sha256" in pa[n] and "pred_sha256" in pb[n]}
        res["env"] = {"a": sa.get("env"), "b": sb.get("env"),
                      "xgboost": [sa.get("xgboost_enabled"), sb.get("xgboost_enabled")]}
        res["failed_steps"] = {"a": [s["step"] for s in sa["steps"] if s["rc"]],
                               "b": [s["step"] for s in sb["steps"] if s["rc"]]}
    res["summary"] = {"files_compared": len(set(A) & set(B)), "identical": len(res["identical"]),
                      "timing_only": len(res["timing_only"]), "substantive": len(res["substantive"])}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", default=None)
    p.add_argument("--examples", type=int, default=14, help="differing values or lines kept per file")
    a = p.parse_args()
    res = compare(a.a, a.b, a.examples)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in res if k not in ("identical",)}, indent=1))


if __name__ == "__main__":
    main()
