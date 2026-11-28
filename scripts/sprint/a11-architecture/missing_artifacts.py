"""Do the generated documents name an artifact that is missing, or does its content quietly disappear?

The model card ("sections whose artifact is missing say so instead of being silently dropped"), the report ("missing
artifacts are named, not hidden"), the threat model ("where an artifact is missing the section says so") and
ARCHITECTURE.md ("a section it cannot find says 'not run' instead of quietly disappearing") all promise this. This
script tests the promise one artifact at a time: it builds each document from a complete artifact set, then removes
one JSON artifact, rebuilds, and classifies the result:

- named:     the text changed and gained a "not available / not run / no artifact" marker;
- silent:    the text changed (content dropped) but no marker was added;
- unchanged: the document does not read that artifact;
- crash:     building raised.

Nothing in models/ or reports/ is touched: the artifacts are copied to a temporary workspace and `config.MODELS_DIR`
/ `config.ROOT` are pointed at it. The complete set is the committed fixture experiments/results/a11-architecture/
golden/models (the baseline run's 28 JSON files: this worktree's models/ plus release, feedback, poison and bench
from the sprint worktree, which the baseline snapshot lacked); `--models DIR` uses another folder.

Usage (from the repository root): $PY scripts/sprint/a11-architecture/missing_artifacts.py --out FILE.json
To measure the code before this review's changes, put the sprint-base src/ first on PYTHONPATH.
"""

import argparse
import contextlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from fraud_detection import config, model_card, report, threat_model

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "experiments" / "results" / "a11-architecture" / "golden" / "models"
SPRINT_MODELS = Path("/Users/vamikasinghal/new_project/.claude/worktrees/sprint/models")
EXTRA = ("release.json", "feedback.json", "poison.json", "bench.json")
MARKER = re.compile(r"not available|not run|no artifact yet|not generated|missing artifacts", re.IGNORECASE)
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def documents() -> dict:
    return {"MODEL_CARD.md": model_card.build,
            "README summary": lambda: "\n".join(report.executive_summary()),
            "THREAT_MODEL.md": threat_model.build}


def workspace(tmp: Path, models: Path = FIXTURE, extra_from: Path = SPRINT_MODELS) -> Path:
    m = tmp / "models"
    m.mkdir(parents=True)
    for p in models.glob("*.json"):
        shutil.copy(p, m / p.name)
    for name in EXTRA:
        if not (m / name).exists() and (extra_from / name).exists():
            shutil.copy(extra_from / name, m / name)
    (tmp / "reports").mkdir()
    return m


@contextlib.contextmanager
def pointed_at(models_dir: Path):
    old = config.MODELS_DIR, config.ROOT
    config.MODELS_DIR, config.ROOT = models_dir, models_dir.parent
    try:
        yield
    finally:
        config.MODELS_DIR, config.ROOT = old


def classify(full: str, build) -> tuple[str, int]:
    try:
        text = build()
    except Exception as e:  # noqa: BLE001 - a crash is one of the outcomes being measured
        return f"crash: {type(e).__name__}: {e}"[:120], 0
    a, b = DATE.sub("D", full), DATE.sub("D", text)
    if a == b:
        return "unchanged", 0
    dropped = len(a) - len(b)
    return ("named" if len(MARKER.findall(b)) > len(MARKER.findall(a)) else "silent"), dropped


# What `make all` (splits train evaluate trust) leaves out: no step of it writes these.
NOT_WRITTEN_BY_MAKE_ALL = ("ablation.json", "experiments.json", "tuned_params.json", "release.json", "feedback.json",
                           "poison.json", "bench.json")
PRODUCER = {"ablation.json": "ablation", "experiments.json": "experiments", "tuned_params.json": "tune",
            "release.json": "release", "feedback.json": "feedback", "poison.json": "poison", "bench.json": "bench"}


def make_all_scenario(mdir: Path, reads: dict[str, set]) -> dict:
    """Build each document with exactly the artifacts a clean `make all` leaves; for every artifact it reads but
    lacks, is the `make` target that writes it named in the text? Also counts "No artifact yet; run `make trust`"
    hints, which are wrong for these artifacts: `make trust` does not write any of them."""
    held = {n: (mdir / n).read_bytes() for n in NOT_WRITTEN_BY_MAKE_ALL if (mdir / n).exists()}
    for n in held:
        (mdir / n).unlink()
    try:
        out = {}
        for doc, build in documents().items():
            text = build()
            lacking = [n for n in held if n in reads[doc]]
            out[doc] = {"named": [n for n in lacking if f"`make {PRODUCER[n]}`" in text],
                        "not_named": [n for n in lacking if f"`make {PRODUCER[n]}`" not in text],
                        "run_make_trust_hints": text.count("run `make trust`._")}
        return out
    finally:
        for n, data in held.items():
            (mdir / n).write_bytes(data)


def run(models: Path = FIXTURE) -> dict:
    out = {"documents": {}}
    with tempfile.TemporaryDirectory() as tmp:
        mdir = workspace(Path(tmp), models)
        names = sorted(p.name for p in mdir.glob("*.json"))
        out["artifacts_in_fixture"] = names
        with pointed_at(mdir):
            for doc, build in documents().items():
                full = build()
                rows = {}
                for name in names:
                    held = mdir / name
                    data = held.read_bytes()
                    held.unlink()
                    try:
                        rows[name] = classify(full, build)
                    finally:
                        held.write_bytes(data)
                counts = {}
                for status, _ in rows.values():
                    key = status.split(":")[0]
                    counts[key] = counts.get(key, 0) + 1
                out["documents"][doc] = {"counts": counts,
                                         "silent": sorted(k for k, (s, _) in rows.items() if s == "silent"),
                                         "named": sorted(k for k, (s, _) in rows.items() if s == "named"),
                                         "crash": {k: s for k, (s, _) in rows.items() if s.startswith("crash")},
                                         "chars_dropped": {k: d for k, (s, d) in rows.items() if s == "silent"}}
            reads = {doc: set(r["silent"]) | set(r["named"]) | set(r["crash"]) for doc, r in out["documents"].items()}
            out["make_all_scenario"] = make_all_scenario(mdir, reads)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    p.add_argument("--models", default=str(FIXTURE), help="folder with the complete JSON artifact set")
    a = p.parse_args()
    res = run(Path(a.models))
    text = json.dumps(res, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    for doc, r in res["documents"].items():
        print(doc, r["counts"], "silent:", ", ".join(r["silent"]))
    for doc, r in res["make_all_scenario"].items():
        print(f"after a clean `make all`, {doc} names {len(r['named'])} of {len(r['named']) + len(r['not_named'])} "
              f"absent artifacts it reads; not named: {', '.join(r['not_named']) or 'none'}; "
              f"'run `make trust`' hints: {r['run_make_trust_hints']}")


if __name__ == "__main__":
    main()
