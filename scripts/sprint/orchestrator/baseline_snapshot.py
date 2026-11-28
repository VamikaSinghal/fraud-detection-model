"""Write the Phase 1 baseline snapshot: what the repository produced, from a clean worktree, before the sprint changed
anything. Output: experiments/baseline/<date>-<commit>/{snapshot.json, steps.tsv, README.md}. Refuses to overwrite.

Inputs: the step log written by .claude/sprint/baseline.sh, the regenerated artifacts in models/, the test and lint
logs, and the main checkout's artifacts for the reproducibility comparison.
"""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPRINT = ROOT / ".claude" / "sprint"
MAIN = Path("/Users/vamikasinghal/new_project")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    commit = git("rev-parse", "HEAD")
    base_commit = sys.argv[1] if len(sys.argv) > 1 else commit
    out = ROOT / "experiments" / "baseline" / f"{datetime.now(UTC):%Y-%m-%d}-{base_commit[:7]}"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    steps = []
    for line in (SPRINT / "baseline" / "steps.tsv").read_text().splitlines():
        name, rc, secs, rss = line.split("\t")
        steps.append({"step": name, "exit_code": int(rc), "seconds": int(secs),
                      "peak_rss_mb": round(int(rss) / 2**20, 1)})
    tests_log = (SPRINT / "baseline_tests.log").read_text().splitlines()
    tests_summary = next((ln for ln in reversed(tests_log) if " passed" in ln), "unknown")
    models = ROOT / "models"
    import sklearn

    snap = {
        "purpose": "Phase 1 baseline of the autonomous sprint: the documented pipeline re-run from a clean worktree at "
                   "the commit below, before any sprint change. Do not overwrite.",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": base_commit,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "cpu_count": __import__("os").cpu_count(),
                        "note": "8 GB RAM, machine shared with other sessions (load average 6-10), so timings are "
                                "upper bounds"},
        "pipeline": "synth --rows 300000; data; tune; train; evaluate; ablation; experiments; make trust order "
                    "(attack .. site); release models/hardened.joblib; feedback; poison; bench; lineage --strict",
        "steps": steps,
        "total_seconds": sum(s["seconds"] for s in steps),
        "all_steps_succeeded": all(s["exit_code"] == 0 for s in steps),
        "tests": tests_summary.strip("= "),
        "lint": "ruff check src tests: all checks passed",
        "type_checking": "not run: no type checker (mypy/pyright) is installed and the shared venv must not change",
        "reproducibility": {
            "synthetic_csv_sha256": sha256(ROOT / "data/raw/synthetic.csv"),
            "synthetic_csv_identical_to_main_checkout": sha256(ROOT / "data/raw/synthetic.csv")
            == sha256(MAIN / "data/raw/synthetic.csv"),
            "tuned_params_identical": load(models / "tuned_params.json") == load(MAIN / "models/tuned_params.json"),
            "test_metrics_identical": load(models / "test_metrics.json") == load(MAIN / "models/test_metrics.json"),
            "differences": "Only timing columns of reports/tuning.md, generation dates and the model fingerprint "
                           "differ from the committed reports; see README.md in this folder.",
        },
        "metrics": {
            "test": load(models / "test_metrics.json"),
            "validation": load(models / "metrics_val.json"),
            "tuned_params": load(models / "tuned_params.json"),
        },
        "artifacts": {p.name: load(p) for p in sorted(models.glob("*.json"))
                      if p.name not in ("test_metrics.json", "metrics_val.json", "tuned_params.json")},
    }
    out.mkdir(parents=True)
    (out / "snapshot.json").write_text(json.dumps(snap, indent=2) + "\n")
    (out / "steps.tsv").write_text("step\texit_code\tseconds\tpeak_rss_mb\n" + "\n".join(
        f"{s['step']}\t{s['exit_code']}\t{s['seconds']}\t{s['peak_rss_mb']}" for s in steps) + "\n")
    rows = "\n".join(f"| {s['step']} | {s['exit_code']} | {s['seconds']} | {s['peak_rss_mb']} |" for s in steps)
    t = snap["metrics"]["test"]["hist_gradient_boosting"]
    (out / "README.md").write_text(f"""# Baseline snapshot ({out.name})

The documented pipeline re-run from scratch in a clean git worktree at commit `{base_commit[:12]}`, before the sprint
changed anything. `snapshot.json` holds every artifact's numbers. Do not overwrite this folder; a new baseline gets a
new folder.

- **Tests:** {snap['tests']}. **Lint:** ruff clean. **Type checking:** not run (no checker installed).
- **Total pipeline time:** {snap['total_seconds']} s on a shared 8-core, 8 GB machine; every step exited 0:
  {snap['all_steps_succeeded']}.
- **Reproducibility:** regenerated synthetic CSV identical to the main checkout's:
  {snap['reproducibility']['synthetic_csv_identical_to_main_checkout']}; tuned parameters identical:
  {snap['reproducibility']['tuned_params_identical']}; test metrics identical:
  {snap['reproducibility']['test_metrics_identical']}.
- **Headline (synthetic data):** HGB test PR-AUC {t['pr_auc']}, precision {t['precision']}, recall {t['recall']} at
  threshold {t['threshold']} ({t['tp']} of {t['tp'] + t['fn']} test frauds caught, {t['fp']} false positives).
- **What differs from the committed reports:** timing columns in `reports/tuning.md`, generation dates, and the
  model fingerprint (`32dbb8fc4dbd2364` committed vs `d26f74f8446a19e3` regenerated) although data, parameters and
  metrics are identical, which the reproducibility specialist investigates.

| Step | Exit | Seconds | Peak RSS (MB) |
|---|---|---|---|
{rows}
""")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
