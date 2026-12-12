"""End-to-end check of the vectorised bin-threshold shim on whole pipeline steps.

    $PY scripts/sprint/a14-performance/shim_pipeline.py <scratch dir> [--paired tune ablation confidence]
                                                        [--shim-only uncertainty poison feedback]

For each `--paired` step: run it twice without the profiler, on stock scikit-learn and with `binning_patch`
installed, each time starting from the baseline model artifacts, and compare every models/*.json the two runs
leave behind, leaf by leaf (wall-clock fields ignored; compare_artifacts.py).
For each `--shim-only` step: run it once with the shim and compare with the JSON artifacts already in models/ (the
output of an earlier stock run of the same code).
Wall times go to experiments/results/a14-performance/steps/<step>_{stock,shim}.json, the comparisons to
experiments/results/a14-performance/shim_outputs.json. The steps run one after another as child processes of this
one. Baseline artifacts and tracked reports are put back at the end. Synthetic PaySim-shaped data.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = Path("/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/baseline/models")
RES = ROOT / "experiments" / "results" / "a14-performance"
TRACKED = ["reports", "README.md", "REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md", "DATASHEET.md"]

sys.path.insert(0, str(HERE))
from compare_artifacts import diff  # noqa: E402


def restore_models():
    for f in BASE.iterdir():
        if f.is_file():
            shutil.copy2(f, ROOT / "models" / f.name)


def restore_reports():
    subprocess.run(["git", "checkout", "--", *TRACKED], cwd=ROOT, check=False)


def snapshot(dest: Path):
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for f in (ROOT / "models").glob("*.json"):
        shutil.copy2(f, dest / f.name)


def run_step(step: str, shim: bool) -> dict:
    tag = f"{step}_{'shim' if shim else 'stock'}"
    extra = ["--harden"] if step == "adversarial" else []
    cmd = [sys.executable, str(HERE / "profile_step.py"), step, "--no-profile", "--tag", tag, *extra]
    if shim:
        cmd.append("--shim")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    out = json.loads((RES / "steps" / f"{tag}.json").read_text()) if r.returncode == 0 else {"error": r.stderr[-400:]}
    out["outer_wall_s"] = round(time.perf_counter() - t0, 2)
    print(f"  {tag}: {out.get('wall_s')} s", flush=True)
    return out


def compare(before: Path, after: Path, changed_only: Path | None = None) -> dict:
    """Leaf differences per JSON file. With `changed_only` (a snapshot taken before the run), only files the run
    rewrote are compared."""
    res = {}
    for f in sorted(after.glob("*.json")):
        g = before / f.name
        if not g.exists():
            continue
        if changed_only is not None and (changed_only / f.name).exists() and \
                (changed_only / f.name).read_bytes() == f.read_bytes() and g.read_bytes() == f.read_bytes():
            continue  # untouched by this step
        d, skipped = diff(json.loads(g.read_text()), json.loads(f.read_text()))
        res[f.name] = {"equal": not d, "leaves_differing": len(d), "differences": d[:8],
                       "timing_keys_skipped": len(skipped), "bytes_identical": g.read_bytes() == f.read_bytes()}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch")
    p.add_argument("--paired", nargs="*", default=["tune", "ablation", "confidence"])
    p.add_argument("--shim-only", nargs="*", default=["uncertainty", "poison", "feedback"])
    a = p.parse_args()
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    out_path = RES / "shim_outputs.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    earlier = scratch / "earlier_stock"
    snapshot(earlier)  # whatever earlier stock runs left in models/ (poison.json, feedback.json are not in baseline)
    try:
        for step in a.paired:
            print(step, "(paired)", flush=True)
            restore_models()
            start = scratch / f"{step}_start"
            snapshot(start)
            stock = run_step(step, False)
            snapshot(scratch / f"{step}_stock")
            restore_reports()
            restore_models()
            shim = run_step(step, True)
            snapshot(scratch / f"{step}_shim")
            restore_reports()
            files = compare(scratch / f"{step}_stock", scratch / f"{step}_shim")
            touched = {k: v for k, v in files.items()
                       if not (start / k).exists() or (start / k).read_bytes() != (scratch / f"{step}_shim" / k)
                       .read_bytes() or not v["bytes_identical"]}
            res[step] = {"design": "paired, both runs unprofiled, same starting artifacts",
                         "stock_wall_s": stock.get("wall_s"), "shim_wall_s": shim.get("wall_s"),
                         "speedup": round(stock["wall_s"] / shim["wall_s"], 2) if stock.get("wall_s") and
                         shim.get("wall_s") else None,
                         "artifacts_rewritten_by_the_step": sorted(touched),
                         "all_json_artifacts_equal": all(v["equal"] for v in files.values()),
                         "files": {k: files[k] for k in touched} or files}
            out_path.write_text(json.dumps(res, indent=1))
        for step in a.shim_only:
            print(step, "(shim only)", flush=True)
            restore_models()
            shim = run_step(step, True)
            snapshot(scratch / f"{step}_shim")
            restore_reports()
            files = compare(earlier, scratch / f"{step}_shim")
            mine = {k: v for k, v in files.items() if k.startswith(step) or not v["bytes_identical"]}
            res[step] = {"design": "shim run compared with the JSON a stock run of the same code left earlier",
                         "shim_wall_s": shim.get("wall_s"),
                         "all_json_artifacts_equal": all(v["equal"] for v in files.values()), "files": mine}
            out_path.write_text(json.dumps(res, indent=1))
    finally:
        restore_models()
        restore_reports()
    print(json.dumps({k: {x: y for x, y in v.items() if x != "files"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
