"""One table from the per-step profiles: where each heavy pipeline step's wall time went.

    $PY scripts/sprint/a14-performance/summarise_steps.py

Reads experiments/results/a14-performance/steps/<step>.json (profile_step.py) and the sprint baseline's
steps.tsv, writes experiments/results/a14-performance/steps_summary.json and prints a Markdown table.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STEPS = ROOT / "experiments" / "results" / "a14-performance" / "steps"
BASELINE = Path("/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/baseline/steps.tsv")
ALIAS = {"adversarial": "attack"}


def cum(rows: list[dict], needle: str) -> tuple[float, int]:
    for r in rows:
        if needle in r["function"]:
            return r["cum_s"], r["calls"]
    return 0.0, 0


def main():
    baseline = {}
    if BASELINE.exists():
        for line in BASELINE.read_text().splitlines():
            step, code, seconds, rss = line.split("\t")
            baseline[step] = {"seconds": float(seconds), "peak_rss_mb": round(int(rss) / 2**20), "exit": int(code)}
    out = {"baseline_total_s": sum(v["seconds"] for v in baseline.values()), "baseline": baseline, "profiled": {}}
    for f in sorted(STEPS.glob("*.json")):
        d = json.loads(f.read_text())
        if not d.get("profiled"):
            continue
        lib = d["library_calls"]
        hgb, n_hgb = cum(lib, "gradient_boosting.py") if any(
            "gradient_boosting.py" in r["function"] and "(fit)" in r["function"] for r in lib) else (0.0, 0)
        for r in lib:
            if "gradient_boosting.py" in r["function"] and "(fit)" in r["function"]:
                hgb, n_hgb = r["cum_s"], r["calls"]
        binning, _ = cum(lib, "binning.py")
        forest = next((r["cum_s"] for r in lib if "_forest.py" in r["function"] and "(fit)" in r["function"]), 0.0)
        name = ALIAS.get(d["module"], d["module"])
        out["profiled"][name] = {
            "wall_s": d["wall_s"], "cpu_s": d["cpu_s"], "peak_rss_mb": d["peak_rss_mb"],
            "baseline_s": baseline.get(name, {}).get("seconds"),
            "hgb_fits": n_hgb, "hgb_fit_s": hgb, "bin_mapper_s": binning, "forest_fit_s": forest,
            "bin_mapper_share_of_wall": round(binning / d["wall_s"], 3),
            "model_fit_share_of_wall": round((hgb + forest) / d["wall_s"], 3),
            "bin_mapper_s_per_fit": round(binning / n_hgb, 2) if n_hgb else None}
    prof = out["profiled"]
    out["totals"] = {"profiled_wall_s": round(sum(v["wall_s"] for v in prof.values()), 1),
                     "profiled_bin_mapper_s": round(sum(v["bin_mapper_s"] for v in prof.values()), 1),
                     "profiled_hgb_fit_s": round(sum(v["hgb_fit_s"] for v in prof.values()), 1),
                     "hgb_fits": sum(v["hgb_fits"] for v in prof.values()),
                     "baseline_s_of_profiled_steps": sum(v["baseline_s"] or 0 for v in prof.values())}
    t = out["totals"]
    t["bin_mapper_share_of_profiled_wall"] = round(t["profiled_bin_mapper_s"] / t["profiled_wall_s"], 3)
    t["profiled_steps_share_of_baseline_pipeline"] = round(t["baseline_s_of_profiled_steps"] /
                                                           out["baseline_total_s"], 3)
    (STEPS.parent / "steps_summary.json").write_text(json.dumps(out, indent=1))
    print("| Step | Baseline s | Re-measured s (profiled) | CPU s | Peak MB | HGB fits | HGB fit s | of which "
          "bin mapper s | Bin mapper share of step | Forest fit s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, v in sorted(prof.items(), key=lambda kv: -kv[1]["wall_s"]):
        print(f"| {name} | {v['baseline_s']:.0f} | {v['wall_s']:.1f} | {v['cpu_s']:.0f} | {v['peak_rss_mb']:.0f} | "
              f"{v['hgb_fits']} | {v['hgb_fit_s']:.1f} | {v['bin_mapper_s']:.1f} | "
              f"{v['bin_mapper_share_of_wall']:.0%} | {v['forest_fit_s']:.1f} |")
    print(json.dumps(t, indent=1))
    print("baseline total", out["baseline_total_s"])


if __name__ == "__main__":
    main()
