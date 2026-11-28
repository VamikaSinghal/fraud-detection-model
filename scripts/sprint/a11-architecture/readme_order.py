"""What does the README quick start produce when it is followed literally on a clean checkout?

README.md runs `make splits && make train && make evaluate` and only then `make tune` ("fraud-train applies the
winner"), and never trains again; `make real` runs `train tune evaluate`. train.py applies models/tuned_params.json
only if it exists when train runs, and tune.py writes nothing else, so in both orders the evaluated model is the
untuned default. The sprint baseline reproduced the headline exactly because its script ran tune *before* train.

This script follows the README order in a temporary workspace (the repository is not touched): synth (300,000 rows,
0.13% fraud, seed 42, byte-identical to the committed run) -> data -> train (no tuned_params.json exists yet) ->
evaluate, then prints the evaluated test metrics next to the documented ones (models/test_metrics.json in this
worktree, from the tune-first baseline run). Synthetic PaySim-shaped data.

By default only hist_gradient_boosting is trained, to spare a memory-bound machine: tuned_params.json holds only HGB
parameters, so the random forest and logistic regression are the same models in either order, and their validation
PR-AUC in the baseline (0.726 and 0.318) is below what untuned HGB reaches, so `evaluate` selects HGB in both orders.
`--models` trains more.

Usage (from the repository root): $PY scripts/sprint/a11-architecture/readme_order.py [--out FILE.json]
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def run(tmp: Path, models=("hist_gradient_boosting",)) -> dict:
    from fraud_detection import config, data, evaluate, synth, train

    for attr, sub in (("RAW_DIR", "raw"), ("PROCESSED_DIR", "processed"), ("MODELS_DIR", "models"),
                      ("FIGURES_DIR", "figures")):
        setattr(config, attr, tmp / sub)
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    config.ROOT, config.RESULTS_PATH = tmp, tmp / "results.md"
    raw = tmp / "raw" / "synthetic.csv"
    synth.generate(300_000, 0.0013).to_csv(raw, index=False)
    t0 = time.time()
    steps = ((["data", "--input", str(raw)], data.main), (["train", "--models", *models], train.main),
             (["evaluate"], evaluate.main))
    for argv, fn in steps:
        sys.argv = argv
        fn()
    assert not (config.MODELS_DIR / "tuned_params.json").exists()
    return {"seconds": round(time.time() - t0, 1),
            "best": json.loads((config.MODELS_DIR / "metrics_val.json").read_text())["best"],
            "test_metrics": json.loads((config.MODELS_DIR / "test_metrics.json").read_text())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    p.add_argument("--models", nargs="+", default=["hist_gradient_boosting"])
    a = p.parse_args()
    documented = json.loads((ROOT / "models" / "test_metrics.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        res = run(Path(tmp), a.models)
    best = res["best"]
    keys = ("pr_auc", "roc_auc", "precision", "recall", "threshold", "tp", "fp", "fn")
    out = {"readme_order_best": best, "readme_order": {k: res["test_metrics"][best][k] for k in keys},
           "documented_tune_first": {k: documented["hist_gradient_boosting"][k] for k in keys},
           "all_models_readme_order": {m: v["pr_auc"] for m, v in res["test_metrics"].items()},
           "models_trained": list(a.models), "seconds": res["seconds"],
           "data": "synthetic PaySim-shaped (300,000 rows, seed 42), random 70/15/15 split"}
    text = json.dumps(out, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
