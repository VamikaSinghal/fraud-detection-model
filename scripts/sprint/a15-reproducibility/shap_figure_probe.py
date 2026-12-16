"""Does passing a seeded generator to `shap.summary_plot` make `shap_summary.png` the same file in every process?

    $PY scripts/sprint/a15-reproducibility/shap_figure_probe.py [--model models/hist_gradient_boosting.joblib]
        [--n 300] [--out experiments/results/a15-reproducibility/shap_figure_probe.json]

REP-17 of docs/reproducibility_audit.md says the figure differs between runs because `explain.global_figures` calls
`shap.summary_plot` without `rng`, and proposes `rng=np.random.default_rng(seed)`. The audit read the cause from
shap's source and did not try the fix. This script tries it without editing `explain.py`: it draws the figures in
four fresh processes, two as the code is and two with `shap.summary_plot` wrapped so that it receives a seeded
generator, and compares the files' SHA-256. Small sample (default 300 rows of the test split), one model, one machine.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CHILD = (
    "import functools, sys, joblib, numpy as np; from pathlib import Path; "
    "from fraud_detection import config, explain; "
    "seeded = sys.argv[4] == 'seeded'; "
    "explain.shap.summary_plot = (functools.partial(explain.shap.summary_plot, rng=np.random.default_rng(42)) "
    "if seeded else explain.shap.summary_plot); "
    "config.FIGURES_DIR = Path(sys.argv[2]); explain.global_figures(joblib.load(sys.argv[1]), n=int(sys.argv[3]))"
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/hist_gradient_boosting.joblib")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/shap_figure_probe.json")
    a = p.parse_args()
    import shap

    runs = []
    with tempfile.TemporaryDirectory() as d:
        for i, mode in enumerate(("as_is", "as_is", "seeded", "seeded")):
            out = Path(d) / f"{mode}_{i}"
            subprocess.run([sys.executable, "-c", CHILD, a.model, str(out), str(a.n), mode], check=True, cwd=REPO,
                           env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True)
            runs.append({"mode": mode, **{f: hashlib.sha256((out / f).read_bytes()).hexdigest()[:16]
                                          for f in ("shap_bar.png", "shap_mean_abs.csv", "shap_summary.png")}})

    def distinct(mode, f):
        return len({r[f] for r in runs if r["mode"] == mode})

    res = {"data": "synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark",
           "model": a.model, "sample_rows": a.n, "shap": shap.__version__, "processes": runs,
           "distinct_shap_summary_as_is": distinct("as_is", "shap_summary.png"),
           "distinct_shap_summary_seeded": distinct("seeded", "shap_summary.png"),
           "distinct_shap_bar_over_all_four": len({r["shap_bar.png"] for r in runs}),
           "distinct_attribution_tables_over_all_four": len({r["shap_mean_abs.csv"] for r in runs})}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k.startswith("distinct")}, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
