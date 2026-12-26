"""Which saved artifacts change when the test labels are replaced by garbage? (sprint a12-testing; synthetic data)

A decision rule (a model, a threshold, a calibrator, a review band, a conformal quantile, a novelty cutoff, a chosen
hyper-parameter) must not depend on the test labels. This script builds the workspace the test suite builds
(tests/conftest.py: synth.generate(6000, 0.02, seed=1), a random 70/15/15 split) twice, identically except that in
the second the test split's labels are a random permutation of themselves, runs the pipeline modules in both, and
compares everything they save:

  - every JSON file in models/, leaf by leaf;
  - every model bundle, component by component (models and ensemble members by their scores on the validation
    features, calibrators on a grid, novelty detectors by their scores, plus every scalar rule in the bundle).

A component of a bundle that differs is a leak of test labels into a decision rule. A JSON leaf that differs is either
a number about the test split (expected to differ) or a choice (must not); the script lists them and leaves that
classification to the reader (docs/test_suite_audit.md has it).

    $PY scripts/sprint/a12-testing/label_invariance.py   # -> experiments/results/a12-testing/label_invariance.json
"""

import json
import re
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import (
    adversarial,
    calibration,
    config,
    conformal,
    data,
    evaluate,
    experiments,
    ood,
    policy,
    release,
    synth,
    thresholds,
    train,
    tune,
    uncertainty,
)
from fraud_detection.train import load_split

OUT = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a12-testing" / "label_invariance.json"
REPORTS = {tune: "TUNING_PATH", calibration: "CALIBRATION_PATH", conformal: "CONFORMAL_PATH", ood: "OOD_PATH",
           adversarial: "ROBUSTNESS_PATH", uncertainty: "UNCERTAINTY_PATH", thresholds: "THRESHOLDS_PATH",
           policy: "POLICY_PATH", experiments: "EXPERIMENTS_PATH", release: "RELEASE_PATH"}
# in pipeline order (Makefile: tune, train, evaluate, then the trust modules); small settings, as in tests/test_trust.py
STEPS = [("tune", tune.main, ["--models", "hist_gradient_boosting", "--n-iter", "2"]),
         ("train", train.main, ["--models", "logistic_regression", "hist_gradient_boosting"]),
         ("evaluate", evaluate.main, []),
         ("calibrate", calibration.main, []),
         ("conformal", conformal.main, []),
         ("ood", ood.main, ["--trees", "50"]),
         ("attack", adversarial.main, ["--harden"]),
         ("uncertainty", uncertainty.main, ["-k", "2"]),
         ("thresholds", thresholds.main, ["--segment", "type"]),
         ("policy", policy.main, []),
         ("experiments", experiments.main, ["--fractions", "0.5", "1.0"]),
         ("release", release.main, None)]  # argv filled in below: the hardened challenger


def build(tmp: Path, garble: bool) -> dict:
    for attr in ("RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIGURES_DIR"):
        setattr(config, attr, tmp / attr.lower())
    config.RESULTS_PATH, config.ROOT = tmp / "results.md", tmp
    for module, attr in REPORTS.items():
        setattr(module, attr, tmp / "reports" / f"{module.__name__.split('.')[-1]}.md")
    tune.PARAMS_PATH = config.MODELS_DIR / "tuned_params.json"
    raw = tmp / "raw.csv"
    synth.generate(rows=6000, fraud_rate=0.02, seed=1).to_csv(raw, index=False)
    sys.argv = ["data", "--input", str(raw)]
    data.main()
    if garble:
        path = config.PROCESSED_DIR / "test.parquet"
        test = pd.read_parquet(path)
        test[config.TARGET] = np.random.default_rng(0).permutation(test[config.TARGET].to_numpy())
        test.to_parquet(path, index=False)
    seconds = {}
    for name, main, argv in STEPS:
        sys.argv = [name, *(argv if argv is not None else [str(config.MODELS_DIR / "hardened.joblib")])]
        t0 = time.time()
        main()
        seconds[name] = round(time.time() - t0, 1)
    return seconds


def flatten(obj, prefix="") -> dict:
    if isinstance(obj, dict):
        return {k2: v for k, x in obj.items() for k2, v in flatten(x, f"{prefix}{k}.").items()}
    if isinstance(obj, list):
        return {k2: v for i, x in enumerate(obj) for k2, v in flatten(x, f"{prefix}{i}.").items()}
    return {prefix.rstrip("."): obj}


def bundle_components(path: Path, X_val: pd.DataFrame) -> dict:
    """Every part of a saved bundle as something comparable with ==."""
    b = joblib.load(path)
    X = X_val.reindex(columns=b["columns"], fill_value=0).astype(float)
    grid = np.linspace(0, 1, 2001)
    out = {}
    for key, value in b.items():
        if key == "model":
            out["model (validation scores)"] = value.predict_proba(X)[:, 1].tolist()
        elif key == "members":
            out["members (validation scores)"] = [m.predict_proba(X)[:, 1].tolist() for m in value]
        elif key == "calibrator":
            out["calibrator (grid)"] = value.predict(grid).tolist()
        elif key == "ood":
            out["ood.detector (validation scores)"] = ood.ood_score(value["detector"], X).tolist()
            out.update({f"ood.{k}": v for k, v in value.items() if k != "detector"})
        else:
            out[key] = value
    return out


def collect() -> dict:
    X_val, _ = load_split("val")
    bundles = {p.name: bundle_components(p, X_val) for p in sorted(config.MODELS_DIR.glob("*.joblib"))}
    jsons = {p.name: flatten(json.loads(p.read_text())) for p in sorted(config.MODELS_DIR.glob("*.json"))}
    return {"bundles": bundles, "json": jsons}


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    try:
        return bool(np.all(a == b))
    except (TypeError, ValueError):
        return repr(a) == repr(b)


def main():
    got, seconds = {}, {}
    for name in ("clean", "garbled"):
        with tempfile.TemporaryDirectory() as d:
            seconds[name] = build(Path(d), garble=name == "garbled")
            got[name] = collect()
    clean, garbled = got["clean"], got["garbled"]
    bundles = {}
    for name in sorted(set(clean["bundles"]) | set(garbled["bundles"])):
        a, b = clean["bundles"].get(name, {}), garbled["bundles"].get(name, {})
        bundles[name] = {k: ("same" if k in a and k in b and same(a[k], b[k]) else "DIFFERENT")
                         for k in sorted(set(a) | set(b))}
    jsons = {}
    for name in sorted(set(clean["json"]) | set(garbled["json"])):
        a, b = clean["json"].get(name, {}), garbled["json"].get(name, {})
        keys = sorted(set(a) | set(b))
        diff = [k for k in keys if not (k in a and k in b and same(a[k], b[k]))]
        # collapse list positions so that a table of 30 rows that differs in one column is one line
        patterns = sorted({re.sub(r"(^|\.)\d+(?=\.|$)", r"\1*", k) for k in diff})
        jsons[name] = {"leaves": len(keys), "different": len(diff), "different_patterns": patterns,
                       "same_patterns": sorted({re.sub(r"(^|\.)\d+(?=\.|$)", r"\1*", k) for k in keys} - set(patterns)),
                       "examples": {k: [a.get(k), b.get(k)] for k in diff[:12]}}
    leaks = sorted(f"{name}: {k}" for name, comp in bundles.items() for k, v in comp.items() if v == "DIFFERENT")
    out = {"data": "synthetic: synth.generate(6000, 0.02, seed=1), random 70/15/15 split (the tests' workspace)",
           "garbling": "test.parquet labels replaced by a permutation of themselves (numpy default_rng(0))",
           "steps": [[n, a] for n, _, a in STEPS], "seconds": seconds,
           "bundle_components_that_differ": leaks, "bundles": bundles, "json": jsons}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print("bundle components that differ:", leaks or "none")
    for name, j in jsons.items():
        print(f"{name}: {j['different']} of {j['leaves']} leaves differ: {j['different_patterns'][:40]}")


if __name__ == "__main__":
    main()
