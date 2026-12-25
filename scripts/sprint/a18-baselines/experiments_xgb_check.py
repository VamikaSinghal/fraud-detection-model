"""What does `fraud-experiments` do when the served model has no `class_weight` (A18-08), for instance train.py's
XGBoost (the A18-07 scenario, where `fraud-train` would ship it)?

Runs `weighting_study` and `learning_curve` from three versions of `experiments.py` on a small SYNTHETIC draw
(`synth.generate(6_000, 0.03, seed=11)`, the `tiny` data of tests/test_sprint_baselines.py):
- `unfixed`: commit 0adb38d, the module as on worktree-sprint before A18;
- `first_fix`: commit 5ebeed9, A18's fix as the verifier reviewed it;
- `corrected`: this working tree (the error confined to the weighting study).
Models: train.py's XGBClassifier (`early_stopping_rounds=50`), fitted as `train.fit` fits it (validation as eval_set);
a plain GaussianNB (no class_weight, no early stopping); train.py's logistic-regression Pipeline (the A18-08 bug).
Records "ok" or the exception's type and message for every (version, model, function). xgboost loads through
scikit-learn's bundled libomp, as in run_cell.py; nothing is installed. Takes well under a minute.

    $PY scripts/sprint/a18-baselines/experiments_xgb_check.py
"""

from __future__ import annotations

from common import ensure_xgboost_loadable

ensure_xgboost_loadable()

import importlib.util  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
from common import OUT, write_json  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402

from fraud_detection import config, synth, train  # noqa: E402
from fraud_detection.data import split  # noqa: E402
from fraud_detection.features import engineer, to_matrix  # noqa: E402
from fraud_detection.sequence import add_account_history  # noqa: E402

VERSIONS = {"unfixed": "0adb38d", "first_fix": "5ebeed9", "corrected": None}
MODULE = "src/fraud_detection/experiments.py"


def load_version(name: str, rev: str | None, tmp: Path):
    if rev is None:
        from fraud_detection import experiments
        return experiments
    src = subprocess.run(["git", "show", f"{rev}:{MODULE}"], cwd=config.ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp / f"experiments_{name}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"experiments_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny():
    raw = add_account_history(synth.generate(6_000, 0.03, seed=11).drop(columns=config.LEAKAGE_COLS))
    parts = [p.reset_index(drop=True) for p in split(raw, seed=11)]
    X_tr, y_tr = to_matrix(engineer(parts[0]))
    cols = list(X_tr.columns)
    out = [(X_tr.astype(float), y_tr.astype(int))]
    for df in parts[1:]:
        X, y = to_matrix(engineer(df))
        out.append((X.reindex(columns=cols, fill_value=0).astype(float), y.astype(int)))
    return out


def outcome(fn):
    try:
        fn()
        return "ok"
    except Exception as e:  # noqa: BLE001 - the point is to record which error each version raises
        return f"{type(e).__name__}: {str(e).splitlines()[0]}"


def main():
    if not train.HAS_XGB:
        raise SystemExit("xgboost does not load even with scikit-learn's libomp")
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = tiny()
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    built = train.build_models(pos_weight)
    xgb = built["xgboost"]
    train.fit(xgb, "xgboost", X_tr, y_tr, X_val, y_val)  # as fraud-train fits and ships it
    models = {"xgboost (train.py)": xgb, "GaussianNB": GaussianNB(),
              "logistic_regression (train.py Pipeline)": built["logistic_regression"]}
    y_val_np, y_te_np = y_val.to_numpy(), y_te.to_numpy()
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for version, rev in VERSIONS.items():
            mod = load_version(version, rev, Path(tmp))
            for name, model in models.items():
                bundle = {"name": name, "model": model, "columns": list(X_tr.columns)}
                results.setdefault(version, {})[name] = {
                    "weighting_study": outcome(lambda m=mod, b=bundle: m.weighting_study(
                        b, X_tr, y_tr, X_val, y_val_np, X_te, y_te_np)),
                    "learning_curve": outcome(lambda m=mod, b=bundle: m.learning_curve(
                        b, X_tr, y_tr, X_val, y_val_np, X_te, y_te_np, fractions=(0.5, 1.0))),
                }
                print(version, name, results[version][name])
    path = write_json(OUT / "experiments_xgb_check.json", {
        "data": "synthetic PaySim-shaped; synth.generate(6_000, 0.03, seed=11), split seed 11 (the tests' tiny data)",
        "versions": {k: (v or "working tree") for k, v in VERSIONS.items()},
        "note": "fraud-experiments runs weighting_study first, so it exits 1 if weighting_study raises",
        "pandas": pd.__version__, "results": results})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
