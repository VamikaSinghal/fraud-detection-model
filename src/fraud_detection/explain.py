"""Explanations: global feature effects and per-transaction reasons.

Uses SHAP TreeExplainer for tree models. If SHAP cannot handle the model, falls back to a model-agnostic
reference-substitution attribution (replace one feature with its training median and measure the change
in log-odds), so every model still yields reasons. Contributions are in log-odds; positive pushes toward fraud.

The reference is fixed: the `reference` argument, else the bundle's own `reference` rows, else a fixed sample of
the training split. It used to default to the median of the rows being explained, so a single row was its own
reference (every contribution 0, every reason "toward legit") and a row's reasons changed with the rest of its
batch (sprint A10, LLM-09).
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.features import matrix

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def _estimator(model):
    return model[-1] if hasattr(model, "steps") else model


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


_features = matrix  # kept for callers that imported the old name
_REFERENCE_CACHE: dict = {}


def default_reference(bundle: dict, n: int = 20_000, seed: int = config.SEED) -> pd.DataFrame:
    """Reference rows for reference substitution, never the rows being explained: the bundle's `reference` if it
    carries one, else a fixed sample of the training split (cached per file and column set)."""
    if bundle.get("reference") is not None:
        return bundle["reference"]
    path = config.PROCESSED_DIR / "train.parquet"
    if not path.exists():
        raise RuntimeError(f"reference substitution needs reference rows: pass `reference`, store them in the bundle "
                           f"under 'reference', or provide the training split at {path}")
    key = (str(path), path.stat().st_mtime_ns, tuple(bundle["columns"]))
    if key not in _REFERENCE_CACHE:
        train = pd.read_parquet(path)
        _REFERENCE_CACHE[key] = matrix(bundle, train.sample(n=min(n, len(train)), random_state=seed))
    return _REFERENCE_CACHE[key]


def attributions(bundle: dict, X: pd.DataFrame, reference: pd.DataFrame | None = None):
    """Return (matrix of per-feature log-odds contributions, method name)."""
    model = bundle["model"]
    if HAS_SHAP and not hasattr(model, "steps"):
        try:
            sv = shap.TreeExplainer(_estimator(model)).shap_values(X)
            if isinstance(sv, list):
                sv = sv[1]
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            return np.asarray(sv), "shap_tree"
        except Exception as e:  # noqa: BLE001 - shap raises assorted errors for unsupported models
            print(f"shap unavailable for {bundle['name']} ({type(e).__name__}); using reference substitution")
    ref = (reference if reference is not None else default_reference(bundle)).median()
    base = _logit(model.predict_proba(X)[:, 1])
    out = np.zeros(X.shape, dtype=float)
    for j, col in enumerate(X.columns):
        Xj = X.copy()
        Xj[col] = ref[col]
        out[:, j] = base - _logit(model.predict_proba(Xj)[:, 1])
    return out, "reference_substitution"


def explain_rows(bundle: dict, df: pd.DataFrame, top: int = 5, reference=None) -> list[dict]:
    X = _features(bundle, df)
    proba = bundle["model"].predict_proba(X)[:, 1]
    contrib, method = attributions(bundle, X, reference)
    out = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(contrib[i]))[:top]
        out.append({
            "row": int(df.index[i]),
            "probability": round(float(proba[i]), 6),
            "method": method,
            "reasons": [{"feature": X.columns[j], "value": round(float(X.iloc[i, j]), 4),
                         "contribution": round(float(contrib[i, j]), 4),
                         "direction": "toward fraud" if contrib[i, j] > 0 else "toward legit"} for j in order],
        })
    return out


def global_figures(bundle: dict, n: int = 5000, seed: int = config.SEED):
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    sample = pd.concat([test[test[config.TARGET] == 1], test[test[config.TARGET] == 0].sample(
        n=max(n - int((test[config.TARGET] == 1).sum()), 100), random_state=seed)])
    X = _features(bundle, sample)
    contrib, method = attributions(bundle, X)
    mean_abs = pd.Series(np.abs(contrib).mean(0), index=X.columns).sort_values(ascending=False)

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    top = mean_abs.head(15).iloc[::-1]
    ax.barh(top.index, top.values)
    ax.set(title=f"Mean |contribution| ({method})", xlabel="mean |log-odds contribution|")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "shap_bar.png", dpi=120); plt.close(fig)

    if HAS_SHAP:
        # shap shuffles the dots and breaks ties in their placement at random; without `rng` it draws from numpy's
        # unseeded global generator and the figure was a different file on every run (sprint A15, REP-17). A new
        # generator per call, so repeated calls in one process write the same file too
        shap.summary_plot(contrib, X, max_display=15, show=False, rng=np.random.default_rng(seed))
        plt.title(f"Feature effects ({method})")
        plt.gcf().set_size_inches(8, 6); plt.tight_layout()
        plt.savefig(config.FIGURES_DIR / "shap_summary.png", dpi=120); plt.close()
    mean_abs.to_csv(config.FIGURES_DIR / "shap_mean_abs.csv")
    return mean_abs, method


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", help="raw PaySim-format CSV to explain")
    p.add_argument("--out", default=None, help="write reasons as JSON here")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--all", action="store_true", help="explain every row, not just flagged ones")
    p.add_argument("--global", dest="global_", action="store_true", help="write global importance figures")
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    a = p.parse_args()
    bundle = joblib.load(a.model)

    if a.global_:
        mean_abs, method = global_figures(bundle)
        print(f"global importance ({method}):")
        print(mean_abs.head(8).round(4).to_string())
    if a.input:
        df = pd.read_csv(a.input)
        if not a.all:
            X = _features(bundle, df)
            flagged = bundle["model"].predict_proba(X)[:, 1] >= bundle.get("threshold", 0.5)
            df = df[flagged]
        if df.empty:
            raise SystemExit("no rows to explain (nothing flagged; pass --all to explain every row)")
        reasons = explain_rows(bundle, df, top=a.top)
        for r in reasons[:5]:
            top_r = ", ".join(f"{x['feature']}={x['value']} ({x['contribution']:+.2f})" for x in r["reasons"][:3])
            print(f"row {r['row']}: p={r['probability']:.4f}  {top_r}")
        if a.out:
            with open(a.out, "w") as f:
                json.dump(reasons, f, indent=2)
            print(f"wrote {len(reasons)} explanations to {a.out}")


if __name__ == "__main__":
    main()
