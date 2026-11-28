"""Is the headline PR-AUC (0.8887) the expected result of the tuned configuration, or a lucky seed?

The tuning search (tune.py) scores 13 configurations on validation with every model's random_state fixed at
config.SEED (42), which fixes HistGradientBoosting's internal early-stopping split; the winner is then retrained with
the same seed and reported. If the winner was partly chosen for how it interacts with that one split, other seeds
should score lower on test. This script measures:

1. test PR-AUC of the tuned configuration over many training seeds, and the rank of seed 42 among them;
2. the same for the default (untuned) configuration, paired by seed, so the tuning gain has a seed distribution;
3. the whole procedure re-run with other search seeds (sampling and model seed both changed): which configuration
   wins and what it scores on test.

Data: the baseline synthetic splits (data/processed). Test is used only to score fixed configurations.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from fraud_detection import config, tracking
from fraud_detection.train import build_models, load_split
from fraud_detection.tune import SPACES, search

OUT = Path("experiments/results/orchestrator")
STUDY = "orchestrator"
TUNED = json.loads((config.MODELS_DIR / "tuned_params.json").read_text())["hist_gradient_boosting"]


def data():
    X_tr, y_tr = load_split("train")
    X_val, y_val = load_split("val")
    X_te, y_te = load_split("test")
    cols = list(X_tr.columns)
    return X_tr, y_tr, X_val.reindex(columns=cols, fill_value=0), y_val, X_te.reindex(columns=cols, fill_value=0), y_te


def seed_distribution(n_seeds: int = 20):
    X_tr, y_tr, X_val, y_val, X_te, y_te = data()
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    base = build_models(pw)["hist_gradient_boosting"]
    rows = []
    seeds = sorted(set(range(n_seeds)) | {config.SEED})
    with tracking.Timer() as t:
        for s in seeds:
            for label, params in (("tuned", TUNED), ("default", {})):
                m = clone(base).set_params(random_state=s, **params).fit(X_tr, y_tr)
                rows.append({"seed": s, "config": label,
                             "val_pr_auc": float(average_precision_score(y_val, m.predict_proba(X_val)[:, 1])),
                             "test_pr_auc": float(average_precision_score(y_te, m.predict_proba(X_te)[:, 1])),
                             "n_iter": int(m.n_iter_)})
                print(f"seed {s:2d} {label:7s}: val {rows[-1]['val_pr_auc']:.4f} test {rows[-1]['test_pr_auc']:.4f} "
                      f"iters {rows[-1]['n_iter']}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "seed_optimism.csv", index=False)
    wide = df.pivot(index="seed", columns="config", values="test_pr_auc")
    others = wide.drop(index=config.SEED)
    gain = (others["tuned"] - others["default"]).to_numpy()
    rng = np.random.default_rng(0)
    boot = [rng.choice(gain, len(gain)).mean() for _ in range(5000)]
    metrics = {
        "reported_seed": config.SEED,
        "tuned_test_pr_auc_at_reported_seed": float(wide.loc[config.SEED, "tuned"]),
        "tuned_test_pr_auc_other_seeds_mean": float(others["tuned"].mean()),
        "tuned_test_pr_auc_other_seeds_sd": float(others["tuned"].std(ddof=1)),
        "tuned_test_pr_auc_other_seeds_min": float(others["tuned"].min()),
        "tuned_test_pr_auc_other_seeds_max": float(others["tuned"].max()),
        "rank_of_reported_seed_among_all": int((wide["tuned"] > wide.loc[config.SEED, "tuned"]).sum()) + 1,
        "n_seeds_total": int(len(wide)),
        "default_test_pr_auc_other_seeds_mean": float(others["default"].mean()),
        "default_test_pr_auc_other_seeds_sd": float(others["default"].std(ddof=1)),
        "tuning_gain_mean": float(gain.mean()),
        "tuning_gain_share_positive": float((gain > 0).mean()),
    }
    ci = {"tuning_gain_mean": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    paths = [config.PROCESSED_DIR / f"{s}.parquet" for s in ("train", "val", "test")]
    tracking.record("seed_conditioned_tuning", study=STUDY, dataset="synthetic_paysim", data_paths=paths,
                    split="random 70/15/15 (baseline)", seeds=seeds,
                    config={"tuned": TUNED, "default": "train.build_models HGB"}, model="hist_gradient_boosting",
                    metrics=metrics, ci=ci, runtime_s=t.seconds, artifacts=[OUT / "seed_optimism.csv"],
                    notes="tuning gain = tuned minus default test PR-AUC, paired by training seed, seed 42 excluded; "
                          "interval: bootstrap over seeds")
    print(json.dumps(metrics, indent=1), ci)


def research_replicas(search_seeds=(1, 2, 3)):
    X_tr, y_tr, X_val, y_val, X_te, y_te = data()
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    rows = []
    with tracking.Timer() as t:
        for s in search_seeds:
            base = build_models(pw, seed=s)["hist_gradient_boosting"]
            df = search("hist_gradient_boosting", base, X_tr, y_tr, X_val, y_val, n_iter=12, seed=s)
            best = df.sort_values("val_pr_auc", ascending=False).iloc[0]
            params = {} if best.params == "default" else json.loads(best.params)
            m = clone(base).set_params(**params).fit(X_tr, y_tr)
            rows.append({"search_seed": s, "chosen": best.params, "best_val_pr_auc": float(best.val_pr_auc),
                         "default_val_pr_auc": float(df.iloc[0].val_pr_auc),
                         "test_pr_auc": float(average_precision_score(y_te, m.predict_proba(X_te)[:, 1]))})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tuning_replicas.csv", index=False)
    paths = [config.PROCESSED_DIR / f"{s}.parquet" for s in ("train", "val", "test")]
    tracking.record("tuning_procedure_replicas", study=STUDY, dataset="synthetic_paysim", data_paths=paths,
                    split="random 70/15/15 (baseline)", seeds=list(search_seeds),
                    config={"n_iter": 12, "space": SPACES["hist_gradient_boosting"]}, model="hist_gradient_boosting",
                    metrics={f"test_pr_auc@search_seed_{r.search_seed}": r.test_pr_auc for r in df.itertuples()}
                    | {f"val_gain@search_seed_{r.search_seed}": r.best_val_pr_auc - r.default_val_pr_auc
                       for r in df.itertuples()},
                    runtime_s=t.seconds, artifacts=[OUT / "tuning_replicas.csv"],
                    notes="the full tune-then-train procedure with a different search seed (parameter sampling and "
                          "model random_state); compare with the reported 0.8887 at seed 42")
    print(df.to_string(index=False))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("seeds", "all"):
        seed_distribution()
    if which in ("replicas", "all"):
        research_replicas()
