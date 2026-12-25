"""A17 (research novelty) experiment N3: the privacy audit under the metric the membership-inference literature uses.

`privacy.py` reports the loss-threshold attack (Yeom et al. 2018) as ROC-AUC and max(TPR - FPR) on balanced
samples, 58 training frauds against the 58 test frauds. Carlini et al. ("Membership Inference Attacks From First
Principles", IEEE S&P 2022) argue that average-case metrics such as AUC say little about privacy and that attacks
should be judged by their true-positive rate at a low false-positive rate. This script re-scores the same attack on
the saved models with that metric, using every training fraud as a member and the held-out frauds as non-members,
with bootstrap intervals (members and non-members resampled separately), and states the smallest false-positive
rate the held-out frauds can resolve at all.

No model is trained and nothing in models/ or reports/ is written. Synthetic data (the project's generator).

Caveat (added after independent verification): for the served hist_gradient_boosting model, "every training fraud"
includes the stratified tenth that its early stopping (validation_fraction=0.1) held out and grew no tree on (27 of
the 273, docs/privacy_deep_audit.md section 4). Those rows behave as non-members, so the booster's TPR and AUC here
are biased toward chance; the size of that bias was not measured.

    $PY scripts/sprint/a17-novelty/mi_low_fpr.py [--record]
Writes experiments/results/a17-novelty/mi_low_fpr.json.
"""

import json
import sys

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from fraud_detection import config
from fraud_detection.privacy import per_example_loss
from fraud_detection.train import load_split

OUT = config.ROOT / "experiments" / "results" / "a17-novelty" / "mi_low_fpr.json"
MODELS = ("logistic_regression", "random_forest", "hist_gradient_boosting")
FPRS = (0.0, 0.01, 0.05, 0.1)


def tpr_at_fpr(member: np.ndarray, score: np.ndarray, fprs=FPRS) -> dict:
    """Largest TPR whose FPR does not exceed each target (ties handled by roc_curve's distinct thresholds)."""
    fpr, tpr, _ = roc_curve(member, score)
    return {f"tpr_at_fpr_{x:g}": float(tpr[fpr <= x + 1e-12].max()) for x in fprs}


def attack_scores(model, X_in, y_in, X_out, y_out) -> tuple[np.ndarray, np.ndarray]:
    """Membership score = - per-example loss (lower loss -> more likely a member)."""
    return -per_example_loss(model, X_in, np.asarray(y_in)), -per_example_loss(model, X_out, np.asarray(y_out))


def evaluate(s_in: np.ndarray, s_out: np.ndarray, n_boot: int, seed: int) -> dict:
    member = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]
    score = np.r_[s_in, s_out]
    point = {"auc": float(roc_auc_score(member, score)), **tpr_at_fpr(member, score)}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        a = rng.choice(s_in, len(s_in)); b = rng.choice(s_out, len(s_out))
        m = np.r_[np.ones(len(a)), np.zeros(len(b))]
        sc = np.r_[a, b]
        draws["auc"].append(roc_auc_score(m, sc))
        for k, v in tpr_at_fpr(m, sc).items():
            draws[k].append(v)
    return {"n_members": int(len(s_in)), "n_non_members": int(len(s_out)),
            "smallest_resolvable_fpr": 1.0 / len(s_out), "point": point,
            "ci95": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()},
            "share_of_members_with_lower_loss_than_every_non_member": point["tpr_at_fpr_0"]}


def main(argv=None) -> int:
    record = "--record" in (sys.argv[1:] if argv is None else argv)
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    out = {"data": config.data_source(), "members": "all training frauds", "fprs": list(FPRS), "models": {}}
    for name in MODELS:
        b = joblib.load(config.MODELS_DIR / f"{name}.joblib")
        cols = b["columns"]
        model = b["model"]

        def X(df, cols=cols):
            return df.reindex(columns=cols, fill_value=0)

        f_tr, f_val, f_te = (y_tr == 1).to_numpy(), (y_val == 1).to_numpy(), (y_te == 1).to_numpy()
        s_in, s_te = attack_scores(model, X(X_tr[f_tr]), y_tr[f_tr], X(X_te[f_te]), y_te[f_te])
        s_val = -per_example_loss(model, X(X_val[f_val]), y_val[f_val].to_numpy())
        res = {"fraud_vs_test_frauds": evaluate(s_in, s_te, 1000, 0),
               "fraud_vs_val_and_test_frauds": evaluate(s_in, np.r_[s_val, s_te], 1000, 1)}
        out["models"][name] = res
        r = res["fraud_vs_val_and_test_frauds"]
        print(f"{name:24s} AUC {r['point']['auc']:.3f} {r['ci95']['auc']} | TPR@FPR0 {r['point']['tpr_at_fpr_0']:.3f} "
              f"{r['ci95']['tpr_at_fpr_0']} | TPR@1% {r['point']['tpr_at_fpr_0.01']:.3f} | "
              f"TPR@5% {r['point']['tpr_at_fpr_0.05']:.3f} {r['ci95']['tpr_at_fpr_0.05']} "
              f"(members {r['n_members']}, non-members {r['n_non_members']})")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}")
    if record:
        from fraud_detection import tracking

        metrics, ci = {}, {}
        for name, res in out["models"].items():
            r = res["fraud_vs_val_and_test_frauds"]
            for k, v in r["point"].items():
                metrics[f"{name}.{k}"] = v
                ci[f"{name}.{k}"] = r["ci95"][k]
            metrics[f"{name}.n_non_members"] = r["n_non_members"]
        rec = tracking.record("mi_tpr_at_low_fpr", study="a17-novelty", dataset="synthetic_paysim",
                              data_paths=[config.PROCESSED_DIR / f"{p}.parquet" for p in ("train", "val", "test")],
                              split="random 70/15/15", seeds=[config.SEED],
                              config={"attack": "loss threshold (Yeom et al. 2018)", "members": "all training frauds",
                                      "non_members": "validation + test frauds", "n_boot": 1000},
                              model=",".join(MODELS), attack="membership inference", metrics=metrics, ci=ci,
                              artifacts=[OUT], notes="re-scoring of the saved models; no training")
        print(f"recorded {rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
