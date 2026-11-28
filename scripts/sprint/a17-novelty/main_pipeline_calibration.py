"""A17 (research novelty) experiment N1b: the same question as N1 for the main pipeline's own calibration claim.

The independent audit classes "calibration improves probability quality" as verified and robust (claim 18, Brier
0.00097 -> 0.00034 on the synthetic test split). The served model (models/best.joblib) is a HistGradientBoosting
classifier trained with class_weight="balanced", so its raw score is a reweighted posterior. This script compares,
on the 45,000-row synthetic test split (58 frauds):
  raw            the served model's score;
  isotonic       the calibrator saved in the bundle (fitted on validation by calibration.py);
  label-free     the prior-shift correction p = q / (q + r (1 - q)), r = n0 / n1 of the training split;
  unweighted     the same hyperparameters refitted with class_weight=None (seed 42), raw and isotonic on validation.
Differences are paired bootstraps over test rows. No file in models/ or reports/ is written. Synthetic data.

    $PY scripts/sprint/a17-novelty/main_pipeline_calibration.py [--record]
Writes experiments/results/a17-novelty/main_pipeline_calibration.json.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.train import load_split

OUT = config.ROOT / "experiments" / "results" / "a17-novelty" / "main_pipeline_calibration.json"
_spec = importlib.util.spec_from_file_location("a17_cbc", Path(__file__).with_name("calibration_by_construction.py"))
cbc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cbc)


def main(argv=None) -> int:
    record = "--record" in (sys.argv[1:] if argv is None else argv)
    t0 = time.time()
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    cols = bundle["columns"]
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = (load_split(s) for s in ("train", "val", "test"))
    X_tr, X_val, X_te = (X.reindex(columns=cols, fill_value=0) for X in (X_tr, X_val, X_te))
    y_tr, y_val, y_te = (np.asarray(y).astype(int) for y in (y_tr, y_val, y_te))
    model = bundle["model"]
    params = model.get_params()
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    q_te = model.predict_proba(X_te)[:, 1]
    variants = {"raw": q_te, "isotonic": bundle["calibrator"].predict(q_te),
                "label_free": cbc.prior_correct(q_te, ratio)}
    plain = clone(model).set_params(class_weight=None)
    plain.fit(X_tr, y_tr)
    p_val, p_te = plain.predict_proba(X_val)[:, 1], plain.predict_proba(X_te)[:, 1]
    variants["unweighted_raw"] = p_te
    variants["unweighted_isotonic"] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        p_val, y_val).predict(p_te)
    per_row, summary = {}, {}
    for name, p in variants.items():
        losses = cbc.row_losses(y_te, p)
        for loss, v in losses.items():
            per_row[f"{loss}:{name}"] = v
        summary[name] = {"brier": float(losses["brier"].mean()), "logloss": float(losses["logloss"].mean()),
                         "mean_prob": float(np.mean(p))}
    contrasts = {}
    for loss in ("brier", "logloss"):
        contrasts[f"{loss}: isotonic - raw (the published claim)"] = (f"{loss}:isotonic", f"{loss}:raw")
        contrasts[f"{loss}: label_free - raw"] = (f"{loss}:label_free", f"{loss}:raw")
        contrasts[f"{loss}: isotonic - label_free"] = (f"{loss}:isotonic", f"{loss}:label_free")
        contrasts[f"{loss}: unweighted_isotonic - unweighted_raw"] = (f"{loss}:unweighted_isotonic",
                                                                     f"{loss}:unweighted_raw")
        contrasts[f"{loss}: unweighted_raw - isotonic"] = (f"{loss}:unweighted_raw", f"{loss}:isotonic")
    boot = cbc.paired_bootstrap(per_row, contrasts, 2000, seed=7)
    share = {loss: (summary["raw"][loss] - summary["label_free"][loss]) / (summary["raw"][loss]
                                                                          - summary["isotonic"][loss])
             for loss in ("brier", "logloss")}
    out = {"data": config.data_source(), "test_rows": int(len(y_te)), "test_frauds": int(y_te.sum()),
           "train_class_ratio_n0_over_n1": ratio, "served_model_class_weight": params.get("class_weight"),
           "unweighted_rounds": int(plain.n_iter_), "served_rounds": int(model.n_iter_),
           "pr_auc": {"served": float(average_precision_score(y_te, q_te)),
                      "unweighted": float(average_precision_score(y_te, p_te))},
           "summary": summary, "paired_bootstrap": boot, "share_of_isotonic_gain_from_label_free_correction": share,
           "runtime_s": round(time.time() - t0, 1)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for name, s in summary.items():
        print(f"{name:22s} Brier {s['brier']:.6f} log loss {s['logloss']:.5f} mean p {s['mean_prob']:.5f}")
    for k, b in boot.items():
        print(f"{k:55s} {b['delta']:+.6f} CI [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}]")
    print(f"PR-AUC served {out['pr_auc']['served']:.4f} unweighted {out['pr_auc']['unweighted']:.4f}; share {share}")
    print(f"wrote {OUT}")
    if record:
        from fraud_detection import tracking

        metrics = {f"{loss}_{name}": s[loss] for name, s in summary.items() for loss in ("brier", "logloss")}
        metrics.update({f"pr_auc_{k}": v for k, v in out["pr_auc"].items()})
        metrics.update({f"share_{k}_gain_label_free": v for k, v in share.items()})
        ci = {k.replace(" ", ""): b["ci95"] for k, b in boot.items()}
        rec = tracking.record("main_pipeline_calibration_by_construction", study="a17-novelty",
                              dataset="synthetic_paysim",
                              data_paths=[config.PROCESSED_DIR / f"{p}.parquet" for p in ("train", "val", "test")],
                              split="random 70/15/15", seeds=[config.SEED],
                              config={"n_boot": 2000, "calibrator": "bundle isotonic (validation)",
                                      "correction": "p = q / (q + r (1 - q)), r = n0/n1 of train"},
                              model="hist_gradient_boosting", metrics=metrics, ci=ci, runtime_s=out["runtime_s"],
                              artifacts=[OUT], notes="served model vs label-free prior correction vs unweighted refit")
        print(f"recorded {rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
