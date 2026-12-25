"""Release gate: may this challenger replace the champion?

Retraining is routine; promoting is a decision. A new bundle (a retrain, the hardened model, a tuned variant)
is compared with the model currently in `best.joblib` on the same held-out test split, and a fixed set of
checks decides whether it may be promoted:

- feature contract: identical feature columns, so every consumer keeps working;
- quality: test PR-AUC not below the champion's minus a tolerance; recall at the model's own threshold not down
  by more than a tolerance;
- robustness: recall under the combined evasion attack not below the champion's minus a tolerance;
- calibration: expected calibration error of the raw score not worse by more than a tolerance;
- segment fairness: worst false-positive disparity across the audited segments not above max(champion, 1.25).

Every check is reported with both values and the rule, so a "hold" names its reasons. The PR-AUC and recall
margins are also compared with a paired bootstrap of the difference on the same test rows: a failing margin that is
within two bootstrap standard deviations of zero is marked "within noise", so a hold on it is read as "not shown
to be at least as good" rather than "shown to be worse". `--promote` carries the
decision out: the champion is kept as `best.previous.joblib`, the challenger becomes `best.joblib` (keeping the
champion's calibrator, review band, conformal quantiles and OOD detector only when the challenger has none of
its own, and only if the columns match), and the run log records the promotion. The gate never retrains.
"""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config, runlog
from fraud_detection.adversarial import recall_under_attack
from fraud_detection.calibration import expected_calibration_error
from fraud_detection.fairness import DISPARITY_FLAG, audit, train_edges
from fraud_detection.features import matrix

RELEASE_PATH = config.ROOT / "reports" / "release.md"
TOLERANCE = {"pr_auc": 0.005, "recall": 0.02, "attack_recall": 0.02, "ece": 0.01}
# Only attachments fitted on the feature space may move to a new model. The calibrator, review band and conformal
# quantiles are fitted to one model's scores and are invalid for another (audit AUD-28): after a promotion, run
# fraud-calibrate and fraud-conformal on the new champion.
CARRY_OVER = ("ood",)
REFIT_AFTER_PROMOTION = ("calibrator", "cost_threshold", "review_band", "conformal")


def measure(bundle: dict, test: pd.DataFrame, seed: int = config.SEED) -> dict:
    """Everything the gate compares, for one bundle, on the test split."""
    y = test[config.TARGET].to_numpy()
    p = bundle["model"].predict_proba(matrix(bundle, test))[:, 1]
    thr = float(bundle.get("threshold", 0.5))
    out = _measure(bundle, test, y, p, thr, seed)
    out["_proba"] = p
    return out


def _measure(bundle, test, y, p, thr, seed) -> dict:
    pred = p >= thr
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    attacked = recall_under_attack(bundle, frauds, thr, seed)
    _, summary = audit(test.reset_index(drop=True), pred.astype(int), edges=train_edges())
    return {"name": bundle["name"], "threshold": thr, "columns": list(bundle["columns"]),
            "pr_auc": float(average_precision_score(y, p)),
            "recall": float(pred[y == 1].mean()) if (y == 1).any() else float("nan"),
            "fpr": float(pred[y == 0].mean()),
            "attack_recall": float(attacked["combined"]["recall"]),
            "ece": expected_calibration_error(y, p),
            "disparity": float(summary["disparity_ratio"].max()) if len(summary) else float("nan")}


def noise(champion: dict, challenger: dict, y: np.ndarray, n_boot: int = 200) -> dict[str, float]:
    """Bootstrap std of (challenger - champion) for the metrics the gate compares on the same rows."""
    from fraud_detection.confidence import paired_bootstrap

    if "_proba" not in champion or "_proba" not in challenger:
        return {}
    d = paired_bootstrap(y, champion["_proba"], challenger["_proba"], champion["threshold"], challenger["threshold"],
                         n_boot)
    return {"test PR-AUC": float(d.pr_auc.std()), "recall at own threshold": float(d.recall.std())}


def checks(champion: dict, challenger: dict, tol: dict = TOLERANCE, noise_std: dict | None = None) -> pd.DataFrame:
    c, n = champion, challenger
    rows = [
        {"check": "feature contract", "champion": len(champion["columns"]), "challenger": len(challenger["columns"]),
         "rule": "identical columns", "passed": champion["columns"] == challenger["columns"]},
        {"check": "test PR-AUC", "champion": champion["pr_auc"], "challenger": challenger["pr_auc"],
         "rule": f">= champion - {tol['pr_auc']}", "passed": n["pr_auc"] >= c["pr_auc"] - tol["pr_auc"]},
        {"check": "recall at own threshold", "champion": champion["recall"], "challenger": challenger["recall"],
         "rule": f">= champion - {tol['recall']}", "passed": n["recall"] >= c["recall"] - tol["recall"]},
        {"check": "recall under combined attack", "champion": champion["attack_recall"],
         "challenger": challenger["attack_recall"], "rule": f">= champion - {tol['attack_recall']}",
         "passed": challenger["attack_recall"] >= champion["attack_recall"] - tol["attack_recall"]},
        {"check": "calibration error (ECE)", "champion": champion["ece"], "challenger": challenger["ece"],
         "rule": f"<= champion + {tol['ece']}", "passed": challenger["ece"] <= champion["ece"] + tol["ece"]},
    ]
    if not (np.isnan(champion["disparity"]) or np.isnan(challenger["disparity"])):
        cap = max(champion["disparity"], DISPARITY_FLAG)
        rows.append({"check": "worst FPR disparity", "champion": champion["disparity"],
                     "challenger": challenger["disparity"], "rule": f"<= max(champion, {DISPARITY_FLAG})",
                     "passed": challenger["disparity"] <= cap})
    df = pd.DataFrame(rows)
    df["within_noise"] = False
    for check, sd in (noise_std or {}).items():
        m = df.check == check
        diff = df.loc[m, "challenger"].astype(float) - df.loc[m, "champion"].astype(float)
        df.loc[m, "within_noise"] = (diff.abs() <= 2 * sd).to_numpy()
    return df


def decide(table: pd.DataFrame) -> tuple[str, list[str]]:
    failed = table[~table.passed]
    if failed.empty:
        return "promote", []
    noise_note = "; within bootstrap noise: not shown to be worse, nor to be at least as good"
    return "hold", [(f"{r.check}: {r.challenger:.4f} vs champion {r.champion:.4f} (rule {r.rule})"
                     + (noise_note if getattr(r, "within_noise", False) else ""))
                    if r.check != "feature contract" else "feature contract: the challenger's columns differ"
                    for r in failed.itertuples()]


def promote(challenger_path, champion_path=None) -> dict:
    champion_path = champion_path or config.MODELS_DIR / "best.joblib"
    champion = joblib.load(champion_path)
    challenger = joblib.load(challenger_path)
    if champion["columns"] == challenger["columns"]:
        for key in CARRY_OVER:
            if key in champion and key not in challenger:
                challenger[key] = champion[key]
    challenger["needs_refit"] = [k for k in REFIT_AFTER_PROMOTION if k not in challenger]
    challenger["promoted_from"] = str(challenger_path)
    challenger["promoted_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    shutil.copy(champion_path, champion_path.with_name(f"{champion_path.stem}.previous.joblib"))
    joblib.dump(challenger, champion_path)
    return challenger


def write_report(champion: dict, challenger: dict, table: pd.DataFrame, verdict: str, reasons: list[str],
                 challenger_path: str, promoted: bool, path=None):
    path = path or RELEASE_PATH
    L = ["# Release gate", "", f"_Data: {config.data_source()}._", "",
         f"Champion `{champion['name']}` (models/best.joblib, threshold {champion['threshold']:.4f}) vs challenger "
         f"`{challenger['name']}` ({challenger_path}, threshold {challenger['threshold']:.4f}) on the held-out test "
         "split.", "", "| Check | Champion | Challenger | Rule | Pass | Within noise |", "|---|---|---|---|---|---|"]
    for r in table.itertuples():
        fmt = (lambda v: f"{int(v)} columns") if r.check == "feature contract" else (lambda v: f"{v:.4f}")
        wn = "yes" if getattr(r, "within_noise", False) else "-"
        L.append(f"| {r.check} | {fmt(r.champion)} | {fmt(r.challenger)} | {r.rule} | {'yes' if r.passed else 'NO'} | "
                 f"{wn} |")
    L += ["", f"## Verdict: {verdict.upper()}", ""]
    if reasons:
        L += ["Held because:", ""] + [f"- {x}" for x in reasons]
    else:
        L.append("Every check passed. " + ("The challenger has been promoted; the previous champion is kept as "
                                            "`models/best.previous.joblib`." if promoted else
                                            "Run with `--promote` to make it the champion."))
    L += ["", "Tolerances: " + ", ".join(f"{k} {v}" for k, v in TOLERANCE.items()) + ". A gate is only as honest as "
          "its tolerances; they are listed so that loosening them is a visible act. 'Within noise' means the margin is "
          "inside two bootstrap standard deviations of the paired difference on this test split "
          "(`reports/confidence.md`); such a hold says the challenger is not shown to be at least as good, not that it "
          "is worse.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("challenger", help="path to a model bundle, e.g. models/hardened.joblib")
    p.add_argument("--champion", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--promote", action="store_true", help="replace the champion if every check passes")
    a = p.parse_args()
    champion_b, challenger_b = joblib.load(a.champion), joblib.load(a.challenger)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    print(f"measuring champion {champion_b['name']} and challenger {challenger_b['name']} on {len(test):,} test rows")
    champion, challenger = measure(champion_b, test), measure(challenger_b, test)
    table = checks(champion, challenger, noise_std=noise(champion, challenger, test[config.TARGET].to_numpy()))
    verdict, reasons = decide(table)
    print(table.to_string(index=False)); print("verdict:", verdict)
    for r in reasons:
        print("  -", r)
    promoted = False
    if a.promote and verdict == "promote":
        promote(Path(a.challenger), Path(a.champion))
        runlog.record(kind="promotion", challenger=a.challenger, champion=a.champion, verdict=verdict,
                      pr_auc=challenger["pr_auc"], recall=challenger["recall"],
                      attack_recall=challenger["attack_recall"])
        promoted = True
        print(f"promoted {a.challenger} -> {a.champion}; previous champion kept as best.previous.joblib")
        print("the new champion has no calibrator, review band or conformal quantiles of its own: "
              "run fraud-calibrate and fraud-conformal before serving it")
    write_report(champion, challenger, table, verdict, reasons, a.challenger, promoted)
    (config.MODELS_DIR / "release.json").write_text(json.dumps(
        {"champion": {k: v for k, v in champion.items() if k not in ("columns", "_proba")},
         "challenger": {k: v for k, v in challenger.items() if k not in ("columns", "_proba")},
         "challenger_path": a.challenger,
         "checks": table.to_dict(orient="records"), "verdict": verdict, "reasons": reasons, "promoted": promoted},
        indent=2, default=float))
    print(f"wrote {RELEASE_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
