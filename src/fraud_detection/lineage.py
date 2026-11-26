"""Artifact lineage: do the reports describe the model that is actually in models/best.joblib?

Every trust module writes a report from whatever model and data existed when it ran. Retrain, forget to re-run
one of them, and the model card quotes a robustness number for a model that no longer exists. This module makes
that visible: it fingerprints the current model (a hash of its pickled estimator and its feature columns) and the
processed data, records when each artifact was written, and flags every report and JSON that predates the model
or the data it should describe. `fraud-lineage --strict` exits non-zero when anything is stale, which is how a CI
job or a release gate can insist on a consistent set of artifacts.
"""

import argparse
import hashlib
import json
import pickle
from datetime import UTC, datetime

import joblib

from fraud_detection import config

LINEAGE_PATH = config.ROOT / "reports" / "lineage.md"
# artifacts that describe the best model: (json in models/, report in reports/)
MODEL_ARTIFACTS = {
    "evaluate": ("test_metrics.json", "results.md"), "attack": ("robustness.json", "robustness.md"),
    "calibrate": ("calibration.json", "calibration.md"), "drift": ("drift.json", "drift.md"),
    "fairness": ("fairness.json", "fairness.md"), "conformal": ("conformal.json", "conformal.md"),
    "safety-evals": ("safety_evals.json", "safety_evals.md"), "ablation": ("ablation.json", "ablation.md"),
    "uncertainty": ("uncertainty.json", "uncertainty.md"), "experiments": ("experiments.json", "experiments.md"),
    "thresholds": ("threshold_policy.json", "threshold_policy.md"), "ood": ("ood.json", "ood.md"),
    "counterfactual": ("counterfactual.json", "counterfactual.md"), "privacy": ("privacy.json", "privacy.md"),
    "release": ("release.json", "release.md"), "replay": ("replay.json", "replay.md"),
    "feedback": ("feedback.json", "feedback.md"), "poison": ("poison.json", "poison.md"),
    "policy": ("policy.json", "policy.md"), "stability": ("stability.json", "stability.md"),
    "scorecard": ("scorecard.json", "scorecard.md"), "confidence": ("confidence.json", "confidence.md"),
}
DOCS = {"model card": config.ROOT / "MODEL_CARD.md", "report": config.ROOT / "REPORT.md",
        "datasheet": config.ROOT / "DATASHEET.md", "threat model": config.ROOT / "THREAT_MODEL.md",
        "readme summary": config.ROOT / "README.md"}


def model_fingerprint(bundle: dict) -> str:
    est = bundle["model"]
    h = hashlib.sha256(pickle.dumps(est, protocol=5))
    h.update(json.dumps(list(bundle["columns"])).encode())
    return h.hexdigest()[:16]


def data_fingerprint() -> str | None:
    parts = []
    for name in ("train", "val", "test"):
        p = config.PROCESSED_DIR / f"{name}.parquet"
        if not p.exists():
            return None
        st = p.stat()
        parts.append(f"{name}:{st.st_size}:{int(st.st_mtime)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _mtime(p) -> float | None:
    return p.stat().st_mtime if p.exists() else None


def estimator_time(bundle: dict | None) -> float | None:
    """When the estimator inside best.joblib last changed. best.joblib itself is rewritten by calibrate, conformal and
    ood, which attach things without touching the estimator, so its own mtime is not the answer: use the training
    artifact for the model's class, or the promotion time if the bundle was promoted through the release gate."""
    if bundle is None:
        return None
    if bundle.get("promoted_at"):
        return datetime.fromisoformat(bundle["promoted_at"]).timestamp()
    trained = config.MODELS_DIR / f"{bundle['name']}.joblib"
    return _mtime(trained) if trained.exists() else _mtime(config.MODELS_DIR / "best.joblib")


def audit() -> dict:
    best = config.MODELS_DIR / "best.joblib"
    bundle = joblib.load(best) if best.exists() else None
    model_time = estimator_time(bundle)
    data_time = max((_mtime(config.PROCESSED_DIR / f"{n}.parquet") or 0) for n in ("train", "val", "test"))
    out = {"checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "model": {"path": str(best.relative_to(config.ROOT)), "exists": best.exists(),
                     "fingerprint": model_fingerprint(bundle) if bundle else None,
                     "name": bundle["name"] if bundle else None, "written": _iso(model_time),
                     "promoted_from": bundle.get("promoted_from") if bundle else None},
           "data": {"fingerprint": data_fingerprint(), "written": _iso(data_time) if data_time else None},
           "artifacts": [], "stale": [], "missing": []}
    for step, (js, md) in MODEL_ARTIFACTS.items():
        jp, mp = config.MODELS_DIR / js, config.ROOT / "reports" / md
        t = min(x for x in (_mtime(jp), _mtime(mp)) if x is not None) if (jp.exists() or mp.exists()) else None
        row = {"step": step, "json": js if jp.exists() else None, "report": md if mp.exists() else None,
               "written": _iso(t)}
        if t is None:
            row["status"] = "missing"; out["missing"].append(step)
        elif (model_time and t < model_time) or (data_time and t < data_time):
            row["status"] = "stale"; out["stale"].append(step)
        else:
            row["status"] = "fresh"
        out["artifacts"].append(row)
    newest_artifact = max((a_t for a_t in (_mtime(config.ROOT / "reports" / md) for _, md in MODEL_ARTIFACTS.values())
                           if a_t is not None), default=0)
    out["docs"] = []
    for name, p in DOCS.items():
        t = _mtime(p)
        reference = data_time if name == "datasheet" else newest_artifact  # the datasheet describes the data only
        status = "missing" if t is None else "stale" if t < reference else "fresh"
        out["docs"].append({"doc": name, "path": p.name, "written": _iso(t), "status": status})
        if status == "stale":
            out["stale"].append(name)
    out["stale_artifacts"] = [s for s in out["stale"] if s in MODEL_ARTIFACTS]  # the docs are rebuilt from these
    return out


def _iso(t: float | None) -> str | None:
    return datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds") if t else None


def write_report(res: dict, path=None):
    path = path or LINEAGE_PATH
    m, d = res["model"], res["data"]
    L = ["# Artifact lineage", "", f"_Checked {res['checked_at']}. Data: {config.data_source()}._", "",
         f"Model `{m['name']}` in `{m['path']}`, fingerprint `{m['fingerprint']}`, written {m['written']}"
         + (f", promoted from `{m['promoted_from']}`" if m.get("promoted_from") else "") + ".",
         f"Processed data fingerprint `{d['fingerprint']}`, written {d['written']}.", "",
         "| Step | JSON | Report | Written | Status |", "|---|---|---|---|---|"]
    L += [f"| {a['step']} | {a['json'] or '-'} | {a['report'] or '-'} | {a['written'] or '-'} | {a['status']} |"
          for a in res["artifacts"]]
    L += ["", "| Document | Written | Status |", "|---|---|---|"]
    L += [f"| {x['doc']} ({x['path']}) | {x['written'] or '-'} | {x['status']} |" for x in res["docs"]]
    L += ["", ("**Stale:** " + ", ".join(res["stale"]) + ". These were written before the current model or data; "
               "re-run them before quoting their numbers." if res["stale"] else
               "Every artifact postdates the current model and data."),
          ("**Not run:** " + ", ".join(res["missing"]) + "." if res["missing"] else ""),
          "", "A stale report is not wrong, it is about a different model. The model card and REPORT.md are rebuilt "
          "from these artifacts, so they inherit any staleness listed here.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(x for x in L if x is not None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict", action="store_true", help="exit 1 if any artifact is stale")
    a = p.parse_args()
    res = audit()
    write_report(res)
    (config.MODELS_DIR / "lineage.json").write_text(json.dumps(res, indent=2))
    print(f"model {res['model']['name']} fingerprint {res['model']['fingerprint']}; "
          f"{len(res['stale'])} stale, {len(res['missing'])} missing")
    for s in res["stale"]:
        print("  stale:", s)
    print(f"wrote {LINEAGE_PATH.relative_to(config.ROOT)}")
    if a.strict and res["stale"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
