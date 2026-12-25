"""Artifact lineage: do the reports describe the model that is actually in models/best.joblib?

Every trust module writes a report from whatever model and data existed when it ran. Retrain, forget to re-run
one of them, and the model card quotes a robustness number for a model that no longer exists. This module makes
that visible: it fingerprints the current model (a content hash of its estimator, its feature columns and the rule
that turns a score into a decision) and the processed data, records when each artifact was written, and flags every
report and JSON that predates the model or the data it should describe. `fraud-lineage --strict` exits non-zero
when anything is stale, which is how a CI job or a release gate can insist on a consistent set of artifacts.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime

import joblib
import numpy as np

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
    """The identifier `/version`, `X-Model-Fingerprint`, the dashboard and the generated documents quote: the
    fingerprint of the whole decision (`decision_fingerprint`: the estimator and its columns from their content, plus
    the threshold, review band, calibrator, conformal quantiles and OOD detector that turn its score into a decision).

    It used to hash the estimator's pickle bytes, which are not a function of the model (docs/reproducibility_audit.md
    REP-03 and REP-04; docs/security_audit.md SEC-07): pickle writes a shared object once and a back-reference
    afterwards, so the bytes depended on which strings happened to be one object in the process (the first load of
    a file and later loads differed), scikit-learn stores the training machine's OpenMP thread count inside a fitted
    booster, and a changed threshold or review band left the value unchanged. Both audits recommended this switch.
    Values therefore differ from those quoted before 25 December 2026."""
    return decision_fingerprint(bundle)


def pickle_fingerprint(bundle: dict) -> str:
    """The identifier `model_fingerprint` returned until 25 December 2026: a hash of the estimator's pickle bytes and
    its columns. Nothing in the package uses it; it is kept so that the audits' forensic scripts
    (scripts/sprint/a13-security, scripts/sprint/a15-reproducibility) still reproduce what they measured. It is not a
    function of the model (see `model_fingerprint`)."""
    import pickle

    h = hashlib.sha256(pickle.dumps(bundle["model"], protocol=5))
    h.update(json.dumps(list(bundle["columns"])).encode())
    return h.hexdigest()[:16]


# attributes that say how a model is executed, not what it computes: the OpenMP thread count scikit-learn records in
# a fitted histogram booster's bin mapper, worker counts, verbosity, and the library version stamp added on pickling.
# The names are skipped in every dictionary at any depth of the walk, and two of them, `n_jobs` and `verbose`, are
# constructor parameters: the content fingerprint does not see a change to either.
EXECUTION_ONLY = frozenset({"n_threads", "_n_threads", "n_jobs", "nthread", "verbose", "_sklearn_version"})
# the parts of a bundle that turn a score into legit / review / fraud (predict.score)
DECISION_KEYS = ("threshold", "cost_threshold", "review_band", "calibrator", "conformal", "ood")
# what the two content identifiers were shown to be, said next to them wherever they are printed
CONTENT_ID_SCOPE = ("The estimator and decision identifiers did not change with a reload, a new process, the hash "
                    "seed or the training thread count in the checks made, all on one machine; they are computed "
                    "from the state the installed libraries store, so they are tied to the library versions, and "
                    "they leave out the `verbose` and `n_jobs` settings.")


def _feed(h, obj, path: tuple = ()) -> None:
    """Feed a canonical description of `obj` into the hash `h`: values only, in a fixed order, never object
    identity, memory layout or hash order. Arrays go in by dtype, shape and element bytes (record arrays field by
    field, so padding between fields is never read); dicts and sets in sorted order; any other object as its class
    name plus the state `__reduce_ex__` would pickle, walked the same way. Classes, functions and methods go in by
    module and qualified name only: two lambdas with different bodies, or one method bound to two objects, are not
    told apart."""
    if obj is None or isinstance(obj, bool | int | float | complex | str):
        h.update(f"{type(obj).__name__}:{obj!r};".encode())
    elif isinstance(obj, bytes | bytearray | memoryview):
        h.update(b"bytes:" + hashlib.sha256(bytes(obj)).digest())
    elif isinstance(obj, np.generic):
        h.update(f"np:{obj.dtype.str}:{obj.item()!r};".encode())
    elif isinstance(obj, np.ndarray):
        h.update(f"array:{obj.shape};".encode())
        if obj.dtype.names:
            for name in obj.dtype.names:
                h.update(f"field:{name};".encode())
                _feed(h, obj[name], path)
        elif obj.dtype.hasobject:
            for item in obj.ravel().tolist():
                _feed(h, item, path)
        else:
            h.update(obj.dtype.str.encode() + b":" + np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, type) or (callable(obj) and hasattr(obj, "__qualname__")):
        h.update(f"named:{getattr(obj, '__module__', '')}.{obj.__qualname__};".encode())
    elif id(obj) in path:
        h.update(b"cycle;")
    elif callable(getattr(obj, "save_raw", None)) and callable(getattr(obj, "save_config", None)):
        # an xgboost Booster: its pickled state embeds the training configuration, thread count included, while the
        # raw model (trees, objective, learned attributes) does not
        h.update(b"booster:" + hashlib.sha256(bytes(obj.save_raw())).digest())
    elif isinstance(obj, list | tuple):
        h.update(f"{type(obj).__name__}:{len(obj)};".encode())
        for item in obj:
            _feed(h, item, (*path, id(obj)))
    elif isinstance(obj, dict | set | frozenset):
        items = obj.items() if isinstance(obj, dict) else ((x, None) for x in obj)
        parts = []
        for k, v in items:
            if isinstance(k, str) and k in EXECUTION_ONLY:
                continue
            hk = hashlib.sha256()
            _feed(hk, k, (*path, id(obj)))
            _feed(hk, v, (*path, id(obj)))
            parts.append(hk.digest())
        h.update(f"{type(obj).__name__}:{len(parts)};".encode() + b"".join(sorted(parts)))
    else:
        cls = type(obj)
        h.update(f"object:{cls.__module__}.{cls.__qualname__};".encode())
        try:
            reduced = obj.__reduce_ex__(5)
        except Exception:  # cannot be pickled either (a lock, an open handle): no content to describe
            h.update(b"opaque;")
            return
        if isinstance(reduced, str):
            h.update(f"global:{reduced};".encode())
            return
        here = (*path, id(obj))
        _feed(h, [a for a in reduced[1] if a is not cls], here)
        # reduced[2] is the object's state: usually a dict, but `__getstate__` may return any picklable value (a
        # number, a string, another object), so it is walked as whatever it is. reduced[3] and reduced[4], when
        # present, are iterators over list items and dictionary items.
        for position, part in enumerate(reduced[2:5]):
            _feed(h, part if position == 0 or part is None else list(part), here)


def estimator_fingerprint(bundle: dict) -> str:
    """Identifier of the fitted estimator and its input columns, computed from their content instead of from pickle
    bytes. What was checked (docs/reproducibility_audit.md; one macOS arm64 machine, one set of library versions,
    a histogram booster, a random forest and an xgboost model, two or three PYTHONHASHSEED values): the same value
    for every load of a file, in every process, and for two fits that learned the same model with different thread
    counts. It changes when a learned array, a column or a hyperparameter changes, except the names in
    `EXECUTION_ONLY`, which are skipped wherever they occur: `verbose` and `n_jobs` are hyperparameters and do not
    move it. It walks the state the installed libraries would pickle, so it is tied to those library versions: an
    upgrade that changes how an estimator stores its state changes the value for an unchanged model. Whether another
    platform gives the same value has not been tested."""
    h = hashlib.sha256(b"estimator-v1;")
    _feed(h, bundle["model"])
    h.update(json.dumps(list(bundle["columns"])).encode())
    return h.hexdigest()[:16]


def decision_fingerprint(bundle: dict) -> str:
    """Identifier of the whole decision: the estimator plus the threshold, review band, calibrator, conformal
    quantiles and OOD detector attached to the bundle. Two bundles with the same estimator and different thresholds
    share `estimator_fingerprint` and differ here."""
    h = hashlib.sha256(b"decision-v1;" + estimator_fingerprint(bundle).encode())
    for key in DECISION_KEYS:
        h.update(f"{key}=".encode())
        _feed(h, bundle.get(key))
    return h.hexdigest()[:16]


def file_sha256(path) -> str | None:
    """SHA-256 of a file's bytes (the value `FRAUD_MODEL_SHA256` pins), or None if it does not exist."""
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_fingerprint() -> str | None:
    """Hash of the bytes of the three processed split files. It used to hash each file's size and modification
    time, so regenerating byte-identical data, copying it or checking it out gave a new fingerprint, and it could not
    tell two different files of equal size written in the same second apart.

    It identifies the files, not the rows: a Parquet file records the versions of the libraries that wrote it
    (`parquet-cpp-arrow version ...` and the pandas version in its footer), so the same rows written under another
    pyarrow or pandas version get another fingerprint. Equal fingerprints mean equal files; unequal fingerprints do
    not by themselves mean different data. Checked on one machine only."""
    h = hashlib.sha256(b"data-v2;")
    for name in ("train", "val", "test"):
        digest = file_sha256(config.PROCESSED_DIR / f"{name}.parquet")
        if digest is None:
            return None
        h.update(f"{name}:{digest};".encode())
    return h.hexdigest()[:16]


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
                     "estimator_fingerprint": estimator_fingerprint(bundle) if bundle else None,
                     "decision_fingerprint": decision_fingerprint(bundle) if bundle else None,
                     "file_sha256": file_sha256(best),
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
         f"Processed data fingerprint `{d['fingerprint']}` (SHA-256 of the three split files' bytes; a Parquet file "
         f"records the pyarrow and pandas versions that wrote it, so this identifies the files, not the rows), "
         f"written {d['written']}.",
         "",
         f"Content identifiers: estimator `{m.get('estimator_fingerprint')}` (learned parameters and columns), "
         f"decision `{m.get('decision_fingerprint')}` (estimator plus threshold, review band, calibrator, conformal "
         f"and OOD attachments), file SHA-256 `{(m.get('file_sha256') or '-')[:16]}`. " + CONTENT_ID_SCOPE + " The "
         "fingerprint above, the one `/version` serves, is the decision identifier. Until 25 December 2026 it was a "
         "hash of pickle bytes, which also record the training machine's thread count, so values quoted before then "
         "differ (`docs/reproducibility_audit.md`).", "",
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
