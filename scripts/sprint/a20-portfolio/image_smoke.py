"""What does the shipped Docker image serve, compared with the API the README describes?

The Dockerfile copies `src/` and `models/best.joblib` only, and `.dockerignore` excludes `data/` and every other file
in `models/`. So the image has no `models/ensemble.joblib` (the source of `evasion_risk`), no
`models/monitor_reference.json` (needed by `GET /monitor`) and no `data/processed/` (from which
`fraud-monitor --reference`, the fix the 503 message suggests, builds that reference). This script reproduces both
layouts in temporary folders and calls the real FastAPI app in-process (Starlette's TestClient; no server, no Docker):

- `image`: models/ holds only best.joblib, data/processed/ is empty; FRAUD_REQUIRE_API_KEY=1 as the image sets, and a
  random per-run test key as the Dockerfile's `docker run -e FRAUD_API_KEY=...` example asks for;
- `repository`: the same best.joblib plus ensemble.joblib and a monitoring reference built from the validation split,
  with the real data/processed/ (what `make serve` sees after `make trust` and `make monitor`).

Synthetic PaySim-shaped data; the model files come from this worktree's models/ (or --models). Prints JSON.

Usage (from the worktree root): $PY scripts/sprint/a20-portfolio/image_smoke.py [--models models] [--out FILE]
"""

import argparse
import json
import os
import secrets
import shutil
import tempfile
from pathlib import Path

import pandas as pd

FIELDS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
          "newbalanceDest"]


def layout(root: Path, models_src: Path, processed_src: Path | None, full: bool) -> dict:
    (root / "models").mkdir(parents=True)
    shutil.copy(models_src / "best.joblib", root / "models" / "best.joblib")
    if full:
        shutil.copy(models_src / "ensemble.joblib", root / "models" / "ensemble.joblib")
    processed = processed_src if processed_src is not None else root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    return {"root": root, "models": root / "models", "processed": processed}


def point_at(paths: dict):
    from fraud_detection import api, config, monitor

    config.ROOT = paths["root"]
    config.MODELS_DIR = paths["models"]
    config.PROCESSED_DIR = paths["processed"]
    monitor.REFERENCE_PATH = paths["models"] / "monitor_reference.json"
    for f in (api.get_bundle, api.get_ensemble, api.get_fingerprint):
        f.cache_clear()


def build_reference_like_the_503_says() -> str:
    """`fraud-monitor --reference` with no batch: what an operator would run inside the container."""
    import sys

    from fraud_detection import monitor

    argv, sys.argv = sys.argv, ["fraud-monitor", "--reference"]
    try:
        monitor.main()
        return "built"
    except Exception as e:  # noqa: BLE001 - report whatever the CLI raises
        return f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        sys.argv = argv


def probe(paths: dict, txns: list[dict], key: str | None, build_reference: bool) -> dict:
    from fastapi.testclient import TestClient

    from fraud_detection import api, monitor
    from fraud_detection.train import load_split

    point_at(paths)
    if build_reference:
        bundle = api.get_bundle()
        X_val, _ = load_split("val")
        ref = monitor.build_reference(bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))
        monitor.REFERENCE_PATH.write_text(json.dumps(ref))
    headers = {"X-API-Key": key} if key else {}
    client = TestClient(api.app, raise_server_exceptions=False)
    out = {}
    r = client.get("/health")
    out["GET /health"] = {"status": r.status_code, **{k: r.json().get(k) for k in ("ensemble", "ood_detector",
                                                                                     "calibrated", "auth_required")}}
    r = client.post("/predict", json=txns[0], headers=headers)
    body = r.json()
    out["POST /predict"] = {"status": r.status_code, "decision": body.get("decision"),
                            "evasion_risk": body.get("evasion_risk"), "ensemble_std": body.get("ensemble_std")}
    r = client.post("/predict?explain=true", json=txns[0], headers=headers)
    body = r.json()
    out["POST /predict?explain=true"] = {"status": r.status_code,
                                         "reasons": len(body.get("reasons") or []) if r.status_code == 200 else None,
                                         "detail": None if r.status_code == 200 else str(body)[:160]}
    r = client.post("/predict/batch", json=txns, headers=headers)
    out["POST /predict/batch"] = {"status": r.status_code, "rows": len(r.json()) if r.status_code == 200 else None}
    r = client.get("/monitor?last=20", headers=headers)
    out["GET /monitor?last=20"] = {"status": r.status_code,
                                   "verdict" if r.status_code == 200 else "detail":
                                   r.json().get("verdict") if r.status_code == 200 else r.json().get("detail")}
    if not build_reference:
        out["fraud-monitor --reference (inside this layout)"] = build_reference_like_the_503_says()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="models")
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    models_src, processed_src = Path(a.models).resolve(), Path(a.processed).resolve()
    test = pd.read_parquet(processed_src / "test.parquet")
    txns = json.loads(test[FIELDS].head(20).to_json(orient="records"))
    key = secrets.token_hex(16)  # a throwaway test key for this in-process run; never stored or printed
    saved = {k: os.environ.get(k) for k in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_LOG_REQUESTS",
                                            "FRAUD_MODEL_SHA256")}
    res = {"data": "synthetic PaySim-shaped (data/processed/test.parquet, first 20 rows)",
           "model_files": a.models}
    try:
        os.environ.pop("FRAUD_MODEL_SHA256", None)
        with tempfile.TemporaryDirectory() as tmp:
            os.environ.update({"FRAUD_REQUIRE_API_KEY": "1", "FRAUD_API_KEY": key, "FRAUD_LOG_REQUESTS": "1"})
            img = layout(Path(tmp) / "image", models_src, None, full=False)
            res["image"] = probe(img, txns, key, build_reference=False)
            os.environ.pop("FRAUD_REQUIRE_API_KEY")
            os.environ.pop("FRAUD_API_KEY")
            repo = layout(Path(tmp) / "repository", models_src, processed_src, full=True)
            res["repository"] = probe(repo, txns, None, build_reference=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    text = json.dumps(res, indent=2, default=str).replace(tmp, "<tmp>")  # no machine-specific paths in the result
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
