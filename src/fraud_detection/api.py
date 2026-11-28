"""FastAPI scoring service. Run: uvicorn fraud_detection.api:app --reload

- POST /predict and /predict/batch score transactions: probability, calibrated probability, three-way decision,
  optional SHAP reasons, an evasion-risk flag from ensemble disagreement when models/ensemble.joblib exists, and
  an out-of-distribution flag (which forces `review`) when the bundle carries the OOD detector (`fraud-ood`).
- Auth: if FRAUD_API_KEY is set in the environment, every request must send it as the X-API-Key header.
- Every scored row is appended to runs/requests.jsonl as its engineered feature vector plus score and decision.
  Account identifiers are never logged. Set FRAUD_LOG_REQUESTS=0 to disable.
- GET /monitor runs the label-free drift check (`monitor.py`) over the most recent logged requests against
  the frozen validation reference, so the model can be watched from the same process that serves it.
- GET /version reports the model fingerprint (`lineage.py`), what is attached to the bundle and the data source;
  every response carries the fingerprint in an X-Model-Fingerprint header so a client can tell which model scored it.
- Every response carries an X-Request-ID: the caller's, if it sent a well-formed one, otherwise a fresh one. The same
  id is written on each logged row, so a decision a customer disputes can be found in the log from the response.
"""

import hmac
import json
import os
import re
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import lru_cache
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from fraud_detection import config, monitor
from fraud_detection.explain import explain_rows
from fraud_detection.features import matrix
from fraud_detection.lineage import model_fingerprint
from fraud_detection.predict import score

app = FastAPI(title="Fraud detection", version="0.6.0", description=__doc__)
STD_ELEVATED, STD_HIGH = 0.05, 0.10


def requests_log_path():
    return config.ROOT / "runs" / "requests.jsonl"


# --------------------------------------------------------------------------- schemas
class Transaction(BaseModel):
    step: int = Field(ge=0, description="hour index")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=1, max_length=32)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    nameDest: str = Field(min_length=1, max_length=32)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


class Reason(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: str


class Scored(BaseModel):
    fraud_probability: float
    calibrated_probability: float | None = None
    decision: Literal["legit", "review", "fraud"]
    threshold: float
    ensemble_std: float | None = None
    evasion_risk: Literal["low", "elevated", "high"] | None = None
    ood_score: float | None = None
    out_of_distribution: bool | None = None
    reasons: list[Reason] | None = None


class MonitorStatus(BaseModel):
    verdict: str
    n: int
    alert_rate: float
    reference_alert_rate: float
    alert_rate_z: float
    score_psi: float
    top_feature_psi: dict[str, float]
    reasons: list[str]
    decisions: dict[str, int]


# --------------------------------------------------------------------------- auth + models
def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.environ.get("FRAUD_API_KEY")
    if expected and not hmac.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")


@lru_cache(maxsize=1)
def get_bundle() -> dict:
    path = config.MODELS_DIR / "best.joblib"
    if not path.exists():
        raise HTTPException(status_code=503, detail="model not trained; run make train && make evaluate")
    return joblib.load(path)


@lru_cache(maxsize=1)
def get_fingerprint() -> str:
    return model_fingerprint(get_bundle())


REQUEST_ID = ContextVar("request_id", default=None)
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def request_id_for(header: str | None) -> str:
    """The caller's id if it is safe to log and echo, otherwise a new one."""
    return header if header and _VALID_ID.match(header) else uuid.uuid4().hex


@app.middleware("http")
async def trace_headers(request, call_next):
    rid = request_id_for(request.headers.get("x-request-id"))
    token = REQUEST_ID.set(rid)
    try:
        response = await call_next(request)
    finally:
        REQUEST_ID.reset(token)
    response.headers["X-Request-ID"] = rid
    try:
        response.headers["X-Model-Fingerprint"] = get_fingerprint()
    except HTTPException:
        pass  # no model yet; /health says so
    return response


@lru_cache(maxsize=1)
def get_ensemble() -> dict | None:
    path = config.MODELS_DIR / "ensemble.joblib"
    return joblib.load(path) if path.exists() else None


def _risk(std: float) -> str:
    return "high" if std >= STD_HIGH else "elevated" if std >= STD_ELEVATED else "low"


def _log(X: pd.DataFrame, scored: list[dict]):
    if os.environ.get("FRAUD_LOG_REQUESTS", "1") == "0":
        return
    path = requests_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rid = REQUEST_ID.get()
    with path.open("a") as f:
        for i, (feats, s) in enumerate(zip(X.to_dict(orient="records"), scored, strict=True)):
            f.write(json.dumps({"time": now, "request_id": rid, "row": i, "features": feats,
                                "score": s["fraud_probability"], "decision": s["decision"],
                                "ensemble_std": s.get("ensemble_std")}) + "\n")


def _score(txns: list[Transaction], explain: bool) -> list[Scored]:
    bundle = get_bundle()
    df = pd.DataFrame([t.model_dump() for t in txns])
    s = score(df, bundle)
    X = matrix(bundle, df)
    ens = get_ensemble()
    stds = None
    if ens is not None:
        P = np.column_stack([m.predict_proba(X.reindex(columns=ens["columns"], fill_value=0))[:, 1]
                             for m in ens["members"]])
        stds = P.std(1)
    reasons = explain_rows(bundle, df) if explain else [None] * len(df)
    out = []
    for i, ((_, row), ex) in enumerate(zip(s.iterrows(), reasons, strict=True)):
        decision = row["decision"] if "decision" in row else ("fraud" if row["is_fraud_pred"] else "legit")
        item = Scored(
            fraud_probability=float(row["fraud_probability"]),
            calibrated_probability=float(row["calibrated_probability"]) if "calibrated_probability" in row else None,
            decision=str(decision), threshold=float(bundle.get("threshold", 0.5)),
            ensemble_std=float(stds[i]) if stds is not None else None,
            evasion_risk=_risk(float(stds[i])) if stds is not None else None,
            ood_score=float(row["ood_score"]) if "ood_score" in row else None,
            out_of_distribution=bool(row["is_ood"]) if "is_ood" in row else None,
            reasons=[Reason(**r) for r in ex["reasons"]] if ex else None,
        )
        out.append(item)
    _log(X, [o.model_dump() for o in out])
    return out


# --------------------------------------------------------------------------- routes
@app.get("/health")
def health():
    b = get_bundle()
    return {"status": "ok", "model": b["name"], "threshold": b.get("threshold"), "calibrated": "calibrator" in b,
            "review_band": b.get("review_band"), "ensemble": get_ensemble() is not None, "ood_detector": "ood" in b,
            "auth": bool(os.environ.get("FRAUD_API_KEY"))}


@app.get("/version")
def version():
    b = get_bundle()
    return {"api": app.version, "model": b["name"], "fingerprint": get_fingerprint(),
            "threshold": b.get("threshold"), "calibrated": "calibrator" in b, "conformal": "conformal" in b,
            "ood_detector": "ood" in b, "ensemble": get_ensemble() is not None,
            "promoted_from": b.get("promoted_from"), "promoted_at": b.get("promoted_at"),
            "data": config.data_source(), "columns": len(b["columns"])}


@app.post("/predict", response_model=Scored, dependencies=[Depends(require_api_key)])
def predict(txn: Transaction, explain: bool = Query(False)):
    return _score([txn], explain)[0]


@app.post("/predict/batch", response_model=list[Scored], dependencies=[Depends(require_api_key)])
def predict_batch(txns: list[Transaction], explain: bool = Query(False)):
    if len(txns) > 1000:
        raise HTTPException(status_code=413, detail="max 1000 transactions per request")
    return _score(txns, explain)


@app.get("/monitor", response_model=MonitorStatus, dependencies=[Depends(require_api_key)])
def monitor_status(last: int = Query(1000, ge=10, le=100_000)):
    ref_path = monitor.REFERENCE_PATH
    if not ref_path.exists():
        raise HTTPException(status_code=503, detail="no monitoring reference; run fraud-monitor --reference")
    path = requests_log_path()
    if not path.exists():
        raise HTTPException(status_code=404, detail="no requests logged yet")
    lines = path.read_text().splitlines()[-last:]
    rows = [json.loads(line) for line in lines if line.strip()]
    if len(rows) < 10:
        raise HTTPException(status_code=422, detail=f"only {len(rows)} logged requests; need at least 10")
    bundle = get_bundle()
    X = pd.DataFrame([r["features"] for r in rows]).reindex(columns=bundle["columns"], fill_value=0).astype(float)
    result = monitor.check_features(bundle, X, json.loads(ref_path.read_text()))
    decisions = pd.Series([r["decision"] for r in rows]).value_counts().to_dict()
    return MonitorStatus(**result, decisions={k: int(v) for k, v in decisions.items()})
