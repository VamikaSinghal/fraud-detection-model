"""FastAPI scoring service. Run: uvicorn fraud_detection.api:app --reload

- POST /predict and /predict/batch score transactions: probability, calibrated probability, three-way decision,
  optional SHAP reasons, an evasion-risk flag from ensemble disagreement when models/ensemble.joblib exists, and
  an out-of-distribution flag (which forces `review`) when the bundle carries the OOD detector (`fraud-ood`).
- Auth: if FRAUD_API_KEY is set in the environment, /predict, /predict/batch and /monitor require it as the
  X-API-Key header. Without a key the API is open, unless FRAUD_REQUIRE_API_KEY=1, which makes those endpoints
  answer 503 until a key is configured (the Docker image sets it). /health and /version never need the key.
- Input limits: request bodies over FRAUD_MAX_BODY_BYTES (default 2 MiB) are refused with 413 before they are read,
  parsed or authenticated; money fields must be finite and at most 1e15, `step` at most 1e9, a batch 1 to 1,000 rows.
- Model integrity: if FRAUD_MODEL_SHA256 is set, models/best.joblib is loaded only when its SHA-256 matches; the
  ensemble then also needs FRAUD_ENSEMBLE_SHA256, or it is not loaded at all (a pickle runs code when it loads).
- Every scored row is appended to runs/requests.jsonl as its engineered feature vector plus score and decision.
  Account identifiers are never logged; amounts, balances and step are, so the log is pseudonymous, not anonymous.
  Set FRAUD_LOG_REQUESTS=0 to disable.
- GET /monitor runs the label-free drift check (`monitor.py`) over the most recent logged requests against
  the frozen validation reference, so the model can be watched from the same process that serves it. It reads only
  the tail of the log it needs and skips lines that do not parse.
- GET /version reports the model fingerprint (`lineage.py`), what is attached to the bundle and the data source;
  every response carries the fingerprint in an X-Model-Fingerprint header so a client can tell which model scored it.
- Every response carries an X-Request-ID: the caller's, if it sent a well-formed one, otherwise a fresh one. The same
  id is written on each logged row, so a decision a customer disputes can be found in the log from the response.
"""

import hashlib
import hmac
import io
import json
import logging
import math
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
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from fraud_detection import config, monitor
from fraud_detection.explain import explain_rows
from fraud_detection.features import matrix
from fraud_detection.lineage import model_fingerprint
from fraud_detection.predict import score

app = FastAPI(title="Fraud detection", version="0.6.0", description=__doc__)
log = logging.getLogger(__name__)
STD_ELEVATED, STD_HIGH = 0.05, 0.10
MAX_BATCH = 1000
# Input bounds (docs/security_audit.md, SEC-03). When they were added, sequence.add_history sorted on the int64 key
# codes * (max step + 2) + step and took every prior amount as a difference of one running sum over the whole batch,
# so an unbounded step or an infinite amount in one row silently rewrote the history features of the other rows in
# the same batch. The bounds keep every engineered feature finite and the step far from int64 overflow; they did not
# isolate rows: under that running sum an accepted 1e15 still moved other accounts' prior amounts by rounding (up to
# about 72 with 500 such rows in the independent verification; no decision changed in the batches checked). Only
# sequence.py could remove that, and it now does: history sums run within each account (eb8430f) and the sort key
# uses the step's rank (e058de3).
MAX_MONEY = 1e15  # above any real balance; 1,000 rows of it sum to 1e18, far from float overflow
MAX_STEP = 10**9  # hours, about 114,000 years; 1,000 accounts * (1e9 + 2) stays far below 2**63
DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024  # a 1,000-row batch is about 0.2-0.3 MB of JSON


def requests_log_path():
    return config.ROOT / "runs" / "requests.jsonl"


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def max_body_bytes() -> int:
    try:
        return max(0, int(os.environ.get("FRAUD_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES)))
    except ValueError:
        return DEFAULT_MAX_BODY_BYTES


# --------------------------------------------------------------------------- schemas
def _money():
    return Field(ge=0, le=MAX_MONEY, allow_inf_nan=False)


class Transaction(BaseModel):
    step: int = Field(ge=0, le=MAX_STEP, description="hour index")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = _money()
    nameOrig: str = Field(min_length=1, max_length=32)
    oldbalanceOrg: float = _money()
    newbalanceOrig: float = _money()
    nameDest: str = Field(min_length=1, max_length=32)
    oldbalanceDest: float = _money()
    newbalanceDest: float = _money()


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
    malformed_lines: int = 0


# --------------------------------------------------------------------------- request limits and errors
class BodySizeLimit:
    """Refuse request bodies over `max_body_bytes()` with 413 before anything reads, buffers or parses them.

    FastAPI reads and JSON-parses the whole body before it runs any dependency, so without this an unauthenticated
    caller could make the server hold an arbitrarily large body (and about five times its size in parsed objects)
    before the API-key check answered 401. A declared Content-Length over the limit is refused at once; a body sent
    without one is counted as it streams and cut off as soon as it passes the limit."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = max_body_bytes()
        declared = dict(scope.get("headers") or ()).get(b"content-length")
        if declared is not None and (not declared.strip().isdigit() or int(declared) > limit):
            status = 413 if declared.strip().isdigit() else 400
            detail = f"request body over {limit} bytes" if status == 413 else "invalid Content-Length"
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
            return
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:  # FastAPI re-raises HTTPException from the body read; ExceptionMiddleware sends it
                    raise HTTPException(status_code=413, detail=f"request body over {limit} bytes")
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(BodySizeLimit)


def _json_safe(x):
    """Validation errors echo the offending input; NaN and inf are not JSON, so the default 422 handler crashed
    into a 500 on exactly the inputs it was rejecting."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_json_safe(v) for v in x]
    return x


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


# --------------------------------------------------------------------------- auth + models
def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.environ.get("FRAUD_API_KEY")
    if not expected:
        if _truthy(os.environ.get("FRAUD_REQUIRE_API_KEY")):
            raise HTTPException(status_code=503, detail="this server requires an API key and none is configured")
        return
    if not hmac.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")


def _load_pickle(path, pin_var: str):
    """Read the file once, check its SHA-256 against the pin (if any) and only then unpickle those same bytes.

    The digests are compared as bytes: hmac.compare_digest raises TypeError for str arguments with non-ASCII
    characters, so a mistyped pin used to answer 500 instead of refusing the file."""
    data = path.read_bytes()
    pinned = os.environ.get(pin_var, "").strip().lower().encode("utf-8", "surrogateescape")
    if pinned and not hmac.compare_digest(hashlib.sha256(data).hexdigest().encode(), pinned):
        raise HTTPException(status_code=503, detail=f"{path.name} does not match {pin_var}; refusing to load it")
    return joblib.load(io.BytesIO(data))


@lru_cache(maxsize=1)
def get_bundle() -> dict:
    path = config.MODELS_DIR / "best.joblib"
    if not path.exists():
        raise HTTPException(status_code=503, detail="model not trained; run make train && make evaluate")
    return _load_pickle(path, "FRAUD_MODEL_SHA256")


@lru_cache(maxsize=1)
def get_fingerprint() -> str:
    return model_fingerprint(get_bundle())


REQUEST_ID = ContextVar("request_id", default=None)
_VALID_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def request_id_for(header: str | None) -> str:
    """The caller's id if it is safe to log and echo, otherwise a new one. fullmatch, not match with `$`: `$` also
    matches before a trailing newline, so "id\\n" used to pass."""
    return header if header and _VALID_ID.fullmatch(header) else uuid.uuid4().hex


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
    if not path.exists():
        return None
    if os.environ.get("FRAUD_MODEL_SHA256") and not os.environ.get("FRAUD_ENSEMBLE_SHA256"):
        # an unpinned pickle next to a pinned model would undo the pin
        log.warning("not loading %s: FRAUD_MODEL_SHA256 is set and FRAUD_ENSEMBLE_SHA256 is not; scoring goes on "
                    "without the evasion-risk flag", path.name)
        return None
    try:
        return _load_pickle(path, "FRAUD_ENSEMBLE_SHA256")
    except HTTPException as e:  # a mismatching ensemble is skipped: scoring goes on without the evasion-risk flag
        log.warning("not loading %s: %s; scoring goes on without the evasion-risk flag", path.name, e.detail)
        return None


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


def _tail_lines(path, n: int, block: int = 1 << 16) -> list[bytes]:
    """The last `n` lines of a file, read backwards in blocks, so memory follows the window and not the file (the
    request log grows by about 0.9 KB per scored row and is never rotated)."""
    with path.open("rb") as f:
        pos = f.seek(0, os.SEEK_END)
        chunks, newlines = [], 0
        while pos > 0 and newlines <= n:
            size = min(block, pos)
            pos -= size
            f.seek(pos)
            chunk = f.read(size)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
    lines = b"".join(reversed(chunks)).splitlines()
    if pos > 0:
        lines = lines[1:]  # the first line may start before the bytes we read
    return lines[-n:] if n else []


def _parse_log(lines: list[bytes]) -> tuple[list[dict], int]:
    rows, malformed = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            malformed += 1  # e.g. a line cut short by a crash mid-write
            continue
        if isinstance(r, dict) and isinstance(r.get("features"), dict) and "decision" in r:
            rows.append(r)
        else:
            malformed += 1
    return rows, malformed


# --------------------------------------------------------------------------- routes
@app.get("/health")
def health():
    b = get_bundle()
    return {"status": "ok", "model": b["name"], "threshold": b.get("threshold"), "calibrated": "calibrator" in b,
            "review_band": b.get("review_band"), "ensemble": get_ensemble() is not None, "ood_detector": "ood" in b,
            "auth": bool(os.environ.get("FRAUD_API_KEY")),
            "auth_required": _truthy(os.environ.get("FRAUD_REQUIRE_API_KEY"))}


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
    if len(txns) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"max {MAX_BATCH} transactions per request")
    if not txns:
        return []  # an empty batch scores nothing (it used to reach feature engineering and fail with a 500)
    return _score(txns, explain)


@app.get("/monitor", response_model=MonitorStatus, dependencies=[Depends(require_api_key)])
def monitor_status(last: int = Query(1000, ge=10, le=100_000)):
    ref_path = monitor.reference_path()  # follows a moved config.MODELS_DIR (OBS-12)
    if not ref_path.exists():
        raise HTTPException(status_code=503, detail="no monitoring reference; run fraud-monitor --reference")
    path = requests_log_path()
    if not path.exists():
        raise HTTPException(status_code=404, detail="no requests logged yet")
    rows, malformed = _parse_log(_tail_lines(path, last))
    if len(rows) < 10:
        raise HTTPException(status_code=422, detail=f"only {len(rows)} logged requests; need at least 10")
    bundle = get_bundle()
    X = pd.DataFrame([r["features"] for r in rows]).reindex(columns=bundle["columns"], fill_value=0).astype(float)
    result = monitor.check_features(bundle, X, json.loads(ref_path.read_text()))
    decisions = pd.Series([r["decision"] for r in rows]).value_counts().to_dict()
    return MonitorStatus(**result, decisions={k: int(v) for k, v in decisions.items()}, malformed_lines=malformed)
