"""FastAPI scoring service. Run: uvicorn fraud_detection.api:app --reload

POST /predict with one transaction returns probability, calibrated probability, a three-way decision
(legit / review / fraud) and, with ?explain=true, the top reasons. Input is validated by pydantic so
malformed or out-of-range transactions are rejected before they reach the model.
"""

from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fraud_detection import config
from fraud_detection.explain import explain_rows
from fraud_detection.predict import score

app = FastAPI(title="Fraud detection", version="0.2.0", description=__doc__)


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
    reasons: list[Reason] | None = None


@lru_cache(maxsize=1)
def get_bundle() -> dict:
    path = config.MODELS_DIR / "best.joblib"
    if not path.exists():
        raise HTTPException(status_code=503, detail="model not trained; run make train && make evaluate")
    return joblib.load(path)


def _score(txns: list[Transaction], explain: bool) -> list[Scored]:
    bundle = get_bundle()
    df = pd.DataFrame([t.model_dump() for t in txns])
    s = score(df, bundle)
    reasons = explain_rows(bundle, df) if explain else [None] * len(df)
    out = []
    for (_, row), ex in zip(s.iterrows(), reasons, strict=True):
        decision = row["decision"] if "decision" in row else ("fraud" if row["is_fraud_pred"] else "legit")
        out.append(Scored(
            fraud_probability=float(row["fraud_probability"]),
            calibrated_probability=float(row["calibrated_probability"]) if "calibrated_probability" in row else None,
            decision=str(decision), threshold=float(bundle.get("threshold", 0.5)),
            reasons=[Reason(**r) for r in ex["reasons"]] if ex else None,
        ))
    return out


@app.get("/health")
def health():
    b = get_bundle()
    return {"status": "ok", "model": b["name"], "threshold": b.get("threshold"),
            "calibrated": "calibrator" in b, "review_band": b.get("review_band")}


@app.post("/predict", response_model=Scored)
def predict(txn: Transaction, explain: bool = Query(False)):
    return _score([txn], explain)[0]


@app.post("/predict/batch", response_model=list[Scored])
def predict_batch(txns: list[Transaction], explain: bool = Query(False)):
    if len(txns) > 1000:
        raise HTTPException(status_code=413, detail="max 1000 transactions per request")
    return _score(txns, explain)
