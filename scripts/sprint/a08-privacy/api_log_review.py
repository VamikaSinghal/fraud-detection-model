"""What personal data does the API request log keep, and can it be joined back to accounts?

Scores real rows of the shipped test split through the FastAPI app (in process, with the shipped bundle), then reads
the log the service wrote and tries to link each logged row to the raw ledger (data/raw/synthetic.csv).

    $PY scripts/sprint/a08-privacy/api_log_review.py

Writes experiments/results/a08-privacy/api_log_review.json. api.py is not modified (it belongs to the security
audit). Synthetic PaySim-shaped data. The generator rounds amounts to cents (synth.py: `.round(2)`), which is why the
amount alone is unique for only about half of the logged rows. The linkage rates are for THIS ledger (300,000 rows
over 743 hourly steps, about 400 rows per step) and for the 300 rows scored here, which are fraud-enriched (all 58
test frauds and 242 legitimate rows), not traffic-shaped. A row is unique on (step, amount) when no other row of the
same hour has the same amount, so the rate falls as the ledger grows: `step_amount_uniqueness_by_ledger_size`
measures that on subsamples of the shipped ledger and on one larger generator draw. Real amounts cluster on round
values, which this generator's lognormal amounts do not; that was not measured.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

from fraud_detection import api, config, synth  # noqa: E402

FIELDS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
          "newbalanceDest"]


def sig(x: np.ndarray, digits: int) -> np.ndarray:
    x = np.asarray(x, float)
    mag = np.where(x > 0, np.floor(np.log10(np.maximum(x, 1e-12))), 0)
    f = 10.0 ** (digits - 1 - mag)
    return np.round(x * f) / f


LARGER_LEDGER_ROWS = 1_200_000  # one fresh generator draw four times the shipped size, same 743 steps
LARGER_LEDGER_SEED = 3001


def share_unique(frame: pd.DataFrame, keys=("step", "amount")) -> float:
    """Share of rows whose `keys` occur on no other row of `frame`."""
    return float((~frame.duplicated(list(keys), keep=False)).mean())


def uniqueness_by_ledger_size(ledger: pd.DataFrame, fractions=(0.1, 0.25, 0.5), seed: int = 0) -> list[dict]:
    """How often (step, amount) identifies one row as the ledger grows: random subsamples of the shipped ledger,
    the shipped ledger itself, and one larger draw from the same generator."""
    def row(source, frame):
        return {"source": source, "rows": int(len(frame)), "rows_per_step": round(len(frame) / frame.step.nunique(), 1),
                "share_unique_on_step_amount": share_unique(frame)}

    out = [row(f"random {f:g} of the shipped ledger (seed {seed})", ledger.sample(frac=f, random_state=seed))
           for f in fractions]
    out.append(row("the shipped ledger", ledger))
    big = synth.generate(LARGER_LEDGER_ROWS, L.FRAUD_RATE, LARGER_LEDGER_SEED)[["step", "amount"]]
    out.append(row(f"fresh generator draw (seed {LARGER_LEDGER_SEED})", big))
    return out


def main():
    work = L.ROOT / "runs" / "a08-privacy" / "api_review"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    log = work / "requests.jsonl"
    api.requests_log_path = lambda: log
    os.environ.pop("FRAUD_LOG_REQUESTS", None)  # the default
    for k in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_MODEL_SHA256"):
        os.environ.pop(k, None)
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()

    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    rows = pd.concat([test[test.isFraud == 1], test[test.isFraud == 0].sample(242, random_state=0)])[FIELDS]
    rows = rows.astype({"type": str}).reset_index(drop=True)
    client = TestClient(api.app)
    first = None
    for i in range(50):  # single requests; the caller uses the customer's account id as its correlation id
        rec = rows.iloc[i].to_dict()
        r = client.post("/predict", json=rec, headers={"X-Request-ID": rec["nameOrig"]})
        assert r.status_code == 200, r.text
        first = first or r.json()
    r = client.post("/predict/batch", json=rows.iloc[50:].to_dict(orient="records"))
    assert r.status_code == 200, r.text

    text = log.read_text()
    logged = [json.loads(x) for x in text.splitlines()]
    out = {"data": "synthetic PaySim-shaped (shipped test split)", "rows_scored": len(rows),
           "log_lines": len(logged), "logging_default": "on (FRAUD_LOG_REQUESTS unset)",
           "bytes_per_row": round(len(text.encode()) / len(logged), 1),
           "file_mode": oct(stat.S_IMODE(log.stat().st_mode)),
           "readable_by_group_or_others": bool(stat.S_IMODE(log.stat().st_mode) & 0o044),
           "top_level_keys": sorted(logged[0]), "feature_keys": sorted(logged[0]["features"]),
           "response_fields": sorted(first),
           "response_score_decimals": len(repr(first["fraud_probability"]).split(".")[-1])}

    # account identifiers in the log
    ids = set(rows.nameOrig) | set(rows.nameDest)
    out["account_ids_in_feature_payload"] = int(sum(any(str(v) in ids for v in r["features"].values()) for r in logged))
    out["rows_whose_request_id_is_an_account_id"] = int(sum(r["request_id"] in ids for r in logged))
    out["distinct_account_ids_found_in_log_text"] = int(sum(i in text for i in ids))

    # linkage to the ledger on what the log does keep
    ledger = pd.read_csv(config.RAW_DIR / "synthetic.csv", usecols=FIELDS)
    feats = pd.DataFrame([r["features"] for r in logged])
    link = {}
    for name, keys in (("amount", ["amount"]), ("step+amount", ["step", "amount"]),
                       ("step+amount+oldbalanceOrg", ["step", "amount", "oldbalanceOrg"])):
        counts = ledger.groupby(keys).size().rename("n").reset_index()
        m = feats[keys].merge(counts, on=keys, how="left")
        link[name] = {"logged_rows_matching_exactly_one_ledger_row": float((m.n == 1).mean()),
                      "logged_rows_with_no_match": float(m.n.isna().mean())}
    # the join an insider with the ledger would run: logged (step, amount) -> the one ledger row that has them.
    # Ledger rows whose (step, amount) is not unique are left out, so every logged row matches at most one.
    only = ledger[~ledger.duplicated(["step", "amount"], keep=False)]
    joined = feats[["step", "amount"]].merge(only, on=["step", "amount"], how="left")
    truth = rows[["nameOrig", "nameDest"]].reset_index(drop=True)
    assert len(joined) == len(truth)
    out["linkage"] = link
    # what the 97.7% is a rate of: the ledger it was joined to and the rows that were scored
    is_fraud = np.r_[np.ones(int((test.isFraud == 1).sum()), bool), np.zeros(242, bool)]
    assert len(is_fraud) == len(rows)
    n_per_key = feats[["step", "amount"]].merge(ledger.groupby(["step", "amount"]).size().rename("n").reset_index(),
                                                on=["step", "amount"], how="left").n.to_numpy()
    out["ledger"] = {"rows": int(len(ledger)), "steps": int(ledger.step.nunique()),
                     "rows_per_step_mean": round(len(ledger) / ledger.step.nunique(), 1),
                     "amount_decimals_max": int(max(len(f"{a:.6f}".rstrip("0").split(".")[1])
                                                    for a in ledger.amount.sample(20000, random_state=0)))}
    out["sample_scored"] = {"frauds": int(is_fraud.sum()), "legitimate": int((~is_fraud).sum()),
                            "fraud_share": round(float(is_fraud.mean()), 4),
                            "note": "fraud-enriched, not traffic-shaped: test-split traffic is 0.13% fraud"}
    out["linkage_step_amount_by_class"] = {
        "fraud_rows_matching_exactly_one_ledger_row": float((n_per_key[is_fraud] == 1).mean()),
        "legitimate_rows_matching_exactly_one_ledger_row": float((n_per_key[~is_fraud] == 1).mean())}
    out["step_amount_uniqueness_by_ledger_size"] = uniqueness_by_ledger_size(ledger[["step", "amount"]])
    out["accounts_recovered_from_log_via_step_and_amount"] = float(
        ((joined.nameOrig.to_numpy() == truth.nameOrig.to_numpy())
         & (joined.nameDest.to_numpy() == truth.nameDest.to_numpy())).mean())

    # how unique the ledger itself is under coarser logging (k-anonymity of what would be kept)
    led = ledger.copy()
    led["day"] = led.step // 24
    coarse = {}
    for name, cols in (("exact: step, amount", [led.step, led.amount]),
                       ("day, type, amount to 2 significant digits", [led.day, led.type, sig(led.amount, 2)]),
                       ("day, type, amount to 1 significant digit", [led.day, led.type, sig(led.amount, 1)]),
                       ("type, amount to 1 significant digit", [led.type, sig(led.amount, 1)])):
        size = pd.DataFrame({i: c for i, c in enumerate(cols)}).groupby(list(range(len(cols))))[0].transform("size")
        coarse[name] = {"share_unique": float((size == 1).mean()), "share_k_below_5": float((size < 5).mean()),
                        "median_k": float(size.median())}
    out["ledger_uniqueness_under_coarsening"] = coarse
    out["history_features_all_zero_in_single_requests"] = bool(
        (feats.iloc[:50][[c for c in feats if "prior" in c]].to_numpy() == 0).all())
    out["timestamp_resolution"] = "seconds (UTC)"
    out["rotation_or_retention"] = "none: the file is appended to and never rotated or expired (api.py _tail_lines)"
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({k: v for k, v in out.items() if k != "feature_keys"}, indent=1))
    print("wrote", L.write_json("api_log_review.json", out))


if __name__ == "__main__":
    main()
