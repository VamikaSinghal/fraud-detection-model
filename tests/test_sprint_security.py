"""Security regression tests from the sprint security review (docs/security_audit.md, agent a13-security).

Fixed in api.py:
- SEC-01 a body over the size limit is refused with 413 before it is read, parsed or authenticated;
- SEC-03 non-finite and out-of-range numbers are refused with 422 (+inf passed `ge=0`; one such row changed the
  history features, and sometimes the decisions, of the other rows in a batch);
- SEC-04 a validation error about a NaN / inf input is a 422, not a 500; an empty batch is 200 [], not a 500;
- SEC-05 /monitor reads only the tail of the log it needs and skips a malformed line instead of failing with 500;
- SEC-08 a request id with a trailing newline is replaced, not echoed;
- SEC-02 FRAUD_REQUIRE_API_KEY=1 makes the scoring endpoints fail closed when no key is configured;
- SEC-06 FRAUD_MODEL_SHA256 / FRAUD_ENSEMBLE_SHA256 pin the pickles the API loads: a mismatch refuses the load
  before any code in the file can run, and an unpinned ensemble is not loaded next to a pinned model.
Not every test here is a regression test. Of the 27 tests the review added, 23 fail on the api.py it started from
(af9bdc1), but only 21 of them on behaviour: test_a_full_1000_row_batch_still_fits_under_the_limit and
test_largest_accepted_values_still_score fail there only because they read constants the fix added
(DEFAULT_MAX_BODY_BYTES, MAX_MONEY, MAX_STEP). Those 2 are compatibility checks, like the 4 that pass there
(test_without_the_switch_the_api_stays_open_as_documented, test_model_pin_accepts_the_genuine_file,
test_pinned_ensemble_is_loaded, test_monitor_window_is_the_last_rows). Independent verification, docs/security_audit.md
section 11.
Added after the independent verification: a non-ASCII pin is refused with 503 instead of crashing into a 500, a skipped
ensemble is logged, and the largest amount the API accepts does not move anything of the other rows in its batch.
Bugs this review found in files it could not edit:
- sequence.add_history (int64 key overflow, one running sum over all accounts; SEC-03's root cause) and
  schema.validate (infinite money values) have since been fixed on the sprint branch (eb8430f, e058de3), and their
  tests below are ordinary regression tests;
- lineage.model_fingerprint differs between the first and later loads of a file, and ignores the decision rule: still
  pinned with strict expected failures (SPRINT-a13-security).
"""

import asyncio
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection import api, config, monitor, schema
from fraud_detection.lineage import model_fingerprint
from fraud_detection.sequence import add_history
from fraud_detection.train import load_split

ENV = ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_MODEL_SHA256", "FRAUD_ENSEMBLE_SHA256", "FRAUD_MAX_BODY_BYTES")
JSON = {"content-type": "application/json"}


def _clear():
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()


@pytest.fixture
def client(trained_workspace, monkeypatch, tmp_path):
    _clear()
    monkeypatch.setattr(api, "requests_log_path", lambda: tmp_path / "requests.jsonl")
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "1")
    yield TestClient(api.app, raise_server_exceptions=False)
    _clear()


@pytest.fixture
def rows(trained_workspace):
    return pd.read_csv(trained_workspace[1]).drop(columns=["isFraud", "isFlaggedFraud"])


def _body(row: dict, field: str, token: str) -> bytes:
    """JSON for `row` with one value replaced by a raw JSON token such as 1e400 or NaN."""
    return json.dumps(dict(row, **{field: "__X__"})).replace('"__X__"', token).encode()


# --------------------------------------------------------------------------- SEC-01 body size
def test_oversized_body_is_refused_before_parsing_or_auth(client, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "k-123")
    junk = b"[" + b"x" * (3 * 1024 * 1024) + b"]"  # not JSON: parsing it would answer 422, auth would answer 401
    r = client.post("/predict/batch", content=junk, headers={**JSON, "x-api-key": "wrong"})
    assert r.status_code == 413, r.text


def test_streamed_body_is_cut_off_at_the_limit(trained_workspace, monkeypatch):
    """No Content-Length (chunked upload): the server must stop reading soon after the limit, not buffer it all."""
    _clear()
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FRAUD_MAX_BODY_BYTES", "100000")
    chunks = [b"[" + b"0," * 32_000] * 40  # 40 chunks of 64 KB, 2.6 MB in all
    pulled, status = [0], []

    async def receive():
        i = pulled[0]
        if i >= len(chunks):
            return {"type": "http.disconnect"}
        pulled[0] += 1
        return {"type": "http.request", "body": chunks[i], "more_body": i < len(chunks) - 1}

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/predict/batch", "raw_path": b"/predict/batch", "query_string": b"", "root_path": "",
             "headers": [(b"content-type", b"application/json")], "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 8000)}
    asyncio.run(api.app(scope, receive, send))
    _clear()
    assert status == [413] and pulled[0] <= 3


def test_a_full_1000_row_batch_still_fits_under_the_limit(client, rows):
    payload = rows.head(1000).to_dict(orient="records")
    assert len(json.dumps(payload)) < api.DEFAULT_MAX_BODY_BYTES / 4
    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 200 and len(r.json()) == 1000


# --------------------------------------------------------------------------- SEC-03 / SEC-04 input validation
@pytest.mark.parametrize("field,token", [
    ("amount", "1e400"), ("amount", "Infinity"), ("oldbalanceDest", "1e400"), ("newbalanceOrig", "1e300"),
    ("amount", "1e16"), ("step", str(2**62 - 2)), ("step", str(2**63)), ("step", "1e400"),
])
def test_non_finite_and_out_of_range_numbers_are_refused(client, rows, field, token):
    r = client.post("/predict", content=_body(rows.iloc[0].to_dict(), field, token), headers=JSON)
    assert r.status_code == 422, r.text
    assert field in r.text


@pytest.mark.parametrize("field", ["amount", "oldbalanceOrg", "step"])
def test_nan_input_is_a_422_not_a_500(client, rows, field):
    r = client.post("/predict", content=_body(rows.iloc[0].to_dict(), field, "NaN"), headers=JSON)
    assert r.status_code == 422, r.text
    assert json.loads(r.text)["detail"][0]["loc"] == ["body", field]


def test_an_extreme_row_cannot_ride_along_in_a_batch(client, rows):
    """Before the fix the extra row was accepted and gave every row sorted after it NaN history features."""
    batch = rows.head(50).to_dict(orient="records")
    extra = dict(batch[0], nameOrig="C1", nameDest="C2")
    body = json.dumps([dict(extra, amount="__X__")] + batch).replace('"__X__"', "1e400").encode()
    r = client.post("/predict/batch", content=body, headers=JSON)
    assert r.status_code == 422 and r.json()["detail"][0]["loc"][:2] == ["body", 0]


def test_empty_batch_is_an_empty_answer_not_a_500(client):
    r = client.post("/predict/batch", json=[])
    assert r.status_code == 200 and r.json() == []


def test_largest_accepted_values_still_score(client, rows):
    row = dict(rows.iloc[0].to_dict(), amount=api.MAX_MONEY, step=api.MAX_STEP)
    r = client.post("/predict", json=row)
    assert r.status_code == 200 and r.json()["decision"] in ("legit", "review", "fraud")


def test_the_largest_accepted_amount_does_not_move_other_rows_in_a_batch(client, rows, tmp_path):
    """The bounds keep features finite; they do not by themselves keep rows apart. While account history took each
    prior amount as a difference of one running sum over every account, a 1e15 row on fresh accounts still moved
    other accounts' prior amounts by rounding (independent verification: up to 0.17 with one such row, about 72 with
    500; scripts/sprint/a13-security/residual_check.py at c23c827: up to 0.12 and 58). With per-account sums
    (eb8430f) the logged features and decisions of the other rows are identical, bit for bit."""
    batch = rows.head(999).to_dict(orient="records")
    big = dict(batch[0], amount=api.MAX_MONEY, oldbalanceOrg=api.MAX_MONEY, newbalanceOrig=0.0, oldbalanceDest=0.0,
               newbalanceDest=api.MAX_MONEY, nameOrig="C900000001", nameDest="C800000001")
    log = tmp_path / "requests.jsonl"
    assert client.post("/predict/batch", json=batch).status_code == 200
    alone = [json.loads(line) for line in log.read_text().splitlines()]
    log.unlink()
    assert client.post("/predict/batch", json=[big] + batch).status_code == 200
    mixed = [json.loads(line) for line in log.read_text().splitlines()][1:]
    assert any(r["features"]["dest_prior_amount"] % 0.125 for r in alone)  # amounts a 1e15 sum would round
    assert [r["features"] for r in mixed] == [r["features"] for r in alone]
    assert [r["decision"] for r in mixed] == [r["decision"] for r in alone]


# --------------------------------------------------------------------------- SEC-05 /monitor and the log
@pytest.fixture
def monitored(client, rows, tmp_path, monkeypatch):
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    X_val, _ = load_split("val")
    ref = monitor.build_reference(b, X_val.reindex(columns=b["columns"], fill_value=0).astype(float))
    monkeypatch.setattr(monitor, "REFERENCE_PATH", tmp_path / "monitor_reference.json")
    monitor.REFERENCE_PATH.write_text(json.dumps(ref))
    return client, tmp_path / "requests.jsonl"


def test_monitor_skips_a_line_cut_short_by_a_crash(monitored, rows):
    client, log = monitored
    assert client.post("/predict/batch", json=rows.head(30).to_dict(orient="records")).status_code == 200
    with log.open("a") as f:
        f.write('{"time": "2026-11-28T00:00:00+00:00", "request_id": "cut-off-mid-wri')  # no newline
    assert client.post("/predict/batch", json=rows.iloc[30:50].to_dict(orient="records")).status_code == 200
    r = client.get("/monitor?last=100")
    assert r.status_code == 200, r.text
    assert r.json()["n"] == 49 and r.json()["malformed_lines"] == 1  # the cut line swallowed the next row


def test_monitor_memory_follows_the_window_not_the_log(monitored, rows):
    client, log = monitored
    assert client.post("/predict/batch", json=rows.head(20).to_dict(orient="records")).status_code == 200
    block = log.read_bytes()
    with log.open("ab") as f:
        for _ in range(1000):
            f.write(block)  # ~20,000 rows, ~18 MB
    size = log.stat().st_size
    tracemalloc.start()
    try:
        r = client.get("/monitor?last=10")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert r.status_code == 200 and r.json()["n"] == 10
    assert peak < size / 4, f"peak {peak / 1e6:.1f} MB for a {size / 1e6:.1f} MB log"


def test_monitor_window_is_the_last_rows(monitored, rows):
    client, _ = monitored
    for i in range(3):
        client.post("/predict/batch", json=rows.iloc[i * 20:(i + 1) * 20].to_dict(orient="records"))
    r = client.get("/monitor?last=25")
    assert r.status_code == 200 and r.json()["n"] == 25 and sum(r.json()["decisions"].values()) == 25


# --------------------------------------------------------------------------- SEC-08 request ids
def test_request_id_with_a_trailing_newline_is_replaced():
    assert api.request_id_for("case-4711") == "case-4711"
    assert api.request_id_for("case-4711\n") != "case-4711\n"
    assert api.request_id_for("a" * 64 + "\n") != "a" * 64 + "\n"


# --------------------------------------------------------------------------- SEC-02 fail closed
def test_require_api_key_fails_closed_without_a_key(client, rows, monkeypatch):
    payload = rows.iloc[0].to_dict()
    monkeypatch.setenv("FRAUD_REQUIRE_API_KEY", "1")
    assert client.post("/predict", json=payload).status_code == 503
    assert client.post("/predict/batch", json=[payload]).status_code == 503
    assert client.get("/monitor").status_code == 503
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["auth"] is False and health.json()["auth_required"] is True
    monkeypatch.setenv("FRAUD_API_KEY", "k-123")
    assert client.post("/predict", json=payload).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "k-123"}).status_code == 200


def test_without_the_switch_the_api_stays_open_as_documented(client, rows):
    assert client.post("/predict", json=rows.iloc[0].to_dict()).status_code == 200


# --------------------------------------------------------------------------- SEC-06 pickle pins
class _Payload:
    """Unpickling this writes a marker file: stands in for arbitrary code in a tampered model file."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return Path.write_text, (Path(self.marker), "payload ran")


@pytest.fixture
def models_copy(trained_workspace, monkeypatch, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(config.MODELS_DIR / "best.joblib", models / "best.joblib")
    monkeypatch.setattr(config, "MODELS_DIR", models)
    monkeypatch.setattr(api, "requests_log_path", lambda: tmp_path / "requests.jsonl")
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    _clear()
    yield models
    _clear()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_model_pin_refuses_a_tampered_file_before_it_runs(models_copy, tmp_path, monkeypatch):
    genuine = _sha(models_copy / "best.joblib")
    marker = tmp_path / "PAYLOAD_RAN"
    joblib.dump(_Payload(marker), models_copy / "best.joblib")
    monkeypatch.setenv("FRAUD_MODEL_SHA256", genuine)
    r = TestClient(api.app, raise_server_exceptions=False).get("/health")
    assert r.status_code == 503 and "FRAUD_MODEL_SHA256" in r.text
    assert not marker.exists()


def test_model_pin_accepts_the_genuine_file(models_copy, monkeypatch, trained_workspace):
    monkeypatch.setenv("FRAUD_MODEL_SHA256", _sha(models_copy / "best.joblib").upper())
    row = pd.read_csv(trained_workspace[1]).drop(columns=["isFraud", "isFlaggedFraud"]).iloc[0].to_dict()
    c = TestClient(api.app, raise_server_exceptions=False)
    assert c.get("/health").status_code == 200 and c.post("/predict", json=row).status_code == 200


def test_unpinned_ensemble_is_not_loaded_next_to_a_pinned_model(models_copy, tmp_path, monkeypatch):
    marker = tmp_path / "PAYLOAD_RAN"
    joblib.dump(_Payload(marker), models_copy / "ensemble.joblib")
    monkeypatch.setenv("FRAUD_MODEL_SHA256", _sha(models_copy / "best.joblib"))
    r = TestClient(api.app, raise_server_exceptions=False).get("/health")
    assert r.status_code == 200 and r.json()["ensemble"] is False
    assert not marker.exists()


def test_pinned_ensemble_is_loaded(models_copy, monkeypatch):
    b = joblib.load(models_copy / "best.joblib")
    joblib.dump({"name": b["name"], "members": [b["model"], b["model"]], "columns": b["columns"]},
                models_copy / "ensemble.joblib")
    monkeypatch.setenv("FRAUD_MODEL_SHA256", _sha(models_copy / "best.joblib"))
    monkeypatch.setenv("FRAUD_ENSEMBLE_SHA256", _sha(models_copy / "ensemble.joblib"))
    r = TestClient(api.app, raise_server_exceptions=False).get("/health")
    assert r.status_code == 200 and r.json()["ensemble"] is True


def test_a_non_ascii_pin_is_refused_not_a_500(models_copy, monkeypatch):
    """hmac.compare_digest raises TypeError for str arguments with non-ASCII characters, so a mistyped pin made every
    request a 500 (independent verification of SEC-06); a pin that is not the file's digest is a mismatch."""
    monkeypatch.setenv("FRAUD_MODEL_SHA256", "é" * 64)
    c = TestClient(api.app, raise_server_exceptions=False)
    r = c.get("/health")
    assert r.status_code == 503 and "does not match FRAUD_MODEL_SHA256" in r.text
    assert c.get("/version").status_code == 503


def test_a_skipped_ensemble_is_logged(models_copy, tmp_path, monkeypatch, caplog):
    """The ensemble is skipped when the model is pinned and the ensemble is not, or when the ensemble's own pin does
    not match; scoring then goes on without the evasion-risk flag. That used to happen without a word."""
    marker = tmp_path / "PAYLOAD_RAN"
    joblib.dump(_Payload(marker), models_copy / "ensemble.joblib")
    monkeypatch.setenv("FRAUD_MODEL_SHA256", _sha(models_copy / "best.joblib"))
    with caplog.at_level(logging.WARNING, logger="fraud_detection.api"):
        assert api.get_ensemble() is None
    assert any("FRAUD_ENSEMBLE_SHA256 is not" in r.getMessage() for r in caplog.records), caplog.text
    caplog.clear()
    _clear()
    monkeypatch.setenv("FRAUD_ENSEMBLE_SHA256", "0" * 64)
    with caplog.at_level(logging.WARNING, logger="fraud_detection.api"):
        assert api.get_ensemble() is None
    assert any("does not match FRAUD_ENSEMBLE_SHA256" in r.getMessage() for r in caplog.records), caplog.text
    assert not marker.exists()


# --------------------------------------------------------------------------- open bugs in files not owned here
def _accounts(n: int, **cols) -> pd.DataFrame:
    """n distinct destination accounts, one transaction each, at steps 1..n; row 0 gets the overrides."""
    df = pd.DataFrame({"step": np.arange(1, n + 1, dtype=np.int64), "amount": [10.0] * n,
                       "nameDest": [f"C{i}" for i in range(n)]})
    for k, v in cols.items():
        df.loc[0, k] = v
    return df


def test_history_of_unrelated_accounts_survives_a_huge_step():
    out = add_history(_accounts(300, step=2**62 - 2), "nameDest", "dest")
    assert (out["dest_prior_txns"].iloc[1:] == 0).all()  # every account appears once, so nobody has history


def test_history_amounts_of_other_accounts_stay_finite():
    out = add_history(_accounts(50, amount=np.inf), "nameDest", "dest")
    assert np.isfinite(out["dest_prior_amount"].iloc[1:]).all()


def test_schema_rejects_infinite_amounts(trained_workspace):
    df = pd.read_csv(trained_workspace[1]).head(5)
    df.loc[0, "amount"] = np.inf
    assert not schema.validate(df)["ok"]


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a13-security: lineage.model_fingerprint hashes pickle bytes, which depend on object "
                          "identity: the first load of a file in a process and later loads give different "
                          "fingerprints (d26f74f8446a19e3 vs 14d996807a2b53a1 for the baseline best.joblib)")
def test_fingerprint_is_the_same_for_every_load_of_a_file(trained_workspace):
    path = config.MODELS_DIR / "hist_gradient_boosting.joblib"
    code = ("import joblib, sys; from fraud_detection.lineage import model_fingerprint as f; "
            "p = sys.argv[1]; print(f(joblib.load(p)), f(joblib.load(p)))")
    first, second = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True,
                                   check=True).stdout.split()
    assert first == second


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a13-security: model_fingerprint covers only the estimator and its columns; the "
                          "threshold, review band, calibrator and OOD detector that decide the outcome can change "
                          "without changing X-Model-Fingerprint")
def test_fingerprint_changes_when_the_decision_rule_changes(trained_workspace):
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    before = model_fingerprint(b)
    assert model_fingerprint(dict(b, threshold=0.999, review_band=(0.5, 0.6))) != before
