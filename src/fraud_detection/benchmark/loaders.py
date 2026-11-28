"""Turn each dataset into the canonical frame (see schema.py). Downloads are verified against a committed lock file.

Downloaded files are treated as untrusted data: only parquet and CSV are read (never pickles, which can execute
code), each dataset lives in its own folder under data/benchmarks/, and its SHA-256 is checked against
benchmarks/datasets.lock.json so a changed upstream file stops the benchmark instead of silently changing results.
"""

import hashlib
import json
import shutil
import tempfile
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

from fraud_detection.benchmark import handbook
from fraud_detection.benchmark.registry import LOCK_PATH, DatasetSpec, get

MONTH = 30 * 86400


class DatasetUnavailable(RuntimeError):
    """The dataset needs credentials or files that are not present; nothing is fabricated in its place."""


class ChecksumMismatch(RuntimeError):
    """A local file differs from the one the lock file recorded."""


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lock() -> dict:
    return json.loads(LOCK_PATH.read_text()) if LOCK_PATH.exists() else {}


def _write_lock(lock: dict):
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def download(key: str, force: bool = False) -> dict:
    """Fetch an open-download dataset into data/benchmarks/<key>/ and record or verify its checksum."""
    spec = get(key)
    if spec.access != "open-download":
        raise DatasetUnavailable(f"{key} cannot be downloaded automatically ({spec.access}); see {spec.source_url}")
    target = spec.local_dir() / spec.files[0]
    if target.exists() and not force:
        return verify(key)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        with urllib.request.urlopen(spec.download_url, timeout=600) as r:  # noqa: S310 - fixed https URL from registry
            shutil.copyfileobj(r, tmp)
    digest = sha256(tmp.name)
    lock = _lock()
    if key in lock and lock[key]["sha256"] != digest:
        raise ChecksumMismatch(f"{key}: downloaded file has sha256 {digest}, lock file expects {lock[key]['sha256']}")
    shutil.move(tmp.name, target)
    lock[key] = {"file": spec.files[0], "url": spec.download_url, "sha256": digest, "bytes": target.stat().st_size,
                 "recorded": lock.get(key, {}).get("recorded", date.today().isoformat())}
    _write_lock(lock)
    return lock[key]


def verify(key: str) -> dict:
    spec = get(key)
    path = spec._file(spec.files[0])
    if not path.exists():
        raise DatasetUnavailable(f"{key}: {path} not found")
    digest = sha256(path)
    lock = _lock()
    if key in lock and lock[key]["sha256"] != digest:
        raise ChecksumMismatch(f"{key}: {path} has sha256 {digest}, lock file expects {lock[key]['sha256']}")
    if key not in lock:
        lock[key] = {"file": spec.files[0], "url": spec.download_url, "sha256": digest,
                     "bytes": path.stat().st_size, "recorded": date.today().isoformat()}
        _write_lock(lock)
    return lock[key]


# ------------------------------------------------------------------------------------------------ canonical builders
def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("event_time", kind="stable").reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    df["label"] = df["label"].astype(int)
    for c in ("src_id", "dst_id"):
        df[c] = df[c].astype(str)
    return df


def _paysim_like(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"event_time": raw["step"].astype(float) * 3600.0, "label": raw["isFraud"],
                        "amount": raw["amount"].astype(float), "src_id": raw["nameOrig"], "dst_id": raw["nameDest"]})
    for c in ("step", "type", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        out[f"raw__{c}"] = raw[c].to_numpy()
    return _finish(out)


def load_synthetic_paysim(rows: int = 300_000, fraud_rate: float = 0.0013, seed: int = 42) -> pd.DataFrame:
    from fraud_detection import synth

    return _paysim_like(synth.generate(rows, fraud_rate, seed))


def load_handbook_sim(**params) -> pd.DataFrame:
    sim = handbook.generate(**{**handbook.DEFAULTS, **params})
    out = pd.DataFrame({"event_time": sim["time"].astype(float), "label": sim["fraud"], "amount": sim["amount"],
                        "src_id": "C" + sim["customer"].astype(str), "dst_id": "T" + sim["terminal"].astype(str),
                        "meta__scenario": sim["scenario"]})
    return _finish(out)


def load_ulb_creditcard() -> pd.DataFrame:
    spec = get("ulb_creditcard")
    verify("ulb_creditcard")
    raw = pd.read_parquet(spec._file(spec.files[0]))
    out = pd.DataFrame({"event_time": raw["Time"].astype(float), "label": raw["Class"].astype(int),
                        "amount": raw["Amount"].astype(float), "src_id": "", "dst_id": ""})
    for c in [f"V{i}" for i in range(1, 29)]:
        out[f"raw__{c}"] = raw[c].astype(float).to_numpy()
    return _finish(out)


def load_baf_base(max_rows: int | None = None, seed: int = 0) -> pd.DataFrame:
    spec = get("baf_base")
    verify("baf_base")
    raw = pd.read_parquet(spec._file(spec.files[0]))
    if max_rows and max_rows < len(raw):
        raw = raw.sample(n=max_rows, random_state=seed)
    out = pd.DataFrame({"event_time": raw["month"].astype(float) * MONTH, "label": raw["fraud_bool"].astype(int),
                        "amount": np.nan, "src_id": "", "dst_id": ""})
    for c in raw.columns:
        if c not in ("fraud_bool", "month"):
            v = raw[c]
            out[f"raw__{c}"] = v.astype(str).to_numpy() if not pd.api.types.is_numeric_dtype(v) else v.to_numpy()
    out["meta__month"] = raw["month"].to_numpy()
    return _finish(out)


def load_paysim() -> pd.DataFrame:
    spec = get("paysim")
    if not spec.available():
        raise DatasetUnavailable("PaySim needs a Kaggle account: place PS_20174392719_1491204439457_log.csv "
                                 "in data/raw/")
    verify("paysim")
    return _paysim_like(pd.read_csv(spec._file(spec.files[0])))


def load_ieee_cis() -> pd.DataFrame:
    spec = get("ieee_cis")
    if not spec.available():
        raise DatasetUnavailable("IEEE-CIS needs the competition rules accepted on Kaggle: place train_transaction.csv "
                                 "in data/benchmarks/ieee_cis/")
    raw = pd.read_csv(spec._file(spec.files[0]))
    uid = raw["card1"].astype(str) + "_" + raw["addr1"].astype(str)  # common heuristic; not a true customer id
    out = pd.DataFrame({"event_time": (raw["TransactionDT"] - raw["TransactionDT"].min()).astype(float),
                        "label": raw["isFraud"], "amount": raw["TransactionAmt"].astype(float), "src_id": uid,
                        "dst_id": ""})
    for c in raw.columns:
        if c not in ("TransactionID", "TransactionDT", "isFraud", "TransactionAmt") and \
                pd.api.types.is_numeric_dtype(raw[c]):
            out[f"raw__{c}"] = raw[c].to_numpy()
    return _finish(out)


LOADERS = {"synthetic_paysim": load_synthetic_paysim, "handbook_sim": load_handbook_sim,
           "ulb_creditcard": load_ulb_creditcard, "baf_base": load_baf_base, "paysim": load_paysim,
           "ieee_cis": load_ieee_cis}


def load(key: str, **params) -> pd.DataFrame:
    spec: DatasetSpec = get(key)
    if not spec.available():
        raise DatasetUnavailable(f"{key} is not available locally ({spec.access}); see {spec.source_url}")
    return LOADERS[key](**params)
