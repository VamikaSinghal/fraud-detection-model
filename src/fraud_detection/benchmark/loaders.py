"""Turn each dataset into the canonical frame (see schema.py). Downloads are verified against a committed lock file.

Downloaded files are treated as untrusted data: only parquet and CSV are read (never pickles, which can execute
code), each dataset lives in its own folder under data/benchmarks/, and its SHA-256 is checked against
benchmarks/datasets.lock.json so a changed upstream file stops the benchmark instead of silently changing results.
Zip archives are never extracted: one named CSV member is streamed from the archive, so a member's path cannot write
anywhere and an unexpected archive layout is refused.

Lock entries: a dataset with one file keeps the flat {file, url, sha256, bytes, recorded} entry; a dataset with
several files has {files: {name: {url, sha256, bytes}}, recorded}.
"""

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from datetime import date

import numpy as np
import pandas as pd

from fraud_detection.benchmark import handbook
from fraud_detection.benchmark.registry import LOCK_PATH, DatasetSpec, get

MONTH = 30 * 86400
ELLIPTIC_STEP = 14 * 86400  # Elliptic's time steps are "about two weeks" apart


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


def locked_files(entry: dict | None) -> dict:
    """{file name: {url, sha256, bytes, ...}} from a lock entry of either shape."""
    if not entry:
        return {}
    return entry["files"] if "files" in entry else {entry["file"]: entry}


def _record(lock: dict, key: str, spec: DatasetSpec, digests: dict) -> dict:
    """Write the lock entry for `key` from {file: (sha256, bytes)}, keeping the date it was first recorded."""
    recorded = lock.get(key, {}).get("recorded", date.today().isoformat())
    urls = dict(zip(spec.files, spec.urls(), strict=True))
    if len(spec.files) == 1:
        f = spec.files[0]
        lock[key] = {"file": f, "url": urls[f], "sha256": digests[f][0], "bytes": digests[f][1], "recorded": recorded}
    else:
        lock[key] = {"files": {f: {"url": urls[f], "sha256": digests[f][0], "bytes": digests[f][1]}
                               for f in spec.files}, "recorded": recorded}
    return lock[key]


def _fetch(url: str, target, expected: str | None, label: str) -> str:
    """Download `url` to `target` through a temporary file in the same folder; the temporary file never survives,
    whether the transfer fails or the checksum disagrees with the lock file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".download-")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=600) as r:  # noqa: S310 - registry URL
            shutil.copyfileobj(r, out)
        digest = sha256(tmp)
        if expected and expected != digest:
            raise ChecksumMismatch(f"{label}: downloaded file has sha256 {digest}, lock file expects {expected}")
        shutil.move(tmp, target)
        return digest
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def download(key: str, force: bool = False) -> dict:
    """Fetch an open-download dataset into data/benchmarks/<key>/ and record or verify its checksums."""
    spec = get(key)
    if spec.access != "open-download":
        raise DatasetUnavailable(f"{key} cannot be downloaded automatically ({spec.access}); see {spec.source_url}")
    if not force and all(spec._file(f).exists() for f in spec.files):
        return verify(key)
    lock = _lock()
    expected = locked_files(lock.get(key))
    digests = {}
    for f, url in zip(spec.files, spec.urls(), strict=True):
        target = spec._file(f)
        want = expected.get(f, {}).get("sha256")
        if target.exists() and not force:
            digest = sha256(target)
            if want and want != digest:
                raise ChecksumMismatch(f"{key}: {target} has sha256 {digest}, lock file expects {want}")
        else:
            digest = _fetch(url, target, want, f"{key}/{f}")
        digests[f] = (digest, target.stat().st_size)
    entry = _record(lock, key, spec, digests)
    _write_lock(lock)
    return entry


def verify(key: str) -> dict:
    """Check every local file of `key` against the lock file; record files the lock file does not know yet."""
    spec = get(key)
    lock = _lock()
    expected = locked_files(lock.get(key))
    digests = {}
    for f in spec.files:
        path = spec._file(f)
        if not path.exists():
            raise DatasetUnavailable(f"{key}: {path} not found")
        digest = sha256(path)
        want = expected.get(f, {}).get("sha256")
        if want and want != digest:
            raise ChecksumMismatch(f"{key}: {path} has sha256 {digest}, lock file expects {want}")
        digests[f] = (digest, path.stat().st_size)
    if key not in lock or set(expected) != set(spec.files):
        _record(lock, key, spec, digests)
        _write_lock(lock)
    return lock[key]


def read_zip_csv(path, member: str, **read_csv_kwargs) -> pd.DataFrame:
    """Read one named CSV member of a zip archive without extracting anything. Refuses an archive that lacks it."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if member not in names:
            raise ValueError(f"{path}: archive has no member {member!r} (members: {names[:5]})")
        with zf.open(member) as f:
            return pd.read_csv(f, **read_csv_kwargs)


# ------------------------------------------------------------------------------------------------ canonical builders
def _finish(df: pd.DataFrame) -> pd.DataFrame:
    if not df["event_time"].is_monotonic_increasing:  # skipping a no-op sort saves a full copy of a large frame
        df = df.sort_values("event_time", kind="stable")
    df = df.reset_index(drop=True)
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


PAYSIM_COLUMNS = {"step": "int32", "type": "category", "amount": "float64", "nameOrig": "str",
                  "oldbalanceOrg": "float64", "newbalanceOrig": "float64", "nameDest": "str",
                  "oldbalanceDest": "float64", "newbalanceDest": "float64", "isFraud": "int8", "isFlaggedFraud": "int8"}
PAYSIM_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")


def _read_paysim(source, types: tuple[str, ...] | None) -> pd.DataFrame:
    """The PaySim CSV with fixed dtypes, so the Kaggle file and the mirror give the same canonical frame.
    `types` keeps only those transaction types (all PaySim frauds are TRANSFER or CASH_OUT)."""
    raw = pd.read_csv(source, dtype=PAYSIM_COLUMNS, engine="pyarrow")
    if list(raw.columns) != list(PAYSIM_COLUMNS):
        raise ValueError(f"PaySim CSV has columns {list(raw.columns)}, expected {list(PAYSIM_COLUMNS)}")
    if types is not None:
        unknown = set(types) - set(PAYSIM_TYPES)
        if unknown:
            raise ValueError(f"unknown PaySim transaction types {sorted(unknown)}; known: {PAYSIM_TYPES}")
        raw = raw[raw["type"].isin(types)]
    return raw


def load_paysim(types: tuple[str, ...] | None = None) -> pd.DataFrame:
    spec = get("paysim")
    if not spec.available():
        raise DatasetUnavailable("PaySim needs a Kaggle account: place PS_20174392719_1491204439457_log.csv "
                                 "in data/raw/ (or use the open copy, `paysim_mirror`)")
    verify("paysim")
    return _paysim_like(_read_paysim(spec._file(spec.files[0]), types))


def load_paysim_mirror(types: tuple[str, ...] | None = None) -> pd.DataFrame:
    """PaySim from the checksum-locked zip of the Hugging Face copy; streams paysim.csv, ignores __MACOSX entries."""
    spec = get("paysim_mirror")
    verify("paysim_mirror")
    with zipfile.ZipFile(spec._file(spec.files[0])) as zf:
        if "paysim.csv" not in zf.namelist():
            raise ValueError(f"{spec.files[0]} has no paysim.csv (members: {zf.namelist()[:5]})")
        with zf.open("paysim.csv") as f:
            raw = _read_paysim(f, types)
    return _paysim_like(raw)


ELLIPTIC_LOCAL = tuple(f"local_{i:02d}" for i in range(1, 94))  # CSV columns 2-94: 93 local features
ELLIPTIC_AGG = tuple(f"agg_{i:02d}" for i in range(1, 73))  # CSV columns 95-166: 72 one-hop neighbourhood aggregates


def load_elliptic(features: str = "all") -> pd.DataFrame:
    """Labelled Elliptic transactions (illicit = 1, licit = 0); the unlabelled 77% are dropped.

    `features`: "all" (93 local + 72 aggregates) or "local". The time step becomes event_time (14 days per step) and
    meta__time_step, never a feature; txId becomes meta__txId so edges can be joined."""
    if features not in ("all", "local"):
        raise ValueError(f"features must be 'all' or 'local', not {features!r}")
    spec = get("elliptic")
    verify("elliptic")
    f_feat, f_cls, _ = (spec._file(f) for f in spec.files)
    names = ["txId", "time_step", *ELLIPTIC_LOCAL, *ELLIPTIC_AGG]
    raw = read_zip_csv(f_feat, "elliptic_txs_features.csv", header=None, dtype="float64")
    if raw.shape[1] != len(names):
        raise ValueError(f"elliptic features: {raw.shape[1]} columns, expected {len(names)}")
    raw.columns = names
    cls = read_zip_csv(f_cls, "elliptic_txs_classes.csv", dtype={"txId": "int64", "class": "str"})
    if list(cls.columns) != ["txId", "class"] or not set(cls["class"]) <= {"1", "2", "unknown"}:
        raise ValueError(f"elliptic classes: unexpected layout {list(cls.columns)} / {sorted(set(cls['class']))[:5]}")
    tx = raw["txId"].astype("int64")
    label = tx.map(cls.set_index("txId")["class"])
    if label.isna().any():
        raise ValueError(f"elliptic: {int(label.isna().sum())} transactions have no class row")
    keep = (label != "unknown").to_numpy()
    raw, label, tx = raw[keep], label[keep], tx[keep]
    step = raw["time_step"].astype("int64")
    out = pd.DataFrame({"event_time": (step - 1).astype(float) * ELLIPTIC_STEP, "label": (label == "1").astype(int),
                        "amount": np.nan, "src_id": "", "dst_id": ""})
    cols = ELLIPTIC_LOCAL + (ELLIPTIC_AGG if features == "all" else ())
    feats = pd.DataFrame(raw[list(cols)].to_numpy(dtype=np.float64), columns=[f"raw__{c}" for c in cols],
                         index=raw.index)  # one block, not one per column
    meta = pd.DataFrame({"meta__time_step": step.to_numpy(), "meta__txId": tx.to_numpy()}, index=raw.index)
    return _finish(pd.concat([out, feats, meta], axis=1))


def load_elliptic_edges() -> pd.DataFrame:
    """The directed payment flows (txId1 -> txId2) between all Elliptic transactions, labelled or not."""
    spec = get("elliptic")
    verify("elliptic")
    edges = read_zip_csv(spec._file(spec.files[2]), "elliptic_txs_edgelist.csv", dtype="int64")
    if list(edges.columns) != ["txId1", "txId2"]:
        raise ValueError(f"elliptic edges: unexpected columns {list(edges.columns)}")
    return edges


def load_ieee_cis() -> pd.DataFrame:
    spec = get("ieee_cis")
    if not spec.available():
        raise DatasetUnavailable("IEEE-CIS needs the competition rules accepted on Kaggle: place train_transaction.csv "
                                 "in data/benchmarks/ieee_cis/")
    verify("ieee_cis")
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
           "ieee_cis": load_ieee_cis, "paysim_mirror": load_paysim_mirror, "elliptic": load_elliptic}


def load(key: str, **params) -> pd.DataFrame:
    spec: DatasetSpec = get(key)
    if not spec.available():
        raise DatasetUnavailable(f"{key} is not available locally ({spec.access}); see {spec.source_url}")
    return LOADERS[key](**params)
