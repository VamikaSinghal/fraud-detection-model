"""SPRINT a16-datasets: the open PaySim copy and the Elliptic graph (registry, multi-file checksum lock, zip
streaming loaders), regression tests for the loader fixes and for the integration gap in benchmark/features.py
(A16-09, fixed by the orchestrator in 25574c3), the experiment helpers, and checks that the committed PaySim results
support what docs/dataset_research.md says about them (per-seed gaps, the balance-column ablation's feature sets).

Everything runs offline on small fake files or committed result files; nothing here downloads data. The one test
that touches real data files only checks them against the committed lock file, and skips when they are absent."""

import io
import json
import pathlib
import zipfile

import numpy as np
import pandas as pd
import pytest

import fraud_detection
from fraud_detection import config
from fraud_detection.benchmark import features, loaders, registry, schema

REPO = pathlib.Path(fraud_detection.__file__).resolve().parents[2]
PAYSIM_HEADER = ("step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,"
                 "isFraud,isFlaggedFraud")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A private data folder and lock file, so no test reads or writes the repository's."""
    monkeypatch.setattr(registry, "DATA_DIR", tmp_path / "benchmarks")
    monkeypatch.setattr(loaders, "LOCK_PATH", tmp_path / "lock.json")
    return tmp_path


def _zip(path: pathlib.Path, members: dict[str, bytes]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def _fake_elliptic(d: pathlib.Path, n: int = 600, seed: int = 0, member: str = "elliptic_txs_features.csv",
                   classes=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tx = rng.choice(np.arange(1, 10**8), size=n, replace=False)
    step = np.sort(rng.integers(1, 50, n))
    feats = pd.DataFrame(rng.normal(size=(n, 165)).round(6))
    feats.insert(0, "step", step)
    feats.insert(0, "tx", tx)
    cls = classes if classes is not None else rng.choice(["1", "2", "unknown"], size=n, p=[0.1, 0.3, 0.6])
    cls = np.asarray(cls, dtype=object)
    cls[0], cls[1] = "1", "2"
    _zip(d / "elliptic_txs_features.csv.zip", {member: feats.to_csv(header=False, index=False).encode()})
    _zip(d / "elliptic_txs_classes.csv.zip",
         {"elliptic_txs_classes.csv": pd.DataFrame({"txId": tx, "class": cls}).to_csv(index=False).encode()})
    edges = pd.DataFrame({"txId1": tx[:-1], "txId2": tx[1:]})
    _zip(d / "elliptic_txs_edgelist.csv.zip", {"elliptic_txs_edgelist.csv": edges.to_csv(index=False).encode()})
    return pd.DataFrame({"tx": tx, "step": step, "cls": cls})


def _fake_paysim_csv(n: int = 400, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    types = rng.choice(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], size=n)
    fraud = ((types == "TRANSFER") | (types == "CASH_OUT")) & (rng.random(n) < 0.2)
    fraud[:2] = True
    types[:2] = "TRANSFER"
    old = rng.uniform(0, 1e5, n).round(2)
    amount = np.where(fraud, old, rng.uniform(1, 5e3, n)).round(2)
    rows = pd.DataFrame({"step": np.sort(rng.integers(1, 744, n)), "type": types, "amount": amount,
                         "nameOrig": [f"C{i}" for i in rng.integers(1, 10**9, n)], "oldbalanceOrg": old,
                         "newbalanceOrig": np.maximum(old - amount, 0).round(2),
                         "nameDest": [f"{'M' if t == 'PAYMENT' else 'C'}{i % 50}" for i, t in enumerate(types)],
                         "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": fraud.astype(int),
                         "isFlaggedFraud": 0})
    assert ",".join(rows.columns) == PAYSIM_HEADER
    return rows.to_csv(index=False).encode()


# ------------------------------------------------------------------------------------------------ registry
def test_new_registry_entries_are_honest_about_what_the_data_is():
    e, p = registry.get("elliptic"), registry.get("paysim_mirror")
    assert e.nature == "real-anonymized" and e.access == "open-download" and not e.entities
    assert p.nature == "synthetic" and p.access == "open-download"  # downloadable, still a simulator
    assert "NC-ND" in e.license and "BY-SA" in p.license
    assert e.time_of_day == "absent" and p.time_of_day == registry.get("paysim").time_of_day
    assert "/resolve/9dc258656e186b03c4fad26ecb02c3ca9d19c337/" in p.download_url  # pinned revision, not "main"
    assert e.download_url == e.urls()[0]
    for s in registry.REGISTRY.values():  # every file has a URL slot; open downloads have a real https URL each
        assert len(s.urls()) == len(s.files)
        if s.access == "open-download":
            assert all(u.startswith("https://") for u in s.urls())
    assert registry.get("paysim").urls() == ("",)


def test_committed_lock_covers_the_new_downloads_with_the_published_sizes():
    lock = json.loads((REPO / "benchmarks" / "datasets.lock.json").read_text())
    pm = loaders.locked_files(lock["paysim_mirror"])
    assert pm["paysim.zip"]["bytes"] == 185_380_299
    el = loaders.locked_files(lock["elliptic"])
    assert {f: el[f]["bytes"] for f in el} == {"elliptic_txs_features.csv.zip": 150_601_883,
                                               "elliptic_txs_classes.csv.zip": 925_698,
                                               "elliptic_txs_edgelist.csv.zip": 1_690_631}
    for k in ("ulb_creditcard", "baf_base"):  # the existing flat entries keep their shape
        assert set(lock[k]) == {"bytes", "file", "recorded", "sha256", "url"}


@pytest.mark.parametrize("key", ["elliptic", "paysim_mirror"])
def test_local_files_if_present_match_the_committed_lock(key, monkeypatch):
    spec = registry.get(key)
    monkeypatch.setattr(registry, "DATA_DIR", REPO / "data" / "benchmarks")
    if not spec.available():
        pytest.skip(f"{key} not downloaded here")
    lock = json.loads((REPO / "benchmarks" / "datasets.lock.json").read_text())
    for f, entry in loaders.locked_files(lock[key]).items():
        assert loaders.sha256(spec._file(f)) == entry["sha256"]


# ------------------------------------------------------------------------------------------------ Elliptic
def test_elliptic_loader_maps_classes_drops_unknown_and_keeps_time_out_of_the_features(sandbox):
    truth = _fake_elliptic(sandbox / "benchmarks" / "elliptic")
    df = loaders.load("elliptic")
    assert schema.validate_canonical(df, "elliptic")["ok"]
    labelled = truth[truth.cls != "unknown"]
    assert len(df) == len(labelled) and df.label.sum() == (labelled.cls == "1").sum()
    got = df.set_index("meta__txId")["label"]
    assert (got.loc[labelled.tx[labelled.cls == "1"]] == 1).all()
    assert (got.loc[labelled.tx[labelled.cls == "2"]] == 0).all()
    raw_cols = [c for c in df.columns if c.startswith("raw__")]
    assert len(raw_cols) == 165 and not any("step" in c or "txId" in c for c in raw_cols)
    assert np.allclose(df.event_time, (df.meta__time_step - 1) * 14 * 86400)
    assert features._native_raw(df).shape[1] == 165  # the generic raw builder sees exactly the 165 features
    local = loaders.load("elliptic", features="local")
    assert sum(c.startswith("raw__") for c in local.columns) == 93
    assert len(loaders.load_elliptic_edges()) == len(truth) - 1
    lock = json.loads((sandbox / "lock.json").read_text())["elliptic"]
    assert set(lock["files"]) == set(registry.get("elliptic").files) and "recorded" in lock


def test_elliptic_loader_refuses_a_changed_file_and_an_unexpected_archive(sandbox):
    d = sandbox / "benchmarks" / "elliptic"
    _fake_elliptic(d)
    loaders.load("elliptic")  # records the lock
    _fake_elliptic(d, seed=1)
    with pytest.raises(loaders.ChecksumMismatch):
        loaders.load("elliptic")
    (sandbox / "lock.json").unlink()
    _fake_elliptic(d, member="features.csv")  # right archive name, wrong member inside
    with pytest.raises(ValueError, match="no member"):
        loaders.load("elliptic")
    (sandbox / "lock.json").unlink()
    _fake_elliptic(d, classes=["1", "2", "3"] * 200)
    with pytest.raises(ValueError, match="unexpected layout"):
        loaders.load("elliptic")


# ------------------------------------------------------------------------------------------------ PaySim copy
def test_paysim_mirror_reads_only_paysim_csv_and_matches_the_kaggle_path(sandbox, monkeypatch):
    csv = _fake_paysim_csv()
    _zip(sandbox / "benchmarks" / "paysim_mirror" / "paysim.zip",
         {"paysim.csv": csv, "__MACOSX/._paysim.csv": b"\x00\x05\x16\x07 resource fork"})
    df = loaders.load("paysim_mirror")
    assert schema.validate_canonical(df, "paysim_mirror")["ok"] and len(df) == 400
    sub = loaders.load("paysim_mirror", types=("TRANSFER", "CASH_OUT"))
    assert set(sub.raw__type) == {"TRANSFER", "CASH_OUT"} and sub.label.sum() == df.label.sum()
    with pytest.raises(ValueError, match="unknown PaySim transaction types"):
        loaders.load("paysim_mirror", types=("WIRE",))
    # the Kaggle file placed in data/raw gives the identical canonical frame
    monkeypatch.setattr(config, "ROOT", sandbox)
    (sandbox / "data" / "raw").mkdir(parents=True)
    (sandbox / "data" / "raw" / "PS_20174392719_1491204439457_log.csv").write_bytes(csv)
    kaggle = loaders.load("paysim")
    assert schema.content_fingerprint(kaggle) == schema.content_fingerprint(df)
    X, _ = features.native(df, registry.get("paysim"))
    assert "step" not in X.columns and "dayOfMonth" not in X.columns  # absolute time stays out (AUD-07)


def test_paysim_mirror_refuses_wrong_layouts_and_changed_files(sandbox):
    z = sandbox / "benchmarks" / "paysim_mirror" / "paysim.zip"
    _zip(z, {"paysim.csv": _fake_paysim_csv()})
    loaders.load("paysim_mirror")
    _zip(z, {"paysim.csv": _fake_paysim_csv(seed=3)})
    with pytest.raises(loaders.ChecksumMismatch):
        loaders.load("paysim_mirror")
    (sandbox / "lock.json").unlink()
    _zip(z, {"other.csv": _fake_paysim_csv()})
    with pytest.raises(ValueError, match="no paysim.csv"):
        loaders.load("paysim_mirror")
    (sandbox / "lock.json").unlink()
    _zip(z, {"paysim.csv": _fake_paysim_csv().replace(b"isFlaggedFraud", b"flag")})
    with pytest.raises(ValueError, match="columns"):
        loaders.load("paysim_mirror")


# ------------------------------------------------------------------------------------------------ downloads
class _FakeWeb:
    """Stands in for urllib.request.urlopen: serves fixed bytes per URL and records what was asked for."""

    def __init__(self, content: dict[str, bytes]):
        self.content, self.calls = content, []

    def __call__(self, url, timeout=None):
        self.calls.append(url)
        return io.BytesIO(self.content[url])


def test_multi_file_download_records_each_file_and_refuses_changed_upstream(sandbox, monkeypatch):
    spec = registry.get("elliptic")
    web = _FakeWeb({u: f"payload {i}".encode() for i, u in enumerate(spec.urls())})
    monkeypatch.setattr(loaders.urllib.request, "urlopen", web)
    entry = loaders.download("elliptic")
    assert web.calls == list(spec.urls())
    assert {f: v["sha256"] for f, v in entry["files"].items()} == \
        {f: loaders.sha256(spec._file(f)) for f in spec.files}
    assert loaders.download("elliptic") == entry and len(web.calls) == 3  # present and verified: no new request
    web.content[spec.urls()[1]] = b"changed upstream"
    with pytest.raises(loaders.ChecksumMismatch):
        loaders.download("elliptic", force=True)
    assert sorted(p.name for p in spec.local_dir().iterdir()) == sorted(spec.files)  # no temporary file left


def test_failed_single_file_download_leaves_no_temporary_file(sandbox, monkeypatch):
    """Regression: the old download() wrote to a NamedTemporaryFile(delete=False) and left it behind (a full-size
    stray file in data/benchmarks/<key>/) whenever the checksum disagreed with the lock file or the transfer failed."""
    spec = registry.get("ulb_creditcard")
    (sandbox / "lock.json").write_text(json.dumps({"ulb_creditcard": {
        "file": spec.files[0], "url": spec.download_url, "sha256": "0" * 64, "bytes": 1, "recorded": "2026-01-01"}}))
    monkeypatch.setattr(loaders.urllib.request, "urlopen", _FakeWeb({spec.download_url: b"not the locked file"}))
    with pytest.raises(loaders.ChecksumMismatch):
        loaders.download("ulb_creditcard")
    assert list(spec.local_dir().iterdir()) == []

    def broken(url, timeout=None):
        raise OSError("connection reset")
    monkeypatch.setattr(loaders.urllib.request, "urlopen", broken)
    with pytest.raises(OSError):
        loaders.download("ulb_creditcard")
    assert list(spec.local_dir().iterdir()) == []


def test_ieee_cis_file_is_checksum_locked_like_every_other_dataset(sandbox):
    """Regression: load_ieee_cis() read train_transaction.csv without verify(), so a changed local file went unnoticed
    although the module promises that every dataset is checked against the lock file."""
    d = sandbox / "benchmarks" / "ieee_cis"
    d.mkdir(parents=True)
    raw = pd.DataFrame({"TransactionID": range(50), "TransactionDT": np.arange(50) * 60 + 86400, "isFraud": [1, 0] * 25,
                        "TransactionAmt": np.linspace(1, 99, 50), "card1": 7, "addr1": 3.0, "V1": 0.5})
    raw.to_csv(d / "train_transaction.csv", index=False)
    assert loaders.load("ieee_cis").label.sum() == 25
    raw.assign(TransactionAmt=raw.TransactionAmt + 1).to_csv(d / "train_transaction.csv", index=False)
    with pytest.raises(loaders.ChecksumMismatch):
        loaders.load("ieee_cis")


# ------------------------------------------------------------------------------------------------ experiment helper
def test_lean_paysim_features_equal_the_benchmark_native_features():
    """The experiment script's memory-lean builder must give exactly the benchmark's native PaySim matrix."""
    import importlib.util

    path = REPO / "scripts" / "sprint" / "a16-datasets" / "paysim_features.py"
    spec = importlib.util.spec_from_file_location("a16_paysim_features", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    df = loaders.load_synthetic_paysim(rows=20_000, fraud_rate=0.01, seed=5)
    ref, _ = features.native(df, registry.get("paysim"))
    rows = np.flatnonzero(df.raw__type.isin(["TRANSFER", "CASH_OUT"]).to_numpy())
    lean = mod.native_paysim_matrix(df, rows)
    assert list(lean.columns) == list(ref.columns) and len(lean.columns) == 26
    pd.testing.assert_frame_equal(lean, ref.iloc[rows])
    assert set(mod.BALANCE_FEATURES) <= set(ref.columns)


def _experiment_module():
    import importlib.util

    path = REPO / "scripts" / "sprint" / "a16-datasets" / "paysim_vs_generator.py"
    spec = importlib.util.spec_from_file_location("a16_paysim_vs_generator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paysim_experiment_reads_the_archive_exactly_like_the_loader(sandbox):
    """The experiment reads PaySim straight from the archive to save memory; it must give the canonical loader's
    values, and its reserved holdout must be a time suffix the arrays never include."""
    mod = _experiment_module()
    z = sandbox / "benchmarks" / "paysim_mirror" / "paysim.zip"
    _zip(z, {"paysim.csv": _fake_paysim_csv(n=500), "__MACOSX/._paysim.csv": b"resource fork"})
    full = mod.arrays_from_frame(loaders.load("paysim_mirror"))
    whole, _ = mod.arrays_from_paysim_zip(z, reserve_from=1.0)
    prefix, hold = mod.arrays_from_paysim_zip(z, reserve_from=0.8)
    n = hold["used_rows"]
    assert 0 < n < 500 and hold["rows"] == 500 - n and hold["total_rows"] == 500
    for k in full:
        np.testing.assert_array_equal(whole[k], full[k])
        np.testing.assert_array_equal(prefix[k], full[k][:n])  # codes of a prefix equal the full-data codes
    assert (full["step"][:n] < hold["from_step"]).all() and (full["step"][n:] >= hold["from_step"]).all()


def test_fast_weighted_average_precision_equals_sklearn_with_ties_and_weights():
    """The PaySim experiment's bootstrap computes PR-AUC from score groups; it must equal scikit-learn's
    average_precision_score with sample weights, including tied scores."""
    from sklearn.metrics import average_precision_score

    mod = _experiment_module()
    rng = np.random.default_rng(3)
    y = (rng.random(3000) < 0.05).astype(float)
    score = np.round(rng.random(3000) + y * 0.3, 2)  # coarse rounding: many ties
    g = mod.ap_groups(score)
    for _ in range(5):
        w = rng.poisson(1.0, len(y)).astype(float)
        assert mod.weighted_ap(g, y, w) == pytest.approx(average_precision_score(y, score, sample_weight=w), abs=1e-12)
    assert mod.weighted_ap(g, y, np.ones_like(y)) == pytest.approx(average_precision_score(y, score), abs=1e-12)


def _isolation_module():
    import importlib.util

    path = REPO / "scripts" / "sprint" / "a16-datasets" / "paysim_balance_isolation.py"
    spec = importlib.util.spec_from_file_location("a16_paysim_balance_isolation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_balance_isolation_sets_keep_exactly_the_balance_columns_they_name():
    """The ablation that tests A16-04's mechanism: each feature set keeps exactly the balance columns its name says
    and every non-balance column; the two sets shared with paysim_vs_generator.py keep its columns and order, so its
    committed runs can be reproduced."""
    mod = _isolation_module()
    df = loaders.load_synthetic_paysim(rows=5_000, fraud_rate=0.01, seed=5)
    native = list(features.native(df, registry.get("paysim"))[0].columns)
    fs = mod.feature_sets([*native, mod.RULE])
    balance = set(mod.pf.BALANCE_FEATURES) | {mod.RULE}
    base = set(fs["minus all balance columns"])
    assert len(base) == 16 and not base & balance
    kept = {"minus balance errors": {*mod.RAW, "amountToOrigBalance"}, "raw balances only": set(mod.RAW),
            "amountToOrigBalance only": {"amountToOrigBalance"}, "minus all balance columns": set(),
            "rule flag, no balance column": {mod.RULE}}
    assert set(fs) == set(kept)
    for name, cols in fs.items():
        assert set(cols) & balance == kept[name], name
        assert set(cols) - balance == base, name
    assert fs["minus balance errors"] == [c for c in native if c not in mod.pf.BALANCE_ERRORS]
    assert fs["minus all balance columns"] == [c for c in native if c not in mod.pf.BALANCE_FEATURES]


def test_committed_seed_gaps_match_the_committed_runs_and_bound_the_transfer_claim():
    """docs/dataset_research.md (A16-03) reports the per-seed gaps behind each paired interval. They must be the ones
    the committed runs give, their mean must be the committed point estimate (seed_gaps.py checks this), and the
    document's reading of the generator-to-PaySim transfer must hold: positive on every seed, smallest gap above
    0.3, and the row interval (seeds fixed) covering none of the per-seed gaps."""
    import importlib.util

    results = REPO / "experiments" / "results" / "a16-datasets"
    spec = importlib.util.spec_from_file_location("a16_seed_gaps", REPO / "scripts/sprint/a16-datasets/seed_gaps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.seed_gaps(results / "paysim_vs_generator_runs.csv", results / "paysim_vs_generator.json")
    assert res == json.loads((results / "paysim_seed_gaps.json").read_text())
    t = res["comparisons"]["paysim: within - transfer from synthetic_paysim"]
    lo, hi = t["committed_row_bootstrap_ci95_seeds_fixed"]
    assert t["sign_holds_on_every_seed"] and t["gap_min"] > 0.3
    assert not any(lo <= g <= hi for g in t["gap_per_seed"])


def test_rule_flag_marks_the_kept_rows_whose_amount_equals_the_origin_balance():
    """prepare() keeps the amount of every row but the balances of the kept rows only; the flag must line them up."""
    mod = _isolation_module()
    c = {"keep": np.array([0, 2, 3]), "amount": np.array([5.0, 7.0, 3.0, 2.5]),
         "oldbalanceOrg": np.array([5.0, 3.1, 2.5])}
    np.testing.assert_array_equal(mod.rule_flag(c), [1.0, 0.0, 1.0])


# ------------------------------------------------------------------------------------------------ integration gap
def test_every_registered_dataset_has_a_native_feature_builder():
    missing = sorted(k for k in registry.REGISTRY if k not in features.NATIVE)
    assert not missing, f"no native feature builder for {missing}"
