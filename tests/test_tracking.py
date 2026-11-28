import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, tracking


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    return tmp_path / "experiments" / "registry"


def test_record_stamps_provenance_and_is_valid_json(registry, tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("a,b\n1,2\n")
    with tracking.Timer() as t:
        pass
    path = tracking.record(
        "seed_stability", study="unit", dataset="synthetic_paysim", data_paths=[data], split="random", seeds=[0, 1],
        config={"rows": np.int64(10)}, model="hgb", metrics={"pr_auc": np.float32(0.5), "bad": float("nan")},
        ci={"pr_auc": [0.4, 0.6]}, runtime_s=t.seconds,
    )
    assert path.parent == registry / "unit"
    rec = json.loads(path.read_text())  # NaN would make this invalid JSON; it must have become null
    assert rec["metrics"] == {"pr_auc": pytest.approx(0.5), "bad": None}
    assert rec["config"] == {"rows": 10}
    assert rec["dataset_fingerprint"] == tracking.file_fingerprint([data])
    assert rec["experiment_id"].startswith("unit.seed_stability.")
    assert set(rec) <= set(tracking.FIELDS)
    assert {"commit", "branch", "dirty"} <= set(rec["git"])
    assert rec["environment"]["sklearn"]


def test_record_never_overwrites(registry, monkeypatch):
    tracking.record("x", study="unit", dataset="d", metrics={"m": 1}, dataset_fingerprint="f")
    # force the same id: same second, same content
    fixed = tracking.datetime(2026, 1, 1, tzinfo=tracking.UTC)

    class Frozen(tracking.datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(tracking, "datetime", Frozen)
    tracking.record("y", study="unit", dataset="d", metrics={"m": 1}, dataset_fingerprint="f")
    with pytest.raises(FileExistsError):
        tracking.record("y", study="unit", dataset="d", metrics={"m": 1}, dataset_fingerprint="f")


def test_fingerprints_change_with_content(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("1")
    before = tracking.file_fingerprint([a])
    a.write_text("2")
    assert tracking.file_fingerprint([a]) != before
    with pytest.raises(FileNotFoundError):
        tracking.file_fingerprint([tmp_path / "missing"])
    df = pd.DataFrame({"x": [1, 2]})
    assert tracking.frame_fingerprint(df) != tracking.frame_fingerprint(df.iloc[::-1])


def test_validate_load_compare(registry):
    tracking.record("a", study="unit", dataset="d", metrics={"m": 0.1}, ci={"m": [0.0, 0.2]}, dataset_fingerprint="f",
                    model="lr")
    tracking.record("b", study="unit", dataset="d", metrics={"m": 0.3}, dataset_fingerprint="f", model="hgb")
    recs = tracking.load("unit")
    assert len(recs) == 2
    assert all("no git commit" in tracking.validate(r) for r in recs)  # the tmp workspace is not a git repo
    assert tracking.git_state(Path(__file__).parent)["commit"]  # the repository itself is
    cmp = tracking.compare(recs, "m").sort_values("m")
    assert cmp["m"].tolist() == [0.1, 0.3]
    assert cmp["ci_low"].tolist()[0] == 0.0
    assert "metric.m" in tracking.table(recs).columns
    assert tracking.validate({"study": "s"})  # incomplete records are reported
    with pytest.raises(ValueError):
        tracking.record("has space", study="unit", dataset="d", metrics={"m": 1})
    with pytest.raises(ValueError):
        tracking.record("ok", study="unit", dataset="d", metrics={})
