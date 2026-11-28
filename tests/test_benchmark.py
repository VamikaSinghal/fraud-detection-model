"""The multi-dataset benchmark: registry, canonical schema, the compatibility guard, the Handbook simulator,
leakage-safe windows, splits and their freezing, metrics, loaders (offline, on fake files), and an end-to-end run."""

import json
import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest

import fraud_detection
from fraud_detection.benchmark import features, handbook, loaders, metrics, registry, report, runner, schema, splits

NATURES = {"synthetic", "synthetic-from-real", "real-anonymized", "real"}
# the repository root from the package location: other tests temporarily point config.ROOT at a scratch workspace
REPO = pathlib.Path(fraud_detection.__file__).resolve().parents[2]


def _canonical(n=400, entities=True, amount=True, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"row_id": np.arange(n), "event_time": np.sort(rng.uniform(0, 30 * 86400, n)),
                       "label": (rng.random(n) < 0.1).astype(int),
                       "amount": rng.lognormal(3, 1, n) if amount else np.nan,
                       "src_id": [f"c{i % 40}" for i in range(n)] if entities else "",
                       "dst_id": [f"t{i % 25}" for i in range(n)] if entities else ""})
    df.loc[0, "label"] = 1
    return df


# ------------------------------------------------------------------------------------------------ registry and schema
def test_registry_metadata_is_complete_and_honest():
    for key, s in registry.REGISTRY.items():
        assert s.key == key and s.nature in NATURES
        assert s.provenance and s.license and s.source_url and s.citation and s.limitations
        assert s.access in {"generated", "open-download", "credentials", "competition-rules"}
        if s.access == "open-download":
            assert s.download_url.startswith("https://") and s.files
    assert registry.get("ulb_creditcard").nature == "real-anonymized"  # real, but not interpretable
    assert registry.get("paysim").nature == "synthetic"  # on Kaggle, still a simulator
    with pytest.raises(KeyError):
        registry.get("nope")


def test_canonical_validation_catches_problems():
    good = _canonical()
    assert schema.validate_canonical(good)["ok"]
    for mutate, msg in ((lambda d: d.drop(columns="event_time"), "missing"),
                        (lambda d: d.assign(label=2), "label"),
                        (lambda d: d.assign(extra=1), "unexpected"),
                        (lambda d: d.assign(amount=-1.0), "negative"),
                        (lambda d: d.assign(label=0), "no fraud")):
        r = schema.validate_canonical(mutate(good.copy()))
        assert not r["ok"] and any(msg in e for e in r["errors"])
    assert any("no entity" in w for w in schema.validate_canonical(_canonical(entities=False))["warnings"])


def test_content_fingerprint_tracks_content():
    a = _canonical()
    assert schema.content_fingerprint(a) == schema.content_fingerprint(a.copy())
    b = a.copy(); b.loc[5, "amount"] += 0.01
    assert schema.content_fingerprint(a) != schema.content_fingerprint(b)


def test_guard_refuses_incompatible_feature_schemas():
    s1 = schema.FeatureSchema("native:a", ("x", "y"), "native", ("a",))
    s2 = schema.FeatureSchema("native:b", ("x", "z"), "native", ("b",))
    assert schema.check_compatible(s1, s1)["compatible"]
    with pytest.raises(schema.IncompatibleFeatureSchema):
        schema.check_compatible(s1, s2)
    rec = schema.check_compatible(s1, s2, justification="unit test")
    assert rec["compatible"] is False and rec["justification"] == "unit test"
    with pytest.raises(schema.IncompatibleFeatureSchema):
        schema.align(pd.DataFrame({"x": [1.0]}), s1)  # refuses to fill a missing column


# ---------------------------------------------------------------------------------------- generator and features
def test_handbook_simulator_follows_its_documented_rules():
    df = handbook.generate(n_customers=200, n_terminals=400, n_days=40, seed=3)
    assert (df.loc[df.amount > 220, "fraud"] == 1).all()  # scenario 1, or a later scenario that is also fraud
    assert set(df.scenario.unique()) <= {0, 1, 2, 3}
    assert (df.loc[df.scenario > 0, "fraud"] == 1).all() and (df.loc[df.scenario == 0, "fraud"] == 0).all()
    assert df.seconds.between(1, 86399).all() and df.time.is_monotonic_increasing
    assert df.equals(handbook.generate(n_customers=200, n_terminals=400, n_days=40, seed=3))  # deterministic


def test_entity_window_uses_only_strictly_earlier_rows_and_respects_delay():
    e = pd.Series(["a", "a", "a", "b", "a"]); t = np.array([0, 10, 10, 10, 100.0])
    assert features.entity_window(e, t, 50).tolist() == [0, 1, 1, 0, 0]
    assert features.entity_window(e, t, 200, np.array([1, 2, 3, 4, 5.0])).tolist() == [0, 1, 1, 0, 6]
    assert features.entity_window(e, t, 200, delay=95).tolist() == [0, 0, 0, 0, 1]  # only t < 5 counts at t=100


def test_common_features_are_nan_where_a_dataset_lacks_the_field():
    spec = registry.get("baf_base")  # no amount, no entities, no time of day
    X = features.common(_canonical(entities=False, amount=False), spec, None)
    assert features.available_common(X) == ()
    X2 = features.common(_canonical(), registry.get("handbook_sim"), np.arange(1, 100.0))
    assert set(features.available_common(X2)) == set(features.COMMON_V1)
    s = features.common_schema(["hour_sin", "amount_pct"], ("a", "b"))
    assert s.columns == ("amount_pct", "hour_sin") and s.name.startswith("common:v1[")


# ------------------------------------------------------------------------------------------------ splits
def test_temporal_split_orders_time_and_is_disjoint():
    df = _canonical(2000)
    parts = splits.make_split(df, splits.SplitSpec("t", "temporal", gap=86400))
    splits.assert_disjoint(parts)
    t = df.event_time.to_numpy()
    for a, b in (("train", "val"), ("val", "cal"), ("cal", "test")):
        assert t[parts[a]].max() < t[parts[b]].min()
    assert t[parts["test"]].min() - t[parts["cal"]].max() >= 86400  # the label-delay gap


def test_grouped_split_keeps_test_entities_out_of_training():
    df = _canonical(3000)
    parts = splits.make_split(df, splits.SplitSpec("g", "temporal_grouped", group="src_id"))
    tr, te = set(df.src_id.to_numpy()[parts["train"]]), set(df.src_id.to_numpy()[parts["test"]])
    assert parts["test"].size and not tr & te
    with pytest.raises(ValueError):
        splits.make_split(_canonical(entities=False), splits.SplitSpec("g", "temporal_grouped", group="src_id"))


def test_frozen_test_set_cannot_change_silently(tmp_path):
    df = _canonical(1000)
    spec = splits.SplitSpec("t", "temporal")
    desc = splits.describe(df, splits.make_split(df, spec))
    path = tmp_path / "frozen.json"
    assert splits.check_frozen("x", "fp1", spec, desc, path=path)["status"] == "frozen now"
    assert splits.check_frozen("x", "fp1", spec, desc, path=path)["status"] == "matches frozen"
    other = splits.describe(df, splits.make_split(df, splits.SplitSpec("t", "temporal", fractions=(0.5, .1, .1, .3))))
    with pytest.raises(splits.FrozenSplitMismatch):
        splits.check_frozen("x", "fp1", spec, other, path=path)
    with pytest.raises(splits.FrozenSplitMismatch):
        splits.check_frozen("x", "fp2", spec, desc, path=path)  # same rows, different data
    assert splits.check_frozen("x", "fp2", spec, desc, refreeze=True, path=path)["status"] == "frozen now"


# ------------------------------------------------------------------------------------------------ metrics
def test_metrics_by_hand():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1]); p = np.array([.9, .8, .7, .1, .2, .05, .3, .1, .2, .4])
    r = metrics.evaluate(y, p, p, 0.5, 10, 1)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["fp_per_1000"] == 100 and r["cost"] == 11
    assert r["recall_at_precision_0.8"] == pytest.approx(2 / 3) and r["precision_at_recall_0.9"] == pytest.approx(0.75)
    const = np.full(10, 0.3)
    assert metrics.ece(y, const) == pytest.approx(0.0)  # the degeneracy the audit flagged (AUD-10) ...
    assert metrics.evaluate(y, const, const, 0.5, 10, 1)["brier_cal"] > r["brier_cal"]  # ... Brier is not fooled
    perfect = metrics.selective(y, y.astype(float), 0.5)
    assert perfect["aurc"] == 0.0


# ------------------------------------------------------------------------------------------------ loaders (offline)
def test_open_download_loader_reads_the_file_and_enforces_the_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "DATA_DIR", tmp_path)
    monkeypatch.setattr(loaders, "LOCK_PATH", tmp_path / "lock.json")
    d = tmp_path / "ulb_creditcard"; d.mkdir()
    n = 300
    fake = pd.DataFrame({"Time": np.arange(n, dtype=float), "Amount": np.linspace(1, 50, n),
                         **{f"V{i}": np.zeros(n) for i in range(1, 29)},
                         "Class": pd.Categorical((np.arange(n) % 30 == 0).astype(int).astype(str))})
    fake.to_parquet(d / "dataset_1597.pq")
    df = loaders.load("ulb_creditcard")
    assert schema.validate_canonical(df)["ok"] and df.label.sum() == 10 and (df.src_id == "").all()
    lock = json.loads((tmp_path / "lock.json").read_text())
    assert lock["ulb_creditcard"]["sha256"] == loaders.sha256(d / "dataset_1597.pq")
    fake.assign(Amount=fake.Amount + 1).to_parquet(d / "dataset_1597.pq")
    with pytest.raises(loaders.ChecksumMismatch):
        loaders.load("ulb_creditcard")


def test_unavailable_datasets_are_refused_not_faked():
    for key in ("paysim", "ieee_cis"):
        if not registry.get(key).available():
            with pytest.raises(loaders.DatasetUnavailable):
                loaders.load(key)


# ------------------------------------------------------------------------------------------------ end to end
@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bench")
    text = (REPO / "benchmarks" / "configs" / "smoke.toml").read_text()
    text = text.replace('results_dir = "benchmarks/results/smoke"', f'results_dir = "{tmp / "results"}"')
    text = text.replace('frozen_path = "benchmarks/frozen_splits_smoke.json"', f'frozen_path = "{tmp / "frozen.json"}"')
    cfg = tmp / "smoke.toml"; cfg.write_text(text)
    out = runner.run(cfg, log=lambda m: None)
    return tmp, cfg, out


def test_smoke_run_writes_results_and_a_complete_manifest(smoke_run):
    _, _, out = smoke_run
    m = json.loads((out / "manifest.json").read_text())
    for k in ("config_text", "code", "environment", "seeds", "training", "evaluation", "datasets", "feature_schemas",
              "splits"):
        assert k in m
    assert m["code"]["commit"] and m["datasets"]["synthetic_paysim"]["content_fingerprint"]
    if not registry.get("paysim").available():
        assert m["datasets"]["paysim"]["status"].startswith("unavailable")
    assert {"spec", "describe", "frozen"} <= set(m["splits"]["handbook_sim/temporal_grouped"])
    w = pd.read_json(out / "within.json")
    assert set(w.nature.dropna()) == {"synthetic"} and "paysim" not in set(w.dataset)
    assert {"pr_auc", "brier_cal", "ece_adaptive_cal", "aurc", "fp_per_1000", "recall_at_precision_0.8"} <= set(w)
    t = pd.read_json(out / "transfer.json")
    assert {"1-2 within", "3 transfer, target-adapted", "5 transfer, zero-shot", "4 pooled A+B",
            "6 source + fine-tune", "6 target-only small"} <= set(t.experiment)
    assert (t[t.target == "paysim"].experiment == "not run").all()


def test_smoke_run_is_reproducible(smoke_run):
    tmp, cfg, out = smoke_run
    first = pd.read_json(out / "within.json").drop(columns=["seconds"])
    shutil.rmtree(out)
    second = pd.read_json(runner.run(cfg, log=lambda m: None) / "within.json").drop(columns=["seconds"])
    pd.testing.assert_frame_equal(first, second)  # same config and frozen splits -> same numbers


def test_transfer_without_shared_features_is_refused():
    def prep(key, df):
        spec = registry.get(key)
        parts = splits.make_split(df, splits.SplitSpec("temporal", "temporal"))
        return {"spec": spec, "df": df, "splits": {"temporal": {"parts": parts,
                                                                "common": features.common(df, spec, None)}}}
    rows = runner.run_transfer(prep("handbook_sim", _canonical()), prep("baf_base", _canonical(entities=False,
                                                                                                amount=False)),
                               {"seeds": [0], "cost": {"fn": 10, "fp": 1}, "model": {}, "transfer": {}}, lambda m: None)
    assert rows[0]["experiment"] == "not run" and rows[0]["reason"] == "no shared feature"
    assert "without a documented justification" in rows[0]["guard"]


def test_reports_render_and_label_the_data(smoke_run, tmp_path):
    _, _, out = smoke_run
    a = report.datasets_report(out, tmp_path / "a.md").read_text()
    b = report.transfer_report(out, tmp_path / "b.md").read_text()
    assert "SYNTHETIC data" in a and "Do the trust conclusions survive?" in a and "temporal shift" in a
    assert "Which features transfer" in b and "Why each comparison is valid" in b


def test_a_feature_on_a_handful_of_rows_is_not_available():
    X = pd.DataFrame({c: np.nan for c in features.COMMON_V1}, index=range(1000))
    X["amount_pct"] = 0.5
    X.loc[:4, "amount_rel_src"] = 1.0  # 0.5% coverage: below the 1% rule
    assert features.available_common(X) == ("amount_pct",)


def test_verdicts_are_three_valued_from_intervals():
    assert report._three([-0.3, -0.1], "negative") == "holds"
    assert report._three([0.1, 0.3], "negative") == "contradicted"
    assert report._three([-0.1, 0.1], "negative") == "inconclusive"
    assert report._three(None, "negative") == "inconclusive"
    assert report._unpaired([0.8, 0.9], [0.5, 0.7]) == "holds"
    assert report._unpaired([0.5, 0.7], [0.8, 0.9]) == "contradicted"
    assert report._unpaired([0.6, 0.85], [0.5, 0.7]) == "inconclusive"


def test_paired_intervals_detect_a_planted_calibration_gain():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    p_raw = np.clip(np.where(y == 1, 0.9, 0.6) + rng.normal(0, 0.05, 4000), 0, 1)  # good ranking, badly calibrated
    p_cal = np.where(y == 1, 0.5, 0.03)
    ci = runner.paired_cis(y, p_raw, p_cal, 0.75, np.arange(4000.0), {"fn": 10, "fp": 1}, 50)
    assert ci["brier_delta_ci95"][1] < 0  # calibration clearly lowers Brier
    assert report._three(ci["brier_delta_ci95"], "negative") == "holds"
