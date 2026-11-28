"""Tests for sprint study A07 (observability, docs/observability_gap_study.md).

Regression tests for the bugs fixed in this sprint (each fails on the code before the fix):
- monitor: the alert-rate z-test treated the reference's alert rate as exact (no reference sampling variance);
- monitor: windows spanning less than a day were compared with the whole-day hourOfDay profile (always alerted);
- drift.psi: binary and near-constant features always got a PSI of 0.0;
- drift.daily_monitoring: recall read 0.00 on a day without frauds (and precision on a day without alerts);
- monitor/replay: the reference path was bound at import time (AUD-39 remainder).

Tests of the study's own machinery (scripts/sprint/a07-observability): the window statistics reproduce
monitor.check_features, the KS statistic matches scipy, incremental re-scoring equals full scoring, the scenario
transforms change what they claim and nothing else, the max-statistic battery holds its family-wise false-alarm rate,
and the label-delay power calculation matches a simulation. Everything runs on small synthetic worlds.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from fraud_detection import config, drift, monitor, ood, replay
from fraud_detection.features import engineer, matrix, to_matrix

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "sprint" / "a07-observability"


def _module(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(name)


class _ScoreIsColumn:
    """A stand-in model whose fraud probability is the column `s`."""

    def predict_proba(self, X):
        s = X["s"].to_numpy(dtype=float)
        return np.column_stack([1 - s, s])


# ------------------------------------------------------------------------------------------------ fixed bugs
def test_alert_rate_z_counts_the_reference_sampling_error():
    """A 45,000-row window with 120 alerts against a 45,000-row reference with 90: the one-sample z was 3.17 (an
    'alert'); with both samples' variance it is 2.07, which is not evidence of a change at |z| > 3."""
    bundle = {"model": _ScoreIsColumn(), "threshold": 0.5, "columns": ["s"]}
    ref = monitor.build_reference(bundle, pd.DataFrame({"s": np.r_[np.full(90, 0.8), np.full(44_910, 0.001)]}))
    window = pd.DataFrame({"s": np.r_[np.full(120, 0.8), np.full(44_880, 0.001)]})
    out = monitor.check_features(bundle, window, ref)
    assert out["alert_rate_z"] == pytest.approx(2.07, abs=0.01)
    assert out["verdict"] != "alert", out["reasons"]


def test_alert_rate_z_is_standard_normal_under_no_change():
    """Window and reference drawn from the same rate, each 45,000 rows: z must have unit variance."""
    rng = np.random.default_rng(0)
    n = N = 45_000
    kw, kr = rng.binomial(n, 0.002, 20_000), rng.binomial(N, 0.002, 20_000)
    z = np.array([monitor.alert_rate_z(a / n, n, b / N, N) for a, b in zip(kw, kr, strict=True)])
    assert 0.95 < z.std() < 1.05
    assert (np.abs(z) > 3).mean() < 0.006  # 0.27% nominal; the old one-sample form gave about 3.4%
    assert monitor.alert_rate_z(0.003, 100, 0.002) == pytest.approx((0.003 - 0.002) / np.sqrt(0.002 * 0.998 / 100))


def test_sub_day_window_is_not_compared_with_the_whole_day_hour_profile():
    """A window of two hours holds two values of hourOfDay; its PSI against a whole-day reference was > 0.25 on every
    such window (every 1,000-row window of a 300k-row month alerted). Whole-day windows are still checked."""
    rng = np.random.default_rng(3)
    bundle = {"model": _ScoreIsColumn(), "threshold": 0.5, "columns": ["s", "step", "hourOfDay"]}

    def rows(steps):
        return pd.DataFrame({"s": rng.uniform(0, 0.4, len(steps)), "step": steps, "hourOfDay": steps % 24})

    ref = monitor.build_reference(bundle, rows(rng.integers(1, 744, 45_000)))
    assert "hourOfDay" in ref["features"]
    two_hours = monitor.check_features(bundle, rows(rng.integers(100, 102, 2_000)), ref)
    assert two_hours["verdict"] == "ok", two_hours["reasons"]
    assert two_hours["skipped_features"] == ["hourOfDay"] and two_hours["window_span_steps"] == 2
    week = rng.integers(200, 368, 20_000)
    daytime = np.where(rng.random(len(week)) < 0.8, week - week % 24 + rng.integers(8, 20, len(week)), week)
    shifted = monitor.check_features(bundle, rows(daytime), ref)  # a real change of the daily profile
    assert shifted["verdict"] == "alert" and "hourOfDay" in shifted["top_feature_psi"]
    assert monitor.check_features(bundle, rows(week), ref)["verdict"] == "ok"


def test_psi_measures_binary_and_near_constant_features():
    rng = np.random.default_rng(1)
    rare, common = (rng.random(20_000) < 0.1).astype(float), (rng.random(20_000) < 0.9).astype(float)
    assert drift.psi(rare, common) > 1.0  # was 0.0: quantile edges of a 0/1 column collapse
    assert drift.psi(rare, (rng.random(20_000) < 0.1).astype(float)) < 0.01
    mostly_zero = np.where(rng.random(20_000) < 0.95, 0.0, rng.lognormal(3, 1, 20_000))
    shifted = np.where(rng.random(20_000) < 0.60, 0.0, rng.lognormal(3, 1, 20_000))
    assert drift.psi(mostly_zero, shifted) > 0.25
    assert drift.psi(np.zeros(5_000), np.r_[np.zeros(2_500), np.ones(2_500)]) > 1.0  # constant reference
    # continuous features keep their decile bins (the existing behaviour)
    x = rng.normal(size=10_000)
    assert np.array_equal(drift.psi_edges(x)[1:-1], np.unique(np.quantile(x, np.linspace(0, 1, 11)))[1:-1])


def test_daily_monitoring_leaves_recall_undefined_on_a_day_without_frauds():
    test = pd.DataFrame({"step": [1, 2, 3, 25, 26], config.TARGET: [1, 0, 0, 0, 0]})
    d = drift.daily_monitoring(test, np.array([0.9, 0.1, 0.7, 0.1, 0.2]), 0.5)
    assert d.loc[0, "recall"] == 1.0 and d.loc[0, "precision"] == 0.5
    assert np.isnan(d.loc[1, "recall"]) and np.isnan(d.loc[1, "precision"])  # were 0.00 and 0.00


def test_reference_path_follows_the_models_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    assert monitor.reference_path() == tmp_path / "monitor_reference.json"
    (tmp_path / "monitor_reference.json").write_text(json.dumps({"sentinel": 1}))
    assert replay.load_reference({}) == {"sentinel": 1}
    patched = tmp_path / "elsewhere.json"
    monkeypatch.setattr(monitor, "REFERENCE_PATH", patched)  # an explicit assignment still wins (api.py, tests)
    assert monitor.reference_path() == patched


# ------------------------------------------------------------------------------------------------ study machinery
@pytest.fixture(scope="module")
def small():
    """A small trained stack on synthetic data: HGB, isotonic calibrator, review band, OOD detector, 2-member
    ensemble, and a context built exactly like the study's (reference from the validation part)."""
    obs = _module("obs")
    raw = obs.raw_world(3, rows=8_000, fraud_rate=0.03)
    df = obs.finalize(raw)
    tr, va = df[df.rid % 5 != 0], df[df.rid % 5 == 0]
    X_tr, y_tr = to_matrix(engineer(tr.drop(columns=["rid"])))
    cols = list(X_tr.columns)
    model = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X_tr, y_tr)
    bundle = {"name": "hgb", "model": model, "columns": cols, "threshold": 0.5}
    X_va = matrix(bundle, va)
    p_va = model.predict_proba(X_va)[:, 1]
    bundle["calibrator"] = IsotonicRegression(out_of_bounds="clip").fit(p_va, va[config.TARGET].to_numpy())
    bundle["cost_threshold"], bundle["review_band"] = 0.09, [0.01, 0.9]
    ood.attach(bundle, X_tr.reindex(columns=cols, fill_value=0).astype(float), X_va, n_estimators=25)
    rng = np.random.default_rng(0)
    members = []
    for i in range(2):
        idx = rng.integers(0, len(X_tr), len(X_tr))
        members.append(HistGradientBoostingClassifier(max_iter=40, random_state=i).fit(X_tr.iloc[idx], y_tr.iloc[idx]))
    ctx = obs.make_context(bundle, {"members": members, "columns": cols}, va)
    return obs, ctx


def test_window_statistics_reproduce_check_features(small):
    obs, ctx = small
    raw = obs.raw_world(5, rows=6_000, fraud_rate=0.03)
    for factor in (1.0, 50.0):
        r = raw.copy()
        r["amount"] = r["amount"] * factor
        df = obs.finalize(r)
        S = obs.score_world(ctx, df).S
        a, b = 1_000, 4_000
        st = obs.window_stats(ctx, S.iloc[a:b])
        chk = monitor.check_features(ctx.bundle, matrix(ctx.bundle, df.iloc[a:b]), ctx.ref)
        assert st["score_psi"] == pytest.approx(chk["score_psi"], abs=1e-12)
        assert st["alert_z_two_sample"] == pytest.approx(chk["alert_rate_z"], abs=1e-9)
        for c, v in chk["top_feature_psi"].items():
            assert st[f"psi_{c}"] == pytest.approx(v, abs=1e-12)
        assert ["ok", "warn", "alert"][st["shipped_level_two_sample_z"]] == chk["verdict"]
    assert chk["verdict"] == "alert"  # amounts x50 must be seen


def test_ks_statistic_matches_scipy_with_ties():
    obs = _module("obs")
    rng = np.random.default_rng(2)
    for n in (50, 500, 3_000):
        r = np.round(rng.lognormal(0, 1, 4_000), 1)
        w = np.round(rng.lognormal(0.1, 1, n), 1)
        rs = np.sort(r)
        mine = obs.ks_stat(w, rs, np.searchsorted(rs, rs, side="right") / len(rs))
        assert mine == pytest.approx(stats.ks_2samp(w, r).statistic, abs=1e-12)


@pytest.mark.parametrize("name", ["adv_small_amounts", "adv_split", "fraud_volume_x3", "adv_change_day15"])
def test_incremental_rescoring_equals_full_scoring(small, name):
    obs, ctx = small
    raw = obs.raw_world(7, rows=6_000, fraud_rate=0.03)
    base = obs.score_world(ctx, obs.finalize(raw))
    _, fn, _ = obs.SCENARIOS[name]
    df1 = obs.finalize(fn(raw, np.random.default_rng(11)))
    inc, fresh = obs.score_incremental(ctx, df1, base)
    full = obs.score_world(ctx, df1)
    assert 0 < fresh < len(df1)
    pd.testing.assert_frame_equal(inc.S, full.S)


def test_scenarios_change_what_they_claim_and_nothing_else():
    obs = _module("obs")
    raw = obs.raw_world(9, rows=20_000, fraud_rate=0.02)
    rng = np.random.default_rng(0)
    legit, fraud = raw[raw.isFraud == 0], raw[raw.isFraud == 1]
    money = obs.MONEY

    x = obs.sc_inflation(raw, rng)
    assert np.allclose(x[money], (raw[money] * 1.2).round(2)) and x.drop(columns=money).equals(raw.drop(columns=money))

    x = obs.sc_daytime(raw, rng)
    xl = x[x.isFraud == 0]
    assert x[x.isFraud == 1].equals(fraud)
    assert ((xl.step // 24) == (legit.step // 24)).mean() > 0.999
    assert abs((((xl.step % 24) >= 8) & ((xl.step % 24) < 20)).mean() - 0.7) < 0.02

    x = obs.sc_new_merchants(raw, rng)
    changed = (x != raw).any(axis=1)
    assert not changed[raw.isFraud == 1].any() and abs(changed[raw.isFraud == 0].mean() - 0.10) < 0.005
    moved = x[x.nameDest.str.startswith("M9")]
    assert (moved.type == "PAYMENT").all() and (moved.nameDest.str.len() == 10).all()
    assert not raw.nameDest.isin(moved.nameDest).any()

    x = obs.sc_fraud_volume(raw, rng, 3)
    assert x.isFraud.sum() == 3 * raw.isFraud.sum() and x.iloc[: len(raw)].equals(raw)
    new = x.iloc[len(raw):]
    assert new.nameDest.isin(obs.mule_pool(raw)).mean() > 0.6 and new.rid.is_unique and not new.rid.isin(raw.rid).any()

    def same_rows(a, b):
        return a.reset_index(drop=True).equals(b.reset_index(drop=True))

    x = obs.sc_adapt(raw, rng, "small_amounts")
    assert same_rows(x[x.isFraud == 0], legit) and (x.loc[x.isFraud == 1, "amount"] <= 10_000).all()

    x = obs.sc_change_point(raw, rng)
    xf = x[x.isFraud == 1].set_index("rid")
    early = fraud[fraud.step < 360].set_index("rid")
    assert xf.loc[early.index].equals(early)
    assert (xf.loc[fraud[fraud.step >= 360].rid, "amount"] <= 10_000).all()

    x = obs.sc_adapt(raw, rng, "split_transaction")
    assert same_rows(x[x.isFraud == 0], legit) and x.isFraud.sum() >= 2 * len(fraud) and x.rid.is_unique

    x = obs.sc_adapt_with_decoys(raw, rng)
    n_f = len(fraud)
    assert same_rows(x[x.isFraud == 0], legit) and x.isFraud.sum() == n_f + round(0.75 * n_f) and x.rid.is_unique


def _null_table(rng, m, shift=1.0):
    lam = rng.gamma(400, 0.25, m)  # overdispersed counts, as between worlds
    k = rng.poisson(lam * shift)
    return pd.DataFrame({
        "k_alert": k, "k_review": rng.poisson(600, m), "k_block": rng.poisson(12, m), "k_ood": rng.poisson(420, m),
        "k_disagree": rng.poisson(180, m), "mean_score": 0.003 * (k + 30) / 130 * rng.lognormal(0, 0.05, m),
        "cal_mean": rng.lognormal(-6.6, 0.1, m), "score_psi": rng.lognormal(-7, 0.6, m),
        "score_ks": rng.lognormal(-5, 0.3, m), "feat_psi_max_nohour": rng.lognormal(-6, 0.4, m),
        "feat_ks_max_nohour": rng.lognormal(-4.5, 0.2, m), "ks_hourOfDay": rng.lognormal(-4, 0.5, m),
        "cat_chi2": rng.chisquare(7, m)})


def test_battery_holds_its_family_wise_false_alarm_rate():
    analyse = _module("analyse")
    rng = np.random.default_rng(4)
    bat = analyse.Battery(_null_table(rng, 3_000))
    held = bat.alarm(_null_table(rng, 40_000)).mean()
    assert 0.004 < held < 0.018  # alpha = 1%, calibrated on 3,000 windows
    assert bat.alarm(_null_table(rng, 2_000, shift=0.6)).mean() > 0.5  # a 40% drop in alerts is seen


def test_label_delay_power_matches_simulation():
    ld = _module("label_delay")
    rng = np.random.default_rng(5)
    f, D, h0, h1 = 12.6, 6, 0.05, 0.05
    th0 = (1 - ld.R0) * h0 / (ld.R0 + (1 - ld.R0) * h0)

    def simulate(R, h, reps=20_000):
        C = rng.poisson(f * D * R, reps)
        M = rng.poisson(f * D * (1 - R) * h, reps)
        return (stats.binom.sf(M - 1, C + M, th0) <= ld.ALPHA) & (M > 0)

    assert simulate(ld.R1, h1).mean() == pytest.approx(ld.power(D, f, h0, h1), abs=0.015)
    assert simulate(ld.R0, h0).mean() <= ld.ALPHA + 0.003  # exact test: size at most alpha
    assert ld.days_to_detect(7, f, 1.0, 1.0) == 7 + ld.labelled_days_needed(f, 1.0, 1.0)
