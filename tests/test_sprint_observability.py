"""Tests for sprint study A07 (observability, docs/observability_gap_study.md).

Regression tests for the bugs fixed in this sprint (each fails on the code before the fix):
- monitor: the alert-rate z-test treated the reference's alert rate as exact (no reference sampling variance);
- monitor: windows spanning less than a day were compared with the whole-day hourOfDay profile (always alerted);
- drift.psi: binary and near-constant features always got a PSI of 0.0;
- monitor: the reference dropped those same features, so nine model inputs were never checked;
- drift.daily_monitoring: recall read 0.00 on a day without frauds (and precision on a day without alerts);
- drift.write_report: that undefined recall then printed as 'nan' in the daily table (found by independent
  verification);
- monitor/replay: the reference path was bound at import time (AUD-39 remainder).

Tests of the study's own machinery (scripts/sprint/a07-observability): the window statistics reproduce
monitor.check_features, the KS statistic matches scipy, incremental re-scoring equals full scoring, the scenario
transforms change what they claim and nothing else, the max-statistic battery holds its family-wise false-alarm rate,
the label-delay power calculation matches a simulation, the retrain check's stratified test is calibrated, the
coverage check measures the added inputs, and the two checks written for the corrections (power counted by world,
two-sided p-values) compute what they say. Everything runs on small synthetic worlds.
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


def test_monitor_reference_covers_binary_and_near_constant_inputs():
    """The reference dropped every input whose decile edges collapse (the type one-hots, the binary flags, the
    24-hour origin count), so the monitor could not see the transaction-type mix change. A constant input is still
    left out, and the reference survives its JSON file."""
    rng = np.random.default_rng(8)
    n = 20_000
    cols = ["s", "type_TRANSFER", "orig_prior_txns_24h", "constant"]
    bundle = {"model": _ScoreIsColumn(), "threshold": 0.5, "columns": cols}

    def rows(transfer_share):
        return pd.DataFrame({"s": rng.uniform(0, 0.4, n), "type_TRANSFER": (rng.random(n) < transfer_share) * 1.0,
                             "orig_prior_txns_24h": (rng.random(n) < 0.0005) * rng.integers(1, 4, n) * 1.0,
                             "constant": 1.0})

    ref = monitor.build_reference(bundle, rows(0.08))
    assert set(ref["features"]) == {"s", "type_TRANSFER", "orig_prior_txns_24h"}  # were: {"s"}
    ref = json.loads(json.dumps(ref))
    same = monitor.check_features(bundle, rows(0.08), ref)
    assert same["verdict"] == "ok", same["reasons"]
    moved = monitor.check_features(bundle, rows(0.30), ref)  # TRANSFER from 8% to 30% of traffic: two-bin PSI 0.35
    assert moved["verdict"] == "alert" and moved["top_feature_psi"]["type_TRANSFER"] == pytest.approx(0.35, abs=0.03)
    # the continuous feature keeps the decile histogram it had
    assert len(ref["features"]["s"]["hist"]) == 10


def test_daily_monitoring_leaves_recall_undefined_on_a_day_without_frauds():
    test = pd.DataFrame({"step": [1, 2, 3, 25, 26], config.TARGET: [1, 0, 0, 0, 0]})
    d = drift.daily_monitoring(test, np.array([0.9, 0.1, 0.7, 0.1, 0.2]), 0.5)
    assert d.loc[0, "recall"] == 1.0 and d.loc[0, "precision"] == 0.5
    assert np.isnan(d.loc[1, "recall"]) and np.isnan(d.loc[1, "precision"])  # were 0.00 and 0.00


def test_drift_report_prints_undefined_daily_rates_as_a_dash(tmp_path):
    """Once recall is NaN on a day without frauds, the daily table of reports/drift.md printed it as 'nan'. It prints
    an em dash with a one-line legend; defined rates keep two decimals, and a table without gaps gets no legend."""
    test = pd.DataFrame({"step": [1, 2, 3, 25, 26], config.TARGET: [1, 0, 0, 0, 0]})
    daily = drift.daily_monitoring(test, np.array([0.9, 0.1, 0.7, 0.1, 0.2]), 0.5)
    m = dict.fromkeys(("pr_auc", "roc_auc", "precision", "recall", "f1", "threshold"), 0.5)
    path = tmp_path / "drift.md"
    drift.write_report(m, m, pd.Series({"amount": 0.01}), daily, path)
    lines = path.read_text().splitlines()
    day = {line.split(" | ")[0]: line for line in lines if line.startswith(("| 0 |", "| 1 |"))}
    assert day["| 0"].endswith("| 1.00 | 0.50 |")
    assert day["| 1"].endswith("| — | — |"), day["| 1"]  # was '| nan | nan |'
    assert sum(line.startswith("—: undefined") for line in lines) == 1
    drift.write_report(m, m, pd.Series({"amount": 0.01}), daily.iloc[:1], path)
    assert "undefined" not in path.read_text()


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


def test_stratified_conditional_test_counts_the_comparison_sample():
    """The retrain check compares 45,000 validation rows with one fresh world of 290,000 rows per model. Under equal
    rates the stratified conditional z must be standard normal; a Poisson test that takes the fresh rate as exact
    rejects too often (its variance is short by 1 + 45/290)."""
    sw = _module("same_world_check")
    rng = np.random.default_rng(6)
    rates_ = np.array([6e-4, 8e-4, 5.8e-4, 8.4e-4])
    z, naive = [], []
    for _ in range(4_000):
        v, f = rng.poisson(rates_ * 45_000), rng.poisson(rates_ * 290_000)
        z.append(sw.stratified_low([(a, 45_000, b, 290_000) for a, b in zip(v, f, strict=True)])["z"])
        naive.append(stats.poisson.cdf(v.sum(), (f / 290_000 * 45_000).sum()))
    z = np.array(z)
    assert 0.95 < z.std() < 1.05 and abs(z.mean()) < 0.05
    assert 0.04 < (stats.norm.cdf(z) < 0.05).mean() < 0.06
    assert (np.array(naive) < 0.05).mean() > (stats.norm.cdf(z) < 0.05).mean()  # the exact-rate test is optimistic
    low = sw.stratified_low([(60, 45_000, 580, 290_000)])  # 60 where 90 are expected
    assert low["z"] < -3 and low["p_low"] < 0.002


def test_retrain_check_summary_reads_the_counts_it_is_given():
    sw = _module("same_world_check")

    def part(fp, tp, legit=45_000, frauds=60):
        return {"rows": legit + frauds, "legit": legit, "frauds": frauds, "fp": fp, "tp": tp, "fpr": fp / legit}

    models = {1: {"threshold": 0.5, "own_validation": part(20, 57), "own_test": part(30, 54),
                  "fresh_world": part(180, 330, 270_000, 360)},
              2: {"threshold": 0.9, "own_validation": part(25, 58), "own_test": part(20, 56),
                  "fresh_world": part(150, 335, 270_000, 360)}}
    s = sw.batch_summary(models)
    assert (s["validation_fp"], s["test_fp"], s["fresh_fp"]) == (45, 50, 330)
    assert s["validation_fp_expected_at_fresh_rate"] == pytest.approx(55.0)  # (180 + 150) / 270,000 * 45,000
    assert s["validation_to_fresh_ratio"] == pytest.approx(45 / 55)
    assert s["validation_vs_test_exact_p_low"] == pytest.approx(stats.binom.cdf(45, 95, 0.5))
    assert (s["validation_fn"], s["test_fn"]) == (5, 10)
    assert s["tuned_cost_validation_vs_test"] == [(50, 90), (45, 60)]
    assert s["models_with_validation_cost_below_test"] == 2 and s["models_with_validation_fp_below_test"] == 1


def test_coverage_check_measures_the_inputs_the_reference_drops():
    """The dropped inputs are binary or nearly constant. With drift.psi_edges their PSI is measurable: a window with
    the reference's type mix reads about 0, one with a much larger share crosses the 0.25 line."""
    cc = _module("coverage_check")
    rng = np.random.default_rng(7)
    m = 20_000
    Xv = pd.DataFrame({"amount": rng.lognormal(6, 1, m), "type_TRANSFER": (rng.random(m) < 0.08) * 1.0,
                       "orig_prior_txns_24h": (rng.random(m) < 0.0005) * 1.0, "step": rng.integers(1, 744, m)})
    feats = cc.dropped_features(Xv)
    assert feats == ["type_TRANSFER", "orig_prior_txns_24h"]  # amount has deciles; step is expected to shift
    ref = cc.reference(Xv, feats)
    n = 300_000
    same = pd.DataFrame({"type_TRANSFER": (rng.random(n) < 0.08) * 1.0, "orig_prior_txns_24h": np.zeros(n)})
    moved = pd.DataFrame({"type_TRANSFER": (rng.random(n) < 0.30) * 1.0, "orig_prior_txns_24h": np.zeros(n)})
    a = pd.DataFrame(cc.window_rows(same, ref, {"seed": 1, "scenario": "null"}))
    b = pd.DataFrame(cc.window_rows(moved, ref, {"seed": 1, "scenario": "moved"}))
    assert set(a["size"]) == {1_000, 10_000, 45_000}
    assert a.groupby("size").overlaps_day0.sum().to_dict() == {1_000: 4, 10_000: 1, 45_000: 1}  # reported apart
    assert a.loc[a["size"] == 45_000, "type_TRANSFER"].max() < 0.005
    assert b.loc[b["size"] == 45_000, "type_TRANSFER"].min() > 0.25
    assert a["orig_prior_txns_24h"].max() < 0.01


def test_alert_level_check_counts_power_by_world():
    """With worlds as the unit, 6 of 6 worlds alarming in every window is a 95% Clopper-Pearson interval of
    [0.025 ** (1/6), 1] = [0.54, 1], not the degenerate [1, 1] a world bootstrap returns."""
    alc = _module("alert_level_check")
    lo, hi = alc.clopper_pearson(6, 6)
    assert lo == pytest.approx(0.025 ** (1 / 6)) and lo == pytest.approx(0.54, abs=0.005) and hi == 1.0
    d = pd.DataFrame({"seed": [1, 1, 2, 2, 3, 3]})
    out = alc.by_world(np.array([True, True, True, False, False, False]), d)
    assert (out["worlds"], out["worlds_every_window_alarmed"], out["worlds_any_window_alarmed"]) == (3, 1, 2)
    assert out["alarm_share_per_world"] == {"1": 1.0, "2": 0.5, "3": 0.0}
    assert out["any_window_clopper_pearson_95"] == alc.clopper_pearson(2, 3)
    # 0 of 18 null worlds with a false alarm in the daily check: upper bound 1 - 0.025 ** (1/18) = 0.185
    tr = alc.trailing_by_world({"10000": {"null": {"worlds": 18, "worlds_alarmed": 0, "median_first_alarm_day": None},
                                          "adv_change_day15": {"worlds": 6, "worlds_alarmed": 6}}})
    assert tr["10000"]["null"]["worlds_alarmed"] == 0
    assert tr["10000"]["null"]["clopper_pearson_95"] == pytest.approx([0.0, 1 - 0.025 ** (1 / 18)])
    assert tr["10000"]["adv_change_day15"]["clopper_pearson_95"][0] == pytest.approx(0.025 ** (1 / 6))
    lv = alc.levels(pd.DataFrame({"seed": [1, 1, 2], "shipped_level": [0, 1, 2],
                                  "shipped_level_after_fixes": [0, 0, 1]}))
    # levels: 0 ok, 1 warn, 2 alert; a warn counts as an alarm only in the warn-or-alert rate
    assert (lv["shipped_warn_or_alert"]["hits"], lv["shipped_alert"]["hits"]) == (2, 1)
    assert (lv["after_fixes_warn_or_alert"]["hits"], lv["after_fixes_alert"]["hits"]) == (1, 0)


def test_sidedness_check_gives_both_tails():
    sc = _module("sidedness_check")
    r = sc.conditional_binomial(39, 70, 0.5)
    assert r["p_one_sided_low"] == pytest.approx(stats.binom.cdf(39, 109, 0.5))
    assert r["p_two_sided"] == pytest.approx(2 * r["p_one_sided_low"])  # the binomial is symmetric at 0.5
    q = sc.poisson_low(36, 49.4)
    assert q["p_one_sided_low"] == pytest.approx(stats.poisson.cdf(36, 49.4))
    assert q["p_two_sided_doubled_smaller_tail"] == pytest.approx(2 * q["p_one_sided_low"])
