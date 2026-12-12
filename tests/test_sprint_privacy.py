"""Sprint A08 (privacy audit, docs/privacy_deep_audit.md): regression tests for the fixes in privacy.py, tests of the
membership-inference library the study runs on (scripts/sprint/a08-privacy/mi_lib.py), and strict expected-failure
tests for the bootstrap ensemble's early stopping (uncertainty.py) and for what the API request log keeps (api.py
belongs to the security audit)."""

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils import compute_sample_weight

from fraud_detection import api, privacy

ROOT = Path(__file__).resolve().parents[1]


def open_issue(reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"SPRINT-a08-privacy: {reason}")


@pytest.fixture(scope="module")
def lib():
    path = ROOT / "scripts/sprint/a08-privacy/mi_lib.py"
    spec = importlib.util.spec_from_file_location("a08_mi_lib", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a08_mi_lib"] = mod
    spec.loader.exec_module(mod)
    return mod


class ScoreIsFeature:
    """A 'model' whose fraud probability is the column `p`: lets a test choose every loss."""

    def predict_proba(self, X):
        p = X["p"].to_numpy()
        return np.column_stack([1 - p, p])


def _frauds(p_in, p_out):
    return (pd.DataFrame({"p": p_in}), np.ones(len(p_in), int), pd.DataFrame({"p": p_out}), np.ones(len(p_out), int))


# --------------------------------------------------------------------------------------- privacy.py: fixed defects
def test_attack_uses_every_member_instead_of_a_random_subsample():
    """The attack drew as many members as there were non-members (58 of 273 training frauds on the shipped split),
    so the published AUC changed with the draw: sd 0.024 to 0.031 over 1,000 draws, range 0.46 to 0.63 for the
    served booster (experiments/results/a08-privacy/shipped_audit.json, `subsample`)."""
    rng = np.random.default_rng(0)
    X_in, y_in, X_out, y_out = _frauds(rng.uniform(0.05, 0.95, 300), rng.uniform(0.05, 0.95, 30))
    a = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out, seed=1, n_boot=0)
    b = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out, seed=2, n_boot=0)
    assert a["n_in_fraud"] == 300 and a["n_out_fraud"] == 30
    assert a["auc_fraud"] == b["auc_fraud"]  # nothing is drawn, so the seed cannot matter
    assert a["auc_fraud"] == pytest.approx(roc_auc_score(np.r_[np.ones(300), np.zeros(30)],
                                                         np.r_[X_in["p"], X_out["p"]]), abs=1e-12)


def test_attack_still_caps_very_large_sides():
    rng = np.random.default_rng(1)
    X_in, y_in, X_out, y_out = _frauds(rng.uniform(0.05, 0.95, 400), rng.uniform(0.05, 0.95, 400))
    r = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out, n_max=100, n_boot=0)
    assert r["n_in_fraud"] == 100 and r["n_out_fraud"] == 100 and r["n_fraud"] == 100


def test_auc_and_advantage_match_the_roc_curve_with_ties():
    rng = np.random.default_rng(2)
    a, b = np.round(rng.normal(0.3, 1, 80), 1), np.round(rng.normal(0, 1, 50), 1)
    member = np.r_[np.ones(80), np.zeros(50)]
    fpr, tpr, _ = roc_curve(member, np.r_[a, b])
    assert privacy._auc(a, b) == pytest.approx(roc_auc_score(member, np.r_[a, b]), abs=1e-12)
    assert privacy._advantage(a, b) == pytest.approx(np.max(tpr - fpr), abs=1e-12)


def test_no_leak_gets_an_interval_around_one_half_and_an_advantage_at_chance_level():
    """max(TPR - FPR) is picked on the rows it is reported on. With 58 against 58 it averages 0.11 and reaches 0.22
    one time in twenty when nothing leaks, so the published 0.155 (booster) and 0.121 (logistic regression) were
    never evidence of anything; the report now prints the chance level beside the advantage."""
    rng = np.random.default_rng(3)
    X_in, y_in, X_out, y_out = _frauds(rng.uniform(0.05, 0.95, 58), rng.uniform(0.05, 0.95, 58))
    r = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out)
    assert r["auc_lo_fraud"] < 0.5 < r["auc_hi_fraud"]
    assert 0.05 < r["advantage_fraud"] <= r["advantage_null95_fraud"] + 0.05
    assert r["advantage_null95_fraud"] > 0.15


def test_memorised_members_get_an_interval_above_one_half():
    rng = np.random.default_rng(4)
    X_in, y_in, X_out, y_out = _frauds(rng.uniform(0.9, 0.999, 120), rng.uniform(0.05, 0.95, 58))
    r = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out)
    assert r["auc_lo_fraud"] > 0.5 and r["advantage_fraud"] > r["advantage_null95_fraud"]
    assert r["auc_lo_fraud"] <= r["auc_fraud"] <= r["auc_hi_fraud"]


def test_asking_for_intervals_does_not_change_the_point_estimates():
    rng = np.random.default_rng(5)
    X_in, y_in, X_out, y_out = _frauds(rng.uniform(0.05, 0.95, 700), rng.uniform(0.05, 0.95, 600))
    with_ci = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out, n_max=200)
    without = privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out, n_max=200, n_boot=0)
    # every row here is a fraud, so the legitimate class is skipped and its entries are NaN on both sides
    assert all(with_ci[k] == v or (np.isnan(with_ci[k]) and np.isnan(v)) for k, v in without.items())
    assert with_ci["auc_fraud"] == without["auc_fraud"] and with_ci["n_in_fraud"] == 200


def _model_row(name, auc, lo, hi):
    return {"model": name, "auc_all": 0.5, "auc_fraud": auc, "auc_lo_fraud": lo, "auc_hi_fraud": hi,
            "n_in_fraud": 273, "n_out_fraud": 58, "auc_legit": 0.5, "advantage_fraud": 0.15,
            "advantage_null95_fraud": 0.22, "train_loss": 0.01, "test_loss": 0.01}


def test_report_does_not_rank_models_whose_intervals_include_one_half(tmp_path):
    """The report said "`logistic_regression` leaks least" on AUC 0.482 against 0.538, two numbers whose intervals
    both include 0.5 (finding AUD-21 asked for intervals)."""
    models = pd.DataFrame([_model_row("forest", 0.75, 0.68, 0.82), _model_row("booster", 0.54, 0.45, 0.63),
                           _model_row("linear", 0.48, 0.39, 0.56)])
    privacy.write_report(models, pd.DataFrame(), tmp_path / "privacy.md")
    text = (tmp_path / "privacy.md").read_text()
    assert "leaks least" not in text
    assert "`forest` leaks most" in text and "0.680 to 0.820" in text
    assert "For `booster`, `linear` the interval includes 0.5" in text
    assert "273 / 58" in text and "0.220" in text  # frauds in / out and the advantage's chance level are shown


def test_report_names_no_leak_when_every_interval_includes_one_half(tmp_path):
    models = pd.DataFrame([_model_row("booster", 0.54, 0.45, 0.63), _model_row("linear", 0.48, 0.39, 0.56)])
    privacy.write_report(models, pd.DataFrame(), tmp_path / "privacy.md")
    text = (tmp_path / "privacy.md").read_text()
    assert "leaks most" not in text and "not evidence of no leak" in text


def test_report_keeps_an_interval_wholly_below_one_half_apart_from_one_that_includes_it(tmp_path):
    """Independent verification of the sprint fix: `unclear = auc_lo_fraud <= 0.5` put a model whose whole interval
    lies below 0.5 (training frauds have the HIGHER loss) under "the interval includes 0.5", which is false for it."""
    models = pd.DataFrame([_model_row("forest", 0.75, 0.68, 0.82), _model_row("booster", 0.54, 0.45, 0.63),
                           _model_row("reversed", 0.40, 0.32, 0.47)])
    privacy.write_report(models, pd.DataFrame(), tmp_path / "privacy.md")
    text = (tmp_path / "privacy.md").read_text()
    assert "For `booster` the interval includes 0.5" in text
    includes = next(line for line in text.splitlines() if "the interval includes 0.5" in line)
    assert "reversed" not in includes
    below = next(line for line in text.splitlines() if "the whole interval lies below 0.5" in line)
    assert "`reversed` (0.400, 0.320 to 0.470)" in below and "not evidence of no leak" in below
    assert "booster" not in below and "`forest` leaks most" in text


def test_report_survives_a_class_too_small_to_attack(tmp_path):
    """attack() skips a class with fewer than five rows on either side and leaves its counts and interval out."""
    rng = np.random.default_rng(11)
    X_in = pd.DataFrame({"p": rng.uniform(0.05, 0.95, 60)})
    X_out = pd.DataFrame({"p": rng.uniform(0.05, 0.95, 60)})
    y_in, y_out = np.r_[np.ones(3), np.zeros(57)].astype(int), np.r_[np.ones(20), np.zeros(40)].astype(int)
    small = {"model": "tiny", **privacy.attack(ScoreIsFeature(), X_in, y_in, X_out, y_out)}
    assert np.isnan(small["auc_fraud"]) and "n_in_fraud" not in small and small["n_in_legit"] == 57
    models = pd.DataFrame([_model_row("forest", 0.75, 0.68, 0.82), small])
    privacy.write_report(models, pd.DataFrame(), tmp_path / "privacy.md")
    text = (tmp_path / "privacy.md").read_text()
    assert "| tiny |" in text and "n/a / n/a" in text
    assert "For `tiny` there were fewer than five frauds" in text and "For `tiny` the interval" not in text
    assert "the whole interval lies below 0.5" not in text  # a missing interval is not an interval below 0.5


def test_leaf_sweep_carries_the_interval_of_each_attack_auc():
    rng = np.random.default_rng(6)
    n = 1500
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(0, 1.0, n) > 1.3).astype(int))
    tr, va, te = slice(0, 900), slice(900, 1200), slice(1200, n)
    sweep = privacy.leaf_sweep(X[tr], y[tr], X[va], y[va], X[te], y[te], leaves=(1, 50))
    assert (sweep.attack_auc_fraud_lo <= sweep.attack_auc_fraud).all()
    assert (sweep.attack_auc_fraud <= sweep.attack_auc_fraud_hi).all()


# ------------------------------------------------------------------------------------------ the study's library
def test_tpr_at_fpr_is_conservative_with_ties_and_small_samples(lib):
    non = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    member = np.array([4.0, 4.5, 5.0, 1.0])
    # 10% of 10 non-members = one false positive allowed, but the top value is tied twice: flagging it costs 20%
    assert lib.tpr_at_fpr(member, non, 0.10) == 0.5
    assert lib.rates(member, non, lib.threshold_at_fpr(non, 0.10))[1] <= 0.10
    # fewer than 1 / alpha non-members: no false positive at all is allowed
    assert lib.threshold_at_fpr(non, 0.001) == 4.0 and lib.tpr_at_fpr(member, non, 0.001) == 0.5
    # two false positives allowed: the tied pair at 4.0 may be flagged, and with it the member at 4.0
    assert lib.tpr_at_fpr(member, non, 0.20) == 0.75 and lib.tpr_at_fpr(member, non, 0.25) == 0.75
    assert lib.rates(member, non, lib.threshold_at_fpr(non, 0.20)) == (0.75, 0.20)
    assert lib.tpr_at_fpr(member, non, 0.40) == 0.75
    for alpha in (0.001, 0.01, 0.05, 0.10, 0.20, 0.25, 0.40):  # the realized rate never exceeds the target
        assert lib.rates(member, non, lib.threshold_at_fpr(non, alpha))[1] <= alpha


def test_auc_counts_ties_as_half(lib):
    assert lib.auc(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == 0.75
    assert np.isnan(lib.auc(np.array([]), np.array([1.0])))


def test_lira_finds_members_a_global_threshold_cannot(lib):
    """Each example has its own difficulty; training on it lifts phi by one unit. A single threshold sees mostly
    the difficulty; the per-example statistic removes it."""
    rng = np.random.default_rng(7)
    n, k = 4000, 16
    difficulty = rng.normal(0, 4, n)
    member = rng.random(n) < 0.5
    own = difficulty + member * 1.0 + rng.normal(0, 0.25, n)
    out = difficulty[None, :] + rng.normal(0, 0.25, (k, n))
    assert lib.auc(own[member], own[~member]) < 0.6
    z = lib.lira_offline(own, out)
    assert lib.auc(z[member], z[~member]) > 0.97
    assert lib.tpr_at_fpr(z[member], z[~member], 0.01) > 0.5
    ins = difficulty[None, :] + 1.0 + rng.normal(0, 0.25, (k, n))
    online = lib.lira_online(own, ins, out)
    assert lib.auc(online[member], online[~member]) > 0.97
    # unused shadow models are NaN and are ignored
    out[0, : n // 2] = np.nan
    assert np.isfinite(lib.lira_offline(own, out)).all()


def test_early_stopping_holdout_is_reconstructed_exactly(lib):
    """The rows HistGradientBoosting holds out for early stopping are in the 'training set' but in no tree: a refit
    on the remaining rows alone reproduces the model, a refit without some other tenth does not."""
    rng = np.random.default_rng(8)
    n = 3000
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 1, n) > 1.5).astype(int)
    m = HistGradientBoostingClassifier(max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                                       class_weight="balanced", random_state=3).fit(X, y)
    held = lib.es_holdout_mask(m, y)
    assert held.sum() == 300 and abs(y[held].mean() - y.mean()) < 0.01  # a stratified tenth
    w = compute_sample_weight("balanced", y)
    plain = dict(max_iter=m.n_iter_, early_stopping=False, random_state=3)
    same = HistGradientBoostingClassifier(**plain).fit(X[~held], y[~held], sample_weight=w[~held])
    assert np.allclose(same.predict_proba(X)[:, 1], m.predict_proba(X)[:, 1], atol=1e-12)
    other = np.zeros(n, bool)
    other[rng.choice(n, 300, replace=False)] = True
    diff = HistGradientBoostingClassifier(**plain).fit(X[~other], y[~other], sample_weight=w[~other])
    assert np.abs(diff.predict_proba(X)[:, 1] - m.predict_proba(X)[:, 1]).max() > 1e-3
    assert lib.es_holdout_mask(HistGradientBoostingClassifier(early_stopping=False, max_iter=5).fit(X, y), y) is None


def test_phi_is_the_logit_of_the_true_class_and_orders_like_the_loss(lib):
    rng = np.random.default_rng(9)
    X = pd.DataFrame({"p": rng.uniform(0.01, 0.99, 200)})
    y = rng.integers(0, 2, 200)
    f = lib.phi(ScoreIsFeature(), X, y)
    loss = privacy.per_example_loss(ScoreIsFeature(), X, y)
    assert np.allclose(lib.loss_from_phi(f), loss, atol=1e-9)
    assert np.allclose(lib.prob_from_phi(f, y), X["p"], atol=1e-9)


def test_cluster_bootstrap_interval_reflects_between_cluster_spread(lib):
    rng = np.random.default_rng(10)
    cluster = np.repeat(np.arange(12), 200)
    member = np.tile(np.r_[np.ones(100, bool), np.zeros(100, bool)], 12)
    shift = np.repeat(rng.normal(0.5, 0.6, 12), 200)  # the leak differs from cluster to cluster
    score = rng.normal(0, 1, len(cluster)) + member * shift
    two_stage = lib.cluster_bootstrap(score, member, cluster, n_boot=200, seed=0)
    rows_only = lib.row_bootstrap(score[member], score[~member], n_boot=200, seed=0)
    lo, hi = two_stage["ci95"]["auc"]
    assert lo <= two_stage["point"]["auc"] <= hi and two_stage["n_clusters"] == 12
    assert hi - lo > 1.5 * (rows_only["ci95"]["auc"][1] - rows_only["ci95"]["auc"][0])


def test_a_world_is_reproducible_and_shaped_like_the_pipeline(lib):
    a, b = lib.make_world(5, rows=4000, fraud_rate=0.02), lib.make_world(5, rows=4000, fraud_rate=0.02)
    assert list(a["train"][0].columns) == lib.COLUMNS
    assert [len(a[k][1]) for k in ("train", "val", "test")] == [2800, 600, 600]
    assert all(np.array_equal(a[k][0].to_numpy(), b[k][0].to_numpy()) for k in a)
    assert int(sum(a[k][1].sum() for k in a)) == 80
    other = lib.make_world(6, rows=4000, fraud_rate=0.02)
    assert not np.array_equal(a["train"][0].to_numpy(), other["train"][0].to_numpy())


def test_model_recipes_are_the_repositorys(lib):
    hgb = lib.build("hgb", 7)
    assert {k: hgb.get_params()[k] for k in lib.TUNED_HGB} == lib.TUNED_HGB and hgb.random_state == 7
    assert hgb.early_stopping is True and hgb.validation_fraction == 0.1 and hgb.class_weight == "balanced"
    rf = lib.build("rf", 7, min_samples_leaf=20)
    assert (rf.n_estimators, rf.max_depth, rf.min_samples_leaf) == (150, 14, 20)
    tuned = ROOT / "models" / "tuned_params.json"
    if tuned.exists():  # the shipped run's artifact, when present, is what the study copies
        assert json.loads(tuned.read_text())["hist_gradient_boosting"] == lib.TUNED_HGB


# ------------------------------------------------------------- ensemble members (uncertainty.py is not ours to edit)
@open_issue("uncertainty.train_ensemble fits each member on a bootstrap resample and HistGradientBoosting then holds "
            "out a tenth of that resample for early stopping: a row drawn more than once can sit on both sides, so "
            "about 59% of the hold-out (1 - exp(-0.9)) are rows the trees were fitted to and the stopping rule is "
            "partly scored on training rows (uncertainty.py:36-40)")
def test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to(lib):
    from sklearn.base import clone

    from fraud_detection import uncertainty

    rng = np.random.default_rng(12)
    n = 2000
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(0, 1, n) > 1.0).astype(int))
    base = HistGradientBoostingClassifier(max_iter=30, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=3, random_state=0)
    (member,) = uncertainty.train_ensemble({"name": "hist_gradient_boosting", "model": base}, X, y, X, y, k=1, seed=5)
    idx = np.random.default_rng(5).integers(0, n, n)  # the resample train_ensemble draws for its first member
    same = clone(base).set_params(random_state=5).fit(X.iloc[idx], y.iloc[idx])
    if not np.array_equal(same.predict_proba(X), member.predict_proba(X)):
        raise RuntimeError("train_ensemble no longer resamples this way: rewrite this test")
    held = lib.es_holdout_mask(member, y.to_numpy()[idx])
    overlap = 0.0 if held is None else float(np.isin(idx[held], idx[~held]).mean())
    assert overlap < 0.05, f"{overlap:.0%} of the early-stopping hold-out are rows the member's trees were fitted to"


# ----------------------------------------------------------------------- the request log (api.py is not ours to edit)
@pytest.fixture
def logged_client(trained_workspace, monkeypatch, tmp_path):
    for clear in (api.get_bundle, api.get_ensemble, api.get_fingerprint):
        clear.cache_clear()
    monkeypatch.setattr(api, "requests_log_path", lambda: tmp_path / "requests.jsonl")
    for var in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_MODEL_SHA256", "FRAUD_LOG_REQUESTS"):
        monkeypatch.delenv(var, raising=False)
    old = os.umask(0o022)  # the usual default, so the test does not depend on the runner's shell
    yield TestClient(api.app), tmp_path / "requests.jsonl"
    os.umask(old)
    for clear in (api.get_bundle, api.get_ensemble, api.get_fingerprint):
        clear.cache_clear()


@pytest.fixture
def txn(trained_workspace):
    return pd.read_csv(trained_workspace[1]).drop(columns=["isFraud", "isFlaggedFraud"]).iloc[0].to_dict()


def test_request_log_is_on_by_default_and_keeps_exact_money_values_and_the_raw_score(logged_client, txn):
    """Documents what the log holds (AUD-21 called it pseudonymous): exact amount, balances and step, which identify
    the ledger row, and the full-precision raw score, which is what a membership-inference attack needs."""
    client, log = logged_client
    body = client.post("/predict", json=txn).json()
    row = json.loads(log.read_text().splitlines()[0])
    assert row["features"]["amount"] == txn["amount"] and row["features"]["step"] == txn["step"]
    assert row["features"]["oldbalanceOrg"] == txn["oldbalanceOrg"]
    assert row["score"] == body["fraud_probability"]
    assert txn["nameOrig"] not in log.read_text() and txn["nameDest"] not in log.read_text()


@open_issue("api.py _log writes whatever well-formed X-Request-ID the caller sends; a client that uses the account "
            "id as its correlation id puts the identifier the module says is 'never logged' on every row "
            "(api.py:14, :222-225, :261-272)")
def test_an_account_id_sent_as_request_id_does_not_reach_the_log(logged_client, txn):
    client, log = logged_client
    r = client.post("/predict", json=txn, headers={"X-Request-ID": txn["nameOrig"]})
    assert r.status_code == 200
    assert txn["nameOrig"] not in log.read_text()


@open_issue("api.py _log creates runs/requests.jsonl with the process umask (0644 by default): every local user can "
            "read amounts, balances and scores (api.py:264-268)")
def test_request_log_is_readable_by_its_owner_only(logged_client, txn):
    client, log = logged_client
    assert client.post("/predict", json=txn).status_code == 200
    assert stat.S_IMODE(log.stat().st_mode) & 0o077 == 0


# ------------------------------------------- the statements of docs/privacy_deep_audit.md against the result files
RESULTS = ROOT / "experiments" / "results" / "a08-privacy"


def _results(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def _fraud(block: dict, attack: str) -> dict:
    return block["fraud"]["attacks"][attack]


def test_results_the_served_recipe_leaks_frauds_and_the_placebo_does_not():
    """Section 5: the booster's interval is above 0.5 for the repository's own attack over 40 worlds, the forest
    leaks more, and validation against test rows (both unseen) gives 0.5."""
    v = _results("worlds_main.json")["variants"]
    weak, strong = _fraud(v["hgb"], "loss_global"), _fraud(v["hgb"], "lira_offline")
    assert weak["ci95"]["auc"][0] > 0.55 and weak["per_world_auc"]["n_worlds"] == 40
    assert strong["ci95"]["auc"][0] > weak["ci95"]["auc"][1]  # the per-example attack is stronger, not just different
    assert strong["point"]["tpr@0.01"] > 4 * weak["point"]["tpr@0.01"]
    assert _fraud(v["rf"], "lira_offline")["ci95"]["auc"][0] > strong["ci95"]["auc"][1]
    for model in ("lr", "rf", "hgb"):
        for attack in ("loss_global", "lira_offline"):
            lo, hi = v[model]["fraud"]["placebo_validation_vs_test"][attack]["ci95"]["auc"]
            assert lo < 0.5 < hi


def test_results_legitimate_rows_show_no_leak_under_any_attack():
    v = _results("worlds_main.json")["variants"]
    points = [e["point"]["auc"] for m in ("lr", "rf", "hgb") for e in v[m]["legit"]["attacks"].values()]
    online = _results("lira_online.json")["kinds"]
    points += [e["point"]["auc"] for m in ("lr", "rf", "hgb") for e in online[m]["legit"]["attacks"].values()]
    assert len(points) == 33 and 0.494 < min(points) and max(points) < 0.506


def test_results_early_stopping_holdout_rows_are_not_members():
    es = _results("worlds_main.json")["variants"]["hgb"]["fraud"]["early_stopping_holdout"]["lira_offline"]
    lo, hi = es["held_vs_non"]["ci95"]["auc"]
    assert lo < 0.5 < hi and es["fitted_vs_non"]["ci95"]["auc"][0] > hi


def test_results_adversarial_training_raises_the_leak():
    d = _results("worlds_hard.json")["paired_vs_baseline"]["hgb_hardened"]
    assert d["attack_delta_fraud"]["lira_offline"]["auc"]["ci95"][0] > 0.1
    assert d["attack_delta_fraud"]["lira_offline"]["tpr@0.01"]["ci95"][0] > 0
    assert d["pr_auc_delta"]["ci95"][1] < 0  # and it costs PR-AUC as well
    longer = _results("extra_checks.json")["hardened_vs_400_trees"]["hardened_minus_400_trees_lira_auc"]
    assert longer["ci95_bootstrap_over_worlds"][0] > 0 and longer["worlds_higher"] < longer["n_worlds"]


def test_results_mitigations_have_the_stated_sign():
    m = _results("worlds_mitig.json")["paired_vs_baseline"]
    leaf = m["rf_leaf100"]
    assert leaf["attack_delta_fraud"]["lira_offline"]["auc"]["ci95"][1] < -0.05  # larger leaves cut the forest's leak
    assert leaf["pr_auc_delta"]["ci95"][0] < 0 < leaf["pr_auc_delta"]["ci95"][1]  # at no measurable PR-AUC cost
    longer = m["hgb_noES_iter400"]  # no early stopping: more accurate and leakier
    assert longer["attack_delta_fraud"]["lira_offline"]["auc"]["ci95"][0] > 0 and longer["pr_auc_delta"]["ci95"][0] > 0
    lo, hi = m["hgb_l2_10"]["attack_delta_fraud"]["lira_offline"]["auc"]["ci95"]
    assert lo < 0 < hi  # L2 on the booster: no demonstrated effect
    c = _results("worlds_main.json")["coarsening"]
    assert abs(c["rf"]["round_2dp"]["fraud"]["lira_offline"]["point"]["auc"]
               - c["rf"]["full_precision"]["fraud"]["lira_offline"]["point"]["auc"]) < 0.005  # rounding: no protection
    assert c["hgb"]["decision_only_0.5"]["fraud"]["lira_offline"]["point"]["tpr@0.01"] > 0.03  # the tail survives


def test_results_agree_with_an_independent_recomputation():
    d = _results("verify_headlines.json")
    assert d["disagreements"] == [] and {"main", "hard", "lira_online"} <= set(d)
    for suite in ("main", "hard"):
        for e in d[suite].values():  # membership shuffled inside each world: nothing to find
            assert abs(e["recomputed"]["lira_offline.auc_membership_shuffled_within_world"] - 0.5) < 0.02


def test_independent_likelihood_ratio_code_matches_the_library(lib):
    spec = importlib.util.spec_from_file_location("a08_verify", ROOT / "scripts/sprint/a08-privacy/verify_headlines.py")
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    rng = np.random.default_rng(13)
    S = rng.normal(0, 2, (9, 40))
    own_row = rng.integers(1, 9, 40)  # row 0 plays the shipped world: never a target, never a shadow
    usable = np.arange(9) != 0
    own, z = verify.z_out(S, own_row, usable)
    out = S.copy()
    out[own_row, np.arange(40)] = np.nan
    out[0] = np.nan
    assert np.allclose(own, S[own_row, np.arange(40)]) and np.allclose(z, lib.lira_offline(own, out), atol=1e-12)
    member = np.r_[np.ones(5), np.zeros(5)]
    assert verify.tpr_at(member, np.r_[9.0, 8, 7, 3, 1, 6, 5, 4, 2, 0], 0.0) == 0.6


def test_results_request_log_rows_link_back_to_the_ledger():
    d = _results("api_log_review.json")
    assert d["account_ids_in_feature_payload"] == 0  # the docstring's claim holds for the payload
    assert d["linkage"]["step+amount"]["logged_rows_matching_exactly_one_ledger_row"] > 0.95
    assert d["accounts_recovered_from_log_via_step_and_amount"] > 0.95
    assert d["rows_whose_request_id_is_an_account_id"] == 50 and d["readable_by_group_or_others"] is True
    coarse = d["ledger_uniqueness_under_coarsening"]["day, type, amount to 2 significant digits"]
    assert coarse["share_unique"] < 0.05 and coarse["median_k"] >= 10
