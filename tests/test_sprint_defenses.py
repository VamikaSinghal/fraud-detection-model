"""Tests for sprint agent A05 (defense effectiveness): the decision accounting used by the ablation in
scripts/sprint/a05-defenses/, the bug fixed in ood.py, and strict expected-failure tests for the same bug in files
A05 does not own.

The decision functions are tested on hand-made arrays (the arithmetic every headline number rests on) and, on the
tiny trained workspace, against the code that serves decisions: the ablation's DEPLOYED system must be exactly what
predict.score returns.
"""

import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection import adversarial, calibration, config, ood

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "sprint" / "a05-defenses"


def _module(name):
    if f"a05_{name}" in sys.modules:
        return sys.modules[f"a05_{name}"]
    spec = importlib.util.spec_from_file_location(f"a05_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"a05_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


D = _module("decisions")


def open_issue(reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


# ------------------------------------------------------------------------------------------ decision rules
def test_three_way_codes_match_calibration_decide():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    for t, band in ((0.0909, (0.0091, 0.9)), (0.5, (0.4, 0.45)), (0.3, (0.3, 0.3))):
        names = calibration.decide(p, t, band)
        codes = D.three_way(p, t, band)
        mapped = np.array(["legit", "review", "fraud"])[codes]
        assert (mapped == names).all()


def test_route_overrides_every_decision_or_only_allows():
    dec = np.array([D.BLOCK, D.ALLOW, D.REVIEW, D.ALLOW, D.BLOCK], dtype=np.int8)
    flag = np.array([True, True, True, False, False])
    assert D.route(dec, flag).tolist() == [D.REVIEW, D.REVIEW, D.REVIEW, D.ALLOW, D.BLOCK]
    assert D.route(dec, flag, only_allowed=True).tolist() == [D.BLOCK, D.REVIEW, D.REVIEW, D.ALLOW, D.BLOCK]


def test_cap_demotes_only_blocks_below_their_segment_threshold():
    dec = np.array([D.BLOCK, D.BLOCK, D.ALLOW, D.REVIEW], dtype=np.int8)
    p = np.array([0.7, 0.95, 0.99, 0.5])
    thr = np.array([0.9, 0.9, 0.9, 0.9])
    assert D.cap(dec, p, thr, D.ALLOW).tolist() == [D.ALLOW, D.BLOCK, D.ALLOW, D.REVIEW]
    assert D.cap(dec, p, thr, D.REVIEW).tolist() == [D.REVIEW, D.BLOCK, D.ALLOW, D.REVIEW]


def test_calibrated_two_way_rule_is_a_threshold_on_the_raw_score():
    """Why D2 alone cannot beat D1 by more than where its threshold lands: isotonic calibration is monotone, so
    'calibrated p >= 1/11' blocks exactly the raw scores above some cut."""
    rng = np.random.default_rng(1)
    y = (rng.random(20000) < 0.01).astype(int)
    p = np.clip(rng.normal(0.2 + 0.5 * y, 0.15), 0, 1)
    iso = calibration.fit_calibrator(p, y)
    blocked = D.two_way(iso.predict(p), calibration.cost_threshold()) == D.BLOCK
    assert blocked.any() and not blocked.all()
    assert p[blocked].min() >= p[~blocked].max()


def test_near_threshold_placebo_reviews_the_requested_validation_volume():
    rng = np.random.default_rng(2)
    p_val, p_te = rng.uniform(0, 1, 5000), rng.uniform(0, 1, 5000)
    flag_val = D.near_threshold(p_val, p_val, 0.6, 137)
    assert flag_val.sum() == 137
    flag_te = D.near_threshold(p_val, p_te, 0.6, 137)
    assert 80 < flag_te.sum() < 200  # same distance cut applied to fresh rows
    assert D.near_threshold(p_val, p_te, 0.6, 0).sum() == 0


# ------------------------------------------------------------------------------------------ accounting
def test_metrics_by_hand():
    c = np.array([10, 4, 2, 3, 20], dtype=float)  # B1 R1 A1 B0 R0
    m = D.metrics(c, a=0.9, cr=0.5)
    assert np.isclose(m["fraud_missed"], 2 + 0.1 * 4)
    assert np.isclose(m["fraud_prevented"], 10 + 0.9 * 4)
    assert np.isclose(m["legit_blocked"], 3 + 0.1 * 20)
    assert m["review_volume"] == 24
    assert np.isclose(m["cost"], 10 * 2.4 + 1 * 5 + 0.5 * 24)
    assert np.isclose(m["auto_block_recall"], 10 / 16)


def test_counts_by_outcome_and_label():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    dec = np.array([D.BLOCK, D.REVIEW, D.ALLOW, D.BLOCK, D.REVIEW, D.REVIEW, D.ALLOW])
    assert D.counts(dec, y).tolist() == [1, 1, 1, 1, 2]


def test_break_even_review_cost_by_hand():
    ref = np.array([50, 0, 5, 39, 0], dtype=float)  # a threshold: 5 missed, 39 false blocks, no review
    band = np.array([26, 29, 3, 0, 108], dtype=float)  # the deployed band on seed 42
    be = float(D.break_even_review_cost(band, ref, a=0.95))
    d0 = (10 * (3 + 0.05 * 29) + 0.05 * 108) - (10 * 5 + 39)
    assert np.isclose(be, -d0 / 137)
    assert np.isclose(D.metrics(band, 0.95, be)["cost"], D.metrics(ref, 0.95, be)["cost"])


def test_holm_by_hand():
    assert np.allclose(D.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert D.holm([0.5]) == [0.5]


def test_paired_bootstrap_is_paired_reproducible_and_discriminates():
    """Identical systems differ by exactly zero in every replicate; a planted 10-fraud difference is detected and a
    1-fraud difference is not (58 frauds, as in the real test split)."""
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(58, int), np.zeros(20000, int)]
    base = np.where(rng.random(len(y)) < 0.002, D.BLOCK, D.ALLOW).astype(np.int8)
    base[:50] = D.BLOCK
    worse = base.copy()
    worse[:10] = D.ALLOW
    slightly = base.copy()
    slightly[:1] = D.ALLOW
    bc = D.bootstrap_counts({"a": base, "b": base.copy(), "w": worse, "s": slightly}, y, n_boot=400, seed=7)
    again = D.bootstrap_counts({"a": base}, y, n_boot=400, seed=7)
    assert np.array_equal(bc["a"], again["a"])
    d_same = D.metrics(bc["b"])["cost"] - D.metrics(bc["a"])["cost"]
    assert np.all(d_same == 0) and D.boot_p(d_same) == 1.0
    d_worse = D.metrics(bc["w"])["cost"] - D.metrics(bc["a"])["cost"]
    assert D.ci(d_worse)[0] > 0 and D.boot_p(d_worse) < 0.01
    d_slight = D.metrics(bc["s"])["cost"] - D.metrics(bc["a"])["cost"]
    lo, hi = D.ci(d_slight)
    # One fraud moved from block to allow costs 10 x its Poisson row weight in every replicate: never negative, and
    # the interval must include 0 (the weight is 0 in ~37% of replicates), so one fraud is not called significant.
    assert np.all(d_slight >= 0)
    assert lo <= 0 < hi
    assert D.boot_p(d_slight) > 0.01


def test_std_high_matches_the_api():
    from fraud_detection import api

    assert api.STD_HIGH == D.STD_HIGH


# ------------------------------------------------------------------------------------------ consistency with serving
def test_deployed_system_is_what_predict_score_serves(trained_workspace):
    """The ablation's DEPLOYED composition (D2 + D3 + D6) must reproduce predict.score decision for decision."""
    from fraud_detection import predict
    from fraud_detection.train import load_split

    b = joblib.load(config.MODELS_DIR / "best.joblib")
    cols = b["columns"]
    X_tr, _ = load_split("train")
    X_val, y_val = load_split("val")
    X_tr, X_val = (x.reindex(columns=cols, fill_value=0).astype(float) for x in (X_tr, X_val))
    val_df = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    test_df = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    p_val = b["model"].predict_proba(X_val)[:, 1]
    ops = D.fit_ops(p_val, y_val.to_numpy(), val_df)
    served = {"name": b["name"], "model": b["model"], "columns": cols, "threshold": ops.t1, "calibrator": ops.iso,
              "cost_threshold": ops.t2, "review_band": list(ops.band)}
    ood.attach(served, X_tr, X_val, n_estimators=50)
    out = predict.score(test_df.drop(columns=[config.TARGET]), served)
    from fraud_detection.features import matrix

    X_te = matrix(served, test_df)
    mine = D.compose(out["fraud_probability"].to_numpy(), ops, threshold="D2", band=True,
                     ood_flag=ood.flag(served, X_te)[1])
    assert (np.array(["legit", "review", "fraud"])[mine] == out["decision"].to_numpy()).all()


def test_harden_subset_with_every_attack_reproduces_adversarial_harden(trained_workspace):
    tc = _module("train_components")
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    ref = adversarial.harden(b, train, val, seed=5)
    mine = tc.harden_subset(b, train, val, list(adversarial.ATTACKS), seed=5)
    from fraud_detection.features import proba

    assert np.allclose(proba(ref, test), proba(mine, test)) and ref["threshold"] == mine["threshold"]
    held_out = tc.harden_subset(b, train, val, [a for a in adversarial.ATTACKS if a != "small_amounts"], seed=5)
    assert held_out["n_train"] < mine["n_train"]


# ------------------------------------------------------------------------------------------ the OOD "caught" bug
def _rates(attacked_rate=0.276, clean_fraud_rate=0.328):
    return [
        {"group": "test legit", "n": 20000, "flag_rate": 0.0094, "by_isolation_forest": 0.0094,
         "by_range_envelope": 0.0001, "mean_score": 0.39, "top_out_of_range": []},
        {"group": "test fraud", "n": 58, "flag_rate": clean_fraud_rate, "by_isolation_forest": clean_fraud_rate,
         "by_range_envelope": 0.0, "mean_score": 0.50, "top_out_of_range": []},
        {"group": "currency_x100", "n": 20000, "flag_rate": 0.873, "by_isolation_forest": 0.873,
         "by_range_envelope": 0.164, "mean_score": 0.65, "top_out_of_range": ["oldbalanceOrg"]},
        {"group": "far_future", "n": 20000, "flag_rate": 0.0144, "by_isolation_forest": 0.0144,
         "by_range_envelope": 0.0001, "mean_score": 0.39, "top_out_of_range": []},
        {"group": "combined_attack", "n": 58, "flag_rate": attacked_rate, "by_isolation_forest": attacked_rate,
         "by_range_envelope": 0.0, "mean_score": 0.48, "top_out_of_range": []},
    ]


def _ood_json(rates):
    return {"model": "hist_gradient_boosting", "n_estimators": 200, "flag_rate": 0.01, "cutoff": 0.53,
            "test_flag_rate": 0.0088, "rates": rates, "attack_auc": {"ood_score": 0.82, "ensemble_std": 0.99},
            "policy": [{"policy": "no abstention", "review_rate": 0.0, "frauds_in_review": 0, "auto_fn": 5,
                        "auto_fp": 39, "auto_cost": 89.0}],
            "quality": [{"subset": "in-distribution", "n": 44602, "frauds": 39, "fraud_rate": 0.00087,
                         "pr_auc": 0.83, "recall": 0.87},
                        {"subset": "out-of-distribution", "n": 398, "frauds": 19, "fraud_rate": 0.048,
                         "pr_auc": 0.99, "recall": 1.0}]}


def test_shift_verdicts_compare_an_attack_with_the_same_frauds_unattacked():
    rates = {r["group"]: r for r in _rates()}
    caught, missed = ood.shift_verdicts(rates)
    assert caught == ["currency_x100"] and missed == ["far_future", "combined_attack"]
    rates = {r["group"]: r for r in _rates(attacked_rate=0.60)}  # an attack that does make frauds look novel
    assert "combined_attack" in ood.shift_verdicts(rates)[0]


def test_ood_report_does_not_credit_the_detector_with_an_attack_it_flags_less_than_clean_frauds(tmp_path):
    """SPRINT-a05 bug fix: reports/ood.md said the detector 'catches' combined_attack because 27.6% of attacked frauds
    are flagged against 0.9% of legitimate traffic, but 32.8% of the same frauds are flagged before the attack."""
    d = _ood_json(_rates())
    path = tmp_path / "ood.md"
    summary = {"model": d["model"], "n_estimators": 200, "flag_rate": 0.01, "cutoff": 0.53}
    ood.write_report(summary, pd.DataFrame(d["rates"]), d["attack_auc"], pd.DataFrame(d["policy"]),
                     pd.DataFrame(d["quality"]), path=path)
    text = path.read_text()
    catches = next(line for line in text.splitlines() if line.startswith("Shifts the detector catches"))
    assert "currency_x100" in catches and "combined_attack" not in catches
    assert "not counted as catching the attack" in text


@pytest.fixture
def ood_only_models(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    (tmp_path / "ood.json").write_text(json.dumps(_ood_json(_rates())))
    return tmp_path


def test_report_summary_does_not_say_ood_catches_combined_attack(ood_only_models):
    from fraud_detection import report

    line = next(s for s in report.executive_summary() if s.startswith("**Novelty.**"))
    assert "combined_attack" not in line.split(" and misses ")[0]


def test_threat_model_does_not_say_ood_catches_combined_attack():
    from fraud_detection import threat_model

    measured = threat_model._novelty(_ood_json(_rates()), None)["measured"][0]
    caught = measured.split("catches ")[1].split(";")[0].split(".")[0]  # the list of shifts it claims to catch
    assert "combined_attack" not in caught
    assert "does not catch that evasion" in measured


def test_model_card_does_not_say_ood_catches_combined_attack(ood_only_models):
    from fraud_detection import model_card

    text = model_card.build()
    line = next(s for s in text.splitlines() if s.startswith("- Shifts it catches:"))
    assert "combined_attack" not in line.split("Shifts it mostly misses")[0]


# ------------------------------------------------------------------------------------------ traceability of the audit
def test_sanitiser_counts_cited_in_the_audit_trace_to_a_committed_file():
    """Section 4.7 of docs/defense_effectiveness_audit.md cites sanitiser removal counts; they must come from the
    committed sanitiser_counts.json (written by sanitiser_counts.py), not from the gitignored score cache."""
    root = Path(__file__).resolve().parents[1]
    counts = json.loads((root / "experiments" / "results" / "a05-defenses" / "sanitiser_counts.json").read_text())
    doc = (root / "docs" / "defense_effectiveness_audit.md").read_text()
    seeds = (42, 0, 1)
    pois = [counts[f"s{s}_poisoned"] for s in seeds]
    clean = [counts[f"s{s}_clean"] for s in seeds]
    assert all(c["poison_rows"] == 2100 and c["genuine_frauds"] == 273 for c in pois)

    def cited(rows, key):
        return " / ".join(f"{r[key]:,}" for r in rows)

    for phrase in (f"removed {cited(pois, 'removed_poison')} of the 2,100 planted rows",
                   f"{cited(pois, 'removed_genuine')} genuine rows, {cited(pois, 'removed_genuine_frauds')} of them",
                   f"it removed {cited(clean, 'removed_genuine')} genuine rows, "
                   f"{cited(clean, 'removed_genuine_frauds')} of them frauds"):
        assert phrase in " ".join(doc.split()), phrase
