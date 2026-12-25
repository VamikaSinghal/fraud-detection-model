"""Sprint a02 (data realism): the generator's non-default realism options and the default generator's defects.

The default output must stay byte-identical to the generator before the options were added; the hashes below were
computed from that original code (commit af9bdc1's src/fraud_detection/synth.py) in this environment.
"""

import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fraud_detection import schema, synth

ORIGINAL_SHA256 = {  # (rows, fraud_rate, seed) -> sha256 of generate(...).to_csv(index=False) before this branch
    (6000, 0.02, 1): "34e2d5dd8f82274d3888f6ed04d8b6c1b96bfec4e1d54529eb1596b9bb1c6ba1",
    (2000, 0.02, 3): "cd538a2a18610f432847755068502b24b9e7a7a60615c3a6ab500d2b98ae7cc1",
    (300_000, 0.0013, 42): "ccd154d720c0020e31ea15027f707cb1a696ae60da4a7d6f1c07cc709c98636d",  # the shipped CSV
}
OUT = ["TRANSFER", "CASH_OUT"]


def _sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def _identities(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class shares of the exact bookkeeping identities, on TRANSFER/CASH_OUT rows (the only fraud types)."""
    t = df[df["type"].isin(OUT)]
    e_o = (t["newbalanceOrig"] + t["amount"] - t["oldbalanceOrg"]).abs() < 0.005
    e_d = (t["oldbalanceDest"] + t["amount"] - t["newbalanceDest"]).abs() < 0.005
    flags = pd.DataFrame({"dest_unchanged": t["newbalanceDest"] == t["oldbalanceDest"], "dest_consistent": e_d,
                          "orig_consistent": e_o, "amount_eq_balance": t["amount"] == t["oldbalanceOrg"],
                          "orig_zero": t["oldbalanceOrg"] == 0, "isFraud": t["isFraud"]})
    return flags.groupby("isFraud").mean()


@pytest.mark.parametrize("key", sorted(ORIGINAL_SHA256))
def test_default_output_is_byte_identical_to_the_original_generator(key):
    rows, rate, seed = key
    assert _sha(synth.generate(rows, rate, seed)) == ORIGINAL_SHA256[key]


def test_default_preset_and_default_object_are_the_original_generator():
    key = (6000, 0.02, 1)
    assert _sha(synth.generate(*key, realism="default")) == ORIGINAL_SHA256[key]
    assert _sha(synth.generate(*key, realism=synth.Realism())) == ORIGINAL_SHA256[key]


@pytest.mark.parametrize("preset", ["consistent", "harder"])
def test_variants_are_schema_valid_and_paired_with_the_default(preset):
    base = synth.generate(20_000, 0.01, seed=3)
    df = synth.generate(20_000, 0.01, seed=3, realism=preset)
    assert schema.validate(df, require_label=True)["ok"]
    for col in ("isFraud", "step", "type", "nameOrig"):  # same base rows in the same order: paired comparisons
        assert (df[col].to_numpy() == base[col].to_numpy()).all(), col
    assert set(df.loc[df.isFraud == 1, "type"]) <= set(OUT)
    money = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    assert (df[money] >= 0).all().all()
    assert _sha(df) != _sha(base)


def test_preset_name_and_object_give_the_same_rows():
    a = synth.generate(5000, 0.02, seed=4, realism="harder")
    b = synth.generate(5000, 0.02, seed=4, realism=synth.PRESETS["harder"])
    pd.testing.assert_frame_equal(a, b)


def test_consistent_removes_the_fraud_only_destination_identity_and_the_drain_defects():
    default = synth.generate(60_000, 0.01, seed=5)
    df = synth.generate(60_000, 0.01, seed=5, realism="consistent")
    d0, d1 = _identities(default), _identities(df)
    assert d0.loc[1, "dest_unchanged"] > 0.6 > 0.05 > d0.loc[0, "dest_unchanged"]  # the default's signature
    assert abs(d1.loc[1, "dest_unchanged"] - d1.loc[0, "dest_unchanged"]) < 0.03  # gone
    assert abs(d1.loc[1, "dest_consistent"] - d1.loc[0, "dest_consistent"]) < 0.1
    assert (df["amount"] == 0).sum() == 0
    legit = df[(df.isFraud == 0) & df["type"].isin(OUT)]
    drains = legit[(legit.amount == legit.oldbalanceOrg) & (legit.oldbalanceOrg > 0) & (legit.newbalanceOrig == 0)]
    credited = (drains.newbalanceDest - drains.oldbalanceDest - drains.amount).abs() < 0.005
    assert credited.mean() > 0.6  # 75% expected: the other 25% carry the legit destination-recording noise
    # fraud behaviour is untouched: full drains from funded accounts
    assert d1.loc[1, "amount_eq_balance"] == pytest.approx(d0.loc[1, "amount_eq_balance"])
    assert d1.loc[1, "orig_zero"] == 0


def test_harder_makes_every_bookkeeping_identity_class_symmetric():
    d = _identities(synth.generate(60_000, 0.01, seed=6, realism="harder"))
    for col in ("dest_unchanged", "dest_consistent", "orig_consistent", "amount_eq_balance", "orig_zero"):
        assert abs(d.loc[1, col] - d.loc[0, col]) < 0.1, (col, d[col].to_dict())


def test_one_knob_changes_only_its_mechanism():
    base = synth.generate(20_000, 0.01, seed=7)
    df = synth.generate(20_000, 0.01, seed=7, realism=replace(synth.Realism(), fraud_dest_credit=True))
    legit_cols = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "nameDest"]
    pd.testing.assert_frame_equal(df[df.isFraud == 0][legit_cols], base[base.isFraud == 0][legit_cols])
    f = df[df.isFraud == 1]
    assert np.allclose(f.newbalanceDest, f.oldbalanceDest + f.amount, atol=0.006)


def test_mule_legit_share_routes_legit_money_to_mules():
    cfg = replace(synth.Realism(), mule_legit_share=0.01)
    df = synth.generate(50_000, 0.01, seed=8, realism=cfg)
    mules = set(df.loc[df.isFraud == 1, "nameDest"].value_counts().loc[lambda s: s >= 2].index)
    assert df.loc[df.isFraud == 0, "nameDest"].isin(mules).sum() > 0
    base = synth.generate(50_000, 0.01, seed=8)
    assert base.loc[base.isFraud == 0, "nameDest"].isin(mules).sum() == 0  # default mules are fraud-only


@pytest.mark.parametrize("bad", ["nope", replace(synth.Realism(), legit_drain_rate=0.01),
                                 replace(synth.Realism(), fraud_balance="huge"),
                                 replace(synth.Realism(), balance_noise=1.5),
                                 replace(synth.Realism(), fraud_partial_low=0.99)])
def test_invalid_realism_is_rejected(bad):
    with pytest.raises(ValueError):
        synth.generate(1000, 0.02, seed=1, realism=bad)


# --------------------------------------------------------------------------- defects of the default generator
# Fixing either changes the default output and every downstream number, so they are pinned here and routed to the
# owner; the `consistent_drains` option is the fix.
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a02-data-realism: default legit 'drains' of empty accounts are zero-amount "
                          "transfers (3,129 rows, 1.04% of the shipped file; synth.py drained/amount lines)")
def test_default_generator_writes_no_zero_amount_transactions():
    df = synth.generate(60_000, 0.01, seed=5)
    assert (df["amount"] == 0).sum() == 0


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a02-data-realism: default legit drains credit the destination with the pre-drain "
                          "amount, so the hard negatives meant to share the fraud drain identity carry a "
                          "destination inconsistency that only they have")
def test_default_legit_drains_credit_the_destination_with_the_recorded_amount():
    df = synth.generate(60_000, 0.01, seed=5)
    legit = df[(df.isFraud == 0) & df["type"].isin(OUT)]
    drains = legit[(legit.amount == legit.oldbalanceOrg) & (legit.oldbalanceOrg > 0) & (legit.newbalanceOrig == 0)]
    others = legit.drop(drains.index)
    credited = lambda t: ((t.newbalanceDest - t.oldbalanceDest - t.amount).abs() < 0.005).mean()  # noqa: E731
    assert credited(drains) > 0.5 * credited(others)


# --------------------------------------------------------------------------- drift monitoring blind spot
# Found by the temporal adversarial validation: `destIsNew` shifts from 57.5% to 50.2% between the early and late
# periods, yet its PSI is 0.0. Quantile bins collapse to fewer than three edges for any binary feature, and both the
# drift report and the monitor reference then drop it: 9 of the 22 non-exempt model inputs, including all five
# transaction-type dummies, are never monitored.
def test_psi_sees_a_shift_in_a_binary_feature():
    from fraud_detection import drift

    rng = np.random.default_rng(0)
    before = (rng.random(5000) < 0.1).astype(float)
    after = (rng.random(5000) < 0.9).astype(float)
    assert drift.psi(before, after) > 0.25


def test_monitor_reference_covers_binary_features():
    from sklearn.dummy import DummyClassifier

    from fraud_detection import monitor

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"amount": rng.lognormal(6, 1, 2000), "type_TRANSFER": (rng.random(2000) < 0.08).astype(float)})
    model = DummyClassifier(strategy="prior").fit(X, (rng.random(2000) < 0.05).astype(int))
    ref = monitor.build_reference({"model": model, "threshold": 0.5}, X)
    assert "type_TRANSFER" in ref["features"]


# --------------------------------------------------------------------------- CLI guard (independent verification)
def test_cli_refuses_to_write_a_variant_to_the_canonical_path(tmp_path, monkeypatch):
    from fraud_detection import config

    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    with pytest.raises(SystemExit):
        synth.main(["--rows", "500", "--fraud-rate", "0.02", "--realism", "consistent"])
    assert not (tmp_path / "synthetic.csv").exists()
    out = tmp_path / "variant.csv"
    synth.main(["--rows", "500", "--fraud-rate", "0.02", "--realism", "consistent", "--out", str(out)])
    assert out.exists() and not (tmp_path / "synthetic.csv").exists()
    synth.main(["--rows", "500", "--fraud-rate", "0.02"])  # the default generator still writes the default path
    assert (tmp_path / "synthetic.csv").exists()
