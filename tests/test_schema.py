import pytest

from fraud_detection import synth
from fraud_detection.schema import SchemaError, validate, validate_or_raise


def test_synthetic_data_passes():
    df = synth.generate(2000, 0.02, seed=3)
    r = validate(df, require_label=True)
    assert r["ok"], r["errors"]


def test_errors_are_caught():
    df = synth.generate(500, 0.02, seed=3)
    bad = df.copy()
    bad.loc[0, "amount"] = -1
    bad.loc[1, "type"] = "WIRE"
    bad = bad.drop(columns=["nameDest"])
    r = validate(bad, require_label=True)
    assert not r["ok"]
    assert any("missing columns" in e for e in r["errors"])
    with pytest.raises(SchemaError):
        validate_or_raise(bad)


def test_warnings_do_not_block():
    df = synth.generate(500, 0.02, seed=3)
    df.loc[df.isFraud == 1, "type"] = "PAYMENT"
    r = validate(df, require_label=True)
    assert r["ok"] and any("outside TRANSFER/CASH_OUT" in w for w in r["warnings"])


def test_label_required_when_asked():
    df = synth.generate(100, 0.02, seed=3).drop(columns=["isFraud"])
    assert validate(df).ok if hasattr(validate(df), "ok") else validate(df)["ok"]
    assert not validate(df, require_label=True)["ok"]
