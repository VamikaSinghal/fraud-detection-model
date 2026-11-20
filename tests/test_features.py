import pandas as pd

from fraud_detection.features import engineer, to_matrix


def _tiny():
    return pd.DataFrame(
        {
            "step": [1, 25],
            "type": ["TRANSFER", "PAYMENT"],
            "amount": [100.0, 50.0],
            "nameOrig": ["C1", "C2"],
            "oldbalanceOrg": [100.0, 200.0],
            "newbalanceOrig": [0.0, 150.0],
            "nameDest": ["C9", "M9"],
            "oldbalanceDest": [0.0, 0.0],
            "newbalanceDest": [100.0, 0.0],
            "isFraud": [1, 0],
        }
    )


def test_engineer_adds_expected_columns_and_drops_ids():
    out = engineer(_tiny())
    for col in ["errorBalanceOrig", "errorBalanceDest", "hourOfDay", "destIsMerchant", "origEmptiedOut"]:
        assert col in out.columns
    assert "nameOrig" not in out.columns and "nameDest" not in out.columns


def test_engineer_values():
    out = engineer(_tiny())
    assert out.loc[0, "errorBalanceOrig"] == 0.0
    assert out.loc[0, "hourOfDay"] == 1 and out.loc[1, "hourOfDay"] == 1
    assert bool(out.loc[0, "origEmptiedOut"]) is True
    assert bool(out.loc[1, "destIsMerchant"]) is True


def test_to_matrix_separates_target_and_one_hots_type():
    X, y = to_matrix(engineer(_tiny()))
    assert list(y) == [1, 0]
    assert "type_TRANSFER" in X.columns and "isFraud" not in X.columns
