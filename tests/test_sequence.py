import numpy as np
import pandas as pd

from fraud_detection.sequence import add_account_history, add_history


def _frame():
    return pd.DataFrame({
        "step": [5, 1, 3, 3, 40, 2],
        "nameDest": ["A", "A", "A", "B", "A", "B"],
        "nameOrig": ["o1", "o2", "o3", "o4", "o5", "o6"],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })


def test_history_uses_only_strictly_earlier_steps():
    out = add_history(_frame(), "nameDest", "dest", window=24)
    # account A in time order: step1 (20), step3 (30), step5 (10), step40 (50)
    by_step = out[out.nameDest == "A"].set_index("step").sort_index()
    assert by_step.loc[1, "dest_prior_txns"] == 0 and by_step.loc[1, "dest_prior_amount"] == 0
    assert by_step.loc[3, "dest_prior_txns"] == 1 and by_step.loc[3, "dest_prior_amount"] == 20
    assert by_step.loc[5, "dest_prior_txns"] == 2 and by_step.loc[5, "dest_prior_amount"] == 50
    assert by_step.loc[40, "dest_prior_txns"] == 3 and by_step.loc[40, "dest_prior_txns_24h"] == 0
    assert by_step.loc[5, "dest_prior_txns_24h"] == 2
    # account B: step2 (60) then step3 (40)
    b = out[out.nameDest == "B"].set_index("step").sort_index()
    assert b.loc[2, "dest_prior_txns"] == 0 and b.loc[3, "dest_prior_amount"] == 60


def test_history_preserves_row_order_and_is_idempotent():
    df = _frame()
    out = add_account_history(df)
    assert list(out.nameOrig) == list(df.nameOrig)
    assert (out.orig_prior_txns == 0).all()  # every origin is unique
    again = add_account_history(out)
    assert np.array_equal(again.dest_prior_amount.to_numpy(), out.dest_prior_amount.to_numpy())


def test_same_step_rows_do_not_see_each_other():
    df = pd.DataFrame({"step": [7, 7, 7], "nameDest": ["M", "M", "M"], "nameOrig": list("xyz"),
                       "amount": [1.0, 2.0, 3.0]})
    out = add_history(df, "nameDest", "dest")
    assert (out.dest_prior_txns == 0).all()
