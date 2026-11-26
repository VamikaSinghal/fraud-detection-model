"""Property-based tests: invariants that must hold for any valid transaction, not just the fixtures we thought of.

Hypothesis generates transactions across the whole valid input space (every type, amounts and balances from zero
to very large, any hour) and checks the properties the rest of the system relies on: engineered features are
finite, scores are probabilities, the decision is one of three words, the OOD flag and the score are deterministic,
and the schema gate rejects what the API's validation rejects. Training is deterministic for a fixed seed, which is
what makes the lineage fingerprint meaningful.
"""

import joblib
import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from fraud_detection import config
from fraud_detection.features import engineer, matrix, to_matrix
from fraud_detection.predict import score
from fraud_detection.schema import validate

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
money = st.floats(min_value=0.0, max_value=5e7, allow_nan=False, allow_infinity=False)


N_ROWS = st.integers(min_value=1, max_value=6)


@st.composite
def transactions(draw):
    k = draw(N_ROWS)
    rows = []
    for _ in range(k):
        rows.append({"step": draw(st.integers(min_value=1, max_value=2000)), "type": draw(st.sampled_from(TYPES)),
                     "amount": draw(money), "nameOrig": f"C{draw(st.integers(1, 10**9))}",
                     "oldbalanceOrg": draw(money), "newbalanceOrig": draw(money),
                     "nameDest": draw(st.sampled_from(["C", "M"])) + str(draw(st.integers(1, 10**9))),
                     "oldbalanceDest": draw(money), "newbalanceDest": draw(money)})
    return pd.DataFrame(rows)


@given(transactions())
@settings(max_examples=60, deadline=None)
def test_engineered_features_are_finite_and_label_free(df):
    X, y = to_matrix(engineer(df))
    assert y is None and len(X) == len(df)
    assert np.isfinite(X.to_numpy(dtype=float)).all()
    assert not any(c in X.columns for c in config.ID_COLS)


@given(transactions())
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_scores_are_probabilities_and_decisions_are_words(trained_workspace, df):
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    out = score(df, bundle)
    p = out["fraud_probability"].to_numpy()
    assert ((0.0 <= p) & (p <= 1.0)).all() and set(out["is_fraud_pred"].unique()) <= {0, 1}
    if "decision" in out:
        assert set(out["decision"].unique()) <= {"legit", "review", "fraud"}
    again = score(df, bundle)
    assert np.array_equal(again["fraud_probability"].to_numpy(), p)  # deterministic
    assert matrix(bundle, df).shape == (len(df), len(bundle["columns"]))


@given(transactions(), st.sampled_from(["amount", "oldbalanceOrg", "newbalanceDest"]))
@settings(max_examples=30, deadline=None)
def test_schema_rejects_negatives_and_unknown_types(df, col):
    assert validate(df)["ok"]
    bad = df.copy(); bad.loc[bad.index[0], col] = -1.0
    assert not validate(bad)["ok"]
    worse = df.copy(); worse.loc[worse.index[0], "type"] = "WIRE"
    assert not validate(worse)["ok"]


def test_training_is_deterministic_for_a_seed(trained_workspace):
    from fraud_detection.lineage import model_fingerprint
    from fraud_detection.train import build_models, fit, load_split

    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val")
    prints = []
    for _ in range(2):
        m = build_models(pos_weight=1.0, seed=7)["hist_gradient_boosting"]
        fit(m, "hist_gradient_boosting", X_tr, y_tr, X_val, y_val)
        prints.append(model_fingerprint({"model": m, "columns": list(X_tr.columns)}))
    assert prints[0] == prints[1]
