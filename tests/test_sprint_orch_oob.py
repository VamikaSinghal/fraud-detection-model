"""Regression tests for the orchestrator's fix of privacy finding P-09 (docs/privacy_deep_audit.md): a member of the
bootstrap ensemble (uncertainty.train_ensemble) that early-stops on a hold-out now stops on its out-of-bag rows, with
the class weights its fitted rows carry, instead of on a tenth of its own resample. The pinned test
tests/test_sprint_privacy.py::test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to checks the rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection import train, uncertainty


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + 0.5 * X["b"] + rng.normal(0, 1, n) > 2.5).astype(int))  # about 3% positives
    return X, y


def _resamples(n, k, seed):
    """The bootstrap draws train_ensemble makes for its k members."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(k)]


def test_members_stop_on_the_class_weighted_loss_of_their_out_of_bag_rows():
    # The stopping rule's last recorded score is the loss of the final model on the rows it stopped on. It must be the
    # class-weighted loss on the member's out-of-bag rows: on the old code it is the loss on a tenth of the resample,
    # and without the out-of-bag class weights it is the unweighted loss.
    X, y = _data()
    base = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.3, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=5, class_weight="balanced",
                                          random_state=0)
    members = uncertainty.train_ensemble({"name": "hist_gradient_boosting", "model": base}, X, y, X, y, k=2, seed=3)
    for member, idx in zip(members, _resamples(len(X), 2, 3), strict=True):
        oob = np.setdiff1d(np.arange(len(X)), idx)
        y_in, y_oob = y.to_numpy()[idx], y.to_numpy()[oob]
        w = len(y_in) / (2 * np.bincount(y_in))  # "balanced", from the labels the member is fitted to
        raw = member.decision_function(X.iloc[oob])
        loss = np.logaddexp(0, raw) - y_oob * raw  # log loss from the raw score
        weighted = np.average(loss, weights=w[y_oob])
        assert abs(loss.mean() - weighted) > 0.01 * weighted  # the two candidates are far apart on these rows
        assert len(member.validation_score_) == member.n_iter_ + 1
        assert -member.validation_score_[-1] == pytest.approx(weighted, rel=1e-9)


def test_each_member_is_fitted_to_its_usual_resample_and_stops_on_the_rest():
    # The resamples are drawn as before (the privacy study replays them to tell in-bag from out-of-bag rows), each
    # member is fitted to all of its resample, and it is given every row its resample left out to stop on.
    X, y = _data(n=1500)
    fits = []

    class Recorded(HistGradientBoostingClassifier):
        def fit(self, X, y, sample_weight=None, **kw):
            fits.append((X.index.to_numpy(), None if kw.get("X_val") is None else kw["X_val"].index.to_numpy()))
            return super().fit(X, y, sample_weight, **kw)

    base = Recorded(max_iter=20, early_stopping=True, n_iter_no_change=3, random_state=0)
    members = uncertainty.train_ensemble({"name": "hist_gradient_boosting", "model": base}, X, y, X, y, k=3, seed=7)
    assert [m.random_state for m in members] == [7, 8, 9]
    for (fitted, held), idx in zip(fits, _resamples(len(X), 3, 7), strict=True):
        assert np.array_equal(fitted, idx)
        assert held is not None and np.array_equal(held, np.setdiff1d(np.arange(len(X)), idx))


@pytest.mark.parametrize("name, model", [
    ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=60, learning_rate=0.3, early_stopping=False)),
    # stops on its training loss: nothing held out, nothing to replace
    ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=60, learning_rate=0.3, early_stopping=True,
                                                              validation_fraction=None, n_iter_no_change=3)),
    # 'auto' turns early stopping on only above 10,000 rows
    ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=60, learning_rate=0.3, early_stopping="auto")),
    ("random_forest", RandomForestClassifier(n_estimators=10, max_depth=4, n_jobs=1)),
    ("logistic_regression", make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))),
], ids=["hgb_no_early_stopping", "hgb_stops_on_training_loss", "hgb_auto_small", "forest", "logistic"])
def test_members_that_hold_no_fit_rows_out_are_fitted_as_before(name, model):
    X, y = _data()
    members = uncertainty.train_ensemble({"name": name, "model": model}, X, y, X, y, k=2, seed=4)
    for i, (member, idx) in enumerate(zip(members, _resamples(len(X), 2, 4), strict=True)):
        before = clone(model)
        if hasattr(before, "random_state"):
            before.set_params(random_state=4 + i)
        train.fit(before, name, X.iloc[idx], y.iloc[idx], X, y)
        assert np.array_equal(before.predict_proba(X), member.predict_proba(X))
