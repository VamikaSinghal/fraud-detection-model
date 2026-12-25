"""Sprint A01 (methodology audit, docs/deep_methodology_audit.md): regression tests for the bugs it fixed and strict
expected-failure tests for the open issues it found in files it does not own."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from fraud_detection import config, synth
from fraud_detection.features import engineer
from fraud_detection.sequence import add_account_history, add_history

ROOT = Path(__file__).resolve().parents[1]


def open_issue(reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"SPRINT-a01-methodology: {reason}")


def _common():
    spec = importlib.util.spec_from_file_location("a01_common", ROOT / "scripts/sprint/a01-methodology/common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ history causality
def test_prior_amount_does_not_depend_on_other_accounts():
    """The prior amount was the difference of two entries of one cumulative sum over every account, so a large
    transfer by another account (here a later one) rounded this account's history: 0.125 instead of 0.1."""
    df = pd.DataFrame({"step": [10, 1, 2], "nameDest": ["B", "A", "A"], "amount": [1e15, 0.1, 0.2]})
    out = add_history(df, "nameDest", "dest")
    assert out.loc[2, "dest_prior_amount"] == 0.1
    alone = add_history(df[df.nameDest == "A"], "nameDest", "dest")
    assert out.loc[[1, 2], "dest_prior_amount"].tolist() == alone["dest_prior_amount"].tolist()


def test_engineered_features_are_bit_identical_after_truncating_the_future():
    """Every engineered column of a row with step <= c is unchanged, bit for bit, when every row after c is removed.
    Before the fix 2,299 of 9,532 rows of the shipped synthetic file failed this at c = 24 (prior amount only)."""
    raw = synth.generate(20_000, 0.01, seed=5).drop(columns=config.LEAKAGE_COLS)
    # large turnover with cents a binary float cannot hold exactly makes cross-account rounding visible (whole-number
    # amounts would sum exactly and hide it); the unfixed code fails at every cut-off below
    raw["amount"] = (raw["amount"] * 1000).round(0) + 0.37
    full = engineer(add_account_history(raw))
    for cutoff in (50, 300, 600):
        part = engineer(add_account_history(raw[raw.step <= cutoff]))
        ref = full.loc[part.index, part.columns]
        for col in part.columns:
            assert np.array_equal(ref[col].to_numpy(), part[col].to_numpy()), (cutoff, col)


def test_history_ignores_labels_and_same_step_rows():
    raw = synth.generate(5_000, 0.02, seed=6).drop(columns=config.LEAKAGE_COLS)
    a = add_account_history(raw)
    shuffled = raw.copy(); shuffled[config.TARGET] = np.random.default_rng(0).permutation(raw[config.TARGET].values)
    b = add_account_history(shuffled)
    cols = [c for c in a.columns if "_prior_" in c]
    assert a[cols].equals(b[cols])
    # reversing file order changes no count (same-step rows never count as earlier, whatever their position) and
    # moves amounts only by the order of floating-point additions
    c = add_account_history(raw.iloc[::-1]).loc[raw.index]
    counts = [x for x in cols if "_txns" in x]
    assert a[counts].equals(c[counts])
    for x in set(cols) - set(counts):
        assert np.allclose(a[x], c[x], rtol=1e-12, atol=0)


# ------------------------------------------------------------------------------------------------ open issues
def _tiny_matrices(seed: int = 3):
    from fraud_detection.data import split
    from fraud_detection.features import to_matrix

    raw = synth.generate(6_000, 0.03, seed=seed).drop(columns=config.LEAKAGE_COLS)
    parts = [to_matrix(engineer(add_account_history(raw.loc[p.index]))) for p in split(raw, seed=seed)]
    cols = list(parts[0][0].columns)
    return [(X.reindex(columns=cols, fill_value=0).astype(float), y) for X, y in parts]


def _reverse(col: pd.Series) -> pd.Series:
    """The same values in the opposite order of merit: what the test split would have said with other labels."""
    return col.max() + col.min() - col


@open_issue("experiments.py:93 names the 'lowest cost' weighting scheme by TEST cost, so its recommendation "
            "changes when only the test split's results change")
def test_weighting_study_recommendation_does_not_depend_on_test_results(tmp_path):
    import re

    from sklearn.linear_model import LogisticRegression

    from fraud_detection import experiments

    (Xtr, ytr), (Xva, yva), (Xte, yte) = _tiny_matrices()
    w = experiments.weighting_study({"model": LogisticRegression(max_iter=200)}, Xtr, ytr, Xva, yva.to_numpy(), Xte,
                                    yte.to_numpy())
    if w.test_cost.nunique() < 2:  # reversing equal test results would not change a test-based winner
        pytest.fail("precondition: the tiny study's test costs are all equal")
    lc = pd.DataFrame({"fraction": [1.0], "n_train": [len(Xtr)], "n_fraud": [int(ytr.sum())], "val_pr_auc": [0.5],
                       "test_pr_auc": [0.5]})
    w_other = w.assign(test_cost=_reverse(w.test_cost))  # every column measured on validation is unchanged
    picks = []
    for frame, name in ((w, "a.md"), (w_other, "b.md")):
        experiments.write_report(frame, lc, "logistic_regression", path=tmp_path / name)
        picks.append(re.search(r"Lowest cost: \*\*(.+?)\*\*", (tmp_path / name).read_text()).group(1))
    assert picks[0] == picks[1], f"recommendation follows the test split: {picks}"


@open_issue("privacy.py picks the recommended leaf size by TEST PR-AUC and the test-based attack AUC "
            "(near_best / idxmin in write_report), so the recommendation changes when only test results change")
def test_privacy_leaf_recommendation_does_not_depend_on_test_results(tmp_path):
    import re

    from fraud_detection import privacy

    (Xtr, ytr), (Xva, yva), (Xte, yte) = _tiny_matrices()
    sweep = privacy.leaf_sweep(Xtr, ytr, Xva, yva, Xte, yte, leaves=(5, 50))
    if sweep.test_pr_auc.nunique() < 2 or sweep.attack_auc_fraud.nunique() < 2:
        pytest.fail("precondition: the two leaf sizes give equal test results")
    # both columns are measured on test rows (PR-AUC on test; attack AUC of train members against test non-members)
    other = sweep.assign(test_pr_auc=_reverse(sweep.test_pr_auc), attack_auc_fraud=_reverse(sweep.attack_auc_fraud))
    picks = []
    for frame, name in ((sweep, "a.md"), (other, "b.md")):
        privacy.write_report(pd.DataFrame(), frame, path=tmp_path / name)
        picks.append(re.search(r"leaf size (\d+) is", (tmp_path / name).read_text()).group(1))
    assert picks[0] == picks[1], f"recommendation follows the test split: {picks}"


# ------------------------------------------------------------------------------------------------ audit helpers
def test_fast_bootstrap_average_precision_matches_sklearn():
    common = _common()
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.05).astype(int)
    p = np.round(np.clip(y * 0.3 + rng.random(3000) * 0.7, 0, 1), 2)  # rounded: many ties
    ap = common.APBoot(y, p)
    for _ in range(5):
        w = common.row_counts(rng, len(y))
        assert ap.ap(ap.weights(w)) == pytest.approx(average_precision_score(y, p, sample_weight=w), abs=1e-12)
