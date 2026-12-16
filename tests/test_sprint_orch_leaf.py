"""Integration fix for A01-10 (docs/deep_methodology_audit.md, P6; docs/privacy_deep_audit.md section 12): the privacy
report recommended the random forest's leaf size by test PR-AUC and by the attack AUC measured against test frauds.
`privacy.leaf_sweep` now also records validation PR-AUC and the attack against validation frauds, and the
recommendation (`privacy.recommend_leaf`, used by `write_report`) reads only those; the test figures stay in the
table and the JSON as reported outcomes. Each test fails on the code before the fix."""

import re

import numpy as np
import pandas as pd
import pytest

from fraud_detection import privacy

# what models/privacy.json carried before the fix; model_card.py and threat_model.py read some of these
OLD_KEYS = ("min_samples_leaf", "test_pr_auc", "attack_auc_all", "attack_auc_fraud", "train_loss", "test_loss",
            "attack_auc_fraud_lo", "attack_auc_fraud_hi")
LEAVES = (1, 5, 20, 100)
# on validation, leaves 5 and 20 are within 0.005 of the best PR-AUC and 20 has the lower attack AUC: 20 is chosen
VAL_PR, VAL_ATT = [0.700, 0.760, 0.758, 0.720], [0.74, 0.75, 0.69, 0.62]


def _sweep(val_pr, val_att, test_pr, test_att) -> pd.DataFrame:
    """A leaf_sweep table with chosen figures (losses and intervals are filler)."""
    n = len(LEAVES)
    return pd.DataFrame({"min_samples_leaf": LEAVES, "test_pr_auc": test_pr, "attack_auc_all": [0.5] * n,
                         "attack_auc_fraud": test_att, "train_loss": [0.01] * n, "test_loss": [0.01] * n,
                         "attack_auc_fraud_lo": [0.0] * n, "attack_auc_fraud_hi": [1.0] * n,
                         "val_pr_auc": val_pr, "val_attack_auc_fraud": val_att})


def _report(sweep, tmp_path) -> str:
    path = tmp_path / "privacy.md"
    privacy.write_report(pd.DataFrame(), sweep, path=path)
    return path.read_text()


def _recommended(sweep, tmp_path) -> int:
    return int(re.search(r"leaf size (\d+) is", _report(sweep, tmp_path)).group(1))


def _test_rule(sweep) -> int:
    """The rule before the fix: near the best test PR-AUC, the lowest attack AUC against test frauds."""
    near = sweep[sweep.test_pr_auc >= sweep.test_pr_auc.max() - 0.005]
    return int(near.loc[near.attack_auc_fraud.idxmin()].min_samples_leaf)


def test_leaf_sweep_records_validation_figures_measured_on_the_validation_rows():
    rng = np.random.default_rng(6)
    n = 1500
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(0, 1.0, n) > 1.3).astype(int))
    tr, va, te = np.arange(900), np.arange(900, 1200), np.arange(1200, n)
    sweep = privacy.leaf_sweep(X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], X.iloc[te], y.iloc[te], leaves=(1, 50))
    assert set(OLD_KEYS) <= set(sweep.columns)
    # with the test rows passed as validation, the validation figures are the test figures bit for bit ...
    same = privacy.leaf_sweep(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], X.iloc[te], y.iloc[te], leaves=(1, 50))
    assert same.val_pr_auc.tolist() == same.test_pr_auc.tolist()
    assert same.val_attack_auc_fraud.tolist() == same.attack_auc_fraud.tolist()
    # ... with the validation rows they are not, and the test figures do not depend on the validation rows
    assert sweep.val_pr_auc.tolist() != sweep.test_pr_auc.tolist()
    assert sweep.val_attack_auc_fraud.tolist() != sweep.attack_auc_fraud.tolist()
    pd.testing.assert_frame_equal(sweep[list(OLD_KEYS)], same[list(OLD_KEYS)])


@pytest.mark.parametrize("test_pr, test_att", [
    ([0.80, 0.70, 0.70, 0.81], [0.60, 0.70, 0.75, 0.65]),  # test PR-AUC is best at leaf 100
    ([0.700, 0.760, 0.758, 0.720], [0.74, 0.60, 0.69, 0.62]),  # same PR-AUC; the test attack AUC is lowest at 5
], ids=["test-pr-auc-differs", "test-attack-auc-differs"])
def test_the_recommended_leaf_size_is_chosen_on_validation(tmp_path, test_pr, test_att):
    s = _sweep(VAL_PR, VAL_ATT, test_pr, test_att)
    assert _test_rule(s) != 20  # precondition: the test split would recommend another leaf size
    assert _recommended(s, tmp_path) == 20
    assert int(privacy.recommend_leaf(s).min_samples_leaf) == 20


def test_the_recommendation_moves_with_the_validation_figures(tmp_path):
    # a rule that ignored every column would pass the test above for one table; this one follows validation
    test = ([0.70, 0.70, 0.80, 0.70], [0.60, 0.70, 0.75, 0.65])
    assert _test_rule(_sweep(VAL_PR, VAL_ATT, *test)) == 20  # the test rule picks 20 for every table below
    assert _recommended(_sweep(VAL_PR, [0.74, 0.60, 0.69, 0.62], *test), tmp_path) == 5
    assert _recommended(_sweep([0.700, 0.700, 0.700, 0.760], VAL_ATT, *test), tmp_path) == 100
    assert _recommended(_sweep([0.760, 0.700, 0.700, 0.700], VAL_ATT, *test), tmp_path) == 1


def test_the_report_says_which_split_each_figure_comes_from(tmp_path):
    # on validation the largest leaves are as useful as the best; on test the smallest are best by far
    text = _report(_sweep([0.700, 0.760, 0.758, 0.757], [0.74, 0.75, 0.69, 0.70], [0.80, 0.70, 0.70, 0.70],
                          [0.60, 0.70, 0.75, 0.65]), tmp_path)
    assert "| 20 | 0.7580 | 0.690 | 0.7000 | 0.500 | 0.750 (0.000 to 1.000) | 0.0100 | 0.0100 |" in text
    assert ("On validation, the largest leaves cost nothing in utility (leaf size 100: PR-AUC 0.7570, within 0.005 of "
            "the best, 0.7600): leaf size 20 is the setting with the lowest attack AUC against validation frauds "
            "(0.690) among those within 0.005 PR-AUC of the best. The test split played no part in this choice; on "
            "it, leaf size 20 scores PR-AUC 0.7000 and attack AUC 0.750 against test frauds.") in text
    # and the other way round
    costly = _report(_sweep([0.760, 0.758, 0.700, 0.700], VAL_ATT, [0.70, 0.70, 0.70, 0.80], VAL_ATT), tmp_path)
    assert ("On validation, the largest leaves cost utility (leaf size 100: PR-AUC 0.7000 against 0.7600 for the "
            "best): leaf size 1 is the setting with the lowest attack AUC against validation frauds (0.740) among "
            "those within 0.005 PR-AUC of the best. Whether larger leaves are worth that cost is a policy "
            "question.") in costly


def test_no_leaf_size_is_recommended_without_validation_figures(tmp_path):
    test = ([0.80, 0.70, 0.70, 0.81], [0.60, 0.70, 0.75, 0.65])
    too_few = _sweep(VAL_PR, [np.nan] * len(LEAVES), *test)  # fewer than five validation frauds: no attack AUC
    recorded_before = too_few.drop(columns=["val_pr_auc", "val_attack_auc_fraud"])
    for s in (too_few, recorded_before):
        text = _report(s, tmp_path)
        assert "No leaf size is recommended" in text
        assert not re.search(r"leaf size \d+ is", text)  # and no fallback to the test split
        assert privacy.recommend_leaf(s) is None
