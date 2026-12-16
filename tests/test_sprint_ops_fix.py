"""Regression tests for the corrections made to the a06-operations audit after its independent verification.

Three things the verifier found that the first version of the audit did not say, each now a number in a committed
table (docs/operational_realism_audit.md, sections 6.2, 6.7, 6.8 and 11):

- the "worst 28-day window" of the dynamic runs was a maximum over full windows that silently dropped the stream's
  final 12-day window; `analyze.window_peaks` now reports that window beside the peak;
- the pooled cost ratios ("about three times", "about half") hide months in which they do not hold;
  `analyze.per_month_ratios` writes the ratio of every month;
- the novelty review's reach on the constructed new fraud type depends on the five shared merchant accounts;
  `ops_sim.merchant_collusion` takes the pool size, and `novel_pool.py` measures the reach for other pools.

The tests of the stored tables need only the committed CSV files. Without the fixes the helper tests fail on a
missing function or argument and the table tests on a missing file or column."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection import config
from fraud_detection import ops_sim as ops

ROOT = Path(__file__).resolve().parents[1]  # not config.ROOT: other tests point that at a temporary workspace
SCRIPTS = ROOT / "scripts" / "sprint" / "a06-operations"
RES = ROOT / "experiments" / "results" / "a06-operations"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"a06_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def analyze():
    return _script("analyze")


def _frauds(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"step": np.arange(n), "type": "TRANSFER", "amount": rng.lognormal(9, 1, n),
                         "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": 1.0, "newbalanceOrig": 0.0,
                         "nameDest": [f"C{9000 + i}" for i in range(n)], "oldbalanceDest": 5.0, "newbalanceDest": 6.0,
                         config.TARGET: 1})


# --------------------------------------------------------------------------- the merchant pool of the new fraud type
def test_default_merchant_pool_draws_what_the_five_merchant_version_drew():
    """Every stored result was made with five shared merchants: the default must not move a single destination."""
    df = _frauds()
    got = ops.merchant_collusion(df, np.random.default_rng(7))
    pool = np.array([f"M{i}" for i in (1_999_000_000 + np.arange(5))])
    expected = np.random.default_rng(7).choice(pool, len(df))  # the line the first version of the function had
    assert ops.MERCHANT_POOL == 5
    assert got["nameDest"].tolist() == expected.tolist()
    assert (got["type"] == "PAYMENT").all() and (got[["oldbalanceDest", "newbalanceDest"]] == 0).all().all()
    assert got["amount"].equals(df["amount"]) and got["nameOrig"].equals(df["nameOrig"])


@pytest.mark.parametrize("n_merchants,distinct", [(1, 1), (5, 5), (50, None), (None, 40)])
def test_merchant_pool_size_changes_only_the_destination_accounts(n_merchants, distinct):
    df = _frauds()
    got = ops.merchant_collusion(df, np.random.default_rng(3), n_merchants)
    if distinct is not None:
        assert got["nameDest"].nunique() == distinct
    else:
        assert 5 < got["nameDest"].nunique() <= n_merchants
    assert got["nameDest"].str.startswith("M").all()
    same = [c for c in df.columns if c not in ("type", "nameDest", "oldbalanceDest", "newbalanceDest")]
    pd.testing.assert_frame_equal(got[same], df[same])
    reference = ops.merchant_collusion(df, np.random.default_rng(3))
    pd.testing.assert_frame_equal(got.drop(columns="nameDest"), reference.drop(columns="nameDest"))


def test_merchant_pool_must_be_positive():
    with pytest.raises(ValueError, match="n_merchants"):
        ops.merchant_collusion(_frauds(), np.random.default_rng(0), 0)


def test_static_study_picks_the_same_frauds_whatever_the_pool():
    """`_with_collusion` converts the same frauds for every pool size, so the pools are compared on equal terms."""
    from fraud_detection import synth

    static = _script("static_policies")
    base = synth.generate(3000, 0.05, seed=5).drop(columns=config.LEAKAGE_COLS)
    from fraud_detection.sequence import add_account_history

    base = add_account_history(base)
    five, own = static._with_collusion(base, 11), static._with_collusion(base, 11, None)
    assert (five["archetype"] == own["archetype"]).all()
    nov = (five["archetype"] == "merchant_collusion").to_numpy()
    assert nov.sum() > 20 and five.loc[nov, "nameDest"].nunique() <= 5
    assert own.loc[nov, "nameDest"].nunique() == nov.sum()
    assert five.loc[~nov, "nameDest"].equals(own.loc[~nov, "nameDest"])


def test_stored_merchant_pool_table_says_what_the_document_says():
    """Section 6.7: with five shared merchants 51-58% of the new type's frauds reach review; with 50 merchants or one
    per fraud 36-41%; the value reaching review stays at 85% or more, and the rules with a novelty review still cost
    under a third of the plain threshold."""
    t = pd.read_csv(RES / "verification" / "novel_merchant_pool.csv")
    assert sorted(t.month.unique()) == [3001, 3002, 3003] and len(t) == 9
    five, other = t[t.merchants == "5"], t[t.merchants != "5"]
    comp = pd.read_csv(RES / "static" / "composition.csv")
    comp = comp[(comp.scenario == "novel") & (comp.rule == "deployed_fifo")].set_index("month")
    assert five.set_index("month").novel_sent_to_review.to_dict() == comp.novel_frauds_review.astype(int).to_dict()
    assert five.novel_review_share.between(0.51, 0.585).all()
    assert other.novel_review_share.between(0.36, 0.41).all()
    assert five.novel_value_share_in_review.min() > 0.91 and other.novel_value_share_in_review.between(0.85, 0.91).all()
    # the same frauds, before they were made PAYMENTs to merchants: a quarter to a third were already flagged
    assert t.same_frauds_ood_flagged_before_conversion.between(0.26, 0.30).all()
    assert (t.novel_median_amount > 20 * t.legit_payment_median_amount).all()
    for pol in ("deployed_risk", "escalate_risk"):
        assert (t[f"money_cost_{pol}"] < 0.45 * t.money_cost_threshold).all()
    assert (other.groupby("merchants").money_cost_deployed_risk.mean() > five.money_cost_deployed_risk.mean()).all()


# --------------------------------------------------------------------------- the final, short window of a dynamic run
def _windows(counts, starts=(60, 88, 116, 144, 172, 200, 228)):
    return pd.DataFrame({"window_start": starts, "false_declines": counts})


def test_window_peaks_reports_the_short_final_window_beside_the_peak(analyze):
    """A run whose worst days are its last twelve: the full-window peak alone would report 53."""
    out = analyze.window_peaks(_windows([52, 46, 50, 42, 53, 53, 59]))
    assert out["peak_window_false_declines"] == 53  # full windows only, as before
    assert out["final_window_days"] == 12 and out["final_window_false_declines"] == 59
    assert out["final_window_false_declines_per_28_days"] == pytest.approx(59 * 28 / 12, abs=0.05)
    assert out["peak_rate_false_declines_per_window"] == pytest.approx(137.7, abs=0.05)


def test_window_peaks_keeps_the_full_window_peak_when_the_final_window_is_quiet(analyze):
    out = analyze.window_peaks(_windows([65, 47, 69, 83, 48, 53, 18]).sample(frac=1, random_state=0))
    assert out["peak_window_false_declines"] == 83 and out["final_window_false_declines"] == 18
    assert out["peak_rate_false_declines_per_window"] == 83


def test_window_peaks_with_a_stream_that_ends_on_a_full_window(analyze):
    out = analyze.window_peaks(_windows([5, 9, 7], starts=(0, 28, 56)), stream_days=84)
    assert out["peak_window_false_declines"] == 9 and out["final_window_days"] == 28
    assert out["final_window_false_declines"] == 7 and out["peak_rate_false_declines_per_window"] == 9


@pytest.mark.parametrize("folder", ["summary", "summary_merged"])
def test_stored_final_windows_agree_with_the_run_files(folder):
    """D1_per_seed carries the final 12-day window, and it is the run file's last window, for both sets of runs."""
    per_seed = pd.read_csv(RES / folder / "D1_per_seed.csv").set_index(["config", "seed"])
    dyn = RES / folder.replace("summary", "dynamic")
    runs = pd.concat([pd.read_csv(dyn / "d1_runs.csv"), pd.read_csv(dyn / "d3_runs.csv")], ignore_index=True)
    assert (per_seed.final_window_days == 12).all()
    last = runs[runs.window_start == 228].set_index(["config", "seed"]).false_declines
    full = runs[runs.window_start < 228].groupby(["config", "seed"]).false_declines.max()
    assert len(per_seed) >= 36 and set(per_seed.index) <= set(last.index)
    assert per_seed.final_window_false_declines.to_dict() == last.loc[per_seed.index].astype(int).to_dict()
    assert per_seed.peak_window_false_declines.to_dict() == full.loc[per_seed.index].astype(int).to_dict()


def test_matured_labels_were_not_bounded_by_eighty_false_declines():
    """The claim the verifier refuted ("at most 80 in any window"): the first set's seed 0 has 59 false declines in the
    final 12 days (138 per 28 days), the second set's seed 2 has a full window of 102."""
    first = pd.read_csv(RES / "summary" / "D1_per_seed.csv").set_index(["config", "seed"]).sort_index()
    second = pd.read_csv(RES / "summary_merged" / "D1_per_seed.csv").set_index(["config", "seed"]).sort_index()
    m = "bank_delay30_matured"
    assert first.loc[m].peak_window_false_declines.tolist() == [53, 80, 72]
    assert first.loc[m].final_window_false_declines.tolist() == [59, 19, 26]
    assert second.loc[m].peak_window_false_declines.tolist() == [54, 58, 102]
    assert second.loc[m].final_window_false_declines.tolist() == [25, 19, 31]
    # ... and not a runaway either: every bank-label run is an order of magnitude above it
    for t in (first, second):
        bank = t.loc[["bank_delay7", "bank_delay30", "bank_delay60"]].peak_window_false_declines
        assert bank.min() > 6 * t.loc[m].peak_rate_false_declines_per_window.max()
        assert t.loc["oracle"].peak_rate_false_declines_per_window.max() <= 84


# --------------------------------------------------------------------------- pooled ratios against single months
def test_per_month_ratios_on_a_toy_table(analyze):
    daily = pd.DataFrame([
        {"scenario": "base", "cost_model": "money", "policy": p, "overflow_rule": "allow", "month": m, "day": d,
         "cost": c}
        for p, costs in (("a", {1: (3.0, 5.0), 2: (1.0, 1.0)}), ("b", {1: (1.0, 1.0), 2: (10.0, 30.0)}))
        for m, per_day in costs.items() for d, c in enumerate(per_day)])
    t = analyze.per_month_ratios(daily, [("a", "b", "allow", "allow")], cost_models=("money",))
    assert t.month.tolist() == [1, 2]
    assert t.ratio.tolist() == pytest.approx([4.0, 0.05])
    assert t.pooled_ratio.tolist() == pytest.approx([10 / 42] * 2)  # "a costs a quarter of b": false in month 1
    assert t.months_a_cheaper.tolist() == [1, 1] and t.months.tolist() == [2, 2]


def test_stored_per_month_ratios_say_what_the_document_says():
    """Section 6.2: pooled, the deployed rule costs 3.08 times the plain threshold in money, but in month 1006 the
    threshold was the dearer rule; the expected-loss rule's pooled 0.47 is 0.68-0.94 in five months of seven."""
    t = pd.read_csv(RES / "summary" / "T3_per_month.csv")
    paired = pd.read_csv(RES / "summary" / "T3_paired.csv")

    def rows(a, oa, cm):
        return t[(t.a == a) & (t.overflow_a == oa) & (t.b == "threshold") & (t.cost_model == cm)].set_index("month")

    dep = rows("deployed_risk", "fallback", "money")
    assert len(dep) == 7 and dep.pooled_ratio.iloc[0] == pytest.approx(3.08, abs=0.005)
    assert dep.ratio.round(2).tolist() == [7.59, 4.81, 8.20, 5.06, 4.56, 0.88, 2.18]
    assert (dep.ratio < 1).sum() == 1 and dep.ratio.idxmin() == 1006
    stored = paired[(paired.a == "deployed_risk") & (paired.b == "threshold") & (paired.overflow_a == "fallback")
                    & (paired.cost_model == "money") & (paired.scenario == "base") & paired.excluded.isna()]
    assert stored.ratio.iloc[0] == pytest.approx(dep.pooled_ratio.iloc[0])
    assert (rows("deployed_risk", "fallback", "count").ratio > 1).all()  # under count costs: dearer in 7 of 7
    assert (rows("deployed_fifo", "allow", "money").ratio > 1.5).all()  # arrival order with release: 7 of 7
    el = rows("expected_loss", "fallback", "money")
    assert el.pooled_ratio.iloc[0] == pytest.approx(0.465, abs=0.001) and (el.ratio < 1).all()
    assert el.ratio.round(2).tolist() == [0.94, 0.79, 0.68, 0.81, 0.69, 0.25, 0.37]
    assert el.ratio.round(2).between(0.68, 0.94).sum() == 5


# --------------------------------------------------------------------------- the document's file:line references
def test_override_reference_points_at_the_override():
    """The audit cites the OOD override by file and line (the first version cited lines that a merge had moved).
    The cited lines must hold the override: the comment and the `np.where` that turns a decision into a review."""
    import re

    doc = (ROOT / "docs" / "operational_realism_audit.md").read_text()
    tests = Path(__file__).with_name("test_sprint_ops.py").read_text()
    source = (ROOT / "src" / "fraud_detection" / "predict.py").read_text().splitlines()
    cited = set(re.findall(r"predict\.py:(\d+)-(\d+)", doc + tests))
    assert cited, "the document no longer cites predict.py by line"
    override = [i for i, line in enumerate(source, 1) if "novelty overrides either automatic decision" in line]
    where = [i for i, line in enumerate(source, 1) if 'np.where(is_ood, "review"' in line]
    if not override or not where:
        pytest.skip("predict.score no longer has the override in this form; update the document's reference by hand")
    holds = [(a, b) for a, b in cited if int(a) <= override[0] and where[0] <= int(b)]
    assert holds, f"the override is at predict.py:{override[0]}-{where[0]}; the document cites {sorted(cited)}"
    # every cited range must at least touch the decision path (the calibrated decision and the override)
    decide = next(i for i, line in enumerate(source, 1) if "decide(" in line and "import" not in line)
    assert all(int(a) <= where[0] and int(b) >= decide for a, b in cited), sorted(cited)
