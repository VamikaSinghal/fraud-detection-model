"""Baselines the shipped model has to beat, and the paired evaluation that compares them with it.

Question: does the system's complexity (a tuned HistGradientBoosting on 28 engineered features, account history
included) buy anything over simple models? A number such as "test PR-AUC 0.889" says nothing until it is set next to
what a constant, a hand-written rule, a logistic regression or an off-the-shelf forest gets on the same rows.

What is here:

- `PREDICATES`: boolean red flags on the engineered matrix, written from PaySim folklore (transfer or cash-out, the
  origin drained, the destination's balance did not move, the origin's books balance), not fitted to anything.
- `REGISTRY`: name -> `Baseline` (family, description, factory). Trivial scores (majority, random), fixed rules and
  rule counts, a cost-aware rule search (the conjunction of up to three predicates that minimises
  `10 * FN + FP` on the training rows), a points scorecard over the predicates, logistic regression with and without
  log scaling, depth-limited trees, random forest, extra trees, HistGradientBoosting untuned and tuned (the shipped
  configuration), XGBoost when its native library loads, and the tuned HistGradientBoosting without the history,
  balance-error or absolute-time features. Every estimator takes the engineered matrix (`features.to_matrix(
  features.engineer(df))`, a DataFrame) and implements `fit` / `predict_proba`, so a fitted baseline wrapped in a
  bundle is scored by `features.proba` like the shipped model (the attacks in `adversarial.py` need that).
- Operating points chosen on validation only: the cost threshold (`cost_threshold`, which unlike
  `evaluate.tune_threshold` may also choose to flag nothing) and thresholds for a target false-positive rate
  (`fpr_threshold`, tie-aware, so a rule that cannot reach the target flags nothing rather than overshooting).
- `paired_bootstrap`: differences against a reference model on the same resampled test rows (PR-AUC, recall at each
  validation-chosen threshold, cost), and `attacked_frames` / `caught` for the attacks of `adversarial.py` on any
  model family.

What it does not do: it reads no files and decides nothing; the experiment scripts under
`scripts/sprint/a18-baselines/` run it, and `docs/baseline_comparison.md` reports it. All conclusions drawn with it in
this repository are about the SYNTHETIC PaySim-shaped generator (`synth.py`), which writes the folklore red flags into
its frauds; a rule that matches them is therefore unusually strong here.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from fraud_detection import config
from fraud_detection.stats import RankedScores, bootstrap_p_value

CENT = 0.005  # half a cent: balances and amounts are written to the cent

# feature groups removed by the ablation baselines (names as `features.engineer` writes them)
HISTORY_FEATURES = ("dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h", "orig_prior_txns",
                    "orig_prior_amount", "orig_prior_txns_24h", "destIsNew")  # destIsNew = (dest_prior_txns == 0)
BALANCE_ERROR_FEATURES = ("errorBalanceOrig", "errorBalanceDest", "deltaOrig", "deltaDest", "origEmptiedOut")
ABSOLUTE_TIME_FEATURES = ("step", "dayOfMonth")  # hourOfDay is kept: it is periodic, not an index (AUD-07)
LINEAR_FEATURES = ("logAmount", "hourOfDay", "step", "dayOfMonth")  # left unlogged by `SignedLog1p`

REFERENCE = "hgb_tuned"  # the shipped configuration: train.py's HistGradientBoosting + models/tuned_params.json


# ------------------------------------------------------------------------------------------------ red flags
def _col(X: pd.DataFrame, name: str) -> np.ndarray:
    """A column as floats; a one-hot column that is absent (the type never occurs) is all zeros."""
    return X[name].to_numpy(dtype=float) if name in X.columns else np.zeros(len(X))


def _amount_at_least(v: float) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda X: _col(X, "amount") >= v


PREDICATES: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    # the two types through which PaySim fraud leaves the system
    "out_type": lambda X: (_col(X, "type_TRANSFER") + _col(X, "type_CASH_OUT")) > 0,
    "transfer": lambda X: _col(X, "type_TRANSFER") > 0,
    # the transfer sends the whole balance (amount == oldbalanceOrg, to the cent)
    "drained": lambda X: (np.abs(_col(X, "amount") - _col(X, "oldbalanceOrg")) <= CENT) & (_col(X, "amount") > 0),
    "half_or_more": lambda X: (_col(X, "oldbalanceOrg") > 0) & (_col(X, "amount") >= 0.5 * _col(X, "oldbalanceOrg")),
    "origin_emptied": lambda X: (np.abs(_col(X, "newbalanceOrig")) <= CENT) & (_col(X, "oldbalanceOrg") > 0),
    # errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg: does the origin's ledger add up?
    "origin_error": lambda X: np.abs(_col(X, "errorBalanceOrig")) > CENT,
    "origin_consistent": lambda X: np.abs(_col(X, "errorBalanceOrig")) <= CENT,
    # money left the origin but the destination's balance did not move ("money disappeared")
    "dest_unchanged": lambda X: ((np.abs(_col(X, "newbalanceDest") - _col(X, "oldbalanceDest")) <= CENT)
                                 & (_col(X, "amount") > 0)),
    "dest_error": lambda X: np.abs(_col(X, "errorBalanceDest")) > CENT,
    "not_merchant": lambda X: _col(X, "destIsMerchant") <= 0,
    "amount_ge_1k": _amount_at_least(1_000),
    "amount_ge_10k": _amount_at_least(10_000),
    "amount_ge_100k": _amount_at_least(100_000),
}
# candidates for the cost-aware rule search: everything except exact complements of another predicate
SEARCH_PREDICATES = tuple(p for p in PREDICATES if p != "origin_error")

# Added AFTER the twelve cells had been computed, so that the "does the model beat a 2-3 rule heuristic" question is
# asked of the strongest hand rules already published for this generator, not only of the folklore rules above: the
# data-realism audit's zero-false-positive identity R_dest (DR-01: a FUNDED destination whose balance did not move)
# and its hand rule H1 (TRANSFER/CASH_OUT, at least half of a funded balance, exact origin debit, destination
# unchanged). Kept out of PREDICATES so the registered scorecard and cost-rule search are unchanged.
POSTHOC_PREDICATES: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "dest_funded_unchanged": lambda X: ((_col(X, "oldbalanceDest") > CENT)
                                        & (np.abs(_col(X, "newbalanceDest") - _col(X, "oldbalanceDest")) <= CENT)),
    "h1": lambda X: (PREDICATES["out_type"](X) & PREDICATES["half_or_more"](X) & PREDICATES["origin_consistent"](X)
                     & PREDICATES["dest_unchanged"](X)),
}


def predicate_matrix(X: pd.DataFrame, names=tuple(PREDICATES)) -> np.ndarray:
    """Boolean matrix, one column per predicate."""
    return np.column_stack([PREDICATES[n](X) for n in names])


def e21_rule(X: pd.DataFrame) -> np.ndarray:
    """The earlier audit's two-line hand rule (scripts/audit_reproduce.py E21): transfer or cash-out from a funded
    origin, at least half its balance, and the destination unchanged or the origin left at zero."""
    p = PREDICATES
    return (p["out_type"](X) & (_col(X, "oldbalanceOrg") > 0) & p["half_or_more"](X)
            & (p["dest_unchanged"](X) | (np.abs(_col(X, "newbalanceOrig")) <= CENT)))


# ------------------------------------------------------------------------------------------------ estimators
class _Fixed(ClassifierMixin, BaseEstimator):
    """Shared plumbing for scores that are not fitted: `fit` records the classes only."""

    def fit(self, X, y=None, sample_weight=None):
        self.classes_ = np.array([0, 1])
        return self

    def _score(self, X) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_proba(self, X):
        s = np.asarray(self._score(X), dtype=float)
        return np.column_stack([1.0 - s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class MajorityClass(_Fixed):
    """Always 'legit': a constant score of 0. PR-AUC equals the fraud rate; the cost rule flags nothing."""

    def _score(self, X):
        return np.zeros(len(X))


class RandomScore(_Fixed):
    """Uniform random scores; a fresh row's score depends only on `random_state` and its position in the batch."""

    def __init__(self, random_state: int = 0):
        self.random_state = random_state

    def _score(self, X):
        return np.random.default_rng(self.random_state).random(len(X))


class RuleCount(_Fixed):
    """Share of `rules` (predicate names) a row satisfies, zero unless every `gate` predicate holds.

    One rule gives a 0/1 flag; k rules give k + 1 levels, so the count ranks rows and a threshold on it is chosen on
    validation like any score. `rules` may also name `"e21"`, the earlier audit's composite rule."""

    def __init__(self, rules: tuple[str, ...] = (), gate: tuple[str, ...] = ()):
        self.rules = rules
        self.gate = gate

    def _truth(self, X, name):
        if name == "e21":
            return e21_rule(X)
        return PREDICATES[name](X) if name in PREDICATES else POSTHOC_PREDICATES[name](X)

    def _score(self, X):
        if not self.rules:
            raise ValueError("RuleCount needs at least one rule")
        s = np.mean([self._truth(X, r) for r in self.rules], axis=0)
        for g in self.gate:
            s = s * self._truth(X, g)
        return s


class CostAwareRule(ClassifierMixin, BaseEstimator):
    """The conjunction of at most `max_terms` predicates with the lowest `c_fn * FN + c_fp * FP` on the training rows
    (flagging nothing is a candidate too). Ties go to fewer terms, then to the first in enumeration order.

    Selecting on the training split keeps validation free for the threshold-type choices of the other models; with
    ~300 candidates and ~270 training frauds the search has little room to overfit (its validation cost is reported
    next to its test cost)."""

    def __init__(self, max_terms: int = 3, candidates: tuple[str, ...] = SEARCH_PREDICATES,
                 c_fn: float = config.COST_FALSE_NEGATIVE, c_fp: float = config.COST_FALSE_POSITIVE):
        self.max_terms = max_terms
        self.candidates = candidates
        self.c_fn = c_fn
        self.c_fp = c_fp

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y).astype(bool)
        P = predicate_matrix(X, self.candidates)
        n_pos = int(y.sum())
        best = (self.c_fn * n_pos, 0, ())  # flag nothing
        for k in range(1, self.max_terms + 1):
            for combo in itertools.combinations(range(len(self.candidates)), k):
                flag = P[:, list(combo)].all(axis=1)
                tp = int((flag & y).sum())
                fp = int(flag.sum()) - tp
                cost = self.c_fn * (n_pos - tp) + self.c_fp * fp
                if cost < best[0]:
                    best = (cost, k, combo)
        self.train_cost_ = float(best[0])
        self.rule_ = tuple(self.candidates[i] for i in best[2])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = (predicate_matrix(X, self.rule_).all(axis=1) if self.rule_ else np.zeros(len(X), bool)).astype(float)
        return np.column_stack([1.0 - s, s])


class PredicateScorecard(ClassifierMixin, BaseEstimator):
    """Logistic regression on the 0/1 red flags: a points scorecard with at most 2^k distinct scores."""

    def __init__(self, names: tuple[str, ...] = tuple(PREDICATES), C: float = 1.0):
        self.names = names
        self.C = C

    def fit(self, X, y, sample_weight=None):
        self.model_ = LogisticRegression(class_weight="balanced", C=self.C, max_iter=2000)
        self.model_.fit(predicate_matrix(X, self.names).astype(float), np.asarray(y), sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(predicate_matrix(X, self.names).astype(float))


class SignedLog1p(TransformerMixin, BaseEstimator):
    """sign(x) * log1p(|x|) on every column except `linear` ones: monetary amounts span six orders of magnitude, and
    a linear model on raw balances is dominated by a handful of huge rows."""

    def __init__(self, linear: tuple[str, ...] = LINEAR_FEATURES):
        self.linear = linear

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.log_mask_ = np.array([c not in self.linear for c in self.columns_])
        return self

    def transform(self, X):
        A = np.asarray(X[self.columns_], dtype=float).copy()
        A[:, self.log_mask_] = np.sign(A[:, self.log_mask_]) * np.log1p(np.abs(A[:, self.log_mask_]))
        return A


class DropColumns(ClassifierMixin, BaseEstimator):
    """Fit and score `estimator` without the named columns (an ablation that leaves everything else unchanged)."""

    def __init__(self, estimator=None, drop: tuple[str, ...] = ()):
        self.estimator = estimator
        self.drop = drop

    def _x(self, X):
        return X.drop(columns=[c for c in self.drop if c in X.columns])

    def fit(self, X, y, **fit_params):
        self.dropped_ = [c for c in self.drop if c in X.columns]
        self.estimator_ = clone(self.estimator).fit(self._x(X), y, **fit_params)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(self._x(X))

    @property
    def n_iter_(self):
        return getattr(self.estimator_, "n_iter_", None)


def xgboost_status() -> tuple[bool, str]:
    """(loads, reason). The venv's xgboost wheel needs libomp.dylib, which this machine does not have, so the
    project's `train.HAS_XGB` is False; `scripts/sprint/a18-baselines` can run it with scikit-learn's bundled copy."""
    try:
        import xgboost  # noqa: F401
    except Exception as exc:  # XGBoostError is a ValueError; a missing package an ImportError
        first = str(exc).strip().splitlines()
        return False, f"{type(exc).__name__}: {first[0] if first else ''}"[:300]
    return True, "loads"


class XGBEarlyStopping(ClassifierMixin, BaseEstimator):
    """train.py's XGBoost configuration, but early-stopped on a stratified 10% of the TRAINING rows (as the
    HistGradientBoosting does) instead of on the validation split that then picks the threshold (A01-12)."""

    def __init__(self, n_estimators=1000, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                 early_stopping_rounds=50, validation_fraction=0.1, n_jobs=2, random_state=config.SEED):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        from xgboost import XGBClassifier

        y = np.asarray(y).astype(int)
        X_fit, X_es, y_fit, y_es = train_test_split(X, y, test_size=self.validation_fraction, stratify=y,
                                                    random_state=self.random_state)
        pos_weight = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree, scale_pos_weight=pos_weight,
            eval_metric="aucpr", early_stopping_rounds=self.early_stopping_rounds, tree_method="hist",
            n_jobs=self.n_jobs, random_state=self.random_state)
        self.model_.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        self.classes_ = self.model_.classes_
        self.n_iter_ = int(self.model_.best_iteration) + 1
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


# ------------------------------------------------------------------------------------------------ registry
@dataclass(frozen=True)
class Baseline:
    name: str
    family: str
    description: str
    factory: Callable[[int, dict], object]  # (seed, tuned HGB params) -> unfitted estimator
    requires: str = ""


def _project_models(seed: int) -> dict:
    from fraud_detection.train import build_models

    models = build_models(pos_weight=1.0, seed=seed)  # pos_weight only reaches xgboost, which is not used from here
    models["random_forest"].set_params(n_jobs=3)  # the machine is shared; the forest is identical otherwise
    return models


def _hgb(seed: int, params: dict | None = None, **overrides):
    m = _project_models(seed)["hist_gradient_boosting"]
    if params:
        m.set_params(**params)
    if overrides:
        m.set_params(**overrides)
    return m


def _register(*baselines: Baseline) -> dict[str, Baseline]:
    return {b.name: b for b in baselines}


REGISTRY: dict[str, Baseline] = _register(
    Baseline("majority", "trivial", "constant score 0: every transaction legit", lambda s, t: MajorityClass()),
    Baseline("random", "trivial", "uniform random score", lambda s, t: RandomScore(random_state=s)),
    Baseline("rule_drain", "rule", "TRANSFER/CASH_OUT and amount == oldbalanceOrg (origin drained)",
             lambda s, t: RuleCount(rules=("drained",), gate=("out_type",))),
    Baseline("rule_origin_error", "rule", "errorBalanceOrig != 0 (the origin's books do not balance), as folklore "
             "states it", lambda s, t: RuleCount(rules=("origin_error",))),
    Baseline("rule_dest_unchanged", "rule", "TRANSFER/CASH_OUT and the destination balance did not move",
             lambda s, t: RuleCount(rules=("dest_unchanged",), gate=("out_type",))),
    Baseline("rule_e21", "rule", "the earlier audit's hand rule (E21): funded origin, >= half its balance, "
             "destination unchanged or origin left at zero", lambda s, t: RuleCount(rules=("e21",))),
    Baseline("heuristic_2rule", "rule", "TRANSFER/CASH_OUT gate; count of {drained, destination unchanged}",
             lambda s, t: RuleCount(rules=("drained", "dest_unchanged"), gate=("out_type",))),
    Baseline("heuristic_3rule", "rule", "TRANSFER/CASH_OUT gate; count of {>= half the balance, destination "
             "unchanged, origin's books balance}",
             lambda s, t: RuleCount(rules=("half_or_more", "dest_unchanged", "origin_consistent"), gate=("out_type",))),
    Baseline("cost_rule", "rule", "conjunction of <= 3 red flags minimising 10*FN + FP on the training rows",
             lambda s, t: CostAwareRule()),
    Baseline("rule_scorecard", "linear", "logistic regression on the 13 0/1 red flags (points scorecard)",
             lambda s, t: PredicateScorecard()),
    Baseline("logreg_project", "linear", "train.py's logistic regression: standardised raw features, C=0.5, "
             "balanced", lambda s, t: _project_models(s)["logistic_regression"]),
    Baseline("logreg_log", "linear", "signed log1p of money and counts, standardised, C=1, balanced",
             lambda s, t: make_pipeline(SignedLog1p(), StandardScaler(),
                                        LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000))),
    Baseline("tree_depth3_balanced", "tree", "decision tree, depth 3, balanced class weights, >= 20 rows per leaf",
             lambda s, t: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced",
                                                 random_state=s)),
    Baseline("tree_depth6_balanced", "tree", "decision tree, depth 6, balanced class weights, >= 20 rows per leaf",
             lambda s, t: DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced",
                                                 random_state=s)),
    Baseline("tree_depth3_unweighted", "tree", "decision tree, depth 3, no class weights, >= 20 rows per leaf",
             lambda s, t: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=s)),
    Baseline("tree_depth6_unweighted", "tree", "decision tree, depth 6, no class weights, >= 20 rows per leaf",
             lambda s, t: DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=s)),
    Baseline("random_forest", "ensemble", "train.py's random forest: 150 trees, depth 14, leaf 5, "
             "balanced_subsample", lambda s, t: _project_models(s)["random_forest"]),
    Baseline("extra_trees", "ensemble", "extra trees with the forest's settings",
             lambda s, t: ExtraTreesClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                               class_weight="balanced_subsample", n_jobs=3, random_state=s)),
    Baseline("hgb_default", "boosting", "train.py's HistGradientBoosting without models/tuned_params.json",
             lambda s, t: _hgb(s)),
    Baseline("hgb_tuned", "boosting", "the shipped configuration: train.py's HistGradientBoosting + "
             "models/tuned_params.json", lambda s, t: _hgb(s, t)),
    Baseline("xgboost", "boosting", "train.py's XGBoost settings, early-stopped on 10% of the training rows",
             lambda s, t: XGBEarlyStopping(random_state=s), requires="xgboost"),
    Baseline("hgb_tuned_no_history", "ablation", "hgb_tuned without the six account-history counts and destIsNew",
             lambda s, t: DropColumns(_hgb(s, t), HISTORY_FEATURES)),
    Baseline("hgb_tuned_no_balance_errors", "ablation", "hgb_tuned without errorBalanceOrig/Dest, deltaOrig/Dest, "
             "origEmptiedOut", lambda s, t: DropColumns(_hgb(s, t), BALANCE_ERROR_FEATURES)),
    Baseline("hgb_tuned_no_abs_time", "ablation", "hgb_tuned without step and dayOfMonth (hourOfDay kept)",
             lambda s, t: DropColumns(_hgb(s, t), ABSOLUTE_TIME_FEATURES)),
    Baseline("hgb_default_patience200", "control", "hgb_default with early-stopping patience 200 instead of 50",
             lambda s, t: _hgb(s, n_iter_no_change=200)),
    Baseline("hgb_tuned_patience200", "control", "hgb_tuned with early-stopping patience 200 instead of 50",
             lambda s, t: _hgb(s, t, n_iter_no_change=200)),
)


# Post-hoc rule baselines (see POSTHOC_PREDICATES): not in REGISTRY, so the registered study is unchanged; scored by
# scripts/sprint/a18-baselines/rules_addendum.py from the stored cells.
POSTHOC: dict[str, Baseline] = _register(
    Baseline("rule_dest_identity", "rule", "data-realism audit's R_dest: a funded destination whose balance did not "
             "move (DR-01)", lambda s, t: RuleCount(rules=("dest_funded_unchanged",))),
    Baseline("rule_h1", "rule", "data-realism audit's hand rule H1: TRANSFER/CASH_OUT, >= half of a funded balance, "
             "exact origin debit, destination unchanged", lambda s, t: RuleCount(rules=("h1",))),
    Baseline("heuristic_identity", "rule", "TRANSFER/CASH_OUT gate; count of {H1, R_dest} (3 score levels)",
             lambda s, t: RuleCount(rules=("h1", "dest_funded_unchanged"), gate=("out_type",))),
)


def available(name: str) -> tuple[bool, str]:
    b = REGISTRY.get(name) or POSTHOC[name]
    if b.requires == "xgboost":
        return xgboost_status()
    return True, "ok"


def build(name: str, seed: int = config.SEED, tuned: dict | None = None):
    """An unfitted estimator for `name`. `tuned` is the HistGradientBoosting entry of models/tuned_params.json; the
    tuned variants refuse to build without it rather than silently training the untuned model."""
    b = REGISTRY.get(name) or POSTHOC[name]
    ok, why = available(name)
    if not ok:
        raise RuntimeError(f"{name} unavailable: {why}")
    needs_tuned = name.startswith("hgb_tuned")
    if needs_tuned and not tuned:
        raise ValueError(f"{name} needs the tuned HistGradientBoosting parameters")
    return b.factory(seed, tuned or {})


# ------------------------------------------------------------------------------------------------ operating points
def _groups_desc(y: np.ndarray, s: np.ndarray):
    """Distinct scores in descending order with cumulative TP and FP when flagging `score >= that value`."""
    order = np.argsort(-s, kind="mergesort")
    ss, ys = s[order], y[order].astype(float)
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp = np.cumsum(ys)[ends]
    fp = np.cumsum(1.0 - ys)[ends]
    return ss[ends], tp, fp


def cost_threshold(y, s, c_fn: float = config.COST_FALSE_NEGATIVE, c_fp: float = config.COST_FALSE_POSITIVE):
    """(threshold, cost): minimise c_fn * FN + c_fp * FP over every distinct score and over flagging nothing
    (threshold +inf). Among equal costs the lowest threshold wins, as in `evaluate.tune_threshold` (which never
    considers flagging nothing, so a constant score there flags everything)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    vals, tp, fp = _groups_desc(y, s)
    n_pos = float(y.sum())
    cost = c_fn * (n_pos - tp) + c_fp * fp
    # ascending thresholds: reverse; flagging nothing is the highest threshold, chosen only if strictly better
    thr_asc, cost_asc = vals[::-1], cost[::-1]
    i = int(np.argmin(cost_asc))
    if c_fn * n_pos < cost_asc[i]:
        return float("inf"), float(c_fn * n_pos)
    return float(thr_asc[i]), float(cost_asc[i])


def fpr_threshold(y, s, target: float) -> float:
    """Lowest threshold whose false-positive rate on these rows is <= target (`score >= threshold` flags), or +inf
    when even the top tie group exceeds it. Tie-aware: a block of tied legit scores is flagged whole or not at all."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_neg = max(int((y == 0).sum()), 1)
    vals, _, fp = _groups_desc(y, s)
    ok = fp / n_neg <= target + 1e-12
    if not ok.any():
        return float("inf")
    return float(vals[np.flatnonzero(ok)[-1]])  # fp is non-decreasing: the last qualifying group is the lowest


def point(y, s, thr: float, c_fn: float = config.COST_FALSE_NEGATIVE, c_fp: float = config.COST_FALSE_POSITIVE):
    y = np.asarray(y).astype(int)
    flag = np.asarray(s, dtype=float) >= thr
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int(y.sum()) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "recall": tp / max(int(y.sum()), 1),
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "fpr": fp / max(int((y == 0).sum()), 1),
            "cost": c_fn * fn + c_fp * fp, "flagged": tp + fp}


FPR_TARGETS = (0.001, 0.01)


def operating_points(y_val, s_val, y_te, s_te, fpr_targets=FPR_TARGETS) -> dict:
    """Thresholds chosen on validation, metrics on test: the cost point and one point per FPR target."""
    thr, val_cost = cost_threshold(y_val, s_val)
    out = {"thresholds": {"cost": thr}, "val_cost": val_cost, "cost": point(y_te, s_te, thr)}
    for f in fpr_targets:
        key = f"fpr{f:g}"
        t = fpr_threshold(y_val, s_val, f)
        out["thresholds"][key] = t
        out[key] = point(y_te, s_te, t)
    return out


# ------------------------------------------------------------------------------------------------ paired bootstrap
def _row_weights(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    return np.vstack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(size)]).astype(float)


def paired_bootstrap(y, scores: dict, thresholds: dict, reference: str = REFERENCE, n_boot: int = 1000,
                     seed: int = 0, chunk: int = 50, c_fn: float = config.COST_FALSE_NEGATIVE,
                     c_fp: float = config.COST_FALSE_POSITIVE) -> dict:
    """Row bootstrap of every model's metrics and of its difference from `reference`, all models on the SAME
    resampled rows (one weight vector per draw), so the differences are paired.

    `scores[name]` are test scores; `thresholds[name]` maps a point name ("cost", "fpr0.001", ...) to the threshold
    chosen on validation (held fixed: this interval covers test-row noise, not the threshold's or the training run's,
    which the seeds of the experiment cover). Returns per model the observed values, and per model and metric the
    bootstrap draws of model - reference."""
    y = np.asarray(y).astype(int)
    n = len(y)
    names = list(scores)
    if reference not in scores:
        raise ValueError(f"reference {reference!r} not among the scores")
    ranked = {m: RankedScores(y, np.asarray(scores[m], dtype=float)) for m in names}
    points = list(thresholds[reference])
    vec = {}
    for m in names:
        for p in points:
            flag = np.asarray(scores[m], dtype=float) >= thresholds[m][p]
            vec[m, p] = ((y == 1) & flag).astype(float), ((y == 0) & flag).astype(float)
    metric_names = ["pr_auc"] + [f"{q}_{p}" for p in points for q in ("recall", "cost")]
    draws = {m: {k: [] for k in metric_names} for m in names}
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        W = _row_weights(rng, n, min(chunk, n_boot - done))
        pos = W @ (y == 1).astype(float)
        for m in names:
            draws[m]["pr_auc"].append(ranked[m].average_precision(W))
            for p in points:
                tp_v, fp_v = vec[m, p]
                tp, fp = W @ tp_v, W @ fp_v
                draws[m][f"recall_{p}"].append(tp / np.maximum(pos, 1e-12))
                draws[m][f"cost_{p}"].append(c_fn * (pos - tp) + c_fp * fp)
        done += len(W)
    draws = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in draws.items()}
    observed = {}
    for m in names:
        o = {"pr_auc": ranked[m].average_precision()}
        for p in points:
            pt = point(y, scores[m], thresholds[m][p], c_fn, c_fp)
            o[f"recall_{p}"], o[f"cost_{p}"] = pt["recall"], pt["cost"]
        observed[m] = o
    delta = {}
    for m in names:
        delta[m] = {}
        for k in metric_names:
            d = draws[m][k] - draws[reference][k]
            obs = observed[m][k] - observed[reference][k]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            delta[m][k] = {"observed": float(obs), "ci95": [float(lo), float(hi)],
                           "p_two_sided": bootstrap_p_value(d) if m != reference else 1.0, "draws": d}
    return {"reference": reference, "n_boot": n_boot, "observed": observed, "delta": delta,
            "points": points, "metrics": metric_names}


def t_interval(values) -> dict:
    """Mean and a t-interval over independent replicates (few replicates: a wide, honest interval)."""
    from scipy import stats as st

    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"mean": float("nan"), "n": 0}
    if len(v) == 1:
        return {"mean": float(v[0]), "n": 1}
    h = float(st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "ci95": [float(v.mean() - h), float(v.mean() + h)],
            "n": int(len(v)), "min": float(v.min()), "max": float(v.max())}


def pooled_draws(draw_lists) -> dict:
    """Mean over independent replicates of their bootstrap draws (replicate r's draw b averaged over r): an interval
    for the average difference that covers test-row noise in every replicate."""
    arrs = [np.asarray(d, dtype=float) for d in draw_lists]
    k = min(len(a) for a in arrs)
    m = np.mean([a[:k] for a in arrs], axis=0)
    lo, hi = np.nanpercentile(m, [2.5, 97.5])
    return {"mean": float(np.nanmean(m)), "ci95": [float(lo), float(hi)], "p_two_sided": bootstrap_p_value(m),
            "replicates": len(arrs)}


# ------------------------------------------------------------------------------------------------ evasion
def attacked_frames(frauds: pd.DataFrame, seed: int = config.SEED, attacks: dict | None = None) -> dict:
    """{"clean": frauds, attack: attacked frauds} built in the order and with the one random stream that
    `adversarial.recall_under_attack` uses, so the shipped model's numbers reproduce `models/robustness.json` and
    every model is scored on identical attacked transactions."""
    from fraud_detection.adversarial import ATTACKS

    rng = np.random.default_rng(seed)
    frames = {"clean": frauds}
    for name, fn in (attacks or ATTACKS).items():
        frames[name] = fn(frauds, rng)
    return frames


def caught(bundle: dict, frames: dict, threshold: float) -> dict:
    """Per frame, which frauds the bundle flags at `threshold`; a split attack's group counts as caught if any of
    its pieces is flagged (as in `adversarial.recall_under_attack`)."""
    from fraud_detection.features import proba

    out = {}
    for name, df in frames.items():
        flagged = proba(bundle, df) >= threshold
        if "attack_group" in df:
            flagged = pd.Series(flagged).groupby(df["attack_group"].to_numpy()).any().to_numpy()
        out[name] = np.asarray(flagged, dtype=bool)
    return out
