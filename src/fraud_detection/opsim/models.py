"""Scoring with the saved models, and retraining from whatever labels the feedback loop produced.

Deployment (version 0) uses the saved bundles as they are: `best.joblib` (or `hardened.joblib`) for the score, its
cost-tuned `threshold`, isotonic `calibrator`, `review_band` and Mondrian `conformal` quantiles; `best.joblib`'s
OOD detector; and the five members of `ensemble.joblib`. Where a bundle lacks a piece (the hardened model has no
calibrator) it is fitted on the validation split with the same function the repository uses for `best.joblib`.
Values chosen by a rate (the ensemble's disagreement cutoff, the targeted audit's lower cutoff) are set on the
validation split at the scenario's review capacity, as `uncertainty.py` and `feedback.py` do.

Retraining (version 1, 2, ...) fits a HistGradientBoosting classifier with the settings `train.py` uses (balanced
class weights, early stopping, 31 leaves), on the original training split (all of its frauds and a fixed-size sample
of its legitimate rows) plus the feedback labels that had arrived by the retraining time, minus a holdout share. The
calibrator, review band and ensemble threshold are then refitted on the validation split plus that holdout, so they
see the new patterns. The conformal quantiles are refitted on the validation split alone: their coverage guarantee
needs calibration rows exchangeable with traffic, and feedback labels are a selected, noisy sample (with them in, a
handful of friendly-fraud labels in the fraud class pushed the fraud quantile to ~1 and sent half of all traffic to
review). Rate-based cutoffs are refitted on the validation split alone for the same reason. The static threshold is
never refitted: that is what makes it static. The OOD detector is not refitted either: it describes the original
training data, which is the thing it exists to compare against.

Simplifications, for speed: the refit uses 20,000 of the original 210,000 legitimate rows and 63 histogram bins
instead of 255 (weighted binning dominated refit time). A refit with no feedback at all scores test PR-AUC ~0.84
against the saved model's 0.89, so a retrain starts slightly behind the model it replaces; the no-retraining arm of
the sensitivity analysis separates that from the effect of the labels. Feedback rows are unweighted.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud_detection import config as repo_config
from fraud_detection import conformal, monitor, ood
from fraud_detection.calibration import choose_band, cost_threshold, fit_calibrator, selective_table
from fraud_detection.evaluate import tune_threshold
from fraud_detection.opsim.config import SimConfig
from fraud_detection.train import load_split

# the saved estimators were fitted on DataFrames; the simulator passes arrays already aligned to bundle["columns"]
warnings.filterwarnings("ignore", message="X does not have valid feature names")


@dataclass
class Reference:
    """Frozen data every run of a process shares: bundles and the original splits as feature matrices."""

    best: dict
    primary: dict
    ensemble: dict
    columns: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_reference: dict  # monitor.build_reference feature histograms on validation (model-independent)

    @classmethod
    def load(cls, primary: str = "best", models_dir=None) -> Reference:
        d = models_dir or repo_config.MODELS_DIR
        best = joblib.load(d / "best.joblib")
        prim = best if primary == "best" else joblib.load(d / f"{primary}.joblib")
        ens = joblib.load(d / "ensemble.joblib")
        cols = list(best["columns"])
        for b in (prim, ens):
            if list(b["columns"]) != cols:
                raise ValueError("all bundles must share best.joblib's feature columns")
        mats = {}
        for split in ("train", "val", "test"):
            X, y = load_split(split)
            mats[split] = (X.reindex(columns=cols, fill_value=0).astype(float).to_numpy(), y.to_numpy())
        ref = monitor.build_reference(best, pd.DataFrame(mats["val"][0], columns=cols))
        return cls(best, prim, ens, cols, *mats["train"], *mats["val"], *mats["test"], ref["features"])


@dataclass
class ModelState:
    """Everything the policies score with at one point in time."""

    version: int
    model: object
    threshold: float  # static raw-score threshold (never refitted)
    calibrator: object
    cost_threshold: float  # on calibrated probability, from the scenario's cost model
    band: tuple[float, float]  # review band on calibrated probability
    conformal: dict
    ood: dict
    members: list | None = None  # ensemble members (None when no policy in the run needs them)
    ens_threshold: float | None = None
    std_cutoff: float | None = None
    audit_cutoff: float | None = None  # targeted audit: review raw scores in [audit_cutoff, threshold)
    score_reference: dict = field(default_factory=dict)  # monitor reference (score hist, alert rate) on validation
    trained_day: int = 0
    n_feedback: int = 0
    n_feedback_fraud: int = 0


def budget_share(cfg: SimConfig) -> float:
    return cfg.review.capacity_share


def _rate_cutoffs(state: ModelState, ref: Reference, cfg: SimConfig) -> None:
    """Cutoffs chosen so a target share of validation traffic is sent to review (no labels used)."""
    share = cfg.review.capacity_share
    p_val = state.model.predict_proba(ref.X_val)[:, 1]
    below = np.sort(p_val[p_val < state.threshold])[::-1]
    k = int(round(share * cfg.policy.audit_fill * len(p_val)))
    state.audit_cutoff = float(below[min(k, len(below)) - 1]) if k > 0 and len(below) else state.threshold
    if state.members is not None:
        budget = cfg.policy.ensemble_budget if cfg.policy.ensemble_budget is not None else share
        _, std = ensemble_predict(state.members, ref.X_val)
        state.std_cutoff = float(np.quantile(std, 1 - budget))
    state.score_reference = {"threshold": state.threshold, "alert_rate": float((p_val >= state.threshold).mean()),
                             "score_hist": monitor.score_hist(p_val)}


def ensemble_predict(members: list, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.column_stack([m.predict_proba(X)[:, 1] for m in members])
    return P.mean(1), P.std(1)


def initial_state(ref: Reference, cfg: SimConfig, need_ensemble: bool) -> ModelState:
    b = ref.primary
    p_val = b["model"].predict_proba(ref.X_val)[:, 1]
    t_cost = cost_threshold(cfg.costs.c_fn, cfg.costs.c_fp)
    if "calibrator" in b:
        cal = b["calibrator"]
    else:
        cal = fit_calibrator(p_val, ref.y_val)
    if "review_band" in b and abs(t_cost - b.get("cost_threshold", -1)) < 1e-12:
        band = tuple(b["review_band"])
    else:
        sel = selective_table(ref.y_val, cal.predict(p_val), t_cost, c_fn=cfg.costs.c_fn, c_fp=cfg.costs.c_fp)
        chosen = choose_band(sel, cfg.review.capacity_share)
        band = (float(chosen.lo), float(chosen.hi))
    conf = b.get("conformal") or conformal.fit_quantiles(p_val, ref.y_val, ref.best["conformal"]["alpha"])
    state = ModelState(0, b["model"], float(b["threshold"]), cal, t_cost, band, conf, ref.best["ood"])
    if need_ensemble:
        state.members = list(ref.ensemble["members"])
        mean_val, _ = ensemble_predict(state.members, ref.X_val)
        state.ens_threshold, _ = tune_threshold(ref.y_val, mean_val)  # the ensemble's own threshold (AUD-30)
    _rate_cutoffs(state, ref, cfg)
    return state


def _hgb(cfg: SimConfig, seed: int) -> HistGradientBoostingClassifier:
    r = cfg.retrain
    return HistGradientBoostingClassifier(learning_rate=r.learning_rate, max_iter=r.max_iter,
                                          max_leaf_nodes=r.max_leaf_nodes, max_bins=r.max_bins,
                                          class_weight="balanced",
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                          random_state=seed)


def base_sample(ref: Reference, cfg: SimConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    pos = np.where(ref.y_train == 1)[0]
    neg = np.where(ref.y_train == 0)[0]
    neg = rng.choice(neg, size=min(cfg.retrain.base_negatives, len(neg)), replace=False)
    idx = np.concatenate([pos, neg])
    return ref.X_train[idx], ref.y_train[idx]


def retrain(ref: Reference, cfg: SimConfig, prev: ModelState, X_fb: np.ndarray, y_fb: np.ndarray, day: int,
            seed: int, need_ensemble: bool) -> ModelState:
    """Fit a new model on base data + feedback labels; refit everything that depends on the score."""
    rng = np.random.default_rng([seed, 5, day])
    hold = np.zeros(len(y_fb), bool)
    for c in (0, 1):  # stratified holdout
        idx = np.where(y_fb == c)[0]
        k = int(round(cfg.retrain.holdout_share * len(idx)))
        if k:
            hold[rng.choice(idx, size=k, replace=False)] = True
    Xb, yb = base_sample(ref, cfg, rng)
    X_fit = np.vstack([Xb, X_fb[~hold]]) if len(y_fb) else Xb
    y_fit = np.concatenate([yb, y_fb[~hold]]) if len(y_fb) else yb
    model = _hgb(cfg, int(rng.integers(1 << 30))).fit(X_fit, y_fit)
    X_rc = np.vstack([ref.X_val, X_fb[hold]]) if hold.any() else ref.X_val
    y_rc = np.concatenate([ref.y_val, y_fb[hold]]) if hold.any() else ref.y_val
    p_rc = model.predict_proba(X_rc)[:, 1]
    cal = fit_calibrator(p_rc, y_rc)
    t_cost = cost_threshold(cfg.costs.c_fn, cfg.costs.c_fp)
    sel = selective_table(y_rc, cal.predict(p_rc), t_cost, c_fn=cfg.costs.c_fn, c_fp=cfg.costs.c_fp)
    chosen = choose_band(sel, cfg.review.capacity_share)
    state = ModelState(prev.version + 1, model, prev.threshold, cal, t_cost, (float(chosen.lo), float(chosen.hi)),
                       conformal.fit_quantiles(p_rc[: len(ref.y_val)], ref.y_val, prev.conformal["alpha"]), prev.ood,
                       trained_day=day,
                       n_feedback=int(len(y_fb)), n_feedback_fraud=int(y_fb.sum()))
    if need_ensemble:
        members = []
        for _ in range(cfg.retrain.ensemble_k):
            boot = rng.integers(0, len(y_fit), len(y_fit))
            members.append(_hgb(cfg, int(rng.integers(1 << 30))).fit(X_fit[boot], y_fit[boot]))
        state.members = members
        mean_rc, _ = ensemble_predict(members, X_rc)
        state.ens_threshold, _ = tune_threshold(y_rc, mean_rc)
    _rate_cutoffs(state, ref, cfg)
    return state


@dataclass
class Scores:
    """Per-transaction scores for one batch, under one ModelState."""

    p: np.ndarray
    p_cal: np.ndarray
    in_legit: np.ndarray
    in_fraud: np.ndarray
    is_ood: np.ndarray
    ood_score: np.ndarray
    ens_mean: np.ndarray | None = None
    ens_std: np.ndarray | None = None

    def take(self, idx) -> Scores:
        return Scores(*(None if v is None else v[idx] for v in (self.p, self.p_cal, self.in_legit, self.in_fraud,
                                                                  self.is_ood, self.ood_score, self.ens_mean,
                                                                  self.ens_std)))

    @staticmethod
    def concat(parts: list[Scores]) -> Scores:
        def cat(name):
            vals = [getattr(s, name) for s in parts]
            return None if any(v is None for v in vals) else np.concatenate(vals)

        return Scores(*(cat(n) for n in ("p", "p_cal", "in_legit", "in_fraud", "is_ood", "ood_score", "ens_mean",
                                         "ens_std")))


def ood_flags(state: ModelState, X: np.ndarray, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return ood.flag({"ood": state.ood}, pd.DataFrame(X, columns=columns))


def score(state: ModelState, X: np.ndarray, columns: list[str], need_ensemble: bool,
          ood_cache: tuple[np.ndarray, np.ndarray] | None = None, need_ood: bool = True) -> Scores:
    """Scores for a batch. OOD flags come from `ood_cache` when given, are computed when `need_ood`, and are
    all-False otherwise (only the policies that route on novelty pay for the isolation forest)."""
    p = state.model.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
    p_cal = state.calibrator.predict(p) if len(X) else np.zeros(0)
    in_legit, in_fraud = conformal.prediction_sets(p, state.conformal)
    if ood_cache is not None:
        s_ood, is_ood = ood_cache
    elif need_ood and len(X):
        s_ood, is_ood = ood_flags(state, X, columns)
    else:
        s_ood, is_ood = np.zeros(len(X)), np.zeros(len(X), bool)
    s = Scores(p, p_cal, in_legit, in_fraud, is_ood, s_ood)
    if need_ensemble and state.members is not None:
        s.ens_mean, s.ens_std = ensemble_predict(state.members, X) if len(X) else (np.zeros(0), np.zeros(0))
    return s
