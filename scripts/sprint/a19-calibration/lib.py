"""Shared code for the calibration study (sprint a19-calibration). Synthetic PaySim-shaped data only.

Three things live here:

1. Calibrators. Every one maps the raw score s of the class-weighted booster to a probability and is fitted on a
   calibration set (s, y). `raw` and `prior` use no calibration labels.

     raw          p = s
     prior        logit p = logit s + log(n1 / n0)        n1, n0 = training class counts (label-free; undoes
                                                          class_weight="balanced", Elkan 2001)
     bias         logit p = logit s + b                   1 parameter (intercept only)
     temperature  logit p = logit s / T                   1 parameter (slope only; Guo et al. 2017)
     platt        logit p = a logit s + b                 2 parameters (Platt 1999, with his smoothed targets)
     beta         logit p = a log s - b log(1 - s) + c    3 parameters, a, b >= 0 (Kull et al. 2017)
     isotonic     the shipped calibrator: calibration.fit_calibrator (sklearn IsotonicRegression, PAV with linear
                  interpolation between the fitted knots)

   The parametric fits minimise cross-entropy against Platt's smoothed targets ((n1 + 1) / (n1 + 2) for frauds,
   1 / (n0 + 2) for legitimate rows), which keeps the slope finite when a small calibration set is separable.

2. The evaluation population. `Population.build(seeds)` generates fresh 300,000-row files with `synth.generate`,
   processes them exactly as `fraud-data` does (schema validation, leakage column dropped, account history on the
   whole file) and scores them with the shipped model `models/best.joblib`. Nothing is cached on disk: one file
   takes about 1.5 s. A fresh file shares no row with the model's training data; it is the same generator, so it is
   what "more test data" means here (the shipped test split has 58 frauds).

3. Metrics with cluster-bootstrap intervals. A file ("draw") is the resampling unit: rows inside one file share a
   mule pool and account histories. Additive metrics (Brier, log loss, cost, class-conditional means, binned
   reliability) are reduced to per-draw sums once, and a bootstrap replicate is a re-weighting of the draws.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from fraud_detection import calibration, config, schema, sequence, synth
from fraud_detection.features import matrix

STUDY = "a19-calibration"
RESULTS = config.ROOT / "experiments" / "results" / STUDY
ROWS, FRAUD_RATE = 300_000, 0.0013
TEST_ROWS = 45_000  # costs are reported per 45,000 transactions, the size of the shipped test split
C_FN, C_FP = config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE
T_BAYES = calibration.cost_threshold()
# Clip for log loss. Isotonic emits exact 0 and 1, so its log loss depends on this choice: at 59 calibration frauds
# the frauds it maps to exactly 0, priced at this clip, are 89% of the isotonic-minus-Platt log-loss gap (see
# zero_fraud_logloss below; `summarise.py e2` prints the decomposition). The clip was not varied in any experiment.
EPS_LOGLOSS = 1e-6
EVAL_SEEDS = tuple(range(2000, 2030))  # evaluation population: 30 files, 9M rows, 11,700 frauds
POOL_SEEDS = tuple(range(3000, 3030))  # calibration-set pool: disjoint files
METHODS = ("raw", "prior", "bias", "temperature", "platt", "beta", "isotonic")
TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")


def logit(p, eps: float = 1e-12):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


# --------------------------------------------------------------------------- calibrators
@dataclass
class Calibrator:
    """A fitted monotone map from raw score to probability."""

    name: str
    params: dict = field(default_factory=dict)
    iso: object = None

    def predict(self, s) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        k, q = self.name, self.params
        if k == "raw":
            return s.copy()
        if k == "isotonic":
            return self.iso.predict(s)
        z = logit(s)
        if k in ("prior", "bias"):
            return expit(z + q["b"])
        if k == "temperature":
            return expit(z / q["T"])
        if k == "platt":
            return expit(q["a"] * z + q["b"])
        if k == "beta":
            sc = np.clip(s, 1e-12, 1 - 1e-12)
            return expit(q["a"] * np.log(sc) - q["b"] * np.log1p(-sc) + q["c"])
        raise ValueError(k)

    def raw_cut(self, t: float) -> float:
        """Smallest raw score whose calibrated probability reaches t (1.0 if none does): the rule 'p >= t' is the
        rule 's >= raw_cut(t)' because every calibrator here is monotone."""
        grid = expit(np.linspace(-14, 14, 200_001))
        ok = self.predict(grid) >= t
        return float(grid[np.argmax(ok)]) if ok.any() else 1.0


def _smoothed_targets(y):
    """Platt's smoothed targets. An analysis choice that was not sensitivity-tested here: on the shipped validation
    split an unsmoothed maximum-likelihood fit has a steeper slope (independent verification: 0.846 against 0.803),
    which changes the cost Platt's probabilities predict for themselves and its share above 0.9 (see the document,
    CAL-12 and P1)."""
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))


def _fit_logistic(F, y, bounds=None, x0=None, w=None):
    """Minimise weighted cross-entropy of expit(F @ theta) against Platt's smoothed targets."""
    t = _smoothed_targets(y)
    w = np.ones(len(y)) if w is None else w

    def nll(theta):
        z = F @ theta
        # log(1 + e^z) - t z, stable for large |z|
        loss = np.logaddexp(0.0, z) - t * z
        grad = F.T @ (w * (expit(z) - t))
        return float(w @ loss), grad

    x0 = np.zeros(F.shape[1]) if x0 is None else np.asarray(x0, dtype=float)
    res = minimize(nll, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-10})
    return res.x


def fit(name: str, s, y, train_counts=None) -> Calibrator:
    """Fit one calibrator on a calibration set. `train_counts` = (n0, n1) of the model's training split, for
    `prior` only."""
    s, y = np.asarray(s, dtype=float), np.asarray(y).astype(int)
    if name == "raw":
        return Calibrator("raw")
    if name == "prior":
        n0, n1 = train_counts
        return Calibrator("prior", {"b": float(np.log(n1 / n0))})
    if name == "isotonic":
        return Calibrator("isotonic", iso=calibration.fit_calibrator(s, y))
    z = logit(s)
    one = np.ones_like(z)
    b0 = float(np.log(max(y.mean(), 1e-9)))
    if name == "bias":
        # fitted with an offset: optimise b in expit(z + b)
        t = _smoothed_targets(y)

        def nll(b):
            zz = z + b[0]
            return float(np.sum(np.logaddexp(0.0, zz) - t * zz)), np.array([np.sum(expit(zz) - t)])

        b = minimize(nll, np.array([b0]), jac=True, method="L-BFGS-B").x[0]
        return Calibrator("bias", {"b": float(b)})
    if name == "temperature":
        (a,) = _fit_logistic(z[:, None], y, bounds=[(1e-3, 1e3)], x0=[1.0])
        return Calibrator("temperature", {"T": float(1 / a)})
    if name == "platt":
        a, b = _fit_logistic(np.c_[z, one], y, x0=[1.0, b0])
        return Calibrator("platt", {"a": float(a), "b": float(b)})
    if name == "beta":
        sc = np.clip(s, 1e-12, 1 - 1e-12)
        a, b, c = _fit_logistic(np.c_[np.log(sc), -np.log1p(-sc), one], y,
                                bounds=[(0, None), (0, None), (None, None)], x0=[1.0, 1.0, b0])
        return Calibrator("beta", {"a": float(a), "b": float(b), "c": float(c)})
    raise ValueError(name)


def fit_all(s, y, train_counts, methods=METHODS) -> dict[str, Calibrator]:
    return {m: fit(m, s, y, train_counts) for m in methods}


def prior_shift(p, ratio: float):
    """Label-shift correction of a probability: odds are multiplied by `ratio` = (pi' / (1 - pi')) / (pi / (1 - pi))
    (Saerens, Latinne & Decaestecker 2002). p = 0 and p = 1 are fixed points."""
    p = np.asarray(p, dtype=float)
    return p * ratio / (p * ratio + (1 - p))


def em_prior(p, pi_cal: float, n_iter: int = 500, tol: float = 1e-10) -> float:
    """Saerens' EM estimate of the fraud prior of an unlabeled sample from probabilities calibrated at prior
    `pi_cal`."""
    p = np.asarray(p, dtype=float)
    pi = pi_cal
    for _ in range(n_iter):
        r = (pi / (1 - pi)) / (pi_cal / (1 - pi_cal))
        new = float(prior_shift(p, r).mean())
        if abs(new - pi) < tol * max(pi, 1e-12):
            pi = new
            break
        pi = new
    return pi


# --------------------------------------------------------------------------- data
def bundle() -> dict:
    return joblib.load(config.MODELS_DIR / "best.joblib")


def train_counts() -> tuple[int, int]:
    y = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=[config.TARGET])[config.TARGET].to_numpy()
    return int((y == 0).sum()), int((y == 1).sum())


def shipped_split(name: str, b: dict) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet").reset_index(drop=True)
    return b["model"].predict_proba(matrix(b, df))[:, 1], df[config.TARGET].to_numpy().astype(int), df


def processed(seed: int, rows: int = ROWS, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    """One fresh file after validation, leakage drop and account history (the state `fraud-data` splits)."""
    df = synth.generate(rows, fraud_rate, seed=seed)
    schema.validate_or_raise(df, require_label=True)
    df = df.drop(columns=config.LEAKAGE_COLS)
    return sequence.add_account_history(df).reset_index(drop=True)


@dataclass
class Population:
    """Scores, labels and a few segment columns of several fresh files, plus the fraud rows themselves."""

    s: np.ndarray
    y: np.ndarray
    draw: np.ndarray  # index into `seeds`
    seeds: tuple
    cols: dict  # name -> array (step, type code, amount, oldbalanceOrg, dest_prior_txns)
    frauds: list  # one DataFrame of fraud rows per draw (for the attacks), with history columns

    @classmethod
    def build(cls, seeds, b: dict | None = None, model=None, step_shift: int = 0, keep_frauds: bool = True,
              verbose: bool = False) -> Population:
        b = b or bundle()
        model = model or b["model"]
        S, Y, D, F = [], [], [], []
        cols = {k: [] for k in ("step", "type", "amount", "oldbalanceOrg", "dest_prior_txns", "newbalanceOrig")}
        for i, seed in enumerate(seeds):
            df = processed(seed)
            if step_shift:
                df["step"] = df["step"] + step_shift
            S.append(model.predict_proba(matrix(b, df))[:, 1])
            y = df[config.TARGET].to_numpy().astype(np.int8)
            Y.append(y)
            D.append(np.full(len(df), i, dtype=np.int16))
            cols["step"].append(df["step"].to_numpy(dtype=np.int16))
            cols["type"].append(pd.Categorical(df["type"], categories=TYPES).codes.astype(np.int8))
            cols["amount"].append(df["amount"].to_numpy(dtype=np.float32))
            cols["oldbalanceOrg"].append(df["oldbalanceOrg"].to_numpy(dtype=np.float32))
            cols["newbalanceOrig"].append(df["newbalanceOrig"].to_numpy(dtype=np.float32))
            cols["dest_prior_txns"].append(df["dest_prior_txns"].to_numpy(dtype=np.int32))
            if keep_frauds:
                F.append(df[y == 1].copy())
            if verbose:
                print(f"  draw {seed}: {len(df):,} rows, {int(y.sum())} frauds", flush=True)
        return cls(np.concatenate(S), np.concatenate(Y), np.concatenate(D), tuple(seeds),
                   {k: np.concatenate(v) for k, v in cols.items()}, F)

    @property
    def n_draws(self) -> int:
        return len(self.seeds)

    def subset(self, mask) -> Population:
        return Population(self.s[mask], self.y[mask], self.draw[mask], self.seeds,
                          {k: v[mask] for k, v in self.cols.items()}, self.frauds)


# --------------------------------------------------------------------------- metrics
def per_draw_sums(p, y, draw, n_draws, t: float = T_BAYES, w=None) -> dict[str, np.ndarray]:
    """Per-draw sums from which every additive metric and its cluster bootstrap follow. `w` = row weights (used for
    prevalence shift)."""
    p = np.asarray(p, dtype=float)
    w = np.ones(len(p)) if w is None else w
    yf = y.astype(float)
    pc = np.clip(p, EPS_LOGLOSS, 1 - EPS_LOGLOSS)
    flag = p >= t

    def by(v):
        return np.bincount(draw, weights=w * v, minlength=n_draws)

    return {
        "n": by(np.ones(len(p))), "n1": by(yf), "sum_p": by(p),
        "sum_p_fraud": by(p * yf), "sum_p_legit": by(p * (1 - yf)),
        "brier": by((p - yf) ** 2), "logloss": by(-(yf * np.log(pc) + (1 - yf) * np.log1p(-pc))),
        "fn": by(yf * ~flag), "fp": by((1 - yf) * flag), "tp": by(yf * flag),
        # cost the probabilities themselves predict for the rule 'flag when p >= t'
        "exp_cost": by(np.where(flag, C_FP * (1 - p), C_FN * p)),
        "fraud_p0": by(yf * (p <= 0)), "legit_p1": by((1 - yf) * (p >= 1)),
        "fraud_ge09": by(yf * (p >= 0.9)), "legit_ge09": by((1 - yf) * (p >= 0.9)),
    }


def summarise(sums: dict[str, np.ndarray], wts=None) -> dict[str, float]:
    """Metrics from per-draw sums; `wts` re-weights the draws (a bootstrap replicate)."""
    k = len(sums["n"])
    wts = np.ones(k) if wts is None else wts
    a = {name: float(wts @ v) for name, v in sums.items()}
    n, n1 = a["n"], a["n1"]
    n0 = n - n1
    cost = C_FN * a["fn"] + C_FP * a["fp"]

    def div(x, d):
        return x / d if d > 0 else float("nan")

    return {
        "brier": div(a["brier"], n), "logloss": div(a["logloss"], n),
        "mean_p_fraud": div(a["sum_p_fraud"], n1), "mean_p_legit": div(a["sum_p_legit"], n0),
        "expected_over_observed": div(a["sum_p"], n1),
        "cost_per_45k": div(cost, n) * TEST_ROWS, "expected_cost_per_45k": div(a["exp_cost"], n) * TEST_ROWS,
        "realised_over_expected_cost": div(cost, a["exp_cost"]),
        "recall_at_bayes": div(a["tp"], n1), "fp_per_45k": div(a["fp"], n) * TEST_ROWS,
        "precision_at_bayes": div(a["tp"], a["tp"] + a["fp"]),
        "share_frauds_p0": div(a["fraud_p0"], n1), "legit_p1_per_45k": div(a["legit_p1"], n) * TEST_ROWS,
        "autoblock_recall": div(a["fraud_ge09"], n1), "autoblock_fp_per_45k": div(a["legit_ge09"], n) * TEST_ROWS,
    }


def zero_fraud_logloss(share_frauds_p0, fraud_rate: float = FRAUD_RATE, eps: float = EPS_LOGLOSS):
    """The part of a clipped log loss (mean over all rows) contributed by frauds whose probability is exactly 0:
    each such fraud costs log(1 / eps), so the part is share * fraud rate * log(1 / eps). It exists only because of
    the clip (unclipped it is infinite) and scales with the choice of eps."""
    return np.asarray(share_frauds_p0, dtype=float) * fraud_rate * np.log(1.0 / eps)


def boot_weights(n_draws: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Multinomial cluster-bootstrap weights, one row per replicate."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_draws, np.full(n_draws, 1 / n_draws), size=n_boot).astype(float)


def with_ci(sums: dict, W: np.ndarray) -> tuple[dict, dict]:
    est = summarise(sums)
    reps = [summarise(sums, w) for w in W]
    ci = {k: [float(np.nanpercentile([r[k] for r in reps], 2.5)), float(np.nanpercentile([r[k] for r in reps], 97.5))]
          for k in est}
    return est, ci


def paired_ci(sums_a: dict, sums_b: dict, W: np.ndarray, keys=("brier", "logloss", "cost_per_45k")) -> dict:
    """a - b with a paired cluster-bootstrap interval (the same draw weights for both)."""
    ea, eb = summarise(sums_a), summarise(sums_b)
    out = {}
    for k in keys:
        d = np.array([summarise(sums_a, w)[k] - summarise(sums_b, w)[k] for w in W])
        out[k] = {"delta": ea[k] - eb[k], "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def binned_reliability(p, y, draw, n_draws, edges, w=None):
    """Per-draw (count, sum p, sum y) for bins [edges[i], edges[i+1]) of p."""
    w = np.ones(len(p)) if w is None else w
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    key = draw.astype(np.int64) * (len(edges) - 1) + b
    shape = (n_draws, len(edges) - 1)
    size = shape[0] * shape[1]
    return (np.bincount(key, weights=w, minlength=size).reshape(shape),
            np.bincount(key, weights=w * p, minlength=size).reshape(shape),
            np.bincount(key, weights=w * y, minlength=size).reshape(shape))


def ece_from_bins(cnt, sp, sy, wts=None) -> float:
    wts = np.ones(cnt.shape[0]) if wts is None else wts
    c, a, o = wts @ cnt, wts @ sp, wts @ sy
    ok = c > 0
    return float(np.sum(np.abs(a[ok] - o[ok])) / c.sum())


def equal_mass_edges(p, n_bins: int = 15) -> np.ndarray:
    """Quantile bin edges; duplicates (ties, isotonic plateaus) are merged, so there can be fewer bins."""
    e = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(e) < 2:
        e = np.array([e[0], e[0] + 1e-12])
    e[0], e[-1] = -np.inf, np.inf
    return e


def adaptive_ece(p, y, draw, n_draws, W=None, n_bins: int = 15, mask=None):
    """Equal-mass ECE (edges fixed on the pooled data) with a cluster-bootstrap interval. `mask` restricts the rows,
    e.g. to the top 1% of scores, and the ECE is then the mean absolute gap inside that slice."""
    if mask is not None:
        p, y, draw = p[mask], y[mask], draw[mask]
    cnt, sp, sy = binned_reliability(p, y, draw, n_draws, equal_mass_edges(p, n_bins))
    est = ece_from_bins(cnt, sp, sy)
    if W is None:
        return est, None
    reps = [ece_from_bins(cnt, sp, sy, w) for w in W]
    return est, [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def slope_intercept(p, y, draw=None, n_draws=None, W=None, res: float = 1e-3):
    """Logistic recalibration of y on logit(p): slope (1 = right spread) and calibration-in-the-large (intercept of
    a fit with slope fixed at 1; 0 = right level). p is clipped to [1e-6, 1 - 1e-6]; rows are grouped by logit(p)
    rounded to `res`, which makes the bootstrap cheap (a replicate re-weights per-draw group counts)."""
    z = np.round(logit(p, EPS_LOGLOSS) / res).astype(np.int64)
    uz, inv = np.unique(z, return_inverse=True)
    zc = uz * res
    if draw is None:
        draw, n_draws = np.zeros(len(p), dtype=np.int64), 1
    key = draw.astype(np.int64) * len(uz) + inv
    size = n_draws * len(uz)
    n1 = np.bincount(key, weights=y.astype(float), minlength=size).reshape(n_draws, len(uz))
    n0 = np.bincount(key, weights=1.0 - y, minlength=size).reshape(n_draws, len(uz))

    def solve(wts):
        a1, a0 = wts @ n1, wts @ n0

        def nll2(th):
            zz = th[0] * zc + th[1]
            f = (a1 + a0) * np.logaddexp(0.0, zz) - a1 * zz
            r = (a1 + a0) * expit(zz) - a1
            return float(f.sum()), np.array([r @ zc, r.sum()])

        def nll1(th):
            zz = zc + th[0]
            return (float(((a1 + a0) * np.logaddexp(0.0, zz) - a1 * zz).sum()),
                    np.array([((a1 + a0) * expit(zz) - a1).sum()]))

        sl = minimize(nll2, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B").x
        ic = minimize(nll1, np.array([0.0]), jac=True, method="L-BFGS-B").x
        return float(sl[0]), float(ic[0])

    est = solve(np.ones(n_draws))
    if W is None:
        return {"slope": est[0], "intercept_in_the_large": est[1]}, None
    reps = np.array([solve(w) for w in W])
    return ({"slope": est[0], "intercept_in_the_large": est[1]},
            {"slope": [float(np.percentile(reps[:, 0], 2.5)), float(np.percentile(reps[:, 0], 97.5))],
             "intercept_in_the_large": [float(np.percentile(reps[:, 1], 2.5)), float(np.percentile(reps[:, 1], 97.5))]})


def compress(s, y, cut: float = 1e-3, n_bins: int = 4000):
    """A weighted stand-in for (s, y) that makes hundreds of evaluations cheap: every fraud and every legitimate row
    with s > cut is kept exactly; the legitimate rows at or below `cut` are replaced by `n_bins` equal-count groups
    at their median score. Every calibrator here is monotone and nearly flat there, so sums change by a negligible
    amount (e2 checks this against the exact rows for the shipped calibrators)."""
    keep = (y == 1) | (s > cut)
    low = np.sort(s[~keep])
    groups = [g for g in np.array_split(low, min(n_bins, max(len(low), 1))) if len(g)]
    gs = np.array([np.median(g) for g in groups])
    gw = np.array([len(g) for g in groups], dtype=float)
    return (np.r_[s[keep], gs], np.r_[y[keep], np.zeros(len(gs), dtype=y.dtype)].astype(int),
            np.r_[np.ones(int(keep.sum())), gw])


def weighted_metrics(p, y, w, t: float = T_BAYES) -> dict[str, float]:
    return summarise(per_draw_sums(p, y, np.zeros(len(p), dtype=np.int64), 1, t=t, w=w))


def three_way(p, y, w, band, t: float = T_BAYES) -> dict[str, float]:
    """Outcome shares of calibration.decide for a band [lo, hi): block / review / allow, by class."""
    lo, hi = band
    review = (p >= lo) & (p < hi)
    block = ~review & (p >= t)
    allow = ~review & ~block
    f, g = w * (y == 1), w * (y == 0)
    n1, n = f.sum(), w.sum()
    return {"fraud_blocked": float(f @ block / n1), "fraud_review": float(f @ review / n1),
            "fraud_allowed": float(f @ allow / n1), "review_rate": float(w @ review / n),
            "legit_blocked_per_45k": float(g @ block / n * TEST_ROWS),
            "review_rows_per_45k": float(w @ review / n * TEST_ROWS)}


def oracle_cost(s, y, w=None) -> tuple[float, float]:
    """Lowest cost any threshold on the raw score reaches on these rows (the limit set by the ranking), per 45,000
    rows, and the threshold. Uses the labels of the rows it is evaluated on: a bound, not a rule."""
    w = np.ones(len(s)) if w is None else w
    order = np.argsort(-s, kind="stable")
    ss, yy, ww = s[order], y[order].astype(float), w[order]
    tp = np.cumsum(ww * yy)
    fp = np.cumsum(ww * (1 - yy))
    n1 = tp[-1]
    cost = C_FN * (n1 - tp) + C_FP * fp
    last = np.r_[ss[1:] != ss[:-1], True]  # only cut between distinct scores
    cost_l = np.where(last, cost, np.inf)
    i = int(np.argmin(cost_l))
    best, thr = float(cost_l[i]), float(ss[i])
    if C_FN * n1 < best:  # flag nothing
        best, thr = float(C_FN * n1), 1.0
    return best / ww.sum() * TEST_ROWS, thr


def stratified_chunks(y, rng, n_fraud: int, n_chunks: int, rate: float = FRAUD_RATE) -> list[np.ndarray]:
    """Disjoint row-index sets with exactly n_fraud frauds and n_fraud / rate rows each (natural prevalence)."""
    pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
    n_neg = int(round(n_fraud / rate)) - n_fraud
    n_chunks = min(n_chunks, len(pos) // n_fraud, len(neg) // n_neg)
    return [np.r_[pos[i * n_fraud:(i + 1) * n_fraud], neg[i * n_neg:(i + 1) * n_neg]] for i in range(n_chunks)]


def write_json(name: str, obj) -> Path:
    import json

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    return path
