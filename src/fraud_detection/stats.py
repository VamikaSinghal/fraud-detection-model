"""Statistics for evaluations with few positives: resampling, intervals, multiplicity and power.

Every headline number in this project rests on a test split with about 58 frauds, so how an interval is computed
decides what a reader may conclude from it. This module holds the tested building blocks used by the statistical
reliability audit (`docs/statistical_reliability_audit.md`):

- `RankedScores`: exact, tie-aware average precision, recall and precision for *weighted* samples. A bootstrap
  resample is a vector of multiplicities, so B resamples cost O(B n) after one sort instead of O(B n log n), and the
  result equals scikit-learn's `average_precision_score` on the resampled rows (tested).
- `bootstrap_weights`: row or stratified resampling. Applying one weight vector to two models' scores is a paired
  bootstrap by construction.
- `percentile_interval`, `bca_interval` (with `jackknife_average_precision`, an exact O(n log n) leave-one-out for
  average precision), `wilson_interval`, `clopper_pearson_interval`.
- `mcnemar_exact`, `bootstrap_p_value`, `p_from_interval`; `holm`, `benjamini_hochberg`.
- `power_normal`, `mde_normal`, `mcnemar_power`, `mde_mcnemar`: what a test of a given size can detect.
- `nested_variance_components`: method-of-moments components for a balanced nested design (data seed > split seed >
  training seed).

Nothing here reads files, models or configuration; every random function takes a `numpy.random.Generator`.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as _st

Z975 = float(_st.norm.ppf(0.975))


# ------------------------------------------------------------------------------------------------ weighted metrics
class RankedScores:
    """Labels and scores sorted once by descending score with ties grouped, for fast weighted metrics.

    `average_precision(w)` is the step-function average precision of the sample in which row i appears w[i] times;
    tied scores form one threshold, exactly as in scikit-learn. `w=None` means every row once.
    """

    def __init__(self, y, s):
        y = np.asarray(y)
        s = np.asarray(s, dtype=float)
        if y.shape != s.shape or y.ndim != 1:
            raise ValueError("y and s must be 1-d arrays of the same length")
        if np.isnan(s).any():
            raise ValueError("scores contain NaN")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        self.n = len(s)
        self.order = np.argsort(-s, kind="mergesort")
        self.s_sorted = s[self.order]
        self.y_sorted = y[self.order].astype(float)
        boundaries = np.flatnonzero(self.s_sorted[1:] != self.s_sorted[:-1])
        self.ends = np.r_[boundaries, self.n - 1]  # last sorted position of each tie group

    def _sorted_weights(self, w):
        if w is None:
            return np.ones((1, self.n))
        w = np.asarray(w, dtype=float)
        w2 = w.reshape(1, -1) if w.ndim == 1 else w
        if w2.shape[1] != self.n:
            raise ValueError("weights must have one entry per row")
        return w2[:, self.order]

    def average_precision(self, w=None) -> np.ndarray | float:
        """AP for one weight vector (returns a float) or for each row of a 2-d weight matrix (returns an array)."""
        ws = self._sorted_weights(w)
        wy = ws * self.y_sorted
        tp = np.cumsum(wy, axis=1)[:, self.ends]
        fp = np.cumsum(ws - wy, axis=1)[:, self.ends]
        total_pos = tp[:, -1]
        dtp = np.diff(tp, axis=1, prepend=0.0)
        denom = tp + fp
        prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ap = np.where(total_pos > 0, np.maximum(0.0, (dtp * prec).sum(axis=1) / total_pos), np.nan)
        return float(ap[0]) if (w is None or np.ndim(w) == 1) else ap

    def _n_at_or_above(self, threshold: float) -> int:
        return int(np.searchsorted(-self.s_sorted, -threshold, side="right"))

    def recall_at(self, threshold: float, w=None):
        """Weighted share of positives with score >= threshold (NaN when the weights hold no positive)."""
        ws = self._sorted_weights(w)
        k = self._n_at_or_above(threshold)
        wy = ws * self.y_sorted
        pos = wy.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(pos > 0, wy[:, :k].sum(axis=1) / pos, np.nan)
        return float(r[0]) if (w is None or np.ndim(w) == 1) else r

    def precision_at(self, threshold: float, w=None):
        """Weighted share of positives among rows with score >= threshold (NaN when nothing is flagged)."""
        ws = self._sorted_weights(w)
        k = self._n_at_or_above(threshold)
        flagged = ws[:, :k].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(flagged > 0, (ws[:, :k] * self.y_sorted[:k]).sum(axis=1) / flagged, np.nan)
        return float(p[0]) if (w is None or np.ndim(w) == 1) else p

    def fpr_at(self, threshold: float, w=None):
        """Weighted share of negatives with score >= threshold."""
        ws = self._sorted_weights(w)
        k = self._n_at_or_above(threshold)
        wn = ws * (1.0 - self.y_sorted)
        neg = wn.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(neg > 0, wn[:, :k].sum(axis=1) / neg, np.nan)
        return float(f[0]) if (w is None or np.ndim(w) == 1) else f


def average_precision_from_counts(scores, pos_counts, neg_counts) -> float:
    """Exact AP of a sample summarised as distinct score values with positive and negative counts at each value.

    This is how a population value is computed from tens of millions of rows without holding them: accumulate
    counts per distinct score (the boosted model emits a few thousand distinct values per 45k rows)."""
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    pos = np.asarray(pos_counts, dtype=float)[order]
    neg = np.asarray(neg_counts, dtype=float)[order]
    if len(np.unique(s)) != len(s):
        raise ValueError("scores must be distinct; aggregate the counts per score first")
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    if tp[-1] <= 0:
        return float("nan")
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(max(0.0, (pos * prec).sum() / tp[-1]))


def merge_score_counts(a: tuple, b: tuple) -> tuple:
    """Merge two (scores, pos_counts, neg_counts) summaries into one with distinct scores."""
    s = np.concatenate([a[0], b[0]])
    u, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=np.concatenate([a[1], b[1]]), minlength=len(u))
    neg = np.bincount(inv, weights=np.concatenate([a[2], b[2]]), minlength=len(u))
    return u, pos, neg


def score_counts(y, s) -> tuple:
    """(distinct scores, positive count, negative count) for one sample."""
    y = np.asarray(y).astype(int)
    u, inv = np.unique(np.asarray(s, dtype=float), return_inverse=True)
    pos = np.bincount(inv, weights=(y == 1).astype(float), minlength=len(u))
    neg = np.bincount(inv, weights=(y == 0).astype(float), minlength=len(u))
    return u, pos, neg


class CellBootstrap:
    """Fast, paired bootstrap of AP, recall, precision and FPR for one or more models scored on the same rows.

    A resample changes these metrics only through (i) the multiplicity of every positive row and (ii) how many
    negative draws land in each *cell* of negatives that are interchangeable for every metric of every model: the
    same position relative to each model's positive tie groups and the same side of each model's threshold. The
    cell counts of a row resample are multinomial, so B resamples cost O(B * cells) instead of O(B * n), and one
    draw of cell counts serves all models, which makes the comparison paired.

    `metrics(pos_w, neg_counts)` is deterministic and equals `RankedScores` applied to the corresponding weight
    vector (tested); `sample` draws (pos_w, neg_counts) for a row (or label-stratified) bootstrap; `jackknife`
    gives every leave-one-out configuration with its multiplicity."""

    def __init__(self, y, scores, thresholds=None):
        y = np.asarray(y).astype(int)
        if np.ndim(scores[0]) == 0:
            scores = [scores]
        self.pos_idx, self.neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        self.n, self.n_pos, self.n_neg = len(y), len(self.pos_idx), len(self.neg_idx)
        thresholds = list(thresholds) if thresholds is not None else [None] * len(scores)
        if len(thresholds) != len(scores):
            raise ValueError("one threshold per model (or None)")
        self.models = []
        code = np.zeros(self.n_neg, dtype=np.int64)
        radix = []
        for s, thr in zip(scores, thresholds, strict=True):
            s = np.asarray(s, dtype=float)
            if s.shape != y.shape or np.isnan(s).any():
                raise ValueError("every score vector must match y and contain no NaN")
            groups = np.unique(s[self.pos_idx])[::-1]  # distinct positive scores, descending
            k = len(groups)
            pos_group = np.searchsorted(-groups, -s[self.pos_idx], side="left")
            neg_first = np.searchsorted(-groups, -s[self.neg_idx], side="left")  # first group that counts it
            pos_flag = (s[self.pos_idx] >= thr) if thr is not None else np.zeros(self.n_pos, bool)
            neg_flag = (s[self.neg_idx] >= thr) if thr is not None else np.zeros(self.n_neg, bool)
            code = (code * (k + 1) + neg_first) * 2 + neg_flag
            radix.append(k)
            self.models.append({"k": k, "pos_group": pos_group, "pos_flag": pos_flag.astype(float),
                                "threshold": thr})
        uniq, self.neg_cell = np.unique(code, return_inverse=True)
        self.cell_sizes = np.bincount(self.neg_cell, minlength=len(uniq)).astype(float)
        rest = uniq.copy()
        for m, k in zip(reversed(self.models), reversed(radix), strict=True):  # decode the mixed radix
            m["cell_flag"] = (rest % 2).astype(float)
            rest //= 2
            m["cell_first"] = rest % (k + 1)
            rest //= k + 1
        for m in self.models:
            k = m["k"]
            m["pos_onehot"] = np.zeros((self.n_pos, k))
            m["pos_onehot"][np.arange(self.n_pos), m["pos_group"]] = 1.0
            m["cell_onehot"] = np.zeros((len(self.cell_sizes), k))
            counted = m["cell_first"] < k
            m["cell_onehot"][np.flatnonzero(counted), m["cell_first"][counted]] = 1.0

    @property
    def n_cells(self) -> int:
        return len(self.cell_sizes)

    def aggregate(self, w) -> tuple[np.ndarray, np.ndarray]:
        """(positive weights, negative cell counts) of a row weight vector."""
        w = np.asarray(w, dtype=float)
        return w[self.pos_idx], np.bincount(self.neg_cell, weights=w[self.neg_idx], minlength=self.n_cells)

    def base(self) -> tuple[np.ndarray, np.ndarray]:
        return np.ones(self.n_pos), self.cell_sizes.copy()

    def metrics(self, pos_w, neg_counts) -> list[dict]:
        """Per model: arrays of AP, recall, precision and FPR (one entry per row of the inputs)."""
        pw = np.atleast_2d(np.asarray(pos_w, dtype=float))
        nc = np.atleast_2d(np.asarray(neg_counts, dtype=float))
        total_pos = pw.sum(axis=1)
        total_neg = nc.sum(axis=1)
        out = []
        with np.errstate(invalid="ignore", divide="ignore"):
            for m in self.models:
                tp_g = pw @ m["pos_onehot"]
                tp = np.cumsum(tp_g, axis=1)
                fp = np.cumsum(nc @ m["cell_onehot"], axis=1)
                denom = tp + fp
                prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
                ap = np.where(total_pos > 0, np.maximum(0.0, (tp_g * prec).sum(axis=1) / total_pos), np.nan)
                tp_thr = pw @ m["pos_flag"]
                fp_thr = nc @ m["cell_flag"]
                out.append({"pr_auc": ap,
                            "recall": np.where(total_pos > 0, tp_thr / total_pos, np.nan),
                            "precision": np.where(tp_thr + fp_thr > 0, tp_thr / (tp_thr + fp_thr), np.nan),
                            "fpr": np.where(total_neg > 0, fp_thr / total_neg, np.nan),
                            "tp": tp_thr, "fp": fp_thr, "fn": total_pos - tp_thr})
        return out

    def sample(self, rng: np.random.Generator, n_boot: int, stratified: bool = False):
        """Positive weights and negative cell counts for n_boot resamples (row bootstrap unless stratified)."""
        if stratified:
            pw = rng.multinomial(self.n_pos, np.full(self.n_pos, 1.0 / self.n_pos), size=n_boot).astype(float)
            nc = rng.multinomial(self.n_neg, self.cell_sizes / self.n_neg, size=n_boot).astype(float)
            return pw, nc
        p = np.concatenate([np.ones(self.n_pos), self.cell_sizes]) / self.n
        draws = rng.multinomial(self.n, p / p.sum(), size=n_boot).astype(float)
        return draws[:, :self.n_pos], draws[:, self.n_pos:]

    def jackknife(self):
        """Every leave-one-out configuration: (positive weights, cell counts, multiplicity), one row per distinct
        deletion (each positive row, and one negative from each cell)."""
        pw0, nc0 = self.base()
        pw_pos = np.tile(pw0, (self.n_pos, 1)) - np.eye(self.n_pos)
        nc_pos = np.tile(nc0, (self.n_pos, 1))
        pw_neg = np.tile(pw0, (self.n_cells, 1))
        nc_neg = np.tile(nc0, (self.n_cells, 1)) - np.eye(self.n_cells)
        mult = np.concatenate([np.ones(self.n_pos), self.cell_sizes])
        return np.vstack([pw_pos, pw_neg]), np.vstack([nc_pos, nc_neg]), mult


# ------------------------------------------------------------------------------------------------ resampling
def bootstrap_weights(n: int, rng: np.random.Generator, strata=None) -> np.ndarray:
    """Multiplicities of one bootstrap resample of n rows.

    Without `strata` this consumes the generator exactly like `rng.integers(0, n, n)`, so it reproduces the
    resamples of `confidence.bootstrap` draw for draw. With `strata` (for example the labels) every stratum is
    resampled within itself, which keeps the number of frauds fixed."""
    if strata is None:
        return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    strata = np.asarray(strata)
    if len(strata) != n:
        raise ValueError("strata must have one entry per row")
    w = np.zeros(n)
    for v in np.unique(strata):
        members = np.flatnonzero(strata == v)
        w[members] = np.bincount(rng.integers(0, len(members), len(members)), minlength=len(members))
    return w


def bootstrap_weight_matrix(n: int, n_boot: int, rng: np.random.Generator, strata=None) -> np.ndarray:
    """`n_boot` resamples as rows of a matrix (mind the memory: n_boot * n floats)."""
    return np.vstack([bootstrap_weights(n, rng, strata) for _ in range(n_boot)])


# ------------------------------------------------------------------------------------------------ intervals
def percentile_interval(values, alpha: float = 0.05) -> tuple[float, float]:
    """Equal-tailed percentile interval, NaNs ignored (as `confidence.summarise` does)."""
    lo, hi = np.nanpercentile(np.asarray(values, dtype=float), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bca_interval(theta_hat: float, boot, jack, alpha: float = 0.05, jack_counts=None) -> tuple[float, float]:
    """Bias-corrected and accelerated bootstrap interval (Efron 1987).

    `boot` are the bootstrap replicates, `jack` the leave-one-out values (with optional multiplicities
    `jack_counts`, so n identical deletions can be passed once). Ties with `theta_hat` count half, which matters for
    discrete statistics such as a recall of k/58."""
    boot = np.asarray(boot, dtype=float)
    boot = boot[~np.isnan(boot)]
    if len(boot) == 0:
        return float("nan"), float("nan")
    b = len(boot)
    prop = (np.sum(boot < theta_hat) + 0.5 * np.sum(boot == theta_hat)) / b
    prop = min(max(prop, 0.5 / b), 1 - 0.5 / b)
    z0 = _st.norm.ppf(prop)
    jack = np.asarray(jack, dtype=float)
    cnt = np.ones_like(jack) if jack_counts is None else np.asarray(jack_counts, dtype=float)
    keep = ~np.isnan(jack) & (cnt > 0)
    jack, cnt = jack[keep], cnt[keep]
    jbar = np.sum(cnt * jack) / np.sum(cnt)
    d = jbar - jack
    den = 6.0 * np.sum(cnt * d ** 2) ** 1.5
    a = float(np.sum(cnt * d ** 3) / den) if den > 0 else 0.0
    z = _st.norm.ppf([alpha / 2, 1 - alpha / 2])
    adj = _st.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    lo, hi = np.percentile(boot, 100 * adj)
    return float(lo), float(hi)


def jackknife_average_precision(y, s) -> tuple[np.ndarray, np.ndarray]:
    """Exact leave-one-out average precision for every row, as (distinct values, multiplicities).

    Deleting one row from a tie group changes the cumulative counts of that group and every lower one, so all n
    deletions reduce to two values per group (delete a positive, delete a negative), each from prefix and suffix
    sums. O(n log n) instead of O(n^2 log n); checked against brute force in the tests."""
    rs = RankedScores(y, s)
    ys = rs.y_sorted
    ctp_all, cfp_all = np.cumsum(ys), np.cumsum(1 - ys)
    ctp, cfp = ctp_all[rs.ends], cfp_all[rs.ends]
    pos = np.diff(ctp, prepend=0.0)
    neg = np.diff(cfp, prepend=0.0)
    total = ctp[-1]

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    A = pos * ratio(ctp, ctp + cfp)
    B = pos * ratio(ctp, ctp + cfp - 1)
    C = pos * ratio(ctp - 1, ctp - 1 + cfp)
    prefix_a = np.concatenate([[0.0], np.cumsum(A)[:-1]])  # sum over groups strictly above g
    suffix_b = np.cumsum(B[::-1])[::-1]  # sum over groups g and below
    suffix_c = np.cumsum(C[::-1])[::-1]
    vals, counts = [], []
    if total > 0:
        g = neg > 0
        vals.append((prefix_a[g] + suffix_b[g]) / total)
        counts.append(neg[g])
    if total > 1:
        g = pos > 0
        own = ratio(ctp[g] - 1, ctp[g] - 1 + cfp[g])
        vals.append((prefix_a[g] + suffix_c[g] - own) / (total - 1))
        counts.append(pos[g])
    elif total == 1:
        vals.append(np.array([np.nan]))
        counts.append(np.array([1.0]))
    if not vals:
        return np.array([np.nan]), np.array([float(rs.n)])
    return np.concatenate(vals), np.concatenate(counts)


def jackknife_proportion(k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out values of k/n: k deletions give (k-1)/(n-1), n-k give k/(n-1)."""
    if n < 2:
        return np.array([np.nan]), np.array([float(n)])
    return np.array([(k - 1) / (n - 1), k / (n - 1)]), np.array([float(k), float(n - k)])


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return float("nan"), float("nan")
    z = _st.norm.ppf(1 - alpha / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def clopper_pearson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (conservative) binomial interval."""
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(_st.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_st.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


# ------------------------------------------------------------------------------------------------ tests and p-values
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts (b: only the second model right, c: only the
    first). Equivalent to a two-sided sign test on the b + c discordant pairs."""
    m = int(b) + int(c)
    if m == 0:
        return 1.0
    return float(min(1.0, 2 * _st.binom.cdf(min(b, c), m, 0.5)))


def bootstrap_p_value(deltas, null: float = 0.0) -> float:
    """Two-sided percentile-bootstrap p-value for H0: delta == null, with the (1 + count) / (B + 1) correction."""
    d = np.asarray(deltas, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    lo = (1 + np.sum(d <= null)) / (len(d) + 1)
    hi = (1 + np.sum(d >= null)) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def p_from_interval(estimate: float, lo: float, hi: float, level: float = 0.95) -> float:
    """Approximate two-sided p-value for H0: effect == 0 from a symmetric-ish interval (Altman and Bland 2011):
    SE = width / (2 z), z = estimate / SE. Only for intervals of an *effect* (a difference), not of a level."""
    z_crit = _st.norm.ppf(0.5 + level / 2)
    se = (hi - lo) / (2 * z_crit)
    if not se > 0:
        return float("nan")
    return float(2 * _st.norm.sf(abs(estimate) / se))


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control), in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


def benjamini_hochberg(pvalues) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (false-discovery-rate control), in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    scaled = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    out = np.empty(m)
    out[order] = adj_sorted
    return out


# ------------------------------------------------------------------------------------------------ power
def power_normal(effect: float, se: float, alpha: float = 0.05) -> float:
    """Power of a two-sided z-test for a true effect with standard error se."""
    z = _st.norm.ppf(1 - alpha / 2)
    t = abs(effect) / se
    return float(_st.norm.cdf(t - z) + _st.norm.cdf(-t - z))


def mde_normal(se: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true effect a two-sided z-test detects with the given power: (z_{1-a/2} + z_power) * se."""
    return float((_st.norm.ppf(1 - alpha / 2) + _st.norm.ppf(power)) * se)


def mcnemar_power(n: int, p10: float, p01: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test with n pairs, where p10 is the probability that only the
    challenger is right on a pair and p01 that only the champion is."""
    psi = p10 + p01
    if psi <= 0:
        return 0.0
    d = np.arange(n + 1)
    p_d = _st.binom.pmf(d, n, psi)
    q = p10 / psi
    power = 0.0
    for m, pm in zip(d, p_d, strict=True):
        if m == 0 or pm < 1e-15:
            continue
        b = np.arange(m + 1)
        reject = 2 * _st.binom.cdf(np.minimum(b, m - b), m, 0.5) <= alpha
        power += pm * float(_st.binom.pmf(b[reject], m, q).sum())
    return float(power)


def mde_mcnemar(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8, grid: int = 400) -> float:
    """Smallest paired difference p10 - p01 detectable with the given power when a share `discordance` of the n
    pairs is discordant (p10 + p01). NaN when even a one-sided split of the discordant pairs is not enough."""
    for delta in np.linspace(0, discordance, grid + 1)[1:]:
        p10, p01 = (discordance + delta) / 2, (discordance - delta) / 2
        if mcnemar_power(n, p10, p01, alpha) >= power:
            return float(delta)
    return float("nan")


# ------------------------------------------------------------------------------------------------ variance components
def nested_variance_components(values) -> dict:
    """Method-of-moments variance components of a balanced three-level nested design.

    `values` has shape (a, b, c): a top-level units (data seeds), b units nested in each (split seeds), c
    replicates nested in each of those (training seeds). Returns the components (truncated at zero), the raw
    mean squares and their degrees of freedom. With few levels these estimates are very imprecise; report the
    degrees of freedom next to them."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 3 or min(v.shape) < 2:
        raise ValueError("values must have shape (a, b, c) with every dimension >= 2")
    a, b, c = v.shape
    m_ds = v.mean(axis=2)
    m_d = v.mean(axis=(1, 2))
    m = v.mean()
    ms_d = b * c * np.sum((m_d - m) ** 2) / (a - 1)
    ms_s = c * np.sum((m_ds - m_d[:, None]) ** 2) / (a * (b - 1))
    ms_t = np.sum((v - m_ds[:, :, None]) ** 2) / (a * b * (c - 1))
    comp = {"top": (ms_d - ms_s) / (b * c), "middle": (ms_s - ms_t) / c, "bottom": ms_t}
    return {"components": {k: float(max(0.0, x)) for k, x in comp.items()},
            "raw_components": {k: float(x) for k, x in comp.items()},
            "mean_squares": {"top": float(ms_d), "middle": float(ms_s), "bottom": float(ms_t)},
            "df": {"top": a - 1, "middle": a * (b - 1), "bottom": a * b * (c - 1)},
            "grand_mean": float(m), "total_variance": float(v.var(ddof=1))}
