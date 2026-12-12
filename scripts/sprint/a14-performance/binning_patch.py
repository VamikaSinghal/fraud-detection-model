"""The single hottest function of the pipeline, and an output-identical replacement.

scikit-learn 1.8 made HistGradientBoosting's bin edges honour `sample_weight`. With weights and at most 200,000
training rows (above that the bin mapper draws a weighted subsample and uses the unweighted, vectorised
`np.percentile`), `_find_binning_thresholds` computes the 254 weighted percentiles of every feature that has more
than 255 distinct values with

    np.array([_weighted_percentile(col_data, sample_weight, percentile, average=True) for percentile in percentiles])

`_weighted_percentile` accepts an array of ranks and loops over them *after* sorting; called one rank at a time it
re-sorts the 189,000-row column, re-gathers the weights and re-accumulates their CDF 254 times per feature that
takes this path. A feature with at most 255 distinct values gets its edges from the midpoints between those values
and never reaches the loop. Independent verification counted 3,302 `_weighted_percentile` calls in a stock fit of
the shipped configuration: 13 of the 28 features have more than 255 distinct values, times 254. (An earlier version
of this note said 7,112, which was 28 x 254 arithmetic, not a count.)

Every model in this repository is fitted with `class_weight="balanced"` (which is passed on as sample weights) on
210,000 training rows, of which early stopping holds out 10%: 189,000 rows, just under the threshold. So every fit
takes the slow path for its many-valued features.

`find_binning_thresholds_vectorised` is the same function with that one call made once with all ranks. The
arithmetic per rank is unchanged, so the thresholds, and therefore the fitted model, are bit-identical
(`compare_binning.py` checks thresholds, predictions and the fitted iteration count).

scikit-learn's development branch has since replaced the loop with one call to a new helper
(`_weighted_percentile_1d_sorted`, read on 4 December 2026); 1.9.1, the latest release on that day, has not. Whether
the next release reproduces 1.9.1's bin edges bit for bit could not be tested here (it is not installed). As a
proxy, `find_binning_thresholds_single_pass` is an independent implementation of the same idea, one pass with no
re-sorting, and `compare_binning.py` reports whether it reproduces 1.9.1's edges on this data. Re-run that script
against the shipped model when upgrading.

Adapted from scikit-learn 1.9.1 (`sklearn/ensemble/_hist_gradient_boosting/binning.py`, BSD-3-Clause).

`installed()` swaps the vectorised function in for the duration of a `with` block. It is a shim around a private
scikit-learn function: it refuses to install on a scikit-learn whose function body it has not been checked against.
"""

import contextlib
import hashlib
import inspect

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble._hist_gradient_boosting import binning
from sklearn.ensemble._hist_gradient_boosting.common import ALMOST_INF, X_DTYPE
from sklearn.utils.stats import _weighted_percentile

# sha256 of inspect.getsource(binning._find_binning_thresholds) for the scikit-learn versions this was compared
# with (`python binning_patch.py` prints the installed one); checked before installing.
CHECKED_SOURCE_SHA256 = {"ab2729a3fe8c8742e42cc69268f51f6289202fe845f486d4e8d0e0a606c3fa51"}  # scikit-learn 1.9.1


def source_hash() -> str:
    return hashlib.sha256(inspect.getsource(binning._find_binning_thresholds).encode()).hexdigest()


def find_binning_thresholds_vectorised(col_data, max_bins, sample_weight=None):
    """`binning._find_binning_thresholds` with the weighted percentiles computed in one call."""
    missing_mask = np.isnan(col_data)
    any_missing = missing_mask.any()
    if any_missing:
        col_data = col_data[~missing_mask]
    if sample_weight is not None:
        if any_missing:
            sample_weight = sample_weight[~missing_mask]
        nnz_sw = sample_weight != 0
        col_data = col_data[nnz_sw]
        sample_weight = sample_weight[nnz_sw]
    sort_idx = np.argsort(col_data)
    col_data = col_data[sort_idx]
    if sample_weight is not None:
        sample_weight = sample_weight[sort_idx]
    distinct_values = np.unique(col_data).astype(X_DTYPE)
    if len(distinct_values) == 1:
        return np.asarray([])
    if len(distinct_values) <= max_bins:
        bin_thresholds = sliding_window_view(distinct_values, 2).mean(axis=1)
    else:
        percentiles = np.linspace(0, 100, num=max_bins + 1)[1:-1]
        if sample_weight is None:
            bin_thresholds = np.percentile(col_data, percentiles, method="averaged_inverted_cdf")
        else:  # the one change: all ranks in one call (one sort, one CDF) instead of one call per rank
            bin_thresholds = np.asarray(_weighted_percentile(col_data, sample_weight, percentiles, average=True))
        assert bin_thresholds.shape[0] == max_bins - 1
    unique_bin_values = np.unique(bin_thresholds)
    if unique_bin_values.shape[0] != bin_thresholds.shape[0]:
        bin_thresholds = unique_bin_values
    np.clip(bin_thresholds, a_min=None, a_max=ALMOST_INF, out=bin_thresholds)
    return bin_thresholds


def weighted_percentiles_single_pass(values, weights, ranks):
    """Weighted "averaged inverted CDF" percentiles of already-sorted values, written from the definition: one
    running sum of the weights in the order given, one binary search per rank, and the mean of two neighbours where
    a rank falls exactly on a step of the CDF. Unlike 1.9.1's `_weighted_percentile` it never re-sorts, so tied
    values keep the order the caller's sort gave them. This is the approach scikit-learn's development branch has
    moved to; it is this specialist's own implementation of it, not that code."""
    cdf = np.cumsum(weights, dtype=values.dtype)
    target = ranks / 100 * cdf[-1]
    last = len(values) - 1
    idx = np.clip(np.searchsorted(cdf, target), 0, last)
    on_step = (cdf[idx] - target) <= np.finfo(values.dtype).eps
    return np.where(on_step, (values[idx] + values[np.clip(idx + 1, 0, last)]) / 2, values[idx])


def find_binning_thresholds_single_pass(col_data, max_bins, sample_weight=None):
    """`find_binning_thresholds_vectorised` with `weighted_percentiles_single_pass` for the weighted case. Not
    guaranteed to equal 1.9.1 (tie order); `compare_binning.py` reports whether it does on this data."""
    missing_mask = np.isnan(col_data)
    if missing_mask.any():
        col_data = col_data[~missing_mask]
        sample_weight = None if sample_weight is None else sample_weight[~missing_mask]
    if sample_weight is None:
        return find_binning_thresholds_vectorised(col_data, max_bins, None)
    keep = sample_weight != 0
    col_data, sample_weight = col_data[keep], sample_weight[keep]
    order = np.argsort(col_data)
    col_data, sample_weight = col_data[order], sample_weight[order]
    distinct_values = np.unique(col_data).astype(X_DTYPE)
    if len(distinct_values) <= max_bins:
        return find_binning_thresholds_vectorised(col_data, max_bins, sample_weight)
    ranks = np.linspace(0, 100, num=max_bins + 1)[1:-1]
    bin_thresholds = weighted_percentiles_single_pass(col_data, sample_weight, ranks)
    unique_bin_values = np.unique(bin_thresholds)
    if unique_bin_values.shape[0] != bin_thresholds.shape[0]:
        bin_thresholds = unique_bin_values
    np.clip(bin_thresholds, a_min=None, a_max=ALMOST_INF, out=bin_thresholds)
    return bin_thresholds


@contextlib.contextmanager
def installed(check: bool = True, single_pass: bool = False):
    if check and source_hash() not in CHECKED_SOURCE_SHA256:
        raise RuntimeError("scikit-learn's _find_binning_thresholds differs from the version this shim was checked "
                           "against; compare the two before using it")
    original = binning._find_binning_thresholds
    binning._find_binning_thresholds = (find_binning_thresholds_single_pass if single_pass
                                        else find_binning_thresholds_vectorised)
    try:
        yield
    finally:
        binning._find_binning_thresholds = original


if __name__ == "__main__":
    import sklearn

    print(sklearn.__version__, source_hash())
    print(inspect.getsource(binning._find_binning_thresholds))
