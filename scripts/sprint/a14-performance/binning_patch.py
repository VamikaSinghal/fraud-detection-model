"""The single hottest function of the pipeline, and an output-identical replacement.

scikit-learn 1.8 made HistGradientBoosting's bin edges honour `sample_weight`. With weights and at most 200,000
training rows (above that the bin mapper draws a weighted subsample and uses the unweighted, vectorised
`np.percentile`), `_find_binning_thresholds` computes the 254 weighted percentiles of every feature with

    np.array([_weighted_percentile(col_data, sample_weight, percentile, average=True) for percentile in percentiles])

`_weighted_percentile` accepts an array of ranks and loops over them *after* sorting; called one rank at a time it
re-sorts the 189,000-row column, re-gathers the weights and re-accumulates their CDF 254 times per feature, 7,112
times per fit for the 28 features here. Every model in this repository is fitted with `class_weight="balanced"`
(which is passed on as sample weights) on 210,000 training rows, of which early stopping holds out 10%: 189,000 rows,
just under the threshold. So every fit takes the slow path.

`find_binning_thresholds_vectorised` is the same function with that one call made once with all ranks. The
arithmetic per rank is unchanged, so the thresholds, and therefore the fitted model, are bit-identical
(`compare_binning.py` checks thresholds, predictions and the fitted iteration count).

`installed()` swaps it in for the duration of a `with` block. It is a shim around a private scikit-learn function:
it refuses to install on a scikit-learn whose function body it has not been checked against.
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


@contextlib.contextmanager
def installed(check: bool = True):
    if check and source_hash() not in CHECKED_SOURCE_SHA256:
        raise RuntimeError("scikit-learn's _find_binning_thresholds differs from the version this shim was checked "
                           "against; compare the two before using it")
    original = binning._find_binning_thresholds
    binning._find_binning_thresholds = find_binning_thresholds_vectorised
    try:
        yield
    finally:
        binning._find_binning_thresholds = original


if __name__ == "__main__":
    import sklearn

    print(sklearn.__version__, source_hash())
    print(inspect.getsource(binning._find_binning_thresholds))
