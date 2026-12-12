"""Prototypes of faster, output-identical versions of hot functions in files specialist A14 does not own.

Nothing here is used by the package. Each function is the proposed replacement for one named function, and
`compare_fast_paths.py` checks it against the shipped function for exact equality (not closeness) on the full
synthetic data before measuring the speed-up. The patches are described in docs/performance_audit.md.

    features.engineer / features.matrix   -> engineer_fast / matrix_fast   (arrays first, one frame at the end)
    sequence.add_history                  -> history_arrays                (run starts from the sorted order instead
                                                                            of binary searches; no frame copies)
    ood.flag                              -> CompiledOOD.flag              (isolation forest without per-tree joblib
                                                                            dispatch; bounds as two arrays)
    api._score                            -> score_request                 (feature matrix once, ensemble columns
                                                                            aligned once, no DataFrame.iterrows)
    api._log                              -> log_lines                     (no DataFrame.to_dict)
    explain.attributions (SHAP branch)    -> CachedExplainer               (TreeExplainer built once per model)
"""

import json

import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.features import DROP_BEFORE_SCORING, engineer, matrix
from fraud_detection.sequence import WINDOW, add_history, history_columns

_NUMERIC_KINDS = "iuf"


# --------------------------------------------------------------------------- sequence.add_history
def _run_starts(sorted_values: np.ndarray) -> np.ndarray:
    """For each position of a sorted array, the index where its run of equal values begins: what
    `np.searchsorted(sorted_values, sorted_values, side="left")` returns, in one linear pass."""
    n = len(sorted_values)
    first = np.empty(n, dtype=bool)
    first[0] = True
    np.not_equal(sorted_values[1:], sorted_values[:-1], out=first[1:])
    return np.maximum.accumulate(np.where(first, np.arange(n, dtype=np.int64), 0))


def history_arrays(df: pd.DataFrame, account_col: str, window: int = WINDOW):
    """(prior_txns, prior_amount, prior_txns_window) as arrays, equal to the three columns `add_history` appends.

    Same sort key and the same pandas group-wise running sum (it is compensated, so a plain numpy cumsum would not be
    bit-identical). What changes:

    - the three binary searches of 300,000 unsorted keys in the sorted key array are 71% of the shipped function
      (108 of 153 ms: every lookup lands on a different cache line). Two of them ask "where does this row's run of
      equal keys start" and "where does this row's account start", which the sorted order answers in one linear pass
      (`_run_starts`); the third (start of the trailing window) is still a search, but its queries are issued in
      sorted order, so consecutive lookups touch neighbouring memory. The positions are integers: identical;
    - no frame copy, no string cast of a column that already holds strings;
    - when every account in the frame is distinct (always for a single transaction, and for the origin account of
      most batches) nothing has an earlier row, so all three are zero and everything after the factorisation is
      skipped."""
    names = df[account_col]
    if not isinstance(names.dtype, pd.StringDtype):
        names = names.astype(str)
    codes, uniques = pd.factorize(names)
    n = len(df)
    if len(uniques) == n and (n == 0 or codes.min() >= 0):
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.int64)
    codes = codes.astype(np.int64)
    step = df["step"].to_numpy(dtype=np.int64)
    amount = df["amount"].to_numpy(dtype=np.float64)
    steps_sorted, rank = np.unique(step, return_inverse=True)
    width = len(steps_sorted) + 1
    base = codes * width
    key = base + rank.astype(np.int64)
    order = np.argsort(key, kind="stable")
    skey, samount, scodes = key[order], amount[order], codes[order]
    cum_within = pd.Series(samount).groupby(scodes, sort=False).cumsum().to_numpy()
    window_start = np.searchsorted(steps_sorted, np.maximum(step - window, 0), side="left")
    # in sorted order: rows of this account and step come after `now`, the account begins at `start`, and the
    # window begins at `win` (its queries, base + window_start, are non-decreasing along the sorted order)
    now = _run_starts(skey)
    start = _run_starts(scodes)
    win = np.searchsorted(skey, (base + window_start)[order], side="left")
    prior_txns = np.empty(n, dtype=np.int64)
    prior_amount = np.empty(n, dtype=np.float64)
    recent = np.empty(n, dtype=np.int64)
    prior_txns[order] = now - start
    prior_amount[order] = np.where(now > start, cum_within[np.maximum(now - 1, 0)], 0.0)
    recent[order] = now - win
    return prior_txns, prior_amount, recent


def add_history_fast(df: pd.DataFrame, account_col: str, prefix: str, window: int = WINDOW) -> pd.DataFrame:
    """Drop-in for `sequence.add_history` (one frame copy instead of the copy plus three column inserts)."""
    txns, amount, recent = history_arrays(df, account_col, window)
    names = [f"{prefix}_prior_txns", f"{prefix}_prior_amount", f"{prefix}_prior_txns_{window}h"]
    if any(c in df.columns for c in names):  # overwriting keeps a column where it is: let the original do it
        return add_history(df, account_col, prefix, window)
    out = df.copy()
    out[names[0]], out[names[1]], out[names[2]] = txns, amount, recent
    return out


# --------------------------------------------------------------------------- features.engineer / features.matrix
_NEEDED = ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "nameDest")


def _plain_numeric(df: pd.DataFrame, cols) -> bool:
    return all(isinstance(df[c].dtype, np.dtype) and df[c].dtype.kind in _NUMERIC_KINDS for c in cols)


def _engineered_columns(df: pd.DataFrame) -> dict | None:
    """New columns of `features.engineer(df)` as arrays, in the order it adds them; None when the frame is not the
    plain numeric frame the fast path was verified on (the caller then uses the original function)."""
    if not all(c in df.columns for c in _NEEDED) or not _plain_numeric(df, _NEEDED[:-1]):
        return None
    if df.columns.has_duplicates:
        return None
    new = {}
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        present = [c in df.columns for c in history_columns(prefix)]
        if col not in df.columns or all(present):
            continue
        if any(present):
            return None  # partly present history columns are overwritten in place by the original
        txns, prior_amount, recent = history_arrays(df, col)
        new[f"{prefix}_prior_txns"], new[f"{prefix}_prior_amount"], new[f"{prefix}_prior_txns_{WINDOW}h"] = \
            txns, prior_amount, recent
    step = df["step"].to_numpy()
    amount = df["amount"].to_numpy()
    old_o, new_o = df["oldbalanceOrg"].to_numpy(), df["newbalanceOrig"].to_numpy()
    old_d, new_d = df["oldbalanceDest"].to_numpy(), df["newbalanceDest"].to_numpy()
    with np.errstate(all="ignore"):
        new["errorBalanceOrig"] = new_o + amount - old_o
        new["errorBalanceDest"] = old_d + amount - new_d
        new["deltaOrig"] = old_o - new_o
        new["deltaDest"] = new_d - old_d
        new["amountToOrigBalance"] = amount / (old_o + 1.0)
        new["logAmount"] = np.log1p(amount)
    new["hourOfDay"] = step % 24
    new["dayOfMonth"] = step // 24
    new["origEmptiedOut"] = (new_o == 0) & (old_o > 0)
    new["destIsMerchant"] = df["nameDest"].astype(str).str.startswith("M").to_numpy()
    prior = new.get("dest_prior_txns")
    if prior is None and "dest_prior_txns" in df.columns:
        prior = df["dest_prior_txns"].to_numpy()
    if prior is not None:
        new["destIsNew"] = prior == 0
    return new


def engineer_fast(df: pd.DataFrame) -> pd.DataFrame:
    """Drop-in for `features.engineer`: compute every new column as an array, build the frame once."""
    new = _engineered_columns(df)
    if new is None or any(c in df.columns for c in new):
        return engineer(df)
    data = {c: df[c] for c in df.columns if c not in config.ID_COLS}
    data.update(new)
    return pd.DataFrame(data, index=df.index)


def matrix_fast(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Drop-in for `features.matrix`: the float matrix is filled column by column from the arrays, so the one-hot
    frame, the reindex and the float cast (three more copies of the data) are never built."""
    df = df.drop(columns=[c for c in DROP_BEFORE_SCORING if c in df.columns])
    new = _engineered_columns(df)
    if new is None or any(c in df.columns for c in new) or "type" not in df.columns:
        return matrix(bundle, df)
    cols = bundle["columns"]
    passthrough = [c for c in df.columns if c not in config.ID_COLS and c != "type"]
    kind = df["type"].dtype
    if isinstance(kind, pd.CategoricalDtype):
        kind = kind.categories.dtype
    if not isinstance(kind, pd.StringDtype) or not all(
            isinstance(df[c].dtype, np.dtype) and df[c].dtype.kind in "iufb" for c in passthrough):
        return matrix(bundle, df)  # a frame the fast path was not verified on
    # column-major, like the single float block pandas builds: writing a column is then one contiguous run
    out = np.zeros((len(df), len(cols)), dtype=np.float64, order="F")
    # one-hot of `type` from integer codes: comparing 45,000 Python strings five times was most of a large call
    codes, kinds = pd.factorize(df["type"])
    code_of = {str(k): i for i, k in enumerate(kinds)}
    for j, c in enumerate(cols):
        if c in new:
            out[:, j] = new[c]
        elif c in passthrough:
            out[:, j] = df[c].to_numpy()
        elif c.startswith("type_") and c[len("type_"):] in code_of:
            out[:, j] = codes == code_of[c[len("type_"):]]
    return pd.DataFrame(out, columns=cols, index=df.index, copy=False)  # pandas 3 copies an array by default


# --------------------------------------------------------------------------- ood.flag
class CompiledOOD:
    """The bundle's OOD detector with everything that does not depend on the request computed once.

    `IsolationForest.score_samples` validates the input, sets up chunking and then sends each of the 200 trees
    through a joblib `Parallel` call (sequential by default, but still one task object, one `delayed` and one lock
    acquisition per tree). For one row that bookkeeping is most of the 4 ms. Here the leaf lookups are precomputed
    (`decision path length + average path length - 1`, the exact expression scikit-learn adds per tree) and the trees
    are walked in the same order with the same accumulation, so the score is bit-identical. It reads private
    attributes of scikit-learn 1.9 (`_decision_path_lengths`, `_average_path_length_per_tree`, `_max_samples`), so a
    patch must keep `ood.flag` as the fallback and a test that compares the two."""

    def __init__(self, bundle: dict):
        from sklearn.ensemble._iforest import _average_path_length

        o = bundle["ood"]
        det = o["detector"]
        if det._max_features != det.n_features_in_:
            raise ValueError("feature subsampling is not handled by the compiled detector")
        self.trees = [e.tree_ for e in det.estimators_]
        self.leaf_depth = [d + a - 1.0 for d, a in zip(det._decision_path_lengths, det._average_path_length_per_tree,
                                                       strict=True)]
        self.denominator = len(det.estimators_) * _average_path_length([det._max_samples])
        self.cutoff = o["cutoff"]
        cols = bundle["columns"]
        self.lo = np.array([o["bounds"][c][0] for c in cols])
        self.hi = np.array([o["bounds"][c][1] for c in cols])

    def score(self, values: np.ndarray) -> np.ndarray:
        """Equal to `ood.ood_score(detector, X)` for `values = X.to_numpy(dtype=float)`."""
        x32 = np.ascontiguousarray(values, dtype=np.float32)
        depths = np.zeros(len(x32), order="f")
        for tree, leaf_depth in zip(self.trees, self.leaf_depth, strict=True):
            depths += leaf_depth[tree.apply(x32)]
        scores = 2 ** (-np.divide(depths, self.denominator, out=np.ones_like(depths),
                                  where=self.denominator != 0))
        return scores  # ood_score is -score_samples and score_samples is -scores: negating twice is exact

    def flag(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.score(values)
        out_of_range = ((values < self.lo) | (values > self.hi)).any(axis=1)
        return s, (s >= self.cutoff) | out_of_range


# --------------------------------------------------------------------------- explain.attributions
class CachedExplainer:
    """`explain.attributions` builds a new `shap.TreeExplainer` for every call; building it walks every tree of the
    model. One explainer per model object gives the same SHAP values."""

    def __init__(self):
        self._by_model = {}

    def shap_values(self, model, X: pd.DataFrame) -> np.ndarray:
        import shap

        key = id(model)
        if key not in self._by_model:
            self._by_model[key] = (model, shap.TreeExplainer(model))
        sv = self._by_model[key][1].shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return np.asarray(sv)


def reasons_from(contrib: np.ndarray, X: pd.DataFrame, top: int = 5) -> list[list[dict]]:
    """The `reasons` list `explain.explain_rows` builds, from an attribution matrix."""
    values = X.to_numpy()
    out = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(contrib[i]))[:top]
        out.append([{"feature": X.columns[j], "value": round(float(values[i, j]), 4),
                     "contribution": round(float(contrib[i, j]), 4),
                     "direction": "toward fraud" if contrib[i, j] > 0 else "toward legit"} for j in order])
    return out


# --------------------------------------------------------------------------- api._score / api._log
def score_request(txns: list, explain: bool, bundle: dict, ens: dict | None, compiled: CompiledOOD | None = None,
                  explainer: CachedExplainer | None = None,
                  fast_features: bool = False) -> tuple[list[dict], pd.DataFrame]:
    """What `api._score` returns (as dicts: the `Scored.model_dump()` of each item) and the feature matrix it logs.

    With `compiled=None, explainer=None, fast_features=False` this is the minimal patch: only shipped functions, each
    called once (`predict.score_with_matrix` returns the matrix `predict.score` used, so the API does not engineer
    the request a second time). `fast_features` swaps in the array-based feature matrix, `compiled` the compiled
    isolation forest, `explainer` a SHAP explainer that is built once."""
    from fraud_detection.calibration import decide
    from fraud_detection.explain import explain_rows
    from fraud_detection.predict import score_with_matrix

    df = pd.DataFrame([t.model_dump() for t in txns])
    n = len(df)
    threshold = float(bundle.get("threshold", 0.5))
    calibrated = ood_s = is_ood = None
    if compiled is None and not fast_features:
        s, X = score_with_matrix(df, bundle)
        raw = s["fraud_probability"].to_numpy()
        decision = s["decision"].to_numpy(dtype=object) if "decision" in s else None
        if "calibrated_probability" in s:
            calibrated = s["calibrated_probability"].to_numpy()
        if "ood_score" in s:
            ood_s, is_ood = s["ood_score"].to_numpy(), s["is_ood"].to_numpy()
    else:
        from fraud_detection import ood

        X = matrix_fast(bundle, df) if fast_features else matrix(bundle, df)
        raw = bundle["model"].predict_proba(X)[:, 1]
        decision = None
        if "calibrator" in bundle:
            calibrated = bundle["calibrator"].predict(raw)
            decision = decide(calibrated, bundle["cost_threshold"], bundle["review_band"])
        if "ood" in bundle:
            ood_s, is_ood = compiled.flag(X.to_numpy()) if compiled is not None else ood.flag(bundle, X)
            if decision is not None:
                decision[is_ood] = "review"
    if decision is None:
        decision = np.where(raw >= threshold, "fraud", "legit")
    stds = None
    if ens is not None:
        Xe = X if list(ens["columns"]) == list(X.columns) else X.reindex(columns=ens["columns"], fill_value=0)
        stds = np.column_stack([m.predict_proba(Xe)[:, 1] for m in ens["members"]]).std(1)
    reasons = [None] * n
    if explain and explainer is not None:
        reasons = reasons_from(explainer.shap_values(bundle["model"], X), X)
    elif explain:
        reasons = [r["reasons"] for r in explain_rows(bundle, df)]
    raw_l, dec_l = raw.tolist(), decision.tolist()
    cal_l = calibrated.tolist() if calibrated is not None else [None] * n
    std_l = stds.tolist() if stds is not None else [None] * n
    ood_l = ood_s.tolist() if ood_s is not None else [None] * n
    flag_l = is_ood.tolist() if is_ood is not None else [None] * n
    out = []
    for i in range(n):
        std = std_l[i]
        risk = None if std is None else "high" if std >= 0.10 else "elevated" if std >= 0.05 else "low"
        out.append({"fraud_probability": raw_l[i], "calibrated_probability": cal_l[i], "decision": dec_l[i],
                    "threshold": threshold, "ensemble_std": std, "evasion_risk": risk, "ood_score": ood_l[i],
                    "out_of_distribution": flag_l[i], "reasons": reasons[i]})
    return out, X


def log_lines(X: pd.DataFrame, scored: list[dict], now: str, rid) -> list[str]:
    """The lines `api._log` appends, without `DataFrame.to_dict(orient="records")`."""
    cols = list(X.columns)
    return [json.dumps({"time": now, "request_id": rid, "row": i, "features": dict(zip(cols, row, strict=True)),
                        "score": s["fraud_probability"], "decision": s["decision"],
                        "ensemble_std": s.get("ensemble_std")}) + "\n"
            for i, (row, s) in enumerate(zip(X.to_numpy().tolist(), scored, strict=True))]
