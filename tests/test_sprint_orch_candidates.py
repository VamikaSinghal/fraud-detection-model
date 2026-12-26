"""`fraud-train` records which candidate models competed (REP-01 in docs/reproducibility_audit.md).

The model `fraud-train` selects depends on whether the xgboost library can load, and it said so only in a line
printed to the terminal. The winner's entry in models/metrics_val.json now carries `candidates`: the candidates
train.py defines, the names requested, each candidate whose library could not be imported with the import error, and
each requested name that did not train with the reason. These tests pin that record and that adding it changed
neither which models train, nor their metrics, nor the file's top-level keys: `fraud-evaluate` and `fraud-model-card`
read every top-level key other than `best` as a trained model, so the record cannot be a top-level key. Training runs
write to their own directory on the splits of the shared tiny workspace (tests/conftest.py).
"""

import importlib
import json
import sys

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection import config, train

# the type and first non-empty line of the error importing xgboost raises on a Mac without libomp
LOAD_ERROR = "XGBoostError: XGBoost Library (libxgboost.dylib) could not be loaded."
NOT_A_CANDIDATE = "not a candidate fraud-train defines"
METRIC_KEYS = {"val_pr_auc", "val_roc_auc", "fit_seconds"}


def _train(mp, out, *models: str) -> dict:
    """One `fraud-train --models ...` run writing to `out`; returns models/metrics_val.json and the run log."""
    mp.setattr(config, "MODELS_DIR", out / "models")
    mp.setattr(config, "ROOT", out)  # the run log goes to out/runs/runs.jsonl
    mp.setattr(sys, "argv", ["train", "--models", *models])
    train.main()
    val = json.loads((out / "models" / "metrics_val.json").read_text())
    runs = [json.loads(line) for line in (out / "runs" / "runs.jsonl").read_text().splitlines()]
    return {"val": val, "runs": runs, "models_dir": out / "models"}


def _record(val: dict):
    return val[val["best"]].get("candidates")


@pytest.fixture(scope="module")
def without_xgboost(trained_workspace, tmp_path_factory):
    """xgboost requested but its import failed (forced, so the run is the same on a machine where it loads), plus a
    name that is not a candidate and a repeated name."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "HAS_XGB", False)
        mp.setattr(train, "XGB_IMPORT_ERROR", LOAD_ERROR, raising=False)
        return _train(mp, tmp_path_factory.mktemp("without_xgboost"),
                      "logistic_regression", "xgboost", "xgb", "logistic_regression")


class StandInXGB:
    """Takes xgboost's constructor arguments and `fit(X, y, eval_set=, verbose=)`; a scaled logistic regression
    inside."""

    def __init__(self, **params):
        self.params = params

    def fit(self, X, y, eval_set=None, verbose=False):
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


# ---- the record ---------------------------------------------------------------------------------------------------

def test_a_requested_candidate_whose_library_cannot_load_is_recorded_as_skipped_with_the_error(without_xgboost):
    assert _record(without_xgboost["val"]) == {
        "defined": ["logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost"],
        "requested": ["logistic_regression", "xgboost", "xgb"],
        "unavailable": {"xgboost": LOAD_ERROR},
        "skipped": {"xgboost": LOAD_ERROR, "xgb": NOT_A_CANDIDATE},
    }


def test_the_shared_workspace_records_its_candidates_and_whether_xgboost_loads_here(trained_workspace):
    """conftest.py trains `--models logistic_regression hist_gradient_boosting`: xgboost is defined but not requested,
    and `unavailable` says whether its library can be imported on this machine, with the real error if not."""
    val = json.loads((config.MODELS_DIR / "metrics_val.json").read_text())
    assert _record(val) == {
        "defined": list(train.CANDIDATES),
        "requested": ["logistic_regression", "hist_gradient_boosting"],
        "unavailable": {} if train.HAS_XGB else {"xgboost": train.XGB_IMPORT_ERROR},
        "skipped": {},
    }


def test_with_xgboost_loadable_it_trains_and_nothing_is_recorded_as_unavailable(trained_workspace, tmp_path,
                                                                                 monkeypatch):
    monkeypatch.setattr(train, "HAS_XGB", True)
    monkeypatch.setattr(train, "XGB_IMPORT_ERROR", None, raising=False)
    monkeypatch.setattr(train, "XGBClassifier", StandInXGB, raising=False)
    run = _train(monkeypatch, tmp_path, "logistic_regression", "xgboost")
    assert set(run["val"]) == {"best", "logistic_regression", "xgboost"}
    assert _record(run["val"]) == {"defined": list(train.CANDIDATES), "requested": ["logistic_regression", "xgboost"],
                                   "unavailable": {}, "skipped": {}}


def test_without_models_every_candidate_counts_as_requested():
    """`fraud-train` with no `--models`, or with `--models` and no names, trains every candidate that loads."""
    trained = [c for c in train.CANDIDATES if c not in train.unavailable_candidates()]
    for given in (None, []):
        record = train.candidate_record(given, trained)
        assert record["requested"] == list(train.CANDIDATES)
        assert record["skipped"] == train.unavailable_candidates()


def test_the_defined_candidates_are_what_build_models_returns_less_the_unavailable_ones(monkeypatch):
    available = [c for c in train.CANDIDATES if c not in train.unavailable_candidates()]
    assert list(train.build_models(1.0)) == available
    monkeypatch.setattr(train, "HAS_XGB", False)
    assert list(train.build_models(1.0)) == ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    assert list(train.unavailable_candidates()) == ["xgboost"]


# ---- the reason ---------------------------------------------------------------------------------------------------

def test_import_error_is_kept_as_its_type_and_first_non_empty_line():
    xgboost_like = ValueError(
        "\nXGBoost Library (libxgboost.dylib) could not be loaded.\nLikely causes:\n  * OpenMP runtime is not "
        "installed\n\nError message(s): [\"dlopen(/Users/someone/.venv/lib/libxgboost.dylib, 0x0006): Library not "
        "loaded: @rpath/libomp.dylib\"]\n")
    assert train.describe_import_error(xgboost_like) == (
        "ValueError: XGBoost Library (libxgboost.dylib) could not be loaded.")
    assert train.describe_import_error(ModuleNotFoundError("No module named 'xgboost'")) == (
        "ModuleNotFoundError: No module named 'xgboost'")
    assert train.describe_import_error(ImportError()) == "ImportError"


def test_the_recorded_error_is_the_one_importing_xgboost_raises_here():
    if train.HAS_XGB:
        pytest.skip("xgboost can be imported here")
    try:
        importlib.import_module("xgboost")
    except (ImportError, ValueError) as e:
        assert train.XGB_IMPORT_ERROR == train.describe_import_error(e)
    else:
        pytest.fail("train.HAS_XGB is False although xgboost imports")


# ---- what did not change ------------------------------------------------------------------------------------------

def test_the_record_changes_neither_which_models_train_nor_their_metrics(without_xgboost):
    """Only the requested candidates that load were trained; the file's top-level keys are still `best` and the
    trained models (what `fraud-evaluate` loads and `fraud-model-card` lists), each model entry holds the same three
    metrics, and those are the numbers the run log recorded for the run."""
    val, models_dir = without_xgboost["val"], without_xgboost["models_dir"]
    assert val["best"] == "logistic_regression"
    assert [k for k in val if k != "best"] == ["logistic_regression"]  # what evaluate.main and model_card.build read
    assert (models_dir / "logistic_regression.joblib").exists() and not (models_dir / "xgboost.joblib").exists()
    metrics = {name: {k: v for k, v in entry.items() if k != "candidates"}
               for name, entry in val.items() if name != "best"}
    assert all(set(m) == METRIC_KEYS for m in metrics.values())
    entry = without_xgboost["runs"][-1]
    assert entry["best"] == val["best"] and entry["models"] == metrics


def test_only_the_winners_entry_carries_the_record(trained_workspace):
    val = json.loads((config.MODELS_DIR / "metrics_val.json").read_text())
    others = [name for name in val if name not in ("best", val["best"])]
    assert others and all("candidates" not in val[name] for name in others)
    assert set(val[val["best"]]) == METRIC_KEYS | {"candidates"}
