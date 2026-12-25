"""Architecture review (docs/architecture_review.md): behaviour-preserving refactors, two bug fixes, and strict
expected failures for defects in files the review does not own.

- Golden tests: MODEL_CARD.md, THREAT_MODEL.md, REPORT.md and the README summary rebuilt from a frozen artifact set
  (experiments/results/a11-architecture/golden/, synthetic PaySim-shaped data) must equal, byte for byte, the text the
  code generated before the refactor (dates normalised). The model card had no test at all before this file.
- Missing artifacts: removing any one JSON a document reads must leave a marker naming the `make` target that writes
  it. Before the fix 15 of the 24 artifacts the model card reads vanished silently, 21 of 25 from the README summary and
  7 of 11 from the threat model (scripts/sprint/a11-architecture/missing_artifacts.py).
- Output paths of the document modules follow `config` when they run, not when they were imported.
- `scorecard.rank` survives an axis that could not be measured (it raised IntCastingNaNError).
- Importing the dashboard no longer runs the Streamlit app.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, datasheet, model_card, report, scorecard, site, stability, threat_model

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "experiments" / "results" / "a11-architecture" / "golden"
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
BUILDERS = {"MODEL_CARD.md": model_card.build, "THREAT_MODEL.md": threat_model.build, "REPORT.md": report.build,
            "README_summary.md": lambda: "\n".join(report.executive_summary())}
# Which `make` target writes each artifact. Written out independently of the code under test on purpose.
PRODUCER = {"ablation.json": "ablation", "bench.json": "bench", "calibration.json": "calibrate",
            "confidence.json": "confidence", "conformal.json": "conformal", "counterfactual.json": "counterfactual",
            "datasheet.json": "datasheet", "drift.json": "drift", "experiments.json": "experiments",
            "fairness.json": "fairness", "feedback.json": "feedback", "lineage.json": "lineage",
            "metrics_val.json": "train", "ood.json": "ood", "poison.json": "poison", "policy.json": "policy",
            "privacy.json": "privacy", "release.json": "release", "replay.json": "replay", "robustness.json": "attack",
            "safety_evals.json": "safety-evals", "scorecard.json": "scorecard", "stability.json": "stability",
            "test_metrics.json": "evaluate", "threshold_policy.json": "thresholds", "thresholds.json": "evaluate",
            "tuned_params.json": "tune", "uncertainty.json": "uncertainty"}


def open_issue(reason: str):
    """Strict expected failure that only an assertion satisfies (a crash is not mistaken for the documented issue)."""
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


def _norm(text: str) -> str:
    return DATE.sub("2000-01-01", text)


def _make_targets() -> set[str]:
    return set(re.findall(r"^([\w-]+):", (REPO / "Makefile").read_text(), flags=re.MULTILINE))


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """A copy of the frozen artifact set, with config pointed at it (and away from any real Kaggle file)."""
    shutil.copytree(GOLDEN / "models", tmp_path / "models")
    shutil.copytree(GOLDEN / "reports", tmp_path / "reports")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "RAW_CSV", tmp_path / "no-kaggle-file.csv")
    return tmp_path


# ------------------------------------------------------------------------------------- behaviour unchanged
@pytest.mark.parametrize("name", list(BUILDERS))
def test_documents_are_unchanged_on_a_complete_artifact_set(frozen, name):
    assert _norm(BUILDERS[name]()) == (GOLDEN / name).read_text()


def test_default_output_paths_are_the_documented_ones():
    root = config.ROOT
    assert report.report_path() == root / "REPORT.md" and report.readme_path() == root / "README.md"
    assert model_card.card_path() == root / "MODEL_CARD.md"
    assert threat_model.threat_model_path() == root / "THREAT_MODEL.md"
    assert datasheet.datasheet_path() == root / "DATASHEET.md"
    assert site.site_path() == root / "site" / "index.html"
    assert scorecard.scorecard_path() == root / "reports" / "scorecard.md"
    assert stability.stability_path() == root / "reports" / "stability.md"


# ------------------------------------------------------------------------------------- missing artifacts
@pytest.mark.parametrize("doc", ["MODEL_CARD.md", "THREAT_MODEL.md", "README_summary.md"])
def test_every_missing_artifact_is_named_with_the_target_that_writes_it(frozen, doc):
    build = BUILDERS[doc]
    full = build()
    silent = []
    for path in sorted((frozen / "models").glob("*.json")):
        data = path.read_bytes()
        path.unlink()
        try:
            text = build()
        finally:
            path.write_bytes(data)
        if _norm(text) == _norm(full):
            continue  # this document does not read that artifact
        hint = f"`make {PRODUCER[path.name]}`"
        if text.count(hint) <= full.count(hint):
            silent.append(path.name)
    assert not silent, f"{doc} drops these artifacts without naming them: {silent}"


def test_threat_model_points_at_the_target_that_produces_the_artifact(frozen):
    """`make trust` does not run poison, feedback or release, so it is the wrong hint for their sections."""
    for name in ("poison.json", "feedback.json", "release.json"):
        (frozen / "models" / name).unlink()
    text = threat_model.build()
    assert "`make poison`" in text and "`make feedback`" in text and "`make release`" in text
    assert "`make trust`" not in text


def test_hints_name_real_make_targets():
    assert set(PRODUCER.values()) <= _make_targets()
    assert set(report.PRODUCERS.values()) <= _make_targets()


def test_nothing_missing_means_no_missing_note(frozen):
    assert "Not run" not in report.build().split("## results")[0]
    assert "Missing artifacts" not in model_card.build()


# ------------------------------------------------------------------------------------- output paths
def _real_outputs() -> dict:
    paths = [REPO / n for n in ("README.md", "REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md", "DATASHEET.md")]
    paths += [REPO / "reports" / "scorecard.md", REPO / "reports" / "stability.md", REPO / "site" / "index.html"]
    return {p: (p.stat().st_mtime_ns if p.exists() else None) for p in paths}


def test_outputs_follow_config_root_when_the_module_runs(frozen, monkeypatch):
    """The modules were imported long before `frozen` moved config.ROOT; their outputs must still land there."""
    assert report.report_path() == frozen / "REPORT.md"
    assert model_card.card_path() == frozen / "MODEL_CARD.md"
    assert threat_model.threat_model_path() == frozen / "THREAT_MODEL.md"
    assert site.site_path() == frozen / "site" / "index.html"
    before = _real_outputs()
    monkeypatch.setattr(sys, "argv", ["doc"])
    model_card.main(); threat_model.main(); report.main(); site.main()
    df = pd.DataFrame({"name": ["a", "b"], "pr_auc": [0.9, 0.5]})
    scorecard.write_report(df, scorecard.rank(df), "a")
    stability.write_report({"perturbation: true positives": {"n": 1, "mean_jaccard": 1.0, "same_top1": 1.0,
                                                             "mean_rank_corr": 1.0, "share_jaccard_below_half": 0.0,
                                                             "mean_score_change": 0.0}}, 0.01)
    for rel in ("MODEL_CARD.md", "THREAT_MODEL.md", "REPORT.md", "site/index.html", "reports/scorecard.md",
                "reports/stability.md"):
        assert (frozen / rel).exists(), rel
    assert _real_outputs() == before, "a document module wrote into the repository"


def test_config_path_helpers_follow_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path / "root")
    assert config.under_root("reports", "x.md") == tmp_path / "root" / "reports" / "x.md"
    assert config.shown(tmp_path / "root" / "reports" / "x.md") == str(Path("reports") / "x.md")
    assert config.shown(tmp_path / "elsewhere.md") == str(tmp_path / "elsewhere.md")  # no ValueError


def test_a_patched_output_attribute_still_wins(frozen, monkeypatch, tmp_path_factory):
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    monkeypatch.setattr(model_card, "CARD_PATH", elsewhere / "card.md")
    monkeypatch.setattr(report, "REPORT_PATH", elsewhere / "report.md")
    monkeypatch.setattr(report, "README_PATH", elsewhere / "README.md")
    model_card.main(); report.main()
    assert (elsewhere / "card.md").exists() and (elsewhere / "report.md").exists()
    assert not (frozen / "MODEL_CARD.md").exists() and not (frozen / "REPORT.md").exists()


# ------------------------------------------------------------------------------------- scorecard
def test_scorecard_rank_survives_an_axis_that_could_not_be_measured(tmp_path):
    """A model that catches no test fraud has no counterfactual distance (NaN); ranking used to raise."""
    df = pd.DataFrame({"name": ["a", "b", "c"], "pr_auc": [0.9, 0.5, 0.7], "cf_distance": [0.2, np.nan, 0.4]})
    r = scorecard.rank(df)
    assert list(r["PR-AUC"]) == [1, 3, 2]
    assert list(r["boundary distance"]) == [2, 3, 1]  # the unmeasured model ranks last, never first
    scorecard.write_report(df, r, "a", path=tmp_path / "scorecard.md")
    assert "- (3)" in (tmp_path / "scorecard.md").read_text()


def test_scorecard_rank_is_unchanged_without_missing_values():
    df = pd.DataFrame({"name": ["a", "b", "c"], "pr_auc": [0.9, 0.5, 0.9], "ece": [0.2, 0.1, 0.3]})
    r = scorecard.rank(df)
    assert list(r["PR-AUC"]) == [1, 3, 1] and list(r["calibration (ECE)"]) == [2, 1, 3]


# ------------------------------------------------------------------------------------- import-time behaviour
def _python(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "MPLBACKEND": "Agg", "FRAUD_LOG_REQUESTS": "0"}
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=REPO,
                         timeout=300)
    if res.returncode:
        # Not an assertion: a crashed probe must never satisfy an `open_issue` (xfail raises=AssertionError) test.
        raise RuntimeError(f"probe exited with {res.returncode}: {res.stderr[-2000:]}")
    return res


def test_a_crashed_probe_is_not_an_assertion_failure():
    """Independent verification: with `assert res.returncode == 0` an import crash satisfied the strict xfail."""
    with pytest.raises(RuntimeError, match="probe exited with 3"):
        _python("import sys\nsys.exit(3)")


def test_importing_the_dashboard_does_not_run_the_app():
    res = _python("import streamlit as st\ncalls = []\nst.set_page_config = lambda **k: calls.append(k)\n"
                  "import fraud_detection.dashboard\nprint('calls', len(calls))")
    assert "calls 0" in res.stdout


def test_documents_quote_the_disparity_line_fairness_uses():
    """report.py and model_card.py write the flag line into prose; fairness.DISPARITY_FLAG is the line applied."""
    from fraud_detection import fairness

    line = f"{fairness.DISPARITY_FLAG:g}x"
    for mod in (report, model_card):
        assert line in Path(mod.__file__).read_text(), mod.__name__


# ------------------------------------------------------------------------------------- open issues elsewhere
@open_issue("SPRINT-a11-architecture: tune.main merges new results into the old file, so a model whose new search "
            "keeps the default still gets the previous run's parameters from fraud-train")
def test_tune_drops_parameters_that_a_new_search_rejects(trained_workspace, monkeypatch):
    from fraud_detection import tune

    params = trained_workspace[0] / "tuned_params_probe.json"
    params.write_text(json.dumps({"hist_gradient_boosting": {"learning_rate": 0.2}}))
    monkeypatch.setattr(tune, "PARAMS_PATH", params)
    monkeypatch.setattr(tune, "TUNING_PATH", trained_workspace[0] / "tuning_probe.md")
    trials = pd.DataFrame([{"trial": 0, "params": "default", "val_pr_auc": 0.90, "seconds": 1.0},
                           {"trial": 1, "params": json.dumps({"learning_rate": 0.03}), "val_pr_auc": 0.80,
                            "seconds": 1.0}])
    monkeypatch.setattr(tune, "search", lambda *a, **k: trials)
    monkeypatch.setattr(sys, "argv", ["tune", "--models", "hist_gradient_boosting"])
    tune.main()
    assert "Default kept" in (trained_workspace[0] / "tuning_probe.md").read_text()
    assert "hist_gradient_boosting" not in json.loads(params.read_text())


def _make_order(goal: str) -> list[str]:
    deps = {m.group(1): m.group(2).split() for m in
            re.finditer(r"^([\w-]+):([^\n=]*)$", (REPO / "Makefile").read_text(), flags=re.MULTILINE)}
    order = []

    def visit(t):
        for d in deps.get(t, []):
            visit(d)
        if t not in order:
            order.append(t)

    visit(goal)
    return order


@open_issue("SPRINT-a11-architecture: `make real` trains before it tunes, so the evaluated model never uses the "
            "parameters tuned on the real data (and uses any stale models/tuned_params.json)")
def test_make_real_tunes_before_it_trains():
    order = _make_order("real")
    assert order.index("tune") < order.index("train")


@open_issue("SPRINT-a11-architecture: `make real` writes the model card, threat model and report before feedback and "
            "poison run, so the documents quote the previous run's feedback.json and poison.json")
def test_make_real_writes_documents_after_the_modules_they_quote():
    order = _make_order("real")
    for doc in ("model-card", "threat-model", "report"):
        assert order.index(doc) > order.index("feedback") and order.index(doc) > order.index("poison")


@open_issue("SPRINT-a11-architecture: the monitor reference records no model identity; fraud-monitor without "
            "--reference keeps an existing one, and replay and /monitor reuse it after a retrain or promotion "
            "(`make monitor` rebuilds it; make trust/all/real never do)")
def test_monitor_reference_records_the_model_it_describes(trained_workspace):
    from fraud_detection import monitor
    from fraud_detection.train import load_split

    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    X, _ = load_split("val")
    ref = monitor.build_reference(bundle, X.reindex(columns=bundle["columns"], fill_value=0).astype(float))
    assert "model_fingerprint" in ref


@open_issue("SPRINT-a11-architecture: config.data_source() checks whether a file exists at RAW_CSV now, not what "
            "produced data/processed, so any file there relabels synthetic results as Kaggle PaySim")
def test_provenance_stamp_describes_the_processed_data(trained_workspace, monkeypatch, tmp_path):
    stray = tmp_path / config.RAW_CSV.name  # the workspace's splits were built from a synthetic CSV (conftest)
    stray.write_text("step,type\n")
    monkeypatch.setattr(config, "RAW_CSV", stray)
    assert "synthetic" in config.data_source()


@open_issue("SPRINT-a11-architecture: importing the API loads matplotlib.pyplot and the training code (api -> monitor "
            "-> drift -> train/evaluate), and its first score() loads the attack library (predict -> ood -> "
            "adversarial)")
def test_serving_does_not_import_the_training_or_plotting_stack():
    res = _python("import sys\nimport fraud_detection.api\n"
                  "print([m for m in ('matplotlib.pyplot', 'fraud_detection.train', 'fraud_detection.drift') "
                  "if m in sys.modules])")
    assert res.stdout.strip().splitlines()[-1] == "[]"
