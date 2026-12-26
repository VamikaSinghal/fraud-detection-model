"""Product fixes for the portfolio review's open findings (integration group orch-portfolio).

`docs/project_positioning.md` (A20) left three strict expected failures in tests/test_sprint_portfolio.py and a list of
wording to-dos in files that sprint did not own. Each test below pins one fix and fails without it:

- A20-03: the Docker image copies `models/ensemble.joblib` and `models/monitor_reference.json` next to the model, so
  `evasion_risk` is set and `/monitor` answers in the image layout; `.dockerignore` lets exactly those files through.
- A20-02: notebook 02's last cell reads the splits `make splits` wrote instead of rewriting them with `data.split`
  alone, which dropped the six account-history columns.
- A20-11: the run log and the experiment registry no longer call a tree dirty when only the pipeline's own outputs
  differ from the commit (`reports/*.md`, the four generated documents, README.md's summary block); they list them
  in a field of their own.
- Wording: `make real` calls PaySim synthetic, names the open copy and tunes before it trains (ARC-04 in
  `docs/architecture_review.md`); pyproject's description names the models `fraud-train` fits (A20-08); SPEC.md and
  ADR 0003 say an open copy of PaySim needs no credentials (A16-01 in `docs/dataset_research.md`).
"""

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection import config

ROOT = Path(__file__).resolve().parents[1]
IMAGE_MODEL_FILES = ("best.joblib", "ensemble.joblib", "monitor_reference.json")


def flat(text: str) -> str:
    return " ".join(text.split())


# ------------------------------------------------------------------------------------------------ wording
def _make_rule(target: str) -> tuple[str, list[str], list[str]]:
    """The comment just above `target`'s rule (its lines joined), the rule's prerequisites and its recipe lines."""
    lines = (ROOT / "Makefile").read_text().splitlines()
    for i, line in enumerate(lines):
        if re.match(rf"{re.escape(target)}\s*:(?!=)", line):
            j = i
            while j > 0 and lines[j - 1].startswith("#"):
                j -= 1
            k = i + 1
            while k < len(lines) and lines[k].startswith("\t"):
                k += 1
            comment = " ".join(x.lstrip("#").strip() for x in lines[j:i])
            return comment, line.split(":", 1)[1].split(), [x.strip() for x in lines[i + 1:k]]
    raise AssertionError(f"the Makefile has no {target} rule")


def test_make_real_calls_paysim_synthetic_names_the_open_copy_and_tunes_before_it_trains():
    comment, prerequisites, recipe = _make_rule("real")
    assert ("the whole pipeline on the PaySim file (itself synthetic; needs ~/.kaggle/kaggle.json, or the open "
            "paysim_mirror copy as in proposal 4 of docs/dataset_research.md)") in comment
    assert "real PaySim" not in comment
    assert recipe == ['@echo "PaySim run complete; REPORT.md, MODEL_CARD.md and THREAT_MODEL.md are regenerated"']
    # ARC-04: tune before train, so the model `real` evaluates is fitted with the parameters tuned on that data
    assert prerequisites == ["data", "splits", "tune", "train", "evaluate", "trust", "replay", "feedback", "poison"]
    # the proposal the comment points to is the one about running the pipeline on the copy, and it says what the
    # comment repeats: the `data` step calls the Kaggle CLI, and a run on all rows spends the holdout
    research = flat((ROOT / "docs" / "dataset_research.md").read_text())
    proposal = research.split("4. **Run proposal 8 of", 1)[1].split(" 5. **", 1)[0]
    for phrase in ("`config.RAW_CSV`", "from its `splits` step onward", "calls the Kaggle CLI", "spend the holdout",
                   "steps 355-743"):
        assert phrase in proposal, phrase


def test_package_description_names_the_models_fraud_train_fits():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    # "when it can be loaded": train.HAS_XGB is whether xgboost imports (on macOS it fails without libomp)
    assert project["description"] == ("Fraud detection on PaySim-format transactions with Logistic Regression, "
                                      "Random Forest and HistGradientBoosting (XGBoost when it can be loaded)")
    from fraud_detection import train

    always = {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert set(train.build_models(pos_weight=1.0)) == always | ({"xgboost"} if train.HAS_XGB else set())


def test_spec_and_adr_0003_say_an_open_paysim_copy_needs_no_credentials(monkeypatch):
    spec = flat((ROOT / "SPEC.md").read_text())
    assert ("- A PaySim run (PaySim is itself synthetic; the open paysim_mirror copy needs no Kaggle credentials, "
            "A16-01) and a results write-up.") in spec
    assert "once Kaggle credentials are in place" not in spec
    adr = flat((ROOT / "docs" / "adr" / "0003-synthetic-stand-in.md").read_text())
    assert ("PaySim is a Kaggle download that needs credentials. (Since A16-01 an open, checksum-locked copy needs "
            "none: `fraud-benchmark download paysim_mirror`.) Without them nothing downstream") in adr
    # the command the ADR gives is a console script that takes that key; the key is an open download whose file has
    # a pinned checksum
    from fraud_detection.benchmark import cli, loaders
    from fraud_detection.benchmark.registry import REGISTRY

    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["fraud-benchmark"] == "fraud_detection.benchmark.cli:main"
    asked = []
    monkeypatch.setattr(loaders, "download", lambda key, force=False: asked.append(key) or {"key": key})
    cli.main(["download", "paysim_mirror"])
    assert asked == ["paysim_mirror"]
    assert REGISTRY["paysim_mirror"].access == "open-download"
    lock = json.loads((ROOT / "benchmarks" / "datasets.lock.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{64}", loaders.locked_files(lock["paysim_mirror"])["paysim.zip"]["sha256"])


# ------------------------------------------------------------------------------------------------ Docker (A20-03)
def _dockerfile_copies() -> list[tuple[str, str]]:
    """(source, destination) for every source of every COPY instruction, in order."""
    copies = []
    for line in (ROOT / "Dockerfile").read_text().splitlines():
        parts = line.split()
        if parts[:1] == ["COPY"]:
            assert not any(p.startswith("--") for p in parts[1:]), line  # a flag would change where files come from
            *sources, destination = parts[1:]
            copies += [(source, destination) for source in sources]
    return copies


def _glob(pattern: str) -> re.Pattern:
    """A .dockerignore pattern as a regular expression: Go's filepath.Match, plus `**` for any number of folders."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def _ignored_by_docker(path: str) -> bool:
    """Whether `docker build` leaves `path` out of the build context: the last matching line of .dockerignore
    decides (a `!` line takes the path back in), and a pattern that matches a folder matches everything in it."""
    parts = path.split("/")
    candidates = ["/".join(parts[:n]) for n in range(1, len(parts) + 1)]
    ignored = False
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pattern = _glob(line.removeprefix("!").strip().strip("/"))
        if any(pattern.match(c) for c in candidates):
            ignored = not line.startswith("!")
    return ignored


def test_docker_image_copies_the_ensemble_and_the_monitoring_reference_next_to_the_model():
    models = [(s, d) for s, d in _dockerfile_copies() if s.startswith("models/")]
    assert models == [(f"models/{name}", f"./models/{name}") for name in IMAGE_MODEL_FILES]  # best.joblib first
    # the matcher reads .dockerignore as docker does on paths whose fate is not in doubt
    assert _ignored_by_docker("data/raw/synthetic.csv") and _ignored_by_docker("models/random_forest.joblib")
    assert _ignored_by_docker("kaggle.json") and _ignored_by_docker("src/fraud_detection/kaggle.json")
    assert not _ignored_by_docker("src/fraud_detection/api.py") and not _ignored_by_docker("pyproject.toml")
    for source, _ in _dockerfile_copies():
        assert not _ignored_by_docker(source), f"the Dockerfile copies {source}, which .dockerignore leaves out"
    # nothing else from models/ enters the build context
    for other in ("tuned_params.json", "hardened.joblib", "hist_gradient_boosting.joblib", "thresholds.json"):
        assert _ignored_by_docker(f"models/{other}"), other


def test_docker_image_layout_serves_the_evasion_flag_and_the_monitor(trained_workspace, tmp_path, monkeypatch):
    """`make train evaluate trust monitor docker` replayed on the test workspace: the image holds what the
    Dockerfile copies and nothing else from models/, and the API serves from that."""
    import joblib
    from fastapi.testclient import TestClient

    from fraud_detection import api, monitor

    workspace, raw = trained_workspace
    context = tmp_path / "context" / "models"
    context.mkdir(parents=True)
    shutil.copy(workspace / "models_dir" / "best.joblib", context / "best.joblib")
    best = joblib.load(context / "best.joblib")
    # the dictionary `make trust` (uncertainty.main) writes; its members here are the workspace's two trained models
    # rather than bootstrap refits of the best one, which would only make the test slower
    members = [joblib.load(workspace / "models_dir" / f"{name}.joblib")["model"]
               for name in ("logistic_regression", "hist_gradient_boosting")]
    joblib.dump({"name": best["name"], "members": members, "columns": best["columns"]}, context / "ensemble.joblib")
    # `make monitor`: fraud-monitor --reference, on the workspace's validation split
    monkeypatch.setattr(monitor, "REFERENCE_PATH", context / "monitor_reference.json")
    monkeypatch.setattr(sys, "argv", ["fraud-monitor", "--reference", "--model", str(context / "best.joblib")])
    monitor.main()
    (context / "random_forest.joblib").write_bytes(b"another model file, which .dockerignore leaves out")

    image = tmp_path / "image"  # the Dockerfile's WORKDIR, /app
    for source, destination in _dockerfile_copies():
        if not source.startswith("models/"):
            continue  # pyproject.toml, README.md and src/: the package under test
        assert not _ignored_by_docker(source) and (context.parent / source).exists(), f"docker build fails: {source}"
        (image / destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(context.parent / source, image / destination)
    (image / "runs").mkdir()  # RUN mkdir -p /app/runs

    rows = pd.read_csv(raw).drop(columns=["isFraud", "isFlaggedFraud"]).head(12)
    monkeypatch.setattr(config, "ROOT", image)
    monkeypatch.setattr(config, "MODELS_DIR", image / "models")
    monkeypatch.setattr(config, "PROCESSED_DIR", image / "data" / "processed")  # .dockerignore leaves data/ out
    monkeypatch.setattr(monitor, "REFERENCE_PATH", image / "models" / "monitor_reference.json")  # import-time value
    monkeypatch.setenv("FRAUD_API_KEY", "test-key-for-this-test-only")
    monkeypatch.setenv("FRAUD_REQUIRE_API_KEY", "1")
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "1")
    monkeypatch.delenv("FRAUD_MODEL_SHA256", raising=False)
    monkeypatch.delenv("FRAUD_ENSEMBLE_SHA256", raising=False)
    caches = (api.get_bundle, api.get_ensemble, api.get_fingerprint)
    for f in caches:
        f.cache_clear()
    try:
        client = TestClient(api.app)
        headers = {"X-API-Key": "test-key-for-this-test-only"}
        assert client.get("/health").json()["ensemble"] is True
        scored = client.post("/predict/batch", json=json.loads(rows.to_json(orient="records")), headers=headers)
        assert scored.status_code == 200, scored.json()
        assert all(s["evasion_risk"] in ("low", "elevated", "high") for s in scored.json())
        status = client.get("/monitor?last=12", headers=headers)
        assert status.status_code == 200, status.json()
        assert status.json()["n"] == 12
    finally:
        for f in caches:
            f.cache_clear()
    assert sorted(p.name for p in (image / "models").iterdir()) == sorted(IMAGE_MODEL_FILES)


# ------------------------------------------------------------------------------------------------ notebook 02 (A20-02)
def _run_last_cell_of_notebook_02(raw: Path, monkeypatch) -> dict:
    """Run notebook 02's last code cell with the names its first code cell defines (`config`, `pd`, the raw frame
    `df`). Writing any parquet file fails the test."""
    from fraud_detection import data

    cells = json.loads((ROOT / "notebooks" / "02_features.ipynb").read_text())["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for name in ("import pandas as pd", "from fraud_detection import config", "df = load_raw("):
        assert name in code[0], name

    def refuse(*args, **kwargs):
        raise AssertionError("notebook 02 wrote a parquet file; the splits are written by `make splits` (A20-02)")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", refuse)
    namespace = {"config": config, "pd": pd, "df": data.load_raw(raw)}
    exec(code[-1], namespace)  # noqa: S102 - the repository's own notebook cell
    return namespace


def test_notebook_02_reads_the_splits_make_splits_wrote_and_writes_none(trained_workspace, tmp_path, monkeypatch,
                                                                         capsys):
    from fraud_detection.sequence import history_columns

    workspace, raw = trained_workspace
    processed = tmp_path / "processed"
    shutil.copytree(workspace / "processed_dir", processed)  # what `make splits` (data.main) wrote
    before = {p.name: p.read_bytes() for p in processed.iterdir()}
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    namespace = _run_last_cell_of_notebook_02(raw, monkeypatch)
    assert {p.name: p.read_bytes() for p in processed.iterdir()} == before
    history = history_columns("dest") + history_columns("orig")
    for name in ("train", "val", "test"):
        part = namespace["parts"][name]
        pd.testing.assert_frame_equal(part, pd.read_parquet(processed / f"{name}.parquet"))
        assert set(history) <= set(part.columns), name  # the columns the old cell's data.split output lacked
    assert capsys.readouterr().out.count(f"{len(history)} of {len(history)} account-history columns") == 3


def test_notebook_02_without_splits_says_to_run_make_splits_and_writes_nothing(trained_workspace, tmp_path,
                                                                                monkeypatch, capsys):
    _, raw = trained_workspace
    processed = tmp_path / "processed"
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    namespace = _run_last_cell_of_notebook_02(raw, monkeypatch)
    assert not processed.exists() and "parts" not in namespace
    assert "run `make splits`" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ run log (A20-11)
def _commit(repo: Path, files: dict[str, str]) -> list[str]:
    """A repository holding `files` in one commit (a fresh clone); returns the git command prefix for it."""
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fresh clone"], check=True)
    return git


def test_run_log_and_registry_list_the_pipelines_rewrites_apart_from_code_changes(tmp_path, monkeypatch):
    from fraud_detection import runlog, tracking
    from fraud_detection.report import MARKERS

    start, end = MARKERS
    readme = f"# Fraud detection\n\nHand-written introduction.\n\n{start}\n- PR-AUC 0.8887\n{end}\n\nHand-written.\n"
    outputs = ["DATASHEET.md", "MODEL_CARD.md", "REPORT.md", "THREAT_MODEL.md", "reports/model comparison.md",
               "reports/tuning.md"]
    repo = tmp_path / "clone"
    git = _commit(repo, {"src/model.py": "ALPHA = 1\n", "reports/sub/notes.md": "kept by hand\n", "README.md": readme,
                         **{path: "| Trial | Seconds |\n| 7 | 6.4 |\n" for path in outputs}})
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    assert runlog.tracked_changes() == {"code": [], "regenerated": []} and runlog.git_dirty() is False

    # what the documented quick start does to a fresh clone before `fraud-train` records its run: the same code,
    # new timings in the reports and new numbers in README.md's summary block
    for path in outputs:
        (repo / path).write_text("| Trial | Seconds |\n| 7 | 12.9 |\n")
    (repo / "README.md").write_text(readme.replace("0.8887", "0.8512"))
    rewritten = sorted(["README.md", *outputs])
    assert runlog.git_dirty() is False
    entry = runlog.record(kind="orch-portfolio-test")
    assert entry["git_dirty"] is False and sorted(entry["git_regenerated"]) == rewritten
    state = tracking.git_state(repo)
    assert state["commit"] and state["branch"] and state["dirty"] is False
    assert sorted(state["regenerated"]) == rewritten
    assert tracking.git_state(repo / "src") == state  # paths are the repository's, whatever folder asks
    saved = tracking.record("rewritten-clone", study="orch-portfolio", dataset="synthetic", metrics={"pr_auc": 0.9},
                            dataset_fingerprint="0" * 16, registry=tmp_path / "registry")
    assert not any("dirty" in p for p in tracking.validate(json.loads(saved.read_text())))

    # a change outside the summary block, to code, to a file below reports/, or a rename that moves code into
    # reports/ is a change to the repository
    (repo / "README.md").write_text(readme.replace("Hand-written.", "Edited by hand."))
    assert runlog.tracked_changes()["code"] == ["README.md"] and runlog.git_dirty() is True
    (repo / "README.md").write_text(readme)
    (repo / "reports" / "sub" / "notes.md").write_text("edited\n")
    assert runlog.tracked_changes()["code"] == ["reports/sub/notes.md"]
    subprocess.run([*git, "checkout", "-q", "--", "reports/sub/notes.md"], check=True)
    (repo / "src" / "model.py").write_text("ALPHA = 2\n")
    assert runlog.tracked_changes()["code"] == ["src/model.py"] and tracking.git_state(repo)["dirty"] is True
    subprocess.run([*git, "checkout", "-q", "--", "src/model.py"], check=True)
    subprocess.run([*git, "mv", "src/model.py", "reports/model.md"], check=True)
    changes = runlog.tracked_changes()
    assert "src/model.py" in changes["code"] and "reports/model.md" in changes["regenerated"]
    assert runlog.git_dirty() is True


def test_run_log_and_registry_say_unknown_outside_a_checkout(tmp_path, monkeypatch):
    from fraud_detection import runlog, tracking

    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    assert runlog.tracked_changes() is None and runlog.git_dirty() is None
    entry = runlog.record(kind="orch-portfolio-test")
    assert entry["git_dirty"] is None and entry["git_regenerated"] is None
    assert tracking.git_state(tmp_path) == {"commit": None, "branch": None, "dirty": None, "regenerated": None}


def test_make_docker_names_a_missing_model_file_before_it_builds(tmp_path):
    # The image COPYs three model files, and docker build fails on the first one missing with only a COPY error, so
    # the target checks them first and says which make targets write them (orch-portfolio review follow-up).
    if shutil.which("make") is None:
        pytest.skip("make is not installed")

    def run():
        r = subprocess.run(["make", "-f", str(ROOT / "Makefile"), "-C", str(tmp_path), "docker"],
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    code, out = run()
    assert code != 0 and "missing models/best.joblib" in out and "make monitor" in out, out
    assert "docker build" not in out, out  # make echoes the build line only if it gets there
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "best.joblib").write_bytes(b"")
    (tmp_path / "models" / "ensemble.joblib").write_bytes(b"")
    code, out = run()
    assert code != 0 and "missing models/monitor_reference.json" in out and "docker build" not in out, out

