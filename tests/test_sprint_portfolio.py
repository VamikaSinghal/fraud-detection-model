"""Sprint A20 (portfolio and product): claim-level tests for the README's hand-written sections and the new guides,
plus strict expected-failures for three product bugs in files this branch does not own.

The README tests read only tracked files (README.md, Makefile, pyproject.toml, reports/*.md, benchmark results and
registry records), so they behave the same on a fresh clone and in CI. Each test that guards a README fix fails on
the README as it was at commit 31ce390.
"""

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection import config

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOCS = {name: ROOT / "docs" / name for name in ("QUICKSTART.md", "EXPERIMENT_GUIDE.md", "project_positioning.md")}
STEPS = ROOT / "scripts" / "sprint" / "a20-portfolio" / "tune_first.steps"
# the top-level modules at commit 31ce390; a module added later is its author's to list (ARCHITECTURE.md)
MODULES_AT_31CE390 = {
    "ablation", "adaptive_attack", "adversarial", "api", "bench", "calibration", "confidence", "config", "conformal",
    "counterfactual", "dashboard", "data", "datasheet", "drift", "evaluate", "experiments", "explain", "fairness",
    "feedback", "features", "lineage", "model_card", "monitor", "narrate", "ood", "poison", "policy", "predict",
    "privacy", "release", "replay", "report", "research_dashboard", "runlog", "safety_evals", "schema", "scorecard",
    "sequence", "site", "stability", "stats", "synth", "threat_model", "thresholds", "tracking", "train", "tune",
    "uncertainty",
}


def strict_xfail(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"SPRINT-a20-portfolio: {reason}")


# ------------------------------------------------------------------------------------------------ README helpers
def readme_text() -> str:
    return README.read_text()


def hand_written(text: str | None = None) -> str:
    """The README without the block that fraud-report regenerates."""
    text = readme_text() if text is None else text
    return re.sub(r"<!-- summary:start -->.*?<!-- summary:end -->", "", text, flags=re.S)


def section(title: str, text: str | None = None) -> str:
    text = readme_text() if text is None else text
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    assert m, f"README has no '## {title}' section"
    return m.group(1)


def code_blocks(text: str) -> list[str]:
    """Fenced blocks of any language (the fence must start a line, so a closing fence never opens a block)."""
    return re.findall(r"^```[^\n]*\n(.*?)^```[ \t]*$", text, flags=re.S | re.M)


def make_commands(text: str) -> list[list[str]]:
    """The targets of every `make ...` command in the text's code blocks, one list per command, in order
    (variables like X=1 skipped; `make a && make b` is two commands)."""
    out = []
    for block in code_blocks(text):
        for line in block.splitlines():
            for part in line.split("#")[0].split("&&"):
                words = part.split()
                if words[:1] == ["make"]:
                    out.append([w for w in words[1:] if "=" not in w])
    return out


def make_targets_in(text: str) -> list[str]:
    return [t for cmd in make_commands(text) for t in cmd]


def code_text(text: str) -> str:
    """Code blocks and inline code spans only, where commands are written."""
    return "\n".join(code_blocks(text) + re.findall(r"`([^`\n]+)`", text))


def makefile_targets() -> set[str]:
    return set(re.findall(r"^([a-z][a-z-]*):", (ROOT / "Makefile").read_text(), flags=re.M))


def slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    return {slug(h) for h in re.findall(r"^#{1,6} (.+)$", path.read_text(), flags=re.M)}


# ------------------------------------------------------------------------------------------------ README: framing
def test_readme_opening_says_the_numbers_are_synthetic_and_real_paysim_never_ran():
    opening = readme_text().split("## How it fits together")[0]
    assert "synthetic" in opening and "never been run" in opening
    assert "58 frauds" in opening
    # the deployed decision, not only the raw-threshold recall (AUD-09)
    assert "blocks 12 of the 58 test frauds" in opening and "sends 43" in opening


def test_readme_has_a_mermaid_architecture_diagram_naming_real_modules():
    m = re.search(r"```mermaid\n(.*?)```", readme_text(), flags=re.S)
    assert m, "no mermaid diagram"
    named = set(re.findall(r"\b([a-z_]+)\.py\b", m.group(1)))
    assert named and named <= {p.stem for p in (ROOT / "src" / "fraud_detection").glob("*.py")}


def test_readme_deployed_decision_numbers_match_the_audit_evidence():
    """12 blocked / 43 reviewed / 3 allowed and 1.17% review share: AUD-09's evidence (re-measured by
    scripts/sprint/a20-portfolio/facts.py at 31ce390, experiments/results/a20-portfolio/facts.json)."""
    evidence = next(f for f in json.loads((ROOT / "docs" / "audit_findings.json").read_text())["findings"]
                    if f["id"] == "AUD-09")["evidence"]
    assert "12/58" in evidence and "43 frauds go to review" in evidence and "3 are auto-allowed" in evidence
    assert "1.17%" in evidence
    facts = json.loads((ROOT / "experiments" / "results" / "a20-portfolio" / "facts.json").read_text())
    d = facts["deployed_decision"]["by_class"]["fraud"]
    assert (d["fraud"], d["review"], d["legit"]) == (12, 43, 3)
    assert facts["deployed_decision"]["review_share"] == 0.0117
    sig = facts["bookkeeping_signature"]
    assert (sig["fires_on_frauds"], sig["frauds"], sig["fires_on_legit"], sig["legit"]) == (227, 390, 0, 299610)
    opening = readme_text().split("## How it fits together")[0]
    assert "227 of its 390 frauds" in opening and "299,610" in opening and "1.17%" in opening


@pytest.mark.parametrize("phrase", [
    "privacy-safe request log",                        # the log is pseudonymous (AUD-21)
    "doubles as an evasion detector",                  # disagreement is a score proxy (AUD-11)
    "which moves the boundary ten times further away",  # different targets, saturating distance (AUD-13)
    "rejects any note that cites a number",            # 28% caught on an independent corpus (A10)
    "106 tests",                                       # stale count
    "Fraud detection on the PaySim mobile-money dataset, built",  # every artifact is synthetic (AUD-20, AUD-27)
    "fraud-train applies the winner",                  # it does not in the documented order (ARC-04)
    "a strict mode for CI",                            # CI runs the non-strict check
])
def test_readme_hand_written_text_drops_claims_the_audits_contradict(phrase):
    assert phrase not in hand_written()


# ------------------------------------------------------------------------------------------------ README: quick start
def test_readme_quick_start_tunes_before_it_trains():
    targets = make_targets_in(section("Quick start"))
    assert "tune" in targets and "train" in targets
    assert targets.index("tune") < targets.index("train")


def test_readme_quick_start_regenerates_documents_after_every_artifact_they_quote():
    targets = make_targets_in(section("Quick start"))
    last_writer = max(targets.index(t) for t in ("release", "feedback", "poison", "bench") if t in targets)
    for doc in ("model-card", "report", "threat-model", "site", "datasheet"):
        positions = [i for i, t in enumerate(targets) if t == doc]
        assert positions and max(positions) > last_writer, doc
    assert targets.index("lineage", last_writer) > last_writer


DOCUMENT_TARGETS = {"datasheet", "lineage", "model-card", "threat-model", "report", "site"}


def test_readme_quick_start_is_the_order_that_was_verified():
    """The quick start's two blocks (the pipeline, then "use what it built"), command by command, are what
    scripts/sprint/a20-portfolio/tune_first.steps ran from a clean copy. That run expands `make trust` and the document
    regeneration into their steps and leaves out `make setup` (uv), `make test` (the suite runs in the CI replica)
    and `make docker` (no Docker here)."""
    ran = []
    for line in STEPS.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        _, documented, _ = line.split("\t")
        if not documented.startswith("make "):
            continue
        words = [w for w in documented.split(":")[0].split()[1:] if "=" not in w]
        target = "documents" if len(words) > 1 else words[0]
        if not ran or ran[-1] != target:
            ran.append(target)
    readme = []
    for cmd in make_commands(section("Quick start")):
        if len(cmd) > 1 and set(cmd) <= DOCUMENT_TARGETS:
            readme.append("documents")
        else:
            readme.extend(t for t in cmd if t not in ("setup", "test", "docker"))
    assert readme == ran
    assert "Then use what it built" in section("Quick start")


def test_every_make_target_in_the_readme_exists():
    missing = sorted(set(make_targets_in(readme_text())) - makefile_targets())
    assert not missing, missing


def test_every_fraud_command_in_the_readme_and_guides_is_a_console_script():
    scripts = set(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"])
    for path in (README, *DOCS.values()):
        named = set(re.findall(r"(?<![\w/.-])(fraud-[a-z]+(?:-[a-z]+)*)", code_text(path.read_text())))
        named -= {"fraud-api"}  # the Docker image's name (`make docker`), not a command
        assert named <= scripts, (path.name, sorted(named - scripts))


def test_every_python_module_named_in_the_guides_exists():
    for path in (README, *DOCS.values()):
        for mod in re.findall(r"python -m (fraud_detection(?:\.[a-z_]+)+)", code_text(path.read_text())):
            assert (ROOT / "src" / Path(*mod.split("."))).with_suffix(".py").exists(), (path.name, mod)


# ------------------------------------------------------------------------------------------------ the literal runs
STEP_LISTS = ["ci_replica", "readme_literal", "literal_core", "tune_first", "quickstart"]


def make_recipe(target: str, variables: dict[str, str]) -> list[str]:
    """The commands `make target VAR=value...` runs, expanded the way make expands the three forms the Makefile uses
    (`$(if $(V),a,b)`, `$(or $(V),default)`, `$(V)`); `@echo` lines dropped."""
    m = re.search(rf"^{re.escape(target)}:[^\n]*\n((?:\t[^\n]*\n?)+)", (ROOT / "Makefile").read_text(), flags=re.M)
    assert m, f"no recipe for {target}"
    out = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if line.startswith("@"):
            continue
        nested = r"((?:[^,()]|\$\(\w+\))*)"  # a branch may itself contain a plain $(VAR)
        line = re.sub(rf"\$\(if \$\((\w+)\),{nested},{nested}\)", lambda g: g[2] if variables.get(g[1]) else g[3], line)
        line = re.sub(r"\$\(or \$\((\w+)\),([^)]*)\)", lambda g: variables.get(g[1]) or g[2], line)
        line = re.sub(r"\$\((\w+)\)", lambda g: variables.get(g[1], ""), line)
        out.append(" ".join(line.split()))
    return out


def through_the_wrapper(command: str) -> str:
    """`uv run fraud-x args` as the sprint wrapper runs it: `$PY -m <the console script's module> args`."""
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    words = command.split()
    assert words[:2] == ["uv", "run"], command
    words = words[2:]
    if words[0] == "python":
        return " ".join(["$PY", *words[1:]])
    if words[0] in scripts:
        module, func = scripts[words[0]].split(":")
        assert func == "main"
        source = (ROOT / "src" / Path(*module.split("."))).with_suffix(".py").read_text()
        assert re.search(r'^if __name__ == "__main__":\n\s+(raise SystemExit\()?main\(\)', source, flags=re.M), module
        return " ".join(["$PY", "-m", module, *words[1:]])
    return " ".join(["$PY", "-m", *words])  # pytest, uvicorn, streamlit: modules of the same name


@pytest.mark.parametrize("name", STEP_LISTS)
def test_step_lists_run_what_the_makefile_and_ci_run(name):
    """The clean-copy runs could not call `make` or `uv` (shared virtualenv), so each step list gives, per step, the
    documented command and the command that was run. This checks the translation mechanically: the command run is
    the Makefile recipe (or the CI line) with `uv run fraud-x` replaced by `$PY -m <module behind fraud-x>`."""
    checked = 0
    for line in (STEPS.parent / f"{name}.steps").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        step, documented, ran = line.split("\t")
        if documented.startswith("uv run "):  # a CI line
            expected = [through_the_wrapper(documented)]
        elif documented.startswith("make ") and "serve_smoke.py" not in ran and "demo_smoke.py" not in ran:
            head, _, one = documented.partition(": ")  # "make trust: attack" is the attack step of `make trust`
            words = head.split()[1:]
            variables = dict(w.split("=", 1) for w in words if "=" in w)
            target = one or next(w for w in words if "=" not in w)
            expected = [through_the_wrapper(c) for c in make_recipe(target, variables)]
        else:
            continue  # shell lines of the guides, and the server start-up scripts (checked below)
        ran = ran.replace(" -p no:cacheprovider", "")  # keeps pytest from writing a cache into the copy
        if step == "lint":
            assert ran.endswith("/ruff check src tests") and documented == "uv run ruff check src tests"
        elif step in ("narrate", "monitor") or (step == "predict" and "&&" in ran):
            assert ran.split(" && ")[-1] == expected[-1], (step, ran, expected)
        else:
            assert [ran] == expected, (step, ran, expected)
        checked += 1
    assert checked >= 3, name


def test_server_smoke_scripts_start_what_make_serve_and_make_demo_start():
    serve, demo = make_recipe("serve", {})[0], make_recipe("demo", {})[0]
    assert serve == "uv run uvicorn fraud_detection.api:app --reload --port 8000"
    assert demo == "uv run streamlit run src/fraud_detection/dashboard.py"
    here = STEPS.parent
    serve_src, demo_src = (here / "serve_smoke.py").read_text(), (here / "demo_smoke.py").read_text()
    assert '"-m", "uvicorn", "fraud_detection.api:app", "--reload", "--port"' in serve_src
    assert '"-m", "streamlit", "run", APP' in demo_src and 'APP = "src/fraud_detection/dashboard.py"' in demo_src


# ------------------------------------------------------------------------------------------------ README: layout
def test_readme_layout_lists_only_modules_that_exist_and_every_module_at_31ce390():
    block = code_blocks(section("Layout"))[0].split("\ndocs/")[0]  # the src/fraud_detection/ part
    listed = set(re.findall(r"\b([a-z_]+)\.py\b", block))
    existing = {p.stem for p in (ROOT / "src" / "fraud_detection").glob("*.py")} - {"__init__"}
    assert listed <= existing, sorted(listed - existing)
    assert MODULES_AT_31CE390 & existing <= listed, sorted((MODULES_AT_31CE390 & existing) - listed)


def test_readme_adr_count_matches_the_folder():
    n = len(list((ROOT / "docs" / "adr").glob("0*.md")))
    words = {10: "ten", 11: "eleven", 12: "twelve"}
    assert f"{words.get(n, n)} architecture decision records" in section("Layout")


# ------------------------------------------------------------------------------------------------ README: numbers
def test_readme_benchmark_numbers_match_the_committed_results():
    within = json.loads((ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json").read_text())
    native = [r for r in within if r["featureset"] == "native"]
    temporal = {r["dataset"]: [] for r in native if r["split"] == "temporal"}
    for r in native:
        if r["split"] == "temporal":
            temporal[r["dataset"]].append(r)
    means = {d: sum(r["pr_auc"] for r in rs) / len(rs) for d, rs in temporal.items()}
    assert round(min(means.values()), 2) == 0.19 and round(max(means.values()), 2) == 0.84
    ulb_frauds = {int(r["frauds"]) for r in temporal["ulb_creditcard"]}
    assert ulb_frauds == {75}
    sd = lambda xs: (sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5  # noqa: E731
    assert round(sd([r["pr_auc"] for r in temporal["ulb_creditcard"]]), 3) == 0.021
    assert round(sd([r["pr_auc"] for r in temporal["synthetic_paysim"]]), 3) == 0.051
    bench = section("Multi-dataset benchmark")
    for s in ("0.19 (BAF)", "0.84", "75 test frauds", "sd 0.021 and 0.051"):
        assert s in bench, s


def test_readme_transfer_counts_match_the_committed_report():
    text = (ROOT / "reports" / "benchmark_transfer.md").read_text()
    ft = re.findall(r"warm-start fine-tune [0-9.]+ \(([a-z ]+)\)", text)
    score = re.findall(r"source score as a feature [0-9.]+ \(([a-z ]+)\)", text)
    assert (len(ft), ft.count("hurts"), ft.count("helps")) == (18, 8, 2)
    assert (len(score), score.count("no clear gain")) == (18, 17)
    assert "hurts in 8 of 18" in section("Multi-dataset benchmark") and "17 of 18" in section("Multi-dataset benchmark")


def registry_metric(study: str, name: str, metric: str):
    recs = [json.loads(p.read_text()) for p in sorted((ROOT / "experiments" / "registry" / study).glob(f"*.{name}.*"))]
    assert recs, (study, name)
    return recs[-1]["metrics"][metric]


def test_readme_numbers_quoted_from_other_audits_match_their_registry_records():
    text = hand_written()
    assert round(registry_metric("a11-architecture", "readme_order_untuned_model", "test_pr_auc_readme_order"), 3) \
        == 0.855 and "0.855 instead of 0.889" in text
    assert round(100 * registry_metric("a10-llm-safety", "gate_independent_corpus_current", "detection_overall")) == 28
    assert round(100 * registry_metric("a10-llm-safety", "gate_independent_corpus_current",
                                       "false_rejection_overall")) == 18
    assert "rejects 28% of the unfaithful ones and 18% of the faithful ones" in text
    sims = [registry_metric("a03-statistics", "release_gate_simulation", f"seed_{i}") for i in (1, 2, 3, 4)]
    assert sims == [0.0, 0.0, 0.0, 0.0] and "0 times in 120" in text
    confidence = (ROOT / "reports" / "confidence.md").read_text()
    assert "Test split: 45,000 rows, 58 frauds" in confidence and "45,000 rows and 58 frauds" in text


# ------------------------------------------------------------------------------------------------ links in the docs
@pytest.mark.parametrize("path", [README, *DOCS.values()], ids=lambda p: p.name)
def test_relative_links_and_anchors_resolve(path):
    for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
        if re.match(r"[a-z]+://", target):
            continue
        file_part, _, anchor = target.partition("#")
        dest = (path.parent / file_part).resolve() if file_part else path
        assert dest.exists(), (path.name, target)
        if anchor and dest.suffix == ".md":
            assert anchor in anchors(dest), (path.name, target)


@pytest.mark.parametrize("path", [README, *DOCS.values()], ids=lambda p: p.name)
def test_no_unfilled_placeholders(path):
    text = path.read_text()
    assert "<<PENDING" not in text and "To be completed" not in text


def test_guides_name_only_files_that_exist():
    for path in DOCS.values():
        for ref in re.findall(r"`((?:src|docs|scripts|tests|experiments|benchmarks|reports)/[^`*<> ]+)`",
                              path.read_text()):
            ref = ref.rstrip("/.,")
            if any(x in ref for x in ("<", "NAME", "{")):
                continue
            assert (ROOT / ref).exists() or list(ROOT.glob(ref)), (path.name, ref)


# ------------------------------------------------------------------------------------------------ open product bugs
def _image_model_files() -> list[str]:
    """The files under models/ that the Dockerfile copies into the image."""
    names = []
    for line in (ROOT / "Dockerfile").read_text().splitlines():
        parts = line.split()
        if parts[:1] == ["COPY"] and len(parts) >= 3 and parts[1].startswith("models/"):
            names.append(Path(parts[1]).name)
    return names


@strict_xfail("the Docker image copies only models/best.joblib, so GET /monitor answers 503 in the container and "
              "the fix its message names (fraud-monitor --reference) cannot run there (no data/, read-only models/); "
              "ship the monitoring reference with the model (in the bundle, or COPY it and make `make docker` "
              "depend on `make monitor`), or stop documenting /monitor for the image")
def test_monitor_endpoint_works_in_the_docker_image_layout(trained_workspace, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fraud_detection import api, monitor
    from fraud_detection.train import load_split

    workspace, raw = trained_workspace
    image = tmp_path / "image"
    (image / "models").mkdir(parents=True)
    (image / "data" / "processed").mkdir(parents=True)
    for name in _image_model_files():
        if name == "monitor_reference.json":  # built the way `make monitor` builds it before `make docker`
            import joblib

            bundle = joblib.load(workspace / "models_dir" / "best.joblib")
            X_val, _ = load_split("val")
            ref = monitor.build_reference(bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))
            (image / "models" / name).write_text(json.dumps(ref))
        elif (workspace / "models_dir" / name).exists():
            shutil.copy(workspace / "models_dir" / name, image / "models" / name)
    rows = pd.read_csv(raw).drop(columns=["isFraud", "isFlaggedFraud"]).head(12)
    monkeypatch.setattr(config, "ROOT", image)
    monkeypatch.setattr(config, "MODELS_DIR", image / "models")
    monkeypatch.setattr(config, "PROCESSED_DIR", image / "data" / "processed")
    monkeypatch.setattr(monitor, "REFERENCE_PATH", image / "models" / "monitor_reference.json")
    monkeypatch.setenv("FRAUD_API_KEY", "test-key-for-this-test-only")
    monkeypatch.setenv("FRAUD_REQUIRE_API_KEY", "1")
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "1")
    monkeypatch.delenv("FRAUD_MODEL_SHA256", raising=False)
    for f in (api.get_bundle, api.get_ensemble, api.get_fingerprint):
        f.cache_clear()
    try:
        client = TestClient(api.app)
        headers = {"X-API-Key": "test-key-for-this-test-only"}
        scored = client.post("/predict/batch", json=json.loads(rows.to_json(orient="records")), headers=headers)
        if scored.status_code != 200:  # a different failure must not pass as the expected one
            pytest.fail(f"scoring failed in the image layout: {scored.status_code} {scored.json()}")
        status = client.get("/monitor?last=12", headers=headers)
        assert status.status_code == 200, status.json()
    finally:
        for f in (api.get_bundle, api.get_ensemble, api.get_fingerprint):
            f.cache_clear()


@strict_xfail("notebooks/02_features.ipynb ends by writing data/processed/{train,val,test}.parquet with data.split "
              "alone: no schema check and none of the six account-history columns `make splits` adds. Nothing fails "
              "afterwards (features.engineer recomputes history inside each split), so every later module silently "
              "scores test rows that cannot see their accounts' earlier train and validation rows; let the notebook "
              "call data.main's steps or stop writing data/processed")
def test_notebook_02_writes_the_same_split_files_as_make_splits(trained_workspace, tmp_path, monkeypatch):
    from fraud_detection import data

    workspace, raw = trained_workspace
    nb = json.loads((ROOT / "notebooks" / "02_features.ipynb").read_text())
    writers = [c for c in ("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")
               if "PROCESSED_DIR" in c and "to_parquet" in c]
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    expected = pd.read_parquet(workspace / "processed_dir" / "test.parquet")
    for code in writers:
        exec(code, {"df": data.load_raw(raw), "config": config})  # noqa: S102 - the repository's own notebook cell
        written = pd.read_parquet(tmp_path / "processed" / "test.parquet")
        assert list(written.columns) == list(expected.columns)


@strict_xfail("runlog.git_dirty (and tracking.git_state) call the tree dirty when any tracked file differs, and the "
              "pipeline itself rewrites tracked files: `make tune` rewrites reports/tuning.md, whose Seconds column "
              "changes on every run, before `make train` writes its run-log entry. So every run of the documented "
              "quick start from a fresh clone is logged as modified code (`make runs` shows the commit with a `*`); "
              "ignore the files the pipeline writes, or stop committing them (A20-11)")
def test_run_log_does_not_call_a_fresh_clone_dirty_because_the_pipeline_rewrote_a_report(tmp_path, monkeypatch):
    from fraud_detection import runlog

    repo = tmp_path / "clone"
    (repo / "src").mkdir(parents=True)
    (repo / "reports").mkdir()
    (repo / "src" / "model.py").write_text("ALPHA = 1\n")
    (repo / "reports" / "tuning.md").write_text("| Trial | Val PR-AUC | Seconds |\n| 7 | 0.8859 | 6.4 |\n")
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fresh clone"], check=True)
    monkeypatch.setattr(config, "ROOT", repo)
    assert runlog.git_dirty() is False  # nothing has run yet
    # what `make tune` does to the clone before `make train` records the run: same code, new timings
    (repo / "reports" / "tuning.md").write_text("| Trial | Val PR-AUC | Seconds |\n| 7 | 0.8859 | 12.9 |\n")
    assert runlog.git_dirty() is False, "the code that ran is exactly the commit; only a generated report changed"
