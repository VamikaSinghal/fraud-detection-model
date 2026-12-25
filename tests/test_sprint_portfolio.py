"""Sprint A20 (portfolio and product): claim-level tests for the README's hand-written sections and the new guides,
plus strict expected-failures for three product bugs in files this branch does not own.

The README tests read only tracked files (README.md, Makefile, pyproject.toml, reports/*.md, benchmark results and
registry records), so they behave the same on a fresh clone and in CI. Each test that guards a README fix fails on
the README as it was at commit 31ce390.
"""

import importlib.util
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


def flat(text: str) -> str:
    """Whitespace collapsed, so a phrase matches wherever the paragraph happens to wrap."""
    return " ".join(text.split())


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
A16 = ROOT / "experiments" / "results" / "a16-datasets"


def test_readme_opening_says_the_numbers_are_synthetic_and_what_the_open_paysim_copy_shows():
    """The opening once said PaySim "needs a Kaggle account and has never been run". The dataset research on this
    branch registered an open copy (`paysim_mirror`, A16-01) and measured it (A16-02, A16-03), and PaySim is itself a
    simulator; the opening gives those numbers, checked here against the research's committed result files."""
    opening = flat(readme_text().split("## How it fits together")[0])
    assert "synthetic" in opening and "58 frauds" in opening
    # the deployed decision, not only the raw-threshold recall (AUD-09)
    assert "blocks 12 of the 58 test frauds" in opening and "sends 43" in opening
    assert "never been run" not in opening and "needs a Kaggle account" not in opening
    assert "itself synthetic" in opening and "`paysim_mirror`" in opening and "needs no Kaggle" in opening
    assert "the documented pipeline has not been run on it" in opening
    counts = json.loads((A16 / "provenance_checks.json").read_text())["datasets"]["paysim_mirror"]["counts"]
    rule = counts["checks"]
    assert rule["legit_tc_amount_eq_oldbalance"] == 0  # precision 1.0 on transfers and cash-outs
    assert set(counts["fraud_types"]) == {"TRANSFER", "CASH_OUT"}  # the only types with fraud
    assert f"{rule['fraud_amount_eq_oldbalance'] / counts['frauds']:.3f}" == "0.978"
    assert "`amount == oldbalanceOrg`" in opening and "recall 0.978 at precision 1.0" in opening
    runs = pd.read_csv(A16 / "paysim_vs_generator_runs.csv")
    native = runs[(runs["features"] == "native") & (runs["eval"] == "paysim")]
    transfer = native[(native["train"] == "synthetic_paysim") & (native["mode"] == "zero-shot")]["pr_auc"]
    own = native[(native["train"] == "paysim") & (native["mode"] == "within")]["pr_auc"]
    assert len(transfer) == 3 and len(own) == 3  # three model seeds
    spread = f"({transfer.min():.2f} to {transfer.max():.2f} over three seeds"
    assert f"PR-AUC {transfer.mean():.2f} on it {spread}" in opening
    assert f"against {own.mean():.2f} for one trained on PaySim" in opening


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
    "rejects any note that cites a number",            # 38% / 71% of what its checks cover (A10)
    "106 tests",                                       # stale count
    "Fraud detection on the PaySim mobile-money dataset, built",  # every artifact is synthetic (AUD-20, AUD-27)
    "fraud-train applies the winner",                  # it does not in the documented order (ARC-04)
    "a strict mode for CI",                            # CI runs the non-strict check
    # found by this branch's independent verification (A20-12, A20-13); all were in the README at 453ce87
    "needs a Kaggle account and has never been run",   # an open copy needs no account (A16-01)
    "PaySim from Kaggle (never run)",                  # the diagram's raw-data node, same
    "need Kaggle credentials, so they produce no numbers",  # the benchmark line, same
    "6M-row PaySim file",                              # the dataset research computed the features there
    "promoted retrains equivalent to the champion 0 times in 120",  # only against the shipped champion (STAT-01)
    "recovers 87-100% of the log-loss gain",           # read as the Brier gain it is not (A17-01: 49-53%)
    "ULB and BAF from OpenML, checksum-locked",        # the download also fetches the PaySim copy and Elliptic
])
def test_readme_hand_written_text_drops_claims_the_audits_contradict(phrase):
    assert phrase not in flat(hand_written())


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
    text = flat(hand_written())
    assert round(registry_metric("a11-architecture", "readme_order_untuned_model", "test_pr_auc_readme_order"), 3) \
        == 0.855 and "0.855 instead of 0.889" in text
    assert round(100 * registry_metric("a10-llm-safety", "gate_independent_corpus_current", "detection_overall")) == 28
    assert round(100 * registry_metric("a10-llm-safety", "gate_independent_corpus_current",
                                       "false_rejection_overall")) == 18
    assert "rejects 18% of the faithful ones" in text and "catches 28% after the fixes" in text
    sims = [registry_metric("a03-statistics", "release_gate_simulation", f"seed_{i}") for i in (1, 2, 3, 4)]
    assert sims == [0.0, 0.0, 0.0, 0.0] and "0 times in 120" in text
    confidence = (ROOT / "reports" / "confidence.md").read_text()
    assert "Test split: 45,000 rows, 58 frauds" in confidence and "45,000 rows and 58 frauds" in text


GATE_REPLAY = ROOT / "experiments" / "results" / "a03-statistics" / "corrections" / "corrections.json"


def gate_scope() -> dict:
    """STAT-01 as corrected: the shipped champion's threshold, and with each seed retrain as champion how often the
    gate promoted the best challenger and challengers that are worse in population (A03's replay)."""
    by = json.loads(GATE_REPLAY.read_text())["gate"]["by_champion"]
    seeds = {k: v for k, v in by.items() if k.startswith("seed_")}
    best = [max(c["promoted"] for c in v["challengers"]) for v in seeds.values()]
    worse = max(seeds.values(), key=lambda v: v["worse_in_population"]["promoted"])["worse_in_population"]
    return {"threshold": f"{by['champion']['threshold']:.3f}", "best": (min(best), max(best)),
            "tests": {c["test_sets"] for v in seeds.values() for c in v["challengers"]},
            "worse": (worse["promoted"], worse["decisions"])}


@pytest.mark.parametrize("path", [README, DOCS["project_positioning.md"]], ids=lambda p: p.name)
def test_release_gate_figure_is_quoted_with_its_champion_scope(path):
    """'0 of 120' holds only against the shipped champion (STAT-01 as corrected): with a seed retrain as champion
    the same gate promotes the best challenger 24-28 times in 30 and sometimes worse models, and it checks no FPR,
    precision or cost (A20-13, found by the independent verification)."""
    s = gate_scope()
    assert s == {"threshold": "0.605", "best": (24, 28), "tests": {30}, "worse": (12, 180)}
    text = flat(hand_written(path.read_text()))
    assert "0 times in 120" in text or "0 of 120" in text
    for phrase in ("shipped champion", f"({s['threshold']})", f"{s['best'][0]} to {s['best'][1]} times in 30",
                   f"up to {s['worse'][0]} of {s['worse'][1]} decisions", "no FPR, precision or cost check"):
        assert phrase in text, phrase


A10_AFTER = ROOT / "experiments" / "results" / "a10-llm-safety" / "stage2_after_fixes" / "summary.json"


def test_readme_case_note_gate_leads_with_the_contract_scope_rate():
    """A10 as corrected: of the bad notes one of the gate's stated checks covers it caught 38% before the sprint's
    fixes and 71% after; the 28% over all bad notes depends on the corpus's mix (62% of the bad notes are of kinds no
    stated check covers), so the README labels it a corpus-composition figure."""
    gates = json.loads(A10_AFTER.read_text())["gates"]

    def by_scope(gate):
        out = {}
        for row in gates[gate]["by_label_scope"]:
            if row["label"] != "supported":  # faithful notes
                caught, n = out.get(row["scope"], (0, 0))
                out[row["scope"]] = (caught + row["rejected"], n + row["n_notes"])
        return out

    before, after = by_scope("baseline")["contract"], by_scope("current")["contract"]
    assert before[1] == after[1] == 407
    bad = sum(n for _, n in by_scope("current").values())
    assert bad == 1074 and round(100 * (bad - 407) / bad) == 62
    row = next(ln for ln in readme_text().splitlines() if ln.startswith("| Can an LLM write the case note safely?"))

    def pct(caught_n):
        return f"{round(100 * caught_n[0] / caught_n[1])}%"

    assert f"caught {pct(before)} of the unfaithful notes that one of its stated checks covers before the sprint's " \
           f"fixes and {pct(after)} after" in row
    assert "catches 28% after the fixes, a corpus-composition figure" in row and "62% of the corpus's bad notes" in row
    safety = next(ln for ln in readme_text().splitlines() if ln.startswith("| Are the safety mechanisms"))
    assert f"caught {pct(before)} of the errors its stated checks cover before the sprint's fixes and {pct(after)} " \
           "after" in safety and "corpus-composition figure" in safety


def test_readme_calibration_sentence_gives_the_brier_share_as_well_as_the_log_loss_share():
    """A17-01's table gives the label-free correction's share of the isotonic gain as Brier / log loss per dataset;
    the README's verdict is about Brier, where the share is about half on ULB and on this project's generator."""
    table = (ROOT / "experiments" / "results" / "a17-novelty" / "summary.md").read_text()
    row = r"^\| `(\w+)` \|.*\| ([01]\.\d\d) / ([01]\.\d\d) \|"  # dataset ... | Brier share / log-loss share |
    shares = {m[1]: (float(m[2]), float(m[3])) for m in re.finditer(row, table, flags=re.M)}
    assert set(shares) == {"ulb_creditcard", "baf_base", "handbook_sim", "synthetic_paysim"}
    log_loss = sorted(v[1] for v in shares.values())
    bench = flat(section("Multi-dataset benchmark"))
    assert f"recovers {round(100 * log_loss[0])}-{round(100 * log_loss[-1])}% of the isotonic gain in log loss" in bench
    ulb, generator = shares["ulb_creditcard"][0], shares["synthetic_paysim"][0]
    assert f"({round(100 * ulb)}% and {round(100 * generator)}%)" in bench
    assert shares["baf_base"][0] == shares["handbook_sim"][0] == 1.0 and "all of it on BAF and the Handbook" in bench


def test_readme_benchmark_download_comment_names_every_dataset_it_fetches():
    """`fraud-benchmark download` with no keys fetches every open-download dataset in the registry (benchmark/cli.py),
    which since A16 includes the PaySim copy and Elliptic, not only the two that benchmark-v1 uses."""
    from fraud_detection.benchmark.registry import REGISTRY

    names = {"ulb_creditcard": "ULB", "baf_base": "BAF", "paysim_mirror": "PaySim", "elliptic": "Elliptic"}
    fetched = [k for k, spec in REGISTRY.items() if spec.access == "open-download"]
    assert set(fetched) <= set(names), fetched
    lines = [ln for block in code_blocks(section("Multi-dataset benchmark")) for ln in block.splitlines()]
    bare = next(ln for ln in lines if ln.split("#")[0].split() == ["uv", "run", "fraud-benchmark", "download"])
    assert all(names[k] in bare.split("#", 1)[1] for k in fetched), bare
    config = tomllib.loads((ROOT / "benchmarks" / "configs" / "benchmark.toml").read_text())
    used = sorted(k for k in config["datasets"] if REGISTRY[k].access == "open-download")
    commands = [ln.split("#")[0].split() for ln in lines]
    assert any(c[:4] == ["uv", "run", "fraud-benchmark", "download"] and sorted(c[4:]) == used for c in commands), used


# ------------------------------------------------------------------------------------------------ this branch's scripts
def script_module(name: str):
    spec = importlib.util.spec_from_file_location(f"a20_portfolio_{name}", STEPS.parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_facts_script_defaults_to_the_commit_its_committed_record_counts_and_can_write_elsewhere(tmp_path):
    """The committed facts.json counts the project at 94907c2 (measure.sh passed SIZE_AT=worktree-sprint, then
    94907c2), while facts.py defaulted to 31ce390 and could only overwrite the committed record, so a reader could
    neither rerun it as documented nor compare a rerun with the record (noted by the independent verification)."""
    facts = script_module("facts")
    committed = json.loads(facts.OUT.read_text())["size"]["commit"]
    assert facts.OUT == ROOT / "experiments" / "results" / "a20-portfolio" / "facts.json"
    defaults = facts.parse_args([])
    assert defaults.size_at == committed and defaults.out == facts.OUT
    assert facts.parse_args(["--out", str(tmp_path / "facts.json")]).out == tmp_path / "facts.json"
    assert f"--size-at, default {committed}" in " ".join(facts.__doc__.split())
    assert f"SIZE_AT=${{SIZE_AT:-{committed}}}" in (STEPS.parent / "measure.sh").read_text()


# ------------------------------------------------------------------------------------------------ positioning document
def positioning() -> str:
    return DOCS["project_positioning.md"].read_text()


def positioning_section(number: str) -> str:
    m = re.search(rf"^## {re.escape(number)}\. .*?\n(.*?)(?=^## |\Z)", positioning(), flags=re.S | re.M)
    assert m, f"no section {number}"
    return m.group(1)


def test_positioning_resume_bullet_is_literally_true_and_names_who_wrote_the_audits():
    """The bullet said it "audited its own claims" and "turned each finding into a fix or a pinned regression test":
    AI agents wrote the audits, and many findings are open with no test (A20-08, A20-09, and many audit proposals)."""
    framing = positioning_section("5")
    bullet = flat(" ".join(ln[2:] for ln in framing.split("**One bullet**")[1].split("**Short project")[0].splitlines()
                           if ln.startswith("> ")))
    assert "turned each finding" not in bullet
    assert "many of the findings into fixes or pinned regression tests" in bullet
    assert "AI-agent audits" in bullet


@pytest.mark.parametrize("phrase", [
    "real data (PaySim",                          # PaySim is itself synthetic (A20-12)
    "Anyone can regenerate every model number",   # only the test metrics, on these library versions (REP-01, A20-10)
    "silently changes every downstream number",   # only the shipped model, the deployed rule and three retrains
    "no real PaySim exists here",                 # PaySim is not real data
    "promoted equivalent retrains 0 times in 120 (STAT-01)",  # against the shipped champion only
    "a gate that catches 28% of unfaithful",      # a corpus-composition figure (A10)
])
def test_positioning_drops_statements_the_independent_verification_found_too_strong(phrase):
    assert phrase not in flat(positioning())


@pytest.mark.parametrize("path", [README, *DOCS.values()], ids=lambda p: p.name)
def test_hand_written_text_does_not_call_paysim_real(path):
    """PaySim is the output of an agent-based simulator (docs/dataset_research.md), so 'the real PaySim file' or 'real
    data (PaySim ...)' reads as real transactions; each of these four files said so at 453ce87 (A20-12)."""
    text = flat(hand_written(path.read_text()))
    assert "real PaySim" not in text and "real data (PaySim" not in text


def test_positioning_ends_with_the_independent_verification():
    last = re.findall(r"^## (\d+)\. (.+)$", positioning(), flags=re.M)[-1]
    assert last[1] == "Independent verification"
    text = positioning_section(last[0])
    for verdict in ("confirmed", "partially confirmed", "refuted", "not checked"):
        assert f"| {verdict} |" in text or f"**{verdict}**" in text, verdict
    assert "merge with fixes" in text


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
