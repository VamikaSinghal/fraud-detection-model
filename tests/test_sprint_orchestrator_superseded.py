"""Tests for build_sprint_results.py's `superseded` marks.

The builder is loaded from scripts/sprint/orchestrator/build_sprint_results.py, or from the path in
BUILD_SPRINT_RESULTS, which shows that these tests fail on an older builder.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "scripts" / "sprint" / "orchestrator"
NOTE = {"status": "fixed", "commit": "abc1234", "by": "merge of sprint/x-fix", "note": "what changed"}


def _builder():
    path = Path(os.environ.get("BUILD_SPRINT_RESULTS", HERE / "build_sprint_results.py"))
    spec = importlib.util.spec_from_file_location("build_sprint_results_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mark(quote: str, status: str = "fixed") -> dict:
    return {"quote": quote, **NOTE, "status": status}


@pytest.fixture
def builder(tmp_path, monkeypatch):
    """The builder, reading one made-up digest (a99-x) and no git."""
    b = _builder()
    reports, digests = tmp_path / "agent_reports", tmp_path / "digests"
    reports.mkdir()
    digests.mkdir()
    (digests / "a99-x.json").write_text(json.dumps({
        "summary": "s", "findings": [],
        "bugs": [{"what": "the bug", "where": "x.py:1", "status": "open", "evidence": "e"}],
        "open_issues": ["first issue", "second issue"],
        "cross_links": [{"area": "security", "relation": "supports", "note": "a link"}],
        "next_tasks": ["do the thing"]}))
    monkeypatch.setattr(b, "ROOT", tmp_path)
    monkeypatch.setattr(b, "REPORTS", reports)
    monkeypatch.setattr(b, "DIGESTS", digests)
    monkeypatch.setattr(b, "git", lambda *a: "")
    return b


def test_a_mark_goes_next_to_its_entry_and_leaves_the_entry_as_written(builder):
    marks = {"bugs": {"0": _mark("the bug")}, "open_issues": {"1": _mark("second", "partly fixed")},
             "cross_links": {"0": _mark("supports | a link", "out of date")}, "next_tasks": {"0": _mark("the", "done")}}
    final = builder.agent_entry("A99", "a99-x", "role", "docs/none.md", superseded=marks)["final"]
    assert final["bugs"] == [{"what": "the bug", "where": "x.py:1", "status": "open", "evidence": "e",
                              "superseded": NOTE}]
    assert final["open_issues"] == ["first issue", {"text": "second issue",
                                                    "superseded": {**NOTE, "status": "partly fixed"}}]
    assert final["cross_links"] == [{"area": "security", "relation": "supports", "note": "a link",
                                     "superseded": {**NOTE, "status": "out of date"}}]
    assert final["next_tasks"] == [{"text": "do the thing", "superseded": {**NOTE, "status": "done"}}]


def test_without_marks_the_entries_are_the_digest_s(builder):
    final = builder.agent_entry("A99", "a99-x", "role", "docs/none.md")["final"]
    assert final["open_issues"] == ["first issue", "second issue"]
    assert final["next_tasks"] == ["do the thing"]
    assert "superseded" not in final["bugs"][0] and "superseded" not in final["cross_links"][0]


@pytest.mark.parametrize("marks, message", [
    ({"open_issues": {"0": _mark("second issue")}}, "does not contain the quote"),
    ({"bugs": {"0": _mark("x.py:2")}}, "does not contain the quote"),
    ({"open_issues": {"2": _mark("issue")}}, "has 2 open_issues entries"),
    ({"open_issues": {"-1": _mark("issue")}}, "numbered from 0"),
    ({"open_issues": {"01": _mark("issue")}}, "numbered from 0"),
    ({"open_issues": {"one": _mark("issue")}}, "numbered from 0"),
    ({"open_issues": {"0": _mark("issue", "obsolete")}}, "is not one of"),
    ({"open_issues": {"0": {k: v for k, v in _mark("issue").items() if k != "commit"}}}, "needs exactly"),
    ({"open_issues": {"0": {**_mark("issue"), "extra": "x"}}}, "needs exactly"),
    ({"open_issues": {"0": {**_mark("issue"), "note": ""}}}, "needs exactly"),
    ({"findings": {"0": _mark("issue")}}, "other than"),
])
def test_a_mark_that_does_not_fit_its_entry_stops_the_build(builder, marks, message):
    with pytest.raises(SystemExit, match=message):
        builder.agent_entry("A99", "a99-x", "role", "docs/none.md", superseded=marks)


def _main(builder, tmp_path, monkeypatch, superseded):
    inp, out = tmp_path / "input.json", tmp_path / "out.json"
    inp.write_text(json.dumps({"superseded": superseded}))
    monkeypatch.setattr(builder, "AGENTS", [("A99", "a99-x", "role", "docs/none.md")])
    monkeypatch.setattr(builder, "INPUT", inp)
    monkeypatch.setattr(builder, "OUT", out)
    monkeypatch.setattr("sys.argv", ["build_sprint_results.py"])
    builder.main()
    return json.loads(out.read_text())


def test_a_mark_for_an_agent_that_does_not_exist_stops_the_build(builder, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="agents that do not exist"):
        _main(builder, tmp_path, monkeypatch, {"a00-nobody": {"open_issues": {"0": _mark("issue")}}})
    assert not (tmp_path / "out.json").exists()


def test_the_results_attach_the_marks_and_count_them_by_field_and_status(builder, tmp_path, monkeypatch):
    marks = {"open_issues": {"0": _mark("first"), "1": _mark("second", "partly fixed")}, "bugs": {"0": _mark("bug")}}
    out = _main(builder, tmp_path, monkeypatch, {"a99-x": marks})
    assert out["totals"]["final_entries_superseded_since_digest"] == {
        "open_issues": {"fixed": 1, "partly fixed": 1}, "bugs": {"fixed": 1}, "cross_links": {}, "next_tasks": {}}
    assert out["agents"][0]["final"]["open_issues"][0] == {"text": "first issue", "superseded": NOTE}
    assert out["orchestrator"]["superseded"] == {"a99-x": marks}


def test_the_committed_marks_fit_the_committed_digests(monkeypatch):
    """Every mark in sprint_summary_input.json names an agent, a field and an entry its digest has, and quotes it."""
    b = _builder()
    monkeypatch.setattr(b, "ROOT", REPO)
    monkeypatch.setattr(b, "REPORTS", REPO / "experiments" / "results" / "orchestrator" / "agent_reports")
    monkeypatch.setattr(b, "DIGESTS", REPO / "experiments" / "results" / "orchestrator" / "digests")
    monkeypatch.setattr(b, "git", lambda *a: "")
    marks = json.loads((HERE / "sprint_summary_input.json").read_text()).get("superseded", {})
    assert marks and set(marks) <= {slug for _, slug, _, _ in b.AGENTS}
    attached = 0
    for aid, slug, role, doc in b.AGENTS:
        final = b.agent_entry(aid, slug, role, doc, superseded=marks.get(slug))["final"]
        attached += sum(isinstance(e, dict) and "superseded" in e for f in b.SUPERSEDABLE for e in final[f])
    assert attached == sum(len(entries) for fields in marks.values() for entries in fields.values())
