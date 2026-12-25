import json

from fraud_detection import config, research_dashboard, tracking


def test_dashboard_renders_missing_sources_honestly(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    page = research_dashboard.build(tmp_path)
    assert page.startswith("<!doctype html>")
    for missing in ("No baseline snapshot", "confidence.json not found", "No benchmark results", "No records",
                    "autonomous_sprint_results.json not found"):
        assert missing in page
    assert "http://" not in page and "https://" not in page  # self-contained: no external requests


def test_dashboard_plots_recorded_intervals_and_escapes_text(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    tracking.record("evil", study="unit", dataset="<script>alert(1)</script>", metrics={"pr_auc": 0.8, "n": 3},
                    ci={"pr_auc": [0.7, 0.9]}, dataset_fingerprint="f")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "confidence.json").write_text(json.dumps({
        "n_test": 100, "n_frauds": 5, "boot": 10,
        "summary": [{"metric": "pr_auc", "point": 0.8, "ci_lo": 0.6, "ci_hi": 0.9}],
        "seeds": [{"seed": 0, "test_pr_auc": 0.7}]}))
    page = research_dashboard.build(tmp_path)
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    assert "evil: pr_auc" in page  # the recorded interval is plotted under its study
    assert "reported model (seed 42)" in page and "training seed 0" in page
    assert page.count("<svg") >= 3


def test_interval_chart_marks_points_without_intervals():
    svg = research_dashboard.interval_chart([{"label": "a", "value": 1.0}, {"label": "b", "value": 2.0, "lo": 1.5,
                                                                            "hi": 2.5, "slot": 2}], "x")
    assert "(no interval)" in svg and "[1.5, 2.5]" in svg
    assert "nothing to plot" in research_dashboard.interval_chart([], "x")


def test_sprint_section_counts_severities_after_verification(tmp_path):
    """The sprint table must count each finding at the severity it has after verification and correction (the final
    digest), not the specialist's original severity, and name the source of the counts."""
    (tmp_path / "docs").mkdir()
    agents = [
        {"id": "A01", "role": "r", "doc": "d", "findings": [{"severity": "HIGH"}, {"severity": "HIGH"}],
         "final": {"available": True, "findings": [{"severity": "MEDIUM"}, {"severity": "low"}]}},
        {"id": "A02", "role": "r", "doc": "d", "findings": [{"severity": "CRITICAL"}],
         "final": {"available": False, "findings": []}},
    ]
    (tmp_path / "docs" / "autonomous_sprint_results.json").write_text(json.dumps({"agents": agents}))
    html = research_dashboard.section_sprint(tmp_path)
    rows = html.split("<tr>")[2:]
    cells = [[c.split(">", 1)[1] for c in r.split("</td>")[:8]] for r in rows]
    assert cells[0][:8] == ["A01", "r", "d", "0", "0", "1", "1", "final"]
    assert cells[1][:8] == ["A02", "r", "d", "1", "0", "0", "0", "original report"]
