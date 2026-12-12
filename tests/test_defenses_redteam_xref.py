"""Tests for the red-team cross-reference in docs/defense_comparison.md: the section on flooding the review queue, the
analysts' catch rate and an attacker who adapts over time, read from the red-team study's summary.json (stored in
analysis.json by analyse(), or read when the report is written for an analysis without it), and the Limitations
bullet on what is not tested. A tiny synthetic summary stands in for the study."""

import json
import re

import pytest

from fraud_detection.defenses import report

PLAN = "CASH_OUT|take0.9|50k|gap0|fresh"
OTHER = "TRANSFER|take0.9|nocap|gap25|reused"
A = {"datasets": {}, "effective_config": {"review": {"fraud_catch": 0.9}}}  # an analysis written before the block
ROUNDS = {"dir": "run-rounds", "datasets": {"d": {"rounds": 3}}, "excluded": []}  # the multi-round block's layout
BEFORE = ("- **Not tested.** Attacks on the review process itself (flooding the queue), collusion across accounts, "
          "attacks that adapt over time to retraining (only the audits experiment has a second period), and "
          "defenses not listed (rules, graph features, velocity limits).")


def _summary(plans=(PLAN, PLAN, OTHER, PLAN)) -> dict:
    """Two seeds, one world, two systems, numbers easy to check by hand; the blocklist runs must be ignored."""
    flood, catch, online = [], [], []
    for seed in (0, 1):
        for i, (sy, base) in enumerate((("S2_deployed", 0.5), ("S5_proposed", 0.2))):
            for d, c in ((0, 0.8), (100, 0.4)):
                flood.append({"seed": seed, "world": "recorded", "system": sy, "decoys_reviewed_per_day": d,
                              "catch_effective": c, "money_share": base + (0.1 if d else 0.0) + 0.02 * seed,
                              "normal_load": 100.0, "capacity": 125.0, "decoys_sent_per_day": (2 + i) * d + 2 * seed,
                              "decoy_cost_per_day": 40.0 * d, "extra_theft_per_day": (1000.0 - 500 * i) * d})
            for k, extra in ((0.5, 0.2), (1.0, 0.0)):
                catch.append({"seed": seed, "world": "recorded", "system": sy, "catch": k, "money_share": base + extra})
            online.append({"seed": seed, "world": "recorded", "system": sy, "blocklist": False, "n": 50,
                           "money_share": base + 0.1 * seed, "final_plan": plans[2 * i + seed]})
            online.append({"seed": seed, "world": "recorded", "system": sy, "blocklist": True, "n": 50,
                           "money_share": 0.99, "final_plan": "IGNORED|take0.9|50k|gap0|fresh"})
    learning = [{"world": "recorded", "system": "S2_deployed", "blocklist": False,
                 "money_share_by_quarter": [0.4, 0.5, 0.6, 0.7]},
                {"world": "recorded", "system": "S5_proposed", "blocklist": False,
                 "money_share_by_quarter": [0.3, 0.2, 0.2, 0.1]},
                {"world": "recorded", "system": "S2_deployed", "blocklist": True,
                 "money_share_by_quarter": [0.9, 0.9, 0.9, 0.9]}]
    return {"name": "rt-test", "data_source": "synthetic test data; numbers are not a benchmark", "catch_rate": 0.8,
            "review_flood": flood, "catch_sensitivity": catch, "online": online, "online_learning": learning,
            "threat_models": {"review_flood": {"tier": "insider", "knowledge": "everything",
                                               "realism": "decoys are its own money"},
                              "online": {"knowledge": "plan space only", "access": "its own past outcomes",
                                         "adaptivity": "over time (a bandit)"}}}


@pytest.fixture
def summary_at(tmp_path, monkeypatch):
    """summary_at(obj) writes obj (a str as it is) to a file of our own and points the report at it."""
    def write(obj):
        path = tmp_path / "summary.json"
        path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
        monkeypatch.setattr(report, "REDTEAM_SUMMARY", path)  # absolute: config.ROOT / path is path
        return path
    return write


def _section(a=A) -> str:
    lines = []
    report._redteam_md(a, lines.append)
    return "\n".join(lines)


def test_the_numbers_are_means_over_seeds_without_the_blocklist_runs():
    x = report.redteam_xref(_summary())
    f, c, o = x["flood"], x["catch"], x["online"]
    assert f["seeds"] == 2 and f["levels"] == [0, 100] and f["headroom"] == pytest.approx([0.25, 0.25])
    s2 = f["rows"][0]
    assert (s2["world"], s2["system"]) == ("recorded", "S2_deployed")
    assert s2["catch"] == pytest.approx([0.8, 0.4]) and s2["stolen"] == pytest.approx([0.51, 0.61])
    assert f["top"]["decoys_sent_per_day"] == pytest.approx([201, 301])  # S2 sends 200 and 202, S5 300 and 302
    assert f["top"]["extra_theft_per_day"] == pytest.approx([50_000, 100_000])
    assert c["rates"] == [0.5, 1.0] and c["rise"] == pytest.approx([0.2, 0.2])
    assert o["runs"] == 4 and o["victims"] == [50]  # the four blocklist runs are left out
    assert [r["month"] for r in o["rows"]] == pytest.approx([0.55, 0.25])
    assert o["rows"][0]["quarters"] == [0.4, 0.5, 0.6, 0.7]
    assert o["plans"] == [PLAN] and o["plan_share"] == pytest.approx(0.75)


def test_the_section_prints_what_the_summary_holds(summary_at):
    summary_at(_summary())
    text = _section()
    assert text.startswith(f"## {report.REDTEAM_TITLE}\n")
    assert ("(red-team run `rt-test`) when this report is written and are not in this run's analysis.json; they are "
            "not outcomes of this run") in text
    assert "[docs/red_team_report.md](red_team_report.md)" in text
    assert "on its simulated data (synthetic test data), not the" in text  # the data source, up to its first ';'
    assert "decision-time defenses compared here, so they say nothing directly" in text
    assert "The attacker (insider tier; knowledge: everything) sends decoy" in text
    assert "The attacker (knowledge: plan space only; access: its own past outcomes) adapts over time (a bandit)." \
        in text
    assert "normal review load plus 25%" in text
    assert "| World | System | 0 a day | 100 a day |" in text
    assert "| recorded | S2 deployed | 0.80 / 51% | 0.40 / 61% |" in text
    assert "| recorded | S5 proposed | 0.80 / 21% | 0.40 / 31% |" in text
    assert ("At 100 decoys reviewed a day the attacker sends 201 to 301 decoys a day, at a cost of 4,000 a day, and "
            "steals 50,000 to 100,000 a day more than with none (range over the rows above).") in text
    assert "(the red-team study assumes 0.80 everywhere else; analysts in this run stop 90% of deferred frauds)" in text
    assert "| recorded | S2 deployed | 70% | 50% |" in text
    assert "From a catch rate of 1.00 to 0.50 the share stolen changes by +20.0 points" in text
    assert "(runs of 50 victims across a month, 2 seeds)" in text
    assert "| recorded | S2 deployed | 40% → 50% → 60% → 70% | 55% |" in text
    assert "| recorded | S5 proposed | 30% → 20% → 20% → 10% | 25% |" in text
    assert "for 1 of the 2 system and world pairs" in text
    assert f"(each run's most used plan in the second half of the month; 4 runs) is `{PLAN}` (take 90%" in text
    assert "in 75% of them." in text and "IGNORED" not in text and "99%" not in text


def test_tied_and_unreadable_plans(summary_at):
    summary_at(_summary(plans=("mystery", "mystery", OTHER, OTHER)))
    text = _section()
    assert "The plans the attacker ends the most runs on" in text
    assert f"are `{OTHER}` (take 90%" in text and " and `mystery`, in 50% of them each." in text


def test_an_absent_or_foreign_summary_changes_nothing(tmp_path, monkeypatch, summary_at):
    monkeypatch.setattr(report, "REDTEAM_SUMMARY", tmp_path / "missing" / "summary.json")
    assert _section() == "" and report._not_tested(A) == BEFORE
    for bad in ("{not json", "[]", json.dumps({"name": "x"}), json.dumps({"review_flood": [{"world": "recorded"}]}),
                json.dumps({"online": [{"world": "recorded", "system": "S0_model"}]})):
        summary_at(bad)
        assert report._redteam_xref() is None and _section() == "" and report._not_tested(A) == BEFORE, bad


def test_the_not_tested_bullet_drops_what_the_section_covers(summary_at):
    summary_at(_summary())
    text = report._not_tested(A)
    assert text.startswith("- **Not tested.** Collusion across accounts, retraining in several rounds with an attacker")
    assert "(flooding the queue)" not in text and "attackers who learn from their own outcomes over time" not in text
    assert "(only the audits experiment has a second period)" in text and "multi-round" not in text
    assert ("Flooding the review queue and an attacker who learns from its own outcomes during a month (the systems "
            "not retrained) are tested only by the red-team study, on "
            f"its own systems (see [Attacks on review and over time]({report.REDTEAM_ANCHOR})).") in text
    text = report._not_tested({**A, "rounds": ROUNDS})
    assert "; retraining in several rounds: see the multi-round section." in text
    assert "second period" not in text and text.startswith("- **Not tested.** Collusion across accounts and ")
    empty = report._not_tested({**A, "rounds": {**ROUNDS, "datasets": {}}})  # no saved seed matched the run
    assert "multi-round" not in empty and "(only the audits experiment has a second period)" in empty


def test_a_partial_summary_moves_only_what_it_shows(summary_at, monkeypatch, tmp_path):
    s = _summary()
    summary_at({k: v for k, v in s.items() if k not in ("online", "online_learning", "catch_sensitivity")})
    text = _section()
    assert "**Flooding the review queue**" in text and "**An attacker who adapts" not in text
    assert "**How much depends on the analyst**" not in text
    bullet = report._not_tested(A)
    assert "attackers who learn from their own outcomes over time" in bullet and "(flooding the queue)" not in bullet
    assert "Flooding the review queue is tested only by the red-team study" in bullet
    monkeypatch.setattr(report, "REDTEAM_SUMMARY", tmp_path / "none.json")  # absent, with a multi-round block
    bullet = report._not_tested({**A, "rounds": ROUNDS})
    assert bullet.startswith("- **Not tested.** Attacks on the review process itself (flooding the queue), collusion")
    assert ("attackers who learn from their own outcomes over time" in bullet
            and bullet.endswith("see the multi-round section."))


def test_the_link_in_the_bullet_is_the_sections_anchor():
    slug = re.sub(r"[^a-z0-9 _-]", "", report.REDTEAM_TITLE.lower()).replace(" ", "-")  # GitHub's heading anchors
    assert report.REDTEAM_ANCHOR == "#" + slug


def test_an_analysis_that_holds_the_numbers_is_rendered_from_them(tmp_path, monkeypatch, summary_at):
    stored = {**A, "redteam_study": {**report.redteam_xref(_summary()), "source": "rt/summary.json"}}
    monkeypatch.setattr(report, "REDTEAM_SUMMARY", tmp_path / "missing.json")  # the file is gone; the analysis has it
    text = _section(stored)
    assert ("The red-team numbers in this section come from `rt/summary.json` (red-team run `rt-test`), copied into "
            "this run's analysis.json (under `redteam_study`) when the run was analysed; they are not outcomes") in text
    assert "| recorded | S2 deployed | 0.80 / 51% | 0.40 / 61% |" in text and "not in this run's" not in text
    assert "(flooding the queue)" not in report._not_tested(stored)
    summary_at(_summary())  # analysed without a summary: nothing, even though the file exists now
    assert _section({**A, "redteam_study": None}) == "" and report._not_tested({**A, "redteam_study": None}) == BEFORE


def test_what_analyse_stores_names_its_file_and_is_plain_json(summary_at):
    path = summary_at(_summary())
    x = report._redteam_xref()
    assert x["source"] == path.as_posix() and json.loads(json.dumps(x, default=report._np)) == x
    s = _summary()
    for r in s["review_flood"]:
        r["capacity"] = r["normal_load"] * (1.2 if r["system"] == "S2_deployed" else 1.3)
    summary_at(s)
    assert "normal review load plus 20% to 30%;" in _section()  # a headroom that differs by system is a range
