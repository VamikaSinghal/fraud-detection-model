"""Tests for the redundancy findings: deferral-only sources that defer nothing in a confirmed system, and calibration
against the recency control. Each one checks a property a reported sentence depends on."""

from types import SimpleNamespace

from fraud_detection.defenses import report

NONE = "no measurable effect"
RECENCY = next(k for k, v in report.CONTROLS.items() if v == ("c", "-"))
BEYOND = next(k for k, v in report.CONTROLS.items() if v == ("C", "c"))


def _seed(shares: dict):
    """A confirmation seed whose recorded deferral split is `shares[cell]` for each cell."""
    return SimpleNamespace(meta={"policies": {c: {"def": {"shares": sh}} for c, sh in shares.items()}})


def test_a_deferral_only_source_idle_on_every_confirmation_seed_is_marked_and_conformal_never_is():
    targets = {"full stack": "ARCSBQEOH", "best screened run (none)": "RCBOH", "minimal combination (none)": "BQ",
               "best single (none)": "C"}
    seeds = [_seed({"ARCSBQEOH": {"B": 0.002, "Q": 0.0, "E": 0.0, "O": 0.0}, "RCBOH": {"B": 0.005, "O": 0.0},
                    "BQ": {"B": 0.0, "Q": 0.0}, "C": {}}),
             _seed({"ARCSBQEOH": {"B": 0.0, "Q": 0.0, "E": 0.001, "O": 0.0}, "RCBOH": {"B": 0.0, "O": 0.0},
                    "BQ": {"B": 0.0, "Q": 0.003}, "C": {}})]
    shares = report._target_shares(seeds, targets)
    assert shares["best screened run (none)"] == [{"B": 0.005, "O": 0.0}, {"B": 0.0, "O": 0.0}]
    rec = {"stage3": {"targets": targets, "shares": shares}}
    assert report._target_idle(rec, "full stack") == ["O"]  # B and E each defer on one seed; Q has no share on either
    assert report._target_idle(rec, "best screened run (none)") == ["O"]
    assert report._target_idle(rec, "minimal combination (none)") == ["B"]  # conformal sets act without a review share
    assert report._target_idle(rec, "best single (none)") == []
    assert report._target_idle(rec, None) == []
    assert report._target_idle({"stage3": {"targets": targets}}, "full stack") == []  # shares not stored: no claim
    gap = report._target_shares([*seeds, SimpleNamespace(meta={"policies": {}})], targets)
    assert gap["full stack"][-1] is None  # a seed that did not record the system: no claim about it
    assert report._target_idle({"stage3": {"targets": targets, "shares": gap}}, "full stack") == []


def test_a_mark_gives_the_idle_sources_time_next_to_the_systems_own():
    la = {"A0R0": {"model": {"single_ms_p50": 2.0}, "ensemble": {"single_ms_p50": 20.0},
                   "ood": {"single_ms_p50": 8.0}},
          "A0R1": {"model": {"single_ms_p50": 1.5}}, "decision_us_per_row": {"RCBOH": 500.0}}
    idle = [{"B": 0.0, "Q": 0.0, "E": 0.0, "O": 0.0}] * 2
    targets = {"best screened run (none)": "RCBOH", "minimal combination (none)": "BQ", "full stack": "ARCSBQEOH",
               "best single (none)": "R"}
    shares = {"best screened run (none)": [{"B": 0.005, "O": 0.0}, {"B": 0.002, "O": 0.0}],
              "minimal combination (none)": idle, "full stack": [{**idle[0], "B": 0.002}] * 2,
              "best single (none)": [{}, {}]}
    rec = {"diagnostics": {"latency": la}, "stage3": {"targets": targets, "shares": shares}}
    combos = {"d": {"none": {"cell": "RCBOH"}, "realistic": {"cell": "-"}}}
    price = {"d": [{"cell": "RCBOH", "name": "best screened run (none)", "recommendation": "use it"},
                   {"cell": "BQ", "name": "minimal combination (none)", "recommendation": None},
                   {"cell": "ARCSBQEOH", "name": "full stack", "recommendation": None},
                   {"cell": "R", "name": "best single (none)", "recommendation": None}]}
    report._mark_idle({"d": rec}, combos, price)
    r = combos["d"]["none"]
    assert r["idle"] == ["O"] and r["idle_ms"] == {"O": 8.0} and abs(r["system_ms"] - 10.0) < 1e-9
    assert combos["d"]["realistic"]["idle"] == []  # screening selected the baseline: nothing to mark
    assert report._idle_cell(r) == " (‡ OOD detection: 8.00 ms)"
    assert report._idle_notes(r) == ["OOD detection ‡: the isolation forest takes 8.00 of the system's 10.00 ms "
                                     "per transaction"]
    b, full, single = price["d"][1], price["d"][2], price["d"][3]
    assert report._idle_cell(b) == " (‡ abstention)" and report._idle_notes(b) == ["abstention ‡"]
    assert report._idle_cell(full) == " (‡ ensemble disagreement: 20.00 ms, OOD detection: 8.00 ms)"
    assert report._idle_notes(full) == ["ensemble disagreement ‡ and OOD detection ‡: the ensemble members and the "
                                        "isolation forest take 20.00 and 8.00 ms per transaction"]  # no A1R1 time
    assert single["idle"] == [] and report._idle_cell(single) == "" and report._idle_notes(single) == []
    lines = []
    report._idle_legend(lines.append, [single])
    assert lines == []
    report._idle_legend(lines.append, price["d"])
    assert len(lines) == 1 and lines[0].startswith("‡ A deferral-only source")
    assert "Without conformal prediction in the system, dropping it changes no decision" in lines[0]
    brief = report._idle_legend_brief({"price": price})
    assert brief.startswith(" ‡: a deferral-only source") and "dropping it changes no decision" in brief
    assert report._idle_legend_brief({"price": {"d": price["d"][1:]}}) == ""  # marked, but none recommended


def _row(v=NONE, p=0.0, ci=None, lb=None, ref=10.0, seeds=None, rel=None):
    d = {"point": p, "ci95": list(ci or (p - 0.1, p + 0.1))}
    sd = list(seeds or (p, p))
    out = {"diff": {"cost": d, "legit_blocked": d}, "verdict": {"cost": v, "legit_blocked": lb or v},
           "ref_abs": {"cost": ref, "legit_blocked": ref}, "seed_diff": {"cost": sd, "legit_blocked": sd}}
    if rel is not None:
        out["cost_rel"] = {"point": 0.0, "ci95": list(rel)}
    return out


def _dataset(cells: dict, inert=False, rel=None) -> dict:
    """Calibration, the recency control and calibration minus it, 'no measurable effect' in every threat and shift
    unless cells[(column, row)] overrides one (`rel`: the relative interval of every calibration-minus-recency row)."""
    def rows(col):
        out = {"C": _row(), RECENCY: _row(), BEYOND: _row(rel=rel)}
        out.update({k: r for (c, k), r in cells.items() if c == col})
        return {"rows": out}

    return {"attack_inert": inert, "diagnostics": {"models": {"A0R0": {"brier_raw": 0.08, "brier_cal": 0.01}}},
            "stage1": {"threats": {th: rows(th) for th in report.THREATS},
                       "scenarios": {sc: rows(sc) for sc in report.SCENARIOS}}}


def test_calibration_is_redundant_with_the_recency_control_only_when_no_cell_is_significant():
    d1 = _dataset({("defense_aware", BEYOND): _row("inconsistent across seeds", -0.6, (-1.0, -0.2)),
                   ("whitebox", BEYOND): _row("helps", -5.0),  # the white-box bound is never counted
                   ("prevalence", "C"): _row("helps", -2.0)})
    d2 = _dataset({("realistic", BEYOND): _row("hurts", 3.0)}, inert=True)  # attack-inert: attacks not counted
    rr = report._recency_redundancy({"d1": d1, "d2": d2}, [])
    cells = len(report.MAIN) + len(report.SCENARIOS) + 1 + len(report.SCENARIOS)
    assert rr["cells"] == cells and rr["redundant"]
    assert rr["verdicts"]["inconsistent across seeds"] == 1 and rr["verdicts"][NONE] == cells - 1
    assert rr["largest"]["dataset"] == "d1" and rr["largest"]["where"] == "defense_aware"
    assert rr["seeds_disagree"] == [["d1", "defense_aware"]] and abs(rr["bound"] - 1.0) < 1e-9
    assert rr["bound_rel"] is None  # no relative interval stored: no relative bound claimed
    assert rr["same_verdict_against_baseline"] == [cells - 1, cells]  # calibration alone helps under one shift
    assert rr["different_against_baseline"] == [["d1", "prevalence", "helps", NONE]]
    assert rr["brier"] == {"d1": [0.08, 0.01], "d2": [0.08, 0.01]}
    brief = report._redundant_brief({"redundant_with_control": rr})
    assert brief.startswith(" Calibration is redundant with the recency control") and f"none of the {cells}" in brief
    assert brief.endswith("every 95% interval within ±1.00 per 1,000).")
    lines = []
    report._redundancy_md({"conclusions": {"redundant_with_control": rr}}, lines.append)
    assert "calibration is redundant with the recency control" in lines[0]
    assert "~ in 1 (d1: defense-aware)" in lines[0] and "d1 0.080 → 0.010" in lines[0]
    assert f"in {cells - 1} of {cells} cells (not in d1, fraud rate ×3: calibration ✓, the recency control ·)" \
        in lines[0]
    assert "% of the recency control's own cost" not in lines[0]
    d3 = _dataset({("later_half", BEYOND): _row("hurts", 0.4, rel=(1.0, 7.5))}, rel=(-2.0, 2.0))  # under a shift
    rr = report._recency_redundancy({"d3": d3}, [])
    assert not rr["redundant"] and rr["verdicts"]["hurts"] == 1 and abs(rr["bound_rel"] - 7.5) < 1e-9
    assert "✓ in 0 and ✗ in 1 of the" in report._redundant_brief({"redundant_with_control": rr})
    lines = []
    report._redundancy_md({"conclusions": {"redundant_with_control": rr}}, lines.append)
    assert "calibration is not redundant" in lines[0] and "within ±7.5% of the recency control's own cost" in lines[0]
    assert report._recency_redundancy({}, [])["cells"] == 0  # nothing to judge: no claim either way
    lines = []
    report._redundancy_md({"conclusions": {"redundant_with_control": report._recency_redundancy({}, [])}},
                          lines.append)
    assert lines == []


def test_each_calibration_trade_off_gets_the_recency_controls_result_on_the_same_comparison():
    d1 = _dataset({("realistic", RECENCY): _row("hurts", 10.5, ref=150.0),
                   ("none", RECENCY): _row("hurts", 0.3, ref=4.0, seeds=(0.2, 0.0, 0.5))})
    d2 = _dataset({("none", RECENCY): _row(NONE, 0.1, lb="hurts", ref=4.0)})
    cal = {"defense": "C", "realistic_hurts_on": ["d1"], "clean_hurts_no_gain_on": ["d2"],
           "more_false_blocks_on": ["d1", "d2"]}
    other = {"defense": "B", "realistic_hurts_on": ["d1"], "clean_hurts_no_gain_on": [], "more_false_blocks_on": []}
    proc = {"defense": "C", "process": True, "realistic_hurts_on": [], "clean_hurts_no_gain_on": ["d1"],
            "more_false_blocks_on": []}
    report._recency_redundancy({"d1": d1, "d2": d2}, [cal, other, proc])
    rc = cal["recency_control"]
    assert rc["realistic"]["d1"]["verdict"] == "hurts" and abs(rc["realistic"]["d1"]["relative"] - 0.07) < 1e-12
    assert rc["clean"]["d2"]["verdict"] == NONE  # cost on clean traffic: not significant for the control there
    assert rc["false_blocks"]["d2"]["verdict"] == "hurts"  # legitimate transactions blocked, clean traffic
    assert rc["false_blocks"]["d1"]["active"] == [2, 3]  # a seed with no difference is not active
    assert "recency_control" not in other and "recency_control" not in proc
    note = report._recency_note(cal, "realistic", "d1")
    assert note == "; the recency control against the baseline: +10.50 (+10.40, +10.60) per 1,000, 7.0% ✗"
    assert report._recency_note(cal, "false_blocks", "d1").endswith("7.5%, 2 of 3 seeds active ✗")
    assert report._recency_note(cal, "clean", "d1") == "" and report._recency_note(other, "realistic", "d1") == ""
    brief = report._recency_brief({"unacceptable_tradeoffs": [other, cal]})
    assert brief == (" Against the baseline, the recency control (the threshold re-tuned on the calibration partition, "
                     "without calibrating) is ✗ as well on the comparisons that make calibration an unacceptable "
                     "trade-off: every one on d1; 1 of 2 on d2.")
    one = {**cal, "recency_control": {"false_blocks": {"d2": rc["false_blocks"]["d2"]}}}
    assert report._recency_brief({"unacceptable_tradeoffs": [one]}).endswith("trade-off: every one on d2.")
    none = {**cal, "recency_control": {"clean": {"d2": rc["clean"]["d2"]}}}
    assert report._recency_brief({"unacceptable_tradeoffs": [none]}).endswith("trade-off: 0 of 1 on d2.")
    assert report._recency_brief({"unacceptable_tradeoffs": [other]}) == ""


def test_the_brief_names_where_the_full_stack_defers_nothing_and_counts_the_selected_systems_with_a_mark():
    price = {"d1": [{"cell": "RCBOH", "selected_under": ["none"], "idle": ["O"]},
                    {"cell": "-", "selected_under": ["realistic"]},
                    {"cell": "ARCSBQEOH", "selected_under": [], "idle": ["E", "O"]}],
             "d2": [{"cell": "AB", "selected_under": ["none"], "idle": []}]}
    brief = report._redundant_brief({"full_stack": {"d1": {"idle": ["E", "O"]}, "d2": {"idle": ["O"]}},
                                     "price": price})
    assert brief == (" The full stack defers nothing through ensemble disagreement on d1, and nothing through OOD "
                     "detection on any dataset: no confirmation seed gives them a review share; 1 of the 2 systems "
                     "screening selected holds such a source too (‡ under What to deploy).")
    assert report._redundant_brief({"full_stack": {"d1": {"idle": []}}, "price": price}).startswith(
        " 1 of the 2 systems screening selected holds a deferral-only source")
    assert report._redundant_brief({"full_stack": {"d1": {"idle": []}}, "price": {"d1": price["d1"][:1]}}) == (
        " The one system screening selected holds a deferral-only source that no confirmation seed gives a review "
        "share (‡ under What to deploy).")
    assert report._redundant_brief({"full_stack": {"d1": {"idle": []}}}) == ""
