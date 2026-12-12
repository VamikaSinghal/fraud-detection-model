"""Tests for the defense cards' computed answers: each one checks a property a card sentence depends on."""

from fraud_detection.defenses import report

ALL = [*report.THREATS, *report.SCENARIOS]


def _row(v="no measurable effect", p=0.1, seeds=(1.0, 1.0, 1.0), deferred=None, ref_deferred=None):
    d = {"point": p, "ci95": [p - 0.2, p + 0.2]}
    return {"diff": {"cost": d, "legit_blocked": d, "catch": d}, "seed_diff": {"cost": list(seeds)},
            "inactive_seeds": sum(abs(x) <= report.ZERO for x in seeds),
            "verdict": {"cost": v, "legit_blocked": v, "catch": v},
            "abs": {"deferred": deferred}, "ref_abs": {"deferred": ref_deferred}}


def _dataset(rows: dict, inert=False, lever=None, brier=None) -> dict:
    """A dataset record whose stage-1 column (threat or shift) `c` holds the rows `rows[c]`."""
    models = {"A0R0": {"brier_raw": brier[0], "brier_cal": brier[1]}} if brier else {}
    return {"attack_inert": inert, "diagnostics": {"holdout_lever": lever, "models": models},
            "stage1": {"threats": {th: {"rows": rows.get(th, {})} for th in report.THREATS},
                       "scenarios": {sc: {"rows": rows.get(sc, {})} for sc in report.SCENARIOS}}}


def test_q9_separates_a_defeated_defense_from_one_that_never_helped():
    quiet = {c: {"C": _row()} for c in report.THREATS}
    a = {"datasets": {
        "d1": _dataset({**quiet, "none": {"C": _row("helps", -1.0)}, "non_adaptive": {"C": _row("helps", -1.0)}}),
        "d2": _dataset({**quiet, "realistic": {"C": _row("hurts", 1.0)}, "whitebox": {"C": _row("helps", -1.0)}}),
        "d3": _dataset({**quiet, "realistic": {"C": _row("helps", -1.0)}}),
        "d4": _dataset({c: {"C": _row("identical", 0.0)} for c in report.THREATS}),
        "d5": _dataset({**quiet, "none": {"C": _row("helps", -1.0)}}, inert=True),
        "d6": _dataset({c: r for c, r in quiet.items() if c != "realistic"})}}
    text = report._defeat_text(a, "C")
    assert text.startswith("**Defeated on 1 of 5** (")
    assert "realistic adaptive attacker: d1 under no attack, non-adaptive)" in text
    assert "; no benefit to defeat on d2 (" in text  # the white-box bound is not a threat model
    assert "it still lowers cost on d3" in text and "inactive (identical to its reference) on d4" in text
    assert "not run on d6" in text and "d5" not in text  # attack-inert datasets are not attack tests


def test_card_changes_carry_their_interval_and_mark():
    def none(blocked, catch, vb, vc):
        return {"none": {"diff": {"legit_blocked": {"point": blocked[0], "ci95": list(blocked[1:])},
                                  "catch": {"point": catch[0], "ci95": list(catch[1:])}},
                         "verdict": {"legit_blocked": vb, "catch": vc}}}
    c = {"per_dataset": {"d1": none((1.5, 0.5, 2.5), (-0.012, -0.03, 0.004), "hurts", "no measurable effect"),
                         "d2": none((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "identical", "identical"), "d3": {}}}
    assert report._range_text(c, "none", "legit_blocked", 2) == \
        "Change by dataset: d1 +1.50 (+0.50, +2.50) ✗; d2 +0.00 (+0.00, +0.00) =."
    assert report._range_text(c, "none", "catch", 1, pct=True) == \
        "Change by dataset: d1 −1.2 pp (−3.0, +0.4) ·; d2 +0.0 pp (+0.0, +0.0) =."


def test_adversarial_training_card_cites_both_held_out_lever_rows():
    vs_base, vs_full = (next(k for k, v in report.CONTROLS.items() if v == p) for p in (("a", "-"), ("a", "A")))

    def rows(b, f):
        return {vs_base: _row(b, -1.0 if b == "helps" else 0.1), vs_full: _row(f, 1.0 if f == "hurts" else 0.1)}
    quiet = "no measurable effect"
    a = {"datasets": {
        "d1": _dataset({"realistic": rows("helps", quiet), "adaptive": rows("helps", "hurts"),
                        "whitebox": rows("helps", "hurts")}, lever="amount"),
        "d2": _dataset({c: rows(quiet, quiet) for c in ("realistic", "adaptive", "whitebox")}, lever="pieces"),
        "d3": _dataset({c: rows("helps", "hurts") for c in ("realistic", "adaptive", "whitebox")}, inert=True)}}
    text = report._q2_lever(a)
    assert ("Against the baseline the control significantly lowers cost on 1 of 2 under each: d1 (amount held out) "
            "−1.00 ") in text
    assert ("Against adversarial training with the full red team the control is significantly dearer on 0 of 2, 1 of 2 "
            "and 1 of 2 respectively: d1 +0.10 (−0.10, +0.30) ·, +1.00 (+0.80, +1.20) ✗, +1.00 (+0.80, +1.20) ✗; "
            "d2 ") in text
    assert text.count("held out)") == 2 and "d3" not in text  # each lever named once; attack-inert skipped
    assert report._q2_controls(a, "A") == text and report._q2_controls(a, "R") == ""


def test_calibration_card_says_whether_calibration_adds_anything_to_its_recency_control():
    key = next(k for k, v in report.CONTROLS.items() if v == ("C", "c"))
    cols = {c: {key: _row()} for c in ALL}
    cols["defense_aware"] = {key: _row("inconsistent across seeds", -0.56, seeds=(0.3, 0.0, -3.1))}  # disagree
    cols["limited_budget"] = {key: _row("inconsistent across seeds", -0.5, seeds=(0.0, 0.0, -2.5))}  # one seed
    cols["whitebox"] = {key: _row(p=-9.0)}  # the bound is not a threat model: never counted, never the largest
    inert = {c: {key: _row(p=5.0)} for c in report.THREATS}  # attack columns of an attack-inert dataset: not counted
    a = {"datasets": {"d1": _dataset(cols, brier=(0.0761, 0.0130)),
                      "d2": _dataset({**inert, "none": {key: _row(p=0.2)}}, inert=True, brier=(0.00233, 0.000499))}}
    text, n = report._q2_recency(a), len(report.MAIN) + len(report.SCENARIOS) + 1  # d2: clean traffic only
    assert (f"has a verdict (✓ or ✗) in none of its {n} comparisons; it is significant but the seeds where it changed "
            "anything are fewer than two or disagree (~) in 2 (d1 defense-aware, limited-budget adaptive); the largest "
            "absolute difference is 0.56 (d1, defense-aware).") in text
    assert "(mean over seeds), raw → calibrated: d1 0.076 → 0.013; d2 0.0023 → 0.00050." in text
    assert text.endswith("adds nothing measurable to cost beyond re-tuning the threshold on the calibration "
                         "partition: the isotonic map is monotone, so on its own calibration only moves the cut-off on "
                         "the raw score, as re-tuning the threshold does.")
    a["datasets"]["d2"]["diagnostics"]["models"]["A0R0"]["brier_cal"] = 0.003  # worse than raw: no mechanism clause
    assert report._q2_recency(a).endswith("So calibrating adds nothing measurable to cost beyond re-tuning the "
                                          "threshold on the calibration partition.")
    a["datasets"]["d2"]["diagnostics"]["models"]["A0R0"]["brier_cal"] = 0.000499
    cols["prevalence"][key] = _row("hurts", 0.3, seeds=(0.2, 0.0, 0.4))  # the dataset holds this dict
    text = report._q2_recency(a)
    assert f"has a verdict (✓ or ✗) in 1 of its {n} comparisons (d1 fraud rate ×3 +0.30 (+0.10, +0.50) ✗ 2/3)" in text
    assert "adds nothing measurable" not in text  # a significant comparison: no such conclusion
    assert report._q2_sig(None) == "–" and report._q2_sig(0.0761) == "0.076"


def test_human_review_card_says_whether_analysts_on_abstentions_band_ever_help():
    key = report.H_SAME
    a = {"datasets": {"d1": _dataset({
        "none": {key: _row(), "H": _row("helps", -1.0, deferred=5.1, ref_deferred=0.6)},
        "realistic": {key: _row("helps", -0.5, seeds=(-0.5, 0.0, -0.4)), "H": _row("helps", -2.0)},
        "adaptive": {key: _row("hurts", 0.2), "H": _row()},
        "whitebox": {key: _row("helps", -3.0), "H": _row("helps", -3.0)}})}}  # the bound is not counted
    text = report._q2_band(a)
    assert "significantly lower cost in 1 of 3 comparisons (d1 realistic adaptive −0.50 (−0.70, −0.30) ✓ 2/3) and " \
           "significantly raise it in 1." in text
    assert ("in 2 of its 3 comparisons (d1 2); the control also significantly lowers it in 1 of them (d1 realistic "
            "adaptive), and in the other 1 the benefit shows only with the wider band re-tuned for analysts, not with "
            "analysts on the step-up band") in text
    assert text.endswith("re-tuned for analysts: d1 0.6 → 5.1).")
    empty = {"datasets": {"d1": _dataset({c: {key: _row("identical", 0.0), "H": _row()} for c in report.MAIN})}}
    text = report._q2_band(empty)
    assert "so the control tests nothing here" in text
    assert text.endswith(f"in none of its {len(report.MAIN)} comparisons.")
    no_h = {"datasets": {"d1": _dataset({c: {key: _row("identical", 0.0)} for c in report.MAIN})}}
    assert report._q2_band(no_h).endswith("so the control tests nothing here.")  # no human review rows: no count
