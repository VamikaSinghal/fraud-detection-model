"""Tests for the ablation report's out-of-sample checks: stage 2 replicated on the confirmation seeds, what the
attackers still do against the full stack, and the leave-one-out note for adversarial training. Each test checks a
property a reported sentence depends on."""

from fraud_detection.defenses import design, stats, system


def _stage2(kinds: dict, verdicts: dict) -> dict:
    """One threat's stage-2 record: pair kinds with their interaction ({'AR': ('redundant', 0.4)}) and main-effect
    verdicts ({'B': 'helps'}); everything else unlabelled and without effect."""
    eff = {f: {"point": 0.0, "ci95": [0.0, 0.0], "verdict": verdicts.get(f, "no measurable effect")}
           for f in system.FACTORS}
    pairs = {k: {"kind": kd, "interaction": {"point": x, "ci95": [x - 0.1, x + 0.1]}} for k, (kd, x) in kinds.items()}
    return {"effects": eff, "pairs": pairs}


def _dataset(screen: dict, confirm: dict, inert=False, in_sample=False) -> dict:
    return {"attack_inert": inert, "stage2": screen, "stage2_confirm": confirm, "stage3": {"in_sample": in_sample}}


def test_a_label_replicates_only_with_the_same_kind_and_sign_out_of_sample():
    from fraud_detection.defenses import report

    screen = {"none": _stage2({"AR": ("redundant", 0.4), "BQ": ("synergistic", -0.3),
                               "CH": ("harmful combination", 0.2), "SO": ("", 0.1)}, {"B": "helps", "C": "hurts"}),
              "realistic": _stage2({"AR": ("redundant", 0.4)}, {"A": "helps", "B": "helps"})}
    confirm = {"none": _stage2({"AR": ("redundant", 0.6), "BQ": ("", -0.2), "CH": ("synergistic", -0.2),
                                "SO": ("synergistic", -0.5)},
                               {"B": "helps", "C": "no measurable effect", "S": "hurts"}),
               "realistic": _stage2({"AR": ("redundant", 0.5)}, {"A": "inconsistent across seeds", "B": "hurts"})}
    dsets = {"d1": _dataset(screen, confirm),
             "d2": _dataset({"none": _stage2({"AR": ("redundant", 0.4)}, {})},  # one fixed file: not counted
                            {"none": _stage2({"AR": ("redundant", 0.4)}, {"E": "helps"})}, in_sample=True),
             "d3": _dataset({"realistic": _stage2({"AR": ("redundant", 0.4)}, {})},  # attacks say nothing here
                            {"realistic": _stage2({"AR": ("redundant", 0.4)}, {})}, inert=True)}
    r = report._replication(dsets)
    c = r["counts"]
    assert c["labels"] == [2, 4]  # AR under both threats; not BQ (no label there) nor CH (another kind)
    assert c["same_sign"] == [3, 4] and c["reversed"] == [1, 4]  # CH turned into a significant negative interaction
    assert c["by_kind"] == {"harmful combination": [0, 1], "redundant": [2, 2], "synergistic": [0, 1]}
    assert c["confirm_only"] == 1  # SO
    assert c["main_effects"] == [1, 4]  # B repeats; C loses significance; A's seeds disagree; B reverses (realistic)
    assert c["main_reversed"] == [1, 4]
    assert c["main_confirm_only"] == 1  # S on d1; E on the in-sample d2 is not counted
    assert r["in_sample"] == ["d2"] and any(x["dataset"] == "d2" and x["replicated"] for x in r["labels"])
    assert not any(x["dataset"] == "d3" for x in r["labels"])
    assert report._replication({"d": {"attack_inert": False, "stage2": screen}}) == {}  # no confirmation stage 2
    assert not report._same_label({"kind": "redundant", "interaction": {"point": 0.4}},
                                  {"kind": "redundant", "interaction": {"point": -0.1}})
    # the pairs table's cell counts the out-of-sample cells and shows the in-sample one apart
    cell = report._pair_replicated(r, "AR", {"d1": ["none", "realistic"], "d2": ["none"]})
    assert cell == " 2 of 2 (in-sample: d2 1 of 1) |"
    assert report._pair_replicated(r, "BQ", {"d1": ["none"]}) == " 0 of 1 |"
    assert report._pair_replicated(r, "CH", {"d1": ["none"]}) == " 0 of 1 (1 reversed) |"
    assert report._pair_replicated({}, "BQ", {"d1": ["none"]}) == ""  # no column without the confirmation stage 2


def test_the_stage_2_tables_mark_the_confirmation_seeds_in_column_order():
    from fraud_detection.defenses import report

    screen = {t: _stage2({"AR": ("redundant", 0.4)}, {"B": "helps"}) for t in report.THREATS}
    confirm = {t: _stage2({"AR": ("redundant" if t == "none" else "", 0.3)},
                          {"B": "no measurable effect" if t == "none" else "helps"}) for t in report.THREATS}
    confirm["whitebox"]["pairs"]["AR"] = {"kind": "synergistic", "interaction": {"point": -0.2, "ci95": [-0.3, -0.1]}}
    confirm["whitebox"]["effects"]["B"]["verdict"] = "hurts"
    rec = _dataset(screen, confirm)
    n = len(report.THREATS)  # the white-box bound is the last column
    marks = " ".join(["·"] + ["✓"] * (n - 2) + ["✗"])
    assert report._main_confirm(rec, "B") == f" {marks} ({n - 2} of {n} replicated, 1 reversed) |"
    assert report._main_confirm(rec, "A") == " " + " ".join(["·"] * n) + " |"  # nothing to replicate
    assert report._pair_confirm(rec, "none", "AR").startswith(" replicated: redundant, interaction +0.30")
    assert report._pair_confirm(rec, "realistic", "AR").startswith(" not replicated: no label")
    assert report._pair_confirm(rec, "whitebox", "AR").startswith(" reversed: synergistic, interaction −0.20")
    assert report._confirm_head(rec) == " Confirmation seeds |"
    assert report._confirm_head({**rec, "stage3": {"in_sample": True}}) == " Confirmation seeds (in-sample) |"
    assert report._confirm_head({"stage2": screen}) == report._main_confirm({"stage2": screen}, "B") == ""
    lines = []
    report._confirm_only_md(rec, lines.append)
    assert lines == ["Labelled on the confirmation seeds only: none.\n"]
    confirm["none"]["pairs"]["BQ"] = {"kind": "harmful combination", "interaction": {"point": 0.3, "ci95": [0.2, 0.4]}}
    screen["none"]["pairs"]["BQ"] = {"kind": "", "interaction": {"point": 0.1, "ci95": [0.0, 0.2]}}
    lines = []
    report._confirm_only_md(rec, lines.append)
    assert lines == ["Labelled on the confirmation seeds only: Abstention × Conformal prediction, harmful combination "
                     "(no attack).\n"]


def test_stage_2_is_repeated_only_where_the_confirmation_seeds_ran_every_screened_run():
    from fraud_detection.defenses import report

    runs, _ = design.factorial()
    cells = [system.code(r) for r in runs]
    full = stats.SeedOutcome("toy", 3, "confirm", cells, {}, {})
    short = stats.SeedOutcome("toy", 4, "confirm", cells[1:], {}, {})
    assert report._ran_factorial([full]) and not report._ran_factorial([full, short]) and not report._ran_factorial([])


def test_usage_tables_print_the_clean_fraud_and_the_selected_system():
    from fraud_detection.defenses import report

    assert report._usage_text({}) == "no lever: every chosen plan is the clean fraud"
    rec = {"usage_full": {"adaptive": {"linkage=1": 0.08}, "realistic": {}},
           "usage_selected": {"cell": "AB", "threats": {"realistic": {"pieces=2": 0.5}, "adaptive": {}}}}
    lines = []
    report._usage_full_md(rec, lines.append)
    rows = [x for x in lines if x.startswith("| ") and not x.startswith("| Threat")]
    assert rows == ["| realistic adaptive | no lever: every chosen plan is the clean fraud |",
                    "| unconstrained adaptive | linkage=1 8% |",
                    "| realistic adaptive, against adversarial training + abstention | pieces=2 50% |",
                    "| unconstrained adaptive, against adversarial training + abstention | no lever: every chosen plan "
                    "is the clean fraud |"]
    lines = []
    report._usage_full_md({**rec, "usage_selected": {**rec["usage_selected"], "cell": report.FULL}}, lines.append)
    assert not any("against" in x for x in lines if x.startswith("| ")) and "full stack itself" in lines[1]
    lines = []
    report._usage_full_md({}, lines.append)
    assert lines == []  # no confirmation seeds, no table
    a = {"datasets": {"d": {"attack_inert": False, **rec}, "inert": {"attack_inert": True, **rec}}}
    lines = []
    report._open_levers_md(a, lines.append)
    assert "d pieces=2 50%" in lines[0] and "inert" not in lines[0].split("):")[1].split(".")[0]


def test_adversarial_training_row_is_explained_only_when_the_red_team_adds_nothing():
    from fraud_detection.defenses import report

    same = {"identical": True}
    rec = {"diagnostics": {"models": {"A1R1": {"n_adversarial": 0.0}}},
           "stage3": {"threats": {t: {"ablation": {"A": same}} for t in report.THREATS}}}
    lines = []
    report._no_examples_note(rec, lines.append)
    assert len(lines) == 1 and "under every threat" in lines[0] and "adds no examples" in lines[0]
    rec["diagnostics"]["models"]["A1R1"]["n_adversarial"] = 2.5  # the red team found evasions on some seed
    lines = []
    report._no_examples_note(rec, lines.append)
    assert lines == []
    rec["diagnostics"]["models"]["A1R1"]["n_adversarial"] = 0.0
    rec["stage3"]["threats"]["none"]["ablation"]["A"] = {"identical": False}  # decides differently on clean traffic
    report._no_examples_note(rec, lines.append)
    assert lines == []


def test_replication_sentences_print_the_counts_they_are_computed_from():
    from fraud_detection.defenses import report

    screen = {"none": _stage2({"AR": ("redundant", 0.4), "CH": ("harmful combination", 0.2), "SO": ("", 0.1)},
                              {"B": "helps"})}
    confirm = {"none": _stage2({"AR": ("redundant", 0.6), "CH": ("synergistic", -0.2), "SO": ("synergistic", -0.5)},
                               {"B": "hurts", "Q": "helps"})}
    dsets = {"d1": _dataset(screen, confirm), "d2": _dataset(screen, confirm, in_sample=True)}
    r = report._replication(dsets)
    pairs = [{"dataset": "d1", "threat": "none", "pair": "AR", "kind": "redundant"}]
    a = {"conclusions": {"replication": r, "pairs": pairs},
         "effective_config": {"seeds": [5, 6, 7], "confirm_seeds": [3, 4]}}
    brief = report._replication_brief(a)
    assert "1 of the 2 labels behind these" in brief and "replicate and 1 reverse" in brief
    assert "1 labels appear there that screening did not find" in brief
    assert "0 of the 1 significant screening main effects replicate and 1 reverse, and 1 are significant there only" \
        in brief and brief.endswith("(in-sample, not counted: d2).")
    lines = []
    report._replication_md(a, lines.append)
    assert lines[0].startswith("**Replication on the confirmation seeds** (seeds: 2 confirmation, 3 screening;")
    assert "1 of 2 labels replicate (harmful combination 0 of 1; redundant 1 of 1)" in lines[0]
    assert "1 main effects are significant on the confirmation seeds only" in lines[0]
    assert "leaving out the in-sample d2" in lines[0] and "in-sample cells apart" in lines[0]
    assert report._replication_brief({"conclusions": {}}) == ""
    lines = []
    report._replication_md({"conclusions": {}}, lines.append)
    assert lines == []


def test_attacker_tables_name_the_baseline_and_tag_in_sample_data():
    from fraud_detection.defenses import report

    rec = {"attack_inert": False, "stage3": {"in_sample": True}, "usage_full": {"realistic": {"pieces=2": 0.5}},
           "usage_selected": {"cell": "-", "threats": {"realistic": {}, "adaptive": {"fresh_dst=1": 0.25}}}}
    lines = []
    report._usage_full_md(rec, lines.append)
    assert "against the baseline (screening selected it under the realistic attacker)" in lines[1]
    assert "| realistic adaptive, against baseline | no lever: every chosen plan is the clean fraud |" in lines
    lines = []
    report._open_levers_md({"datasets": {"d": rec}}, lines.append)
    assert "d (in-sample) none (every chosen plan is the clean fraud" in lines[0]
    lines = []
    report._open_levers_md({"datasets": {"d": {**rec, "usage_full": {}}}}, lines.append)
    assert lines == []  # no confirmation seeds: nothing to point to


def test_adversarial_training_note_names_the_threats_where_the_row_is_identical():
    from fraud_detection.defenses import report

    abl = {t: {"ablation": {"A": {"identical": t in ("none", "whitebox")}}} for t in report.THREATS}
    rec = {"diagnostics": {"models": {"A1R1": {"n_adversarial": 0.0}}}, "stage3": {"threats": abl}}
    lines = []
    report._no_examples_note(rec, lines.append)
    assert lines[0].startswith("Adversarial training's row is identical to the full stack (=) under no attack, "
                               "white-box bound: with robust features on, the red team finds no evasion")
    assert lines[0].endswith("; under the other threats only the attacker's choices differ.\n")


def test_raises_cost_entries_carry_their_confirmation_estimate_only_for_main_effects():
    from fraud_detection.defenses import report

    e = {"point": -0.71, "ci95": [-1.12, -0.33], "verdict": "helps"}
    rec = {"stage2_confirm": {"realistic": {"effects": {"S": e}}}, "stage3": {"in_sample": False}}
    a = {"datasets": {"d": rec}}
    main = {"dataset": "d", "threat": "realistic", "where": "main effect"}
    assert report._inside_confirm(a, "S", main) == ", on the confirmation seeds −0.71 (−1.12, −0.33) ✓"
    assert report._inside_confirm(a, "S", {**main, "where": "full stack"}) == ""  # already a confirmation estimate
    rec["stage3"]["in_sample"] = True
    assert report._inside_confirm(a, "S", main).endswith("✓ (in-sample)")
    assert report._inside_note(a).startswith("; a main effect is followed by its estimate")
    lines = []
    report._confirm_design_md({**a, "effective_config": {"seeds": [5, 6, 7], "confirm_seeds": [3, 4]}}, lines.append)
    assert lines[0].startswith("*Confirmation seeds* (last column of the main-effect and interaction tables): the "
                               "confirmation seeds (2, against 3 for screening)")
    lines = []
    a_old = {"datasets": {"d": {"stage2": {}}}}
    assert report._inside_note(a_old) == "" and report._inside_confirm(a_old, "S", main) == ""
    report._confirm_design_md(a_old, lines.append)
    assert lines == []  # no confirmation stage 2: no column, no explanation
