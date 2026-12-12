"""Tests for the best single defense per threat and per shift: each one checks a property the table depends on."""

from fraud_detection.defenses import report, system

NONE = "no measurable effect"


def _row(verdict=NONE, rel=-1.0, seeds=(-1.0, -1.0, -1.0)):
    """A stage-1 row against the baseline; 'identical' when the single decides exactly like it on every seed."""
    same = verdict == "identical"
    rel, seeds = (0.0, [0.0] * len(seeds)) if same else (rel, list(seeds))
    return {"verdict": {"cost": verdict, "legit_blocked": "identical" if same else NONE}, "identical": same,
            "cost_rel": {"point": rel}, "diff": {"cost": {"point": rel, "p": 1.0 if same else 0.5,
                                                          "ci95": [rel - 1.0, rel + 1.0]}},
            "seed_diff": {"cost": seeds}, "inactive_seeds": sum(abs(d) <= report.ZERO for d in seeds),
            "vs_allow": {"verdict": "helps"}}


def _dataset(rows=None, shift_rows=None, pairwise=None):
    """Every single 'no measurable effect' unless overridden: rows[threat][key], shift_rows[scenario][key] (key: a
    factor or report.H_BASE) and pairwise[threat]['f>g'] (the verdict of f against g)."""
    keys = [*system.FACTORS, report.H_BASE]
    threats = {th: {"rows": {k: _row() for k in keys}, "pairwise": {}, "blind": [],
                    "allow_minus_baseline": {"cost": {"ci95": [1.0, 2.0]}}} for th in report.THREATS}
    scenarios = {sc: {"rows": {k: _row() for k in keys}} for sc in report.SCENARIOS}
    for th, per in (rows or {}).items():
        threats[th]["rows"].update(per)
    for sc, per in (shift_rows or {}).items():
        scenarios[sc]["rows"].update(per)
    for th, per in (pairwise or {}).items():
        threats[th]["pairwise"].update({k: {"verdict": v} for k, v in per.items()})
    return {"attack_inert": False, "stage1": {"threats": threats, "scenarios": scenarios, "knowledge": {}},
            "stage2": {th: {"pairs": {}, "effects": {}} for th in report.MAIN}, "diagnostics": {}}


def test_each_shift_gets_a_best_single_ranked_against_the_baseline():
    # human review's own row (against abstention) helps on both datasets; against the baseline it does nothing
    shift = {"later_half": {"H": _row("helps", -9.0), "B": _row("helps", -1.0)}}
    d1 = _dataset(shift_rows=shift)
    d2 = {**_dataset(shift_rows={"later_half": {"H": _row("helps", -9.0)}}), "attack_inert": True}
    best = report.conclusions({"datasets": {"d1": d1, "d2": d2}})["best_defense_per_threat"]
    assert list(best) == [*report.MAIN, *report.SCENARIOS]
    b = best["later_half"]
    # the shifts are clean traffic, so the attack-inert d2 counts there (and only on d1 under an attack threat)
    assert b["defense"] == "B" and b["datasets_helped"] == 1 and b["datasets_tested"] == 2
    assert best["realistic"]["datasets_tested"] == 1
    assert b["runner_up"] is None  # nothing else helps on more datasets than it hurts
    assert all(best[sc]["beats_runner_up"] == {} for sc in report.SCENARIOS)  # the shifts have no pairwise family
    assert best["prevalence"]["defense"] is None  # no single helps anywhere under that shift


def test_identical_datasets_are_no_test_of_the_best_defense():
    # ensemble disagreement saves 2% where it acts and is identical to the baseline on d3; abstention saves 1.5% on
    # every dataset (significantly on two): with d3's 0% in its mean, ensemble disagreement would rank second
    rows = {"E": _row("helps", -2.0), "B": _row("helps", -1.5)}
    d1 = _dataset(rows={"none": rows}, pairwise={"none": {"B>E": "hurts"}})  # abstention costs more than E
    d2 = _dataset(rows={"none": rows}, pairwise={"none": {"B>E": "identical"}})
    d3 = _dataset(rows={"none": {"E": _row("identical"), "B": _row(NONE, -1.5)}})  # no pairwise row at all
    b = report.conclusions({"datasets": {"d1": d1, "d2": d2, "d3": d3}})["best_defense_per_threat"]["none"]
    assert b["defense"] == "E" and b["runner_up"] == "B"
    assert b["datasets_helped"] == 2 and b["datasets_tested"] == 2  # 'helps on 2 of 2', not '2 of 3'
    assert b["beats_runner_up"] == {"d1": "helps"}  # the identical and the missing head-to-head are no test
    assert b["active_seeds"] == {"d1": [3, 3], "d2": [3, 3]}
    assert dict((f, m) for f, _, _, m in b["ranking"])["E"] == -2.0  # mean over the datasets where it acts
