"""Tests for the report lines on exposure and metrics: the realistic attacker's frauds stopped and value moved in the
system metrics, the no-attack value moved beside the unresolved vulnerabilities, the intervals and the strongest
process comparison of the unified table, and drift detection's shifts and attack campaigns kept apart."""

from fraud_detection.defenses import report, stats

DS = "synthetic_paysim"


def _levels(**x) -> dict:
    return {m: {"point": x.get(m, 0.0), "ci95": [x.get(m, 0.0)] * 2} for m in stats.METRICS}


def _row(cell: str, **x) -> dict:
    d = {"point": -1.0, "ci95": [-2.0, -0.5], "se": 0.4, "p": 0.001, "p_holm": 0.002}
    return {"cell": cell, "ref": "-", "abs": {m: x.get(m, 0.0) for m in stats.METRICS}, "identical": False,
            "inactive_seeds": 0, "diff": {m: dict(d) for m in stats.METRICS}, "cost_rel": {**d, "point": -5.0},
            "seed_diff": {m: [-1.0, -1.0] for m in stats.METRICS}, "verdict": {m: "helps" for m in stats.METRICS},
            "vs_allow": {"verdict": "helps"}}


def _analysis(pick: str = "AB") -> dict:
    """One dataset whose screening selected `pick` under the realistic attacker (or the baseline, '-'), with stage-3
    levels that differ by threat: what conclusions() and the system metrics read, and nothing else."""
    loss = {**dict.fromkeys(report.THREATS, 0.5), "none": 0.1, "realistic": 0.6, "adaptive": 0.8, "whitebox": 0.9}
    s3 = {}
    for th in report.THREATS:
        rows = {"best screened run (realistic)": _row(pick, loss=loss[th] / 2, catch=0.7 - loss[th] / 2, cost=3.0,
                                                      legit_blocked=1.5, deferred=2.0)} if pick != "-" else {}
        s3[th] = {"baseline": _levels(loss=loss[th], catch=1 - loss[th], cost=5.0, legit_blocked=2.0),
                  "allow_all": _levels(loss=1.0, cost=9.0), "rows": rows, "confirmatory": {}, "ablation": {},
                  "allow_minus_baseline": {"cost": {"point": 4.0, "ci95": [3.0, 5.0]}}}
    stage1 = {"threats": {th: {"rows": {}, "baseline": _levels(loss=loss[th]), "allow_all": _levels(loss=1.0),
                               "allow_minus_baseline": {"cost": {"point": 4.0, "ci95": [3.0, 5.0]}}}
                          for th in report.THREATS},
              "scenarios": {sc: {"rows": {}} for sc in report.SCENARIOS}}
    rec = {"attack_inert": False, "stage1": stage1, "stage2": {th: {"pairs": {}, "effects": {}} for th in report.MAIN},
           "stage3": {"in_sample": False, "targets": {"best screened run (realistic)": pick} if pick != "-" else {},
                      "threats": s3, "scenarios": {}},
           "diagnostics": {"latency": {}, "fit_seconds": {"base": None, "members": None, "redteam": None,
                                                           "adversarial_refit": None}}}
    sel = {"realistic": {"best_run": pick, "best_single": "A", "minimal": "-"}}
    return {"datasets": {DS: rec}, "selection": {"per_dataset": {DS: sel}}}


def test_unresolved_vulnerabilities_carry_the_no_attack_value_moved():
    u = report.conclusions(_analysis())["unresolved"][DS]
    assert u["cell"] == "AB" and u["clean_loss"] == 0.05 and u["baseline_clean_loss"] == 0.1
    assert (u["realistic_loss"], u["adaptive_loss"], u["whitebox_loss"]) == (0.3, 0.4, 0.45)
    b = report.conclusions(_analysis("-"))["unresolved"][DS]  # screening selected the baseline: its own levels
    assert b["clean_loss"] == b["baseline_clean_loss"] == 0.1 and b["adaptive_loss"] == 0.8


def test_system_metrics_show_frauds_stopped_and_value_moved_under_the_realistic_attacker():
    lines = []
    report._system_metrics(_analysis(), lines.append)
    head = next(x for x in lines if x.startswith("| System |")).strip("|").split("|")
    rows = [x.strip("|").split("|") for x in lines if x.startswith("| ") and not x.startswith("| System |")]
    i, j = (head.index(f" {c} (realistic) ") for c in ("Frauds stopped", "Value moved"))
    assert "Legit blocked (realistic)" not in "|".join(head)  # an attack never changes the legitimate rows
    got = {r[0].strip(): (r[i].strip(), r[j].strip()) for r in rows if len(r) == len(head)}
    assert got["baseline (baseline)"] == ("40%", "60%")
    assert got["allow everything (allow everything)"] == ("0%", "100%")
    pick = f"selected under realistic adaptive ({report._cell_label('AB')})"  # its role, worded as in the price sheet
    assert got[pick] == ("40%", "30%")  # the realistic attacker's rows, not the clean ones


def test_drift_detection_keeps_shifts_and_campaigns_apart():
    def comps(verdicts):
        return {f"{report.DRIFT_PRE}{k}": {"verdict": v, "role": "primary", "metric": "alarm_excess"}
                for k, v in verdicts.items()}

    n, h, q = "no measurable effect", "helps", "inconclusive"
    per = {"d1": {"amount_shift": h, "prevalence_x3": n, "campaign_0.001": n, "campaign_0.01": h, "campaign_0.05": h},
           "d2": {"amount_shift": h, "prevalence_x3": h, "campaign_0.001": h, "campaign_0.01": n, "campaign_0.05": h},
           "d3": {"amount_shift": n, "prevalence_x3": q, "campaign_0.001": n, "campaign_0.01": h, "campaign_0.05": q},
           "d4": dict.fromkeys(("amount_shift", "prevalence_x3", "campaign_0.01"), q)}
    dsets = {ds: {"process": {"drift": {"n_seeds": 3}, "verdicts": {"drift_detection": {ds: comps(v)}}}}
             for ds, v in per.items()}
    dsets["d1"]["process"]["verdicts"]["drift_detection"]["d1"][f"{report.DRIFT_PRE}null_false_alarm"] = {
        "verdict": h, "role": "control", "metric": "alarm_excess"}  # a control never counts
    split = report._drift_split(dsets)
    assert split["shift"] == {"amount_shift": ["d1", "d2"], "prevalence_x3": ["d2"]}  # undecided: not 'nowhere'
    assert split["campaign"] == {"d1": {"alarm_at": [0.01, 0.05], "from": 0.01},
                                 "d2": {"alarm_at": [0.001, 0.05], "from": 0.05},
                                 "d3": {"alarm_at": [0.01], "from": None}}  # an undecided larger share
    findings = {"drift_detection": {"helps_on": ["d1", "d2", "d3"], "hurts_on": [], "decided_on": ["d1", "d2", "d3"]}}
    v = report._process_threats(dsets, findings)["drift_detection"]
    assert v["split"] == split and v["shown_on"] == ["d1", "d2", "d3", "d4"]
    assert report._drift_helps(v) == ("shift: d1, d2 (amounts +50% on each; fraud rate ×3 on d2); campaign: d1 (from "
                                      "1% of traffic), d2 (from 5% of traffic), d3 (at 1% of traffic); "
                                      "inconclusive on d4")
    one = {"shift": {"amount_shift": ["d1"], "prevalence_x3": []},
           "campaign": {"d1": {"alarm_at": [0.02], "from": 0.02}, "d3": {"alarm_at": [0.02], "from": 0.02}}}
    assert report._drift_helps({**v, "split": one, "decided_on": ["d1", "d2", "d3", "d4"]}) == (
        "shift: d1 (amounts +50%; fraud rate ×3 nowhere); campaign: d1, d3 (from 2% of traffic)")
    none = {"shift": {}, "campaign": {}}
    assert report._drift_helps({**v, "split": none, "decided_on": []}) == (
        "shift: none; campaign: none; inconclusive on d1, d2, d3, d4")


def test_the_unified_table_shows_the_strongest_decided_process_comparison():
    def c(verdict, p_holm, p, point=-0.2, metric="cost_per_1000", **kw):
        return {"verdict": verdict, "p_holm": p_holm, "p": p, "point": point, "ci95": [point - 0.1, point + 0.1],
                "n_seeds": 5, "seeds": [point] * 5, "metric": metric, "role": "primary", **kw}

    n = "no measurable effect"
    comps = {"a [cost_per_1000]": c(n, 0.01, 0.001, point=-0.3, seeds=[-1.0, 1.0, -1.0, -1.0, -1.0]),
             "b [scripted_success]": c("helps", 0.02, 0.002, point=-0.25, metric="scripted_success"),
             "c [cost_per_1000]": c("inconclusive", 0.001, 0.0001),
             "d [cost_per_1000]": c(n, 0.5, 0.1, role="side_effect")}
    # a significant comparison whose seeds disagree is not the strongest result: the counted one (✓) is
    assert report._top_comparison(comps) == "b [playbook value moved]: −25.0 (−35.0, −15.0) ✓"
    tie = {"x_y: errors minus no gate": c(n, 1.0, 0.3739009663000589, point=0.8, metric="gate_errors"),
           "z: errors minus no gate": c(n, 1.0, 0.37390096630005876, point=-0.2, metric="gate_errors"),
           "w: errors minus no gate": c(n, 1.0, 0.9, metric="gate_errors")}
    assert report._top_comparison(tie) == "x y: errors minus no gate: +0.8 (+0.7, +0.9) ·"  # float noise: first listed
    drift = {f"{report.DRIFT_PRE}amount_shift": c("helps", 0.004, 0.00025, point=0.57, metric="alarm_excess"),
             f"{report.DRIFT_PRE}campaign_0.02": c("helps", 0.004, 0.00024, point=0.568, metric="alarm_excess")}
    assert report._top_comparison(drift) == "campaign at 2% of traffic: +56.8 (+46.8, +66.8) ✓"
    same = {"s [cost_per_1000]": c("hurts", 0.03, 0.0625, point=2.0, all_equal=True, ci95=[2.0, 2.0])}
    assert report._top_comparison(same) == "s [cost per 1,000]: +2.00 (all seeds equal) ✗"
    assert report._top_comparison({"c": c("inconclusive", 0.001, 0.0001)}) == "–"
    audit = {"audit_aware attacker, victims report 0.6: targeted audit minus no audit [replay_success]": c(
        n, 1.0, 0.11, point=-0.024, metric="replay_success")}  # the attacker as the audits tables name it
    assert report._top_comparison(audit) == ("audit-aware attacker, victims report 0.6: targeted audit minus no audit "
                                             "[the replayed campaign's value moved]: −2.4 (−12.4, +7.6) ·")


def test_the_unified_table_gives_each_decision_cell_its_interval_mark_and_active_seeds():
    def row(point, lo, hi, verdict, seeds):
        return {"cost_rel": {"point": point, "ci95": [lo, hi]}, "verdict": {"cost": verdict},
                "seed_diff": {"cost": seeds}, "inactive_seeds": sum(abs(s) <= report.ZERO for s in seeds)}

    rows = {"A": row(-61.96, -64.4, -59.4, "helps", [-1.0] * 5),
            "H": row(9.0, 7.0, 11.0, "hurts", [1.0] * 5),  # human review's own row: not what the table ranks
            report.H_BASE: row(-0.33, -0.56, -0.12, "helps", [0.0, 0.0, -1.26, 0.0, -0.76])}
    stage1 = {"threats": {th: {"rows": rows} for th in report.THREATS}}
    a = {"datasets": {"d1": {"attack_inert": False, "stage1": stage1}, "d2": {"attack_inert": True, "stage1": stage1}}}
    lines = []
    report._unified_md(a, lines.append)
    got = {c[0]: c[3:] for c in ([y.strip() for y in x.strip().strip("|").split("|")] for x in lines
                                 if x.startswith("| "))}
    assert got["Adversarial training"] == ["clean −62% (−64, −59) ✓; realistic −62% (−64, −59) ✓",
                                           "clean −62% (−64, −59) ✓; realistic: attack inert"]
    assert got["Human review"][0] == "clean −0% (−1, −0) ✓ 2/5; realistic −0% (−1, −0) ✓ 2/5"  # 3 seeds idle
    assert got["Calibration"] == ["–", "realistic: attack inert"]
