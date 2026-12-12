"""Regression tests for fixes the sprint orchestrator made while integrating specialist branches.

Each test names the finding it pins. These are cross-owner fixes: a specialist found the bug in a file it did not own
and pinned it, and the fix landed at integration.
"""

from fraud_detection.ood import describe_shifts


def _rates(**flag_rates):
    return {g.replace("_", " ") if g.startswith("test_") else g: {"flag_rate": v} for g, v in flag_rates.items()}


def test_a05_03b_documents_never_credit_the_detector_with_an_evasion_it_flags_less_often():
    """A05-03b: report, model card and threat model listed combined_attack as caught because attacked frauds are
    flagged far above legitimate traffic, although they are flagged less often than the same frauds unattacked."""
    rates = _rates(test_legit=0.009, test_fraud=0.328, currency_x100=0.9, combined_attack=0.276, far_future=0.01)
    caught, missed, notes = describe_shifts(rates)
    assert caught == ["currency_x100"]
    assert missed == ["far_future"]
    assert len(notes) == 1 and "combined_attack" in notes[0] and "27.6%" in notes[0] and "32.8%" in notes[0]


def test_a05_03b_an_evasion_flagged_more_often_than_before_the_attack_is_caught():
    rates = _rates(test_legit=0.009, test_fraud=0.30, combined_attack=0.6)
    caught, missed, notes = describe_shifts(rates)
    assert caught == ["combined_attack"] and missed == [] and notes == []


def test_rt06_summary_leads_with_the_realistic_fragility_when_it_is_measured(tmp_path, monkeypatch):
    """RT-06: the published '49% hidden under 10%' came from edits no sender can make. When the realistic search has
    been run, the summary quotes it and calls the unrestricted figure an upper bound."""
    import json
    import shutil
    from pathlib import Path

    import fraud_detection
    from fraud_detection import config, report

    golden = Path(fraud_detection.__file__).resolve().parents[2] / "experiments/results/a11-architecture/golden"
    shutil.copytree(golden / "models", tmp_path / "models")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    old = "\n".join(report.executive_summary())
    assert "can be hidden with consistent edits" in old  # artifacts without the realistic search keep the old text
    path = tmp_path / "models" / "counterfactual.json"
    cf = json.loads(path.read_text())
    cf["summary"]["detected frauds/baseline (realistic)"] = dict(cf["summary"]["detected frauds/baseline"],
                                                                 fragile_share=0.019, flip_rate=0.30)
    path.write_text(json.dumps(cf))
    new = "\n".join(report.executive_summary())
    assert "With edits a sender can actually make" in new and "2% of detected frauds" in new
    assert "upper bound" in new and "can be hidden with consistent edits" not in new


def test_rt06_counterfactual_run_publishes_the_realistic_search(trained_workspace, monkeypatch):
    import json
    import sys

    from fraud_detection import config, counterfactual

    monkeypatch.setattr(counterfactual, "COUNTERFACTUAL_PATH", config.ROOT / "reports" / "counterfactual.md")
    (config.ROOT / "reports").mkdir(exist_ok=True)
    monkeypatch.setattr(sys, "argv", ["counterfactual", "--max-rows", "15", "--grid", "8", "--no-hardened"])
    counterfactual.main()
    summary = json.loads((config.MODELS_DIR / "counterfactual.json").read_text())["summary"]
    real, free = summary[counterfactual.REALISTIC_KEY], summary["detected frauds/baseline"]
    assert real["n"] == free["n"]
    assert real["flip_rate"] <= free["flip_rate"] + 1e-9  # fewer actions cannot hide more frauds
    assert "Read this first" in (config.ROOT / "reports" / "counterfactual.md").read_text()
