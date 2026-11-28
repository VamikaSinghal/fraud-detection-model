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
