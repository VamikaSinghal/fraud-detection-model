"""Regression tests from the correction pass on the test-suite audit (sprint a12-testing, docs/test_suite_audit.md,
section 14).

The independent verification found that the strict pin for TST-05 (a) gave its evidence as "seen in four of four
shuffled runs", while the isolation runs it rests on show the failure in three of the four (within_1, within_2 and
all_1). The first test keeps the pin's stated evidence equal to that result file. The verification also found that
"7 of 24 hand mutants survive" read like a detection rate, although the auditor chose the 24 bugs; the document no
longer gives that count an interval, and the second test keeps the registry record that the audit's script writes
from giving it one. Neither test exercises the package: they guard the audit's own files, the kind of test section 4
of the audit describes.
"""

import ast
import importlib.util
import json
import re
from pathlib import Path

# resolved from this file, not from config.ROOT, which the session fixture moves (TST-05 d)
ROOT = Path(__file__).resolve().parents[1]
ISOLATION = ROOT / "experiments" / "results" / "a12-testing" / "isolation.json"
PIN = "test_runlog_test_does_not_depend_on_running_before_the_release_test"
ORDER_DEPENDENT = "tests.test_trust::test_runlog_records_training"
WORDS = {"no": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def _pin_reason() -> str:
    """The reason string the pin passes to `open_issue`, read from the source without importing the test module."""
    tree = ast.parse(Path(__file__).with_name("test_sprint_testing.py").read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == PIN)
    (mark,) = [d for d in func.decorator_list if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "open_issue"]
    return ast.literal_eval(mark.args[0])


def test_tst05_pin_reason_states_the_shuffled_runs_that_failed():
    runs = json.loads(ISOLATION.read_text())["runs"]
    shuffled = {name for name in runs if name.startswith(("within_", "all_"))}
    failed = {name for name in shuffled if runs[name]["outcomes"].get(ORDER_DEPENDENT) == "failed"}
    assert shuffled and failed, "isolation.json no longer holds the shuffled runs the pin cites"

    reason = _pin_reason()
    stated = re.search(r"seen in (\w+) of (?:the )?(\w+) shuffled runs", reason)
    assert stated, reason
    assert (WORDS[stated[1]], WORDS[stated[2]]) == (len(failed), len(shuffled)), (
        f"the pin says {stated[1]} of {stated[2]}; isolation.json shows {len(failed)} of {len(shuffled)}: "
        f"{sorted(failed)}")
    assert set(re.findall(r"\b(?:within|all)_\d+\b", reason)) == failed, reason


def test_hand_mutant_count_is_recorded_without_a_detection_rate_interval(monkeypatch):
    path = ROOT / "scripts" / "sprint" / "a12-testing" / "record_results.py"
    spec = importlib.util.spec_from_file_location("a12_testing_record_results", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    records = {}
    monkeypatch.setattr(mod.tracking, "record", lambda name, **kw: records.setdefault(name, kw))
    monkeypatch.setattr(mod.tracking, "frame_fingerprint", lambda df: "stub")
    monkeypatch.setattr(mod.synth, "generate", lambda **kw: None)
    mod.main()  # reads the committed result files; the registry is not written (record is stubbed)

    hand = records["mutation_score_existing_suite"]
    assert (hand["metrics"]["mutants"], hand["metrics"]["killed"]) == (24, 17)
    assert not hand.get("ci"), f"a hand-picked count carries an interval: {hand.get('ci')}"
    assert "not a detection rate" in hand["notes"]
    # the held-out sample keeps the interval the document quotes next to it (5 of 8, Wilson 0.31-0.86)
    held_out = records["held_out_mechanical_mutants"]
    assert held_out["metrics"]["killed_by_either"] == 5 and held_out["metrics"]["mutants"] == 8
    assert [round(x, 2) for x in held_out["ci"]["killed_by_either_share"]] == [0.31, 0.86]
