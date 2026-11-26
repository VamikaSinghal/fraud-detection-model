"""The Claude-written case-note path, exercised with a fake client so no API key or network is needed.

What is tested is the contract around the model, not the model: the request that is built, how a refusal or an
unparseable answer is handled, and that a fabricated note is rejected and replaced by the template with the
violations recorded.
"""

import json

import joblib
import pandas as pd
import pytest

from fraud_detection import config, narrate


class _Response:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed_output = parsed
        self.stop_reason = stop_reason


class FakeClient:
    """Mimics `anthropic.Anthropic().messages.parse`; returns whatever narrative it was given."""

    def __init__(self, narrative=None, stop_reason="end_turn"):
        self.calls = []
        self._narrative, self._stop = narrative, stop_reason
        self.messages = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return _Response(self._narrative, self._stop)


@pytest.fixture
def flagged_case(trained_workspace):
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    df = pd.read_csv(trained_workspace[1])
    cases = narrate.narrate(df.head(400), bundle)
    assert cases, "the tiny workspace should flag at least one row"
    return bundle, df, cases[0]


def test_llm_request_carries_only_the_facts(flagged_case):
    bundle, df, case = flagged_case
    facts = case["facts"]
    good = narrate.template_narrative(facts)
    client = FakeClient(good)
    out = narrate.llm_narrative(facts, client, model="test-model")
    assert out == good
    call = client.calls[0]
    assert call["model"] == "test-model" and call["output_format"] is narrate.CaseNarrative
    assert call["system"] == narrate.SYSTEM_PROMPT
    sent = json.loads(call["messages"][0]["content"])
    assert set(sent) == {"transaction", "model_probability", "calibrated_probability", "decision", "evidence"}
    assert not any(k.startswith("name") for k in sent["transaction"])  # identifiers never go to the model


def test_refusal_and_empty_answer_fall_back_to_the_template(flagged_case):
    bundle, df, case = flagged_case
    rows = df.loc[[case["row"]]]
    for client in (FakeClient(None, stop_reason="refusal"), FakeClient(None, stop_reason="end_turn")):
        out = narrate.narrate(rows, bundle, use_llm=True, client=client)
        assert out and out[0]["source"] == "template_fallback"
        assert out[0]["violations"] and "no usable narrative" in out[0]["violations"][0]
        assert out[0]["narrative"] == narrate.template_narrative(out[0]["facts"]).model_dump()


def test_fabricated_llm_note_is_rejected_and_logged(flagged_case):
    bundle, df, case = flagged_case
    rows = df.loc[[case["row"]]]
    facts = case["facts"]
    bad = narrate.CaseNarrative(summary="Customer has 3 prior chargebacks; amount 123,456.78 is typical for them.",
                                key_signals=[facts["evidence"][0]["feature"]],
                                recommended_action=narrate.ACTION_FOR_DECISION[facts["decision"]], confidence="high")
    out = narrate.narrate(rows, bundle, use_llm=True, client=FakeClient(bad))
    rec = out[0]
    assert rec["source"] == "template_fallback" and rec["rejected_llm"] == bad.model_dump()
    kinds = " ".join(rec["violations"])
    assert "not in facts" in kinds and "unsupported context" in kinds
    assert rec["narrative"]["recommended_action"] == narrate.ACTION_FOR_DECISION[facts["decision"]]


def test_faithful_llm_note_is_accepted(flagged_case):
    bundle, df, case = flagged_case
    rows = df.loc[[case["row"]]]
    facts = case["facts"]
    t = facts["transaction"]
    good = narrate.CaseNarrative(
        summary=f"{t['type']} of {t['amount']:,.2f} with calibrated fraud probability "
                f"{facts['calibrated_probability']:.1%}; the strongest signal is {facts['evidence'][0]['feature']}.",
        key_signals=[facts["evidence"][0]["feature"]],
        recommended_action=narrate.ACTION_FOR_DECISION[facts["decision"]], confidence="medium")
    out = narrate.narrate(rows, bundle, use_llm=True, client=FakeClient(good))
    assert out[0]["source"] == "llm" and out[0]["narrative"] == good.model_dump() and not out[0]["violations"]
