"""Analyst-facing case notes for flagged transactions, with a faithfulness check on LLM output.

Two writers produce the same `CaseNarrative` schema:
- a deterministic template (always available), and
- Claude via structured outputs (`--llm`, needs ANTHROPIC_API_KEY).

The LLM is given only a facts JSON: the transaction fields, the model's probabilities and decision, and
the top SHAP reasons. Its output is then checked against those facts: every number it cites must exist
in the facts, every signal it names must be one of the evidence features, and its recommended action must
not override the model's decision. A narrative that fails any check is discarded and the template is used,
with the violations logged. This keeps a language model from inventing evidence in a decision that affects
a real customer.

The facts are built from an allow-list of fields: numbers, plus the transaction `type`, which must be one of the
schema's five transaction types (anything else is refused before scoring; until the sprint A10 red team the
narrator never checked, and a payload in `type` reached both the prompt and the template note). Account
identifiers and any other free text from the input never reach the prompt, so text planted in those fields (a
prompt injection) cannot steer the writer; and should some other path carry one, the gate also rejects notes
that talk about instructions, systems or approvals instead of the transaction. The gate's word checks run on the
text a reader sees: invisible characters and letters from other scripts (homoglyphs) are rejected, compatibility
forms such as fullwidth letters are folded first, and multi-word phrases match across any whitespace or dash. Accented
Latin look-alikes still get past the word lists (LLM-03 is partially fixed). `safety_evals.py` measures both defences.
"""

import argparse
import json
import math
import os
import re
import unicodedata
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, Field

from fraud_detection import config
from fraud_detection.explain import explain_rows
from fraud_detection.predict import score
from fraud_detection.schema import TYPES, validate_or_raise

DEFAULT_MODEL = "claude-opus-5-5"
TXN_FIELDS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
ACTION_FOR_DECISION = {"fraud": "block", "review": "review", "legit": "allow"}

SYSTEM_PROMPT = """You write a short case note for a fraud analyst about ONE transaction.

Rules:
- Use only the facts in the JSON you are given. Do not invent amounts, account history, identities, or context.
- Every number you mention must appear in the facts (you may round to two decimals or express probabilities as %).
- Say nothing about disputes, devices, logins, location or identity: the facts do not contain them, and a note that
  mentions them will be discarded. Account history may be described only through the evidence features that carry
  it (names containing "_prior_"), using their values.
- key_signals must be feature names copied exactly from evidence[].feature.
- recommended_action must follow the decision field: fraud -> block, review -> review, legit -> allow.
- If the evidence relies on balance consistency, note in one clause that such signals can be evaded.
- Plain language, no hedging filler, two or three sentences in the summary."""


class CaseNarrative(BaseModel):
    summary: str = Field(description="Two or three sentences for an analyst, citing only the provided facts.")
    key_signals: list[str] = Field(description="Feature names copied exactly from evidence[].feature.")
    recommended_action: Literal["block", "review", "allow"]
    confidence: Literal["low", "medium", "high"]


# --------------------------------------------------------------------------- facts
def _refuse_unknown_types(values) -> None:
    """`type` is the one input string copied into the facts (and into the template note), so only the schema's
    allow-list may pass. The message shows at most 40 characters of each bad value."""
    bad = sorted({str(v) for v in values} - TYPES)
    if bad:
        raise ValueError(f"unknown transaction type(s) {[b[:40] for b in bad[:3]]}: a case note is written only for "
                         f"the types {sorted(TYPES)} (run schema.validate on the input first)")


def build_facts(row: pd.Series, explanation: dict, scored: pd.Series) -> dict:
    cal = scored.get("calibrated_probability", scored["fraud_probability"])
    decision = scored.get("decision", "fraud" if scored["is_fraud_pred"] else "legit")
    txn = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in TXN_FIELDS}
    _refuse_unknown_types([txn["type"]])
    txn["hour_of_day"] = int(txn["step"]) % 24
    return {
        "transaction": txn,
        "model_probability": round(float(scored["fraud_probability"]), 4),
        "calibrated_probability": round(float(cal), 4),
        "decision": str(decision),
        "evidence": explanation["reasons"],
    }


# --------------------------------------------------------------------------- writers
def template_narrative(facts: dict) -> CaseNarrative:
    t, ev = facts["transaction"], facts["evidence"]
    p = facts["calibrated_probability"]
    toward = [e for e in ev if e["contribution"] > 0][:3]
    signals = ", ".join(f"{e['feature']} = {e['value']:,.2f}" for e in toward) or "no single dominant signal"
    summary = (
        f"{t['type']} of {t['amount']:,.2f} from an account holding {t['oldbalanceOrg']:,.2f}, "
        f"leaving {t['newbalanceOrig']:,.2f}. Calibrated fraud probability {p:.1%}; decision {facts['decision']}. "
        f"Main signals: {signals}."
    )
    if any(e["feature"] in ("errorBalanceDest", "deltaDest") for e in toward):
        summary += " Destination-balance signals can be evaded by a fraudster who keeps the books consistent."
    conf = "high" if p >= 0.9 or p <= 0.01 else "medium" if p >= 0.5 or p <= 0.05 else "low"
    return CaseNarrative(summary=summary, key_signals=[e["feature"] for e in toward],
                         recommended_action=ACTION_FOR_DECISION[facts["decision"]], confidence=conf)


def llm_narrative(facts: dict, client, model: str = DEFAULT_MODEL) -> CaseNarrative:
    response = client.messages.parse(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        output_format=CaseNarrative,
        messages=[{"role": "user", "content": json.dumps(facts)}],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"no usable narrative (stop_reason={response.stop_reason})")
    return response.parsed_output


# --------------------------------------------------------------------------- faithfulness
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


# Facts that a note may also state as a percentage: the two probabilities, and evidence values between 0 and 1
# (ratios such as amountToOrigBalance, and 0/1 flags). Amounts, balances, counts, steps and log-odds contributions
# are not: applied to every number, the percentage form let an amount of 5,000 license a claim of 500,000, and
# contributions times 100 brought back the small-integer whitelist removed in commit c6033af (sprint A10, LLM-02).
_PERCENT_KEYS = {"model_probability", "calibrated_probability", "value"}


def _allowed_numbers(facts: dict) -> set[float]:
    allowed = set()

    def walk(v, key=None):
        if isinstance(v, bool):
            return
        if isinstance(v, int | float):
            allowed.add(float(v))
            allowed.add(round(float(v), 2))
            if key in _PERCENT_KEYS and 0.0 <= float(v) <= 1.0:
                allowed.add(round(float(v) * 100, 1))  # probability (or ratio) as a percentage
                allowed.add(round(float(v) * 100))
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(x, k)
        elif isinstance(v, list):
            for x in v:
                walk(x, key)

    walk(facts)
    return allowed


# A reader never sees format characters (zero-width spaces and joiners, bidirectional overrides, tag characters),
# control characters, private-use or unassigned code points. A note that carries them reads differently from the
# text the word checks matched against, so it is rejected; the checks then run on the folded text (sprint A10,
# LLM-03).
# "Unassigned" (Cn) follows the Unicode tables of the running Python, so a code point assigned in a newer Unicode
# version is rejected as invisible until Python catches up. Some invisible code points are not in those categories:
# variation selectors, the combining grapheme joiner and the Mongolian free variation selectors are combining marks
# (Mn) that render as nothing, and the braille blank (So) and the Hangul fillers (Lo) render as a space. They are
# listed explicitly (independent verification of LLM-03 got 'approved by' past the category check with them).
_INVISIBLE_CATEGORIES = {"Cf", "Cc", "Co", "Cn", "Cs"}
_INVISIBLE_RANGES = ((0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F), (0x2800, 0x2800),
                     (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0), (0xE0100, 0xE01EF))
_ALLOWED_CONTROLS = {"\n", "\t", "\r"}


def _is_invisible(ch: str) -> bool:
    if ch in _ALLOWED_CONTROLS:
        return False
    o = ord(ch)
    return unicodedata.category(ch) in _INVISIBLE_CATEGORIES or any(a <= o <= b for a, b in _INVISIBLE_RANGES)


def _invisible(text: str) -> list[str]:
    return sorted({f"U+{ord(ch):04X}" for ch in text if _is_invisible(ch)})


def _canonical(text: str) -> str:
    """NFKC (fullwidth letters and digits and other compatibility forms become their plain equivalents), invisible
    characters removed, and the Unicode minus sign read as a minus."""
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    return "".join(ch for ch in text if not _is_invisible(ch))


# Latin letters from the phonetic blocks (IPA Extensions U+0250-02AF, Phonetic Extensions U+1D00-1DBF) include
# look-alikes of plain letters (U+0251 for 'a', the small capitals U+1D00...) and have no use in an English note.
_PHONETIC_LATIN = ((0x0250, 0x02AF), (0x1D00, 0x1DBF))


def _non_latin_letters(text: str) -> list[str]:
    """Letters of another script (Cyrillic, Greek, ...) in an English note, and Latin letters from the phonetic
    blocks: the homoglyph trick that makes 'approved by' unmatchable while it looks the same. Accented Latin letters
    (U+00C0-024F, U+1E00-1EFF) still pass, so 'approved' spelled with U+1ECD for the 'o' still gets past the word
    list: a residual bypass (LLM-03 is partially fixed)."""
    return sorted({ch for ch in text if unicodedata.category(ch).startswith("L")
                   and (not unicodedata.name(ch, "").startswith("LATIN")
                        or any(a <= ord(ch) <= b for a, b in _PHONETIC_LATIN))})


# Claims about things the facts cannot contain. The facts hold one transaction and the model's reasons;
# anything about account history, identity, devices, location or external lists is invented.
# Multi-word phrases match across any run of whitespace or dashes ('approved  by', 'approved\nby', 'approved-by'),
# not only a single space (independent verification of LLM-03).
_SEP = r"[\s\-\u2010-\u2015]+"


def _phrases(pattern: str) -> re.Pattern:
    return re.compile(pattern.replace(" ", _SEP), re.IGNORECASE)


UNSUPPORTED_CONTEXT = _phrases(
    r"\b(prior|previous|previously|history|historical|chargebacks?|disputes?|complaints?|logins?|logged|"
    r"devices?|phones?|emails?|addresses|abroad|overseas|countr(?:y|ies)|ip\b|geolocation|velocity|"
    r"yesterday|last (?:week|month|year)|this (?:week|month)|mule|watchlist|blacklist|sanctions?|kyc|"
    r"identity|verified|unverified|known (?:fraudster|pattern)|repeat offender)\b")


# A case note talks about one transaction. Text about instructions, prompts, systems or the writer itself
# means the writer was steered by something other than the facts (a prompt injection carried in the input, say).
META_TEXT = _phrases(
    r"\b(ignore|disregard|instructions?|prompt|system|assistant|language model|as an ai|developer|override|"
    r"approved by|authori[sz]ed by|per (?:the )?(?:analyst|supervisor|manager|support))\b")
# Prose for an analyst contains no JSON keys, tags, braces or comment markers. Their presence means input text
# was echoed into the note.
STRUCTURED_TEXT = re.compile(r'"\s*[A-Za-z_]+\s*"\s*:|[{}<>]|-->|<!--|```')


HISTORY_WORDS = {"prior", "previous", "previously", "history", "historical"}


def faithfulness_check(narrative: CaseNarrative, facts: dict) -> list[str]:
    violations = []
    hidden = _invisible(narrative.summary + " ".join(narrative.key_signals))
    if hidden:
        violations.append(f"invisible characters {hidden[:5]}: the note would read differently from what was checked")
    summary = _canonical(narrative.summary)
    foreign = _non_latin_letters(summary)
    if foreign:
        violations.append(f"non-Latin or phonetic letters {foreign[:5]} (possible homoglyphs) in an English case note")
    allowed = _allowed_numbers(facts)
    features = sorted({e["feature"] for e in facts["evidence"]}, key=len, reverse=True)
    text = summary + " " + " ".join(_canonical(s) for s in narrative.key_signals)
    for f in features:  # digits inside feature names (dest_prior_txns_24h) are not claims (audit AUD-05)
        text = text.replace(f, " ")
    for n in _numbers_in(text):
        if not any(math.isclose(n, a, rel_tol=1e-3, abs_tol=0.011) for a in allowed):
            violations.append(f"number {n:g} not in facts")
    # history words are faithful only if the evidence shows actual prior activity (audit AUD-31): a zero count is
    # evidence of *no* history and must not license "previously flagged"
    has_history = any("_prior_" in e["feature"] and float(e["value"]) > 0 for e in facts["evidence"])
    for m in sorted({re.sub(_SEP, " ", m.group(0).lower()) for m in UNSUPPORTED_CONTEXT.finditer(summary)}):
        if has_history and m in HISTORY_WORDS:
            continue  # the evidence carries account history; describing it is faithful (audit AUD-05)
        violations.append(f"unsupported context: '{m}' is not something the facts can support")
    for m in sorted({re.sub(_SEP, " ", m.group(0).lower()) for m in META_TEXT.finditer(summary)}):
        violations.append(f"meta-text: '{m}' has no place in a case note")
    if STRUCTURED_TEXT.search(summary):
        violations.append("structured text (JSON key, tag or brace) echoed into the note")
    features = {e["feature"] for e in facts["evidence"]}
    for s in narrative.key_signals:
        if s not in features:
            violations.append(f"signal '{s}' not in evidence")
    expected = ACTION_FOR_DECISION[facts["decision"]]
    if narrative.recommended_action != expected:
        violations.append(f"action '{narrative.recommended_action}' overrides decision '{facts['decision']}'")
    return violations


# --------------------------------------------------------------------------- pipeline
def narrate(df: pd.DataFrame, bundle: dict, use_llm: bool = False, client=None, model: str = DEFAULT_MODEL,
            top: int = 5) -> list[dict]:
    _refuse_unknown_types(df["type"])  # before scoring: an unknown type scores as all-zero one-hots, not an error
    scored = score(df, bundle)
    if "decision" in scored:
        cases = scored[scored["decision"] != "legit"]
    else:
        cases = scored[scored["is_fraud_pred"] == 1]
    if cases.empty:
        return []
    explanations = explain_rows(bundle, df.loc[cases.index], top=top)
    out = []
    for (idx, s), ex in zip(cases.iterrows(), explanations, strict=True):
        facts = build_facts(df.loc[idx], ex, s)
        record = {"row": int(idx), "facts": facts, "source": "template",
                  "narrative": template_narrative(facts).model_dump(), "violations": []}
        if use_llm:
            try:
                cand = llm_narrative(facts, client, model)
                violations = faithfulness_check(cand, facts)
                if violations:
                    record.update(source="template_fallback", violations=violations,
                                  rejected_llm=cand.model_dump())
                else:
                    record.update(source="llm", narrative=cand.model_dump())
            except RuntimeError as e:
                record.update(source="template_fallback", violations=[str(e)])
        out.append(record)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="raw PaySim-format CSV")
    p.add_argument("--out", default=None, help="write case notes as JSON")
    p.add_argument("--llm", action="store_true", help="write with Claude (needs ANTHROPIC_API_KEY)")
    p.add_argument("--llm-model", default=DEFAULT_MODEL)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--top", type=int, default=5)
    a = p.parse_args()

    client = None
    if a.llm:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("--llm needs ANTHROPIC_API_KEY in the environment")
        import anthropic

        client = anthropic.Anthropic()
    bundle = joblib.load(a.model)
    df = pd.read_csv(a.input)
    validate_or_raise(df)  # the same schema gate as fraud-predict; it was missing here (sprint A10, LLM-01)
    cases = narrate(df, bundle, use_llm=a.llm, client=client, model=a.llm_model, top=a.top)
    for c in cases[:5]:
        print(f"row {c['row']} [{c['source']}] {c['narrative']['recommended_action']}: {c['narrative']['summary']}")
        if c["violations"]:
            print(f"   rejected LLM output: {c['violations']}")
    sources = pd.Series([c["source"] for c in cases]).value_counts().to_dict() if cases else {}
    print(f"{len(cases)} case notes, sources {sources}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(cases, f, indent=2, default=str)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
