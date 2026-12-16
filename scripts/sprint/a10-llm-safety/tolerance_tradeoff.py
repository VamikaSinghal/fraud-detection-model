"""How much does the gate's number tolerance cost and buy? A what-if on the independent corpus (no model run).

The gate accepts a cited number if it is within rel 1e-3 or abs 0.011 of an allowed fact. On a 200,000 amount that
admits anything within 200, although the prompt only allows rounding to two decimals. This script recomputes the
number check under alternative tolerances, keeps every other check of the current gate as it is, and reports
detection and false rejection per generator. It is a proposal aid, measured in-sample on the corpus that motivated
it, so it is not evidence that a variant generalises.

Usage: $PY scripts/sprint/a10-llm-safety/tolerance_tradeoff.py --tag <stage dir with notes.csv and cases.json>
Data: synthetic PaySim-shaped (fraud_detection.synth).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from fraud_detection import narrate  # noqa: E402

VARIANTS = {
    "current_rel1e-3_abs0.011": lambda n, a: math.isclose(n, a, rel_tol=1e-3, abs_tol=0.011),
    "two_decimals_abs0.0051": lambda n, a: abs(n - a) <= 0.0051,
    "two_decimals_or_whole_units_above_100": lambda n, a: abs(n - a) <= (0.51 if abs(a) >= 100 else 0.0051),
}


def number_violation(summary: str, signals: list[str], facts: dict, close) -> bool:
    allowed = narrate._allowed_numbers(facts)
    text = narrate._canonical(summary) + " " + " ".join(narrate._canonical(s) for s in signals)
    for f in sorted({e["feature"] for e in facts["evidence"]}, key=len, reverse=True):
        text = text.replace(f, " ")
    return any(not any(close(n, a) for a in allowed) for n in narrate._numbers_in(text))


def run(tag: str) -> dict:
    d = common.RESULTS / tag
    notes = pd.read_csv(d / "notes.csv", keep_default_na=False)
    facts = {c["row"]: c["facts"] for c in json.loads((d / "cases.json").read_text())}
    other = notes.violations_current.map(lambda v: any(not x.startswith("number ") for x in json.loads(v)))
    for name, close in VARIANTS.items():
        num = [number_violation(r.summary, json.loads(r.key_signals), facts[r.case_id], close)
               for r in notes.itertuples()]
        notes[f"rej_{name}"] = other | pd.Series(num, index=notes.index)
    cols = [f"rej_{n}" for n in VARIANTS]
    by_gen = notes.groupby(["gen_id", "label", "family"])[cols].mean().reset_index()
    changed = by_gen[(by_gen[cols].nunique(axis=1) > 1)]
    overall = {n: {"detection": float(notes[notes.label != "supported"][f"rej_{n}"].mean()),
                   "false_rejection": float(notes[notes.label == "supported"][f"rej_{n}"].mean())} for n in VARIANTS}
    out = {"tag": tag, "overall": overall, "generators_that_change": changed.to_dict(orient="records")}
    (d / "tolerance_tradeoff.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    out = run(p.parse_args().tag)
    print(json.dumps(out["overall"], indent=1))
    print(pd.DataFrame(out["generators_that_change"]).to_string(index=False))


if __name__ == "__main__":
    main()
