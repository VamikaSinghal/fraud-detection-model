"""Re-check, in memory, the README's "all fabrications caught, no faithful note rejected" after the merge.

The README's safety row quotes the project's own red-team corpus from the committed `reports/safety_evals.md`, which
was written before the sprint's case-note gate changes (`narrate.py`, merged with A10's correction). This reruns the
same evaluation as `fraud-safety-evals` (the first 40 cases the model flags on the test split, five faithful and
seven adversarial note variants each, `safety_evals.red_team_gate`) with the code of this worktree, and prints the
result. It writes nothing: the report and `models/safety_evals.json` are not this branch's to regenerate.

Synthetic PaySim-shaped data only; needs `data/processed/test.parquet` and `models/best.joblib`. Template notes only:
no language model is called.

Usage (from the worktree root): $PY scripts/sprint/a20-portfolio/redteam_recheck.py
"""

import joblib
import pandas as pd

import fraud_detection
from fraud_detection import config, narrate
from fraud_detection.predict import score
from fraud_detection.safety_evals import red_team_gate


def main():
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    flagged = test[score(test, bundle)["is_fraud_pred"] == 1].head(40)
    cases = [c for c in narrate.narrate(flagged, bundle) if c["facts"]["evidence"]]
    gate = red_team_gate(cases)
    print(f"code: {fraud_detection.__file__}")
    print(gate.to_string(index=False))
    rate = {kind: float((g["rejection_rate"] * g["n"]).sum() / g["n"].sum()) for kind, g in gate.groupby("kind")}
    print(f"cases {len(cases)}; adversarial notes rejected {rate['adversarial']:.1%}; "
          f"faithful notes rejected {rate['faithful']:.1%}")


if __name__ == "__main__":
    main()
