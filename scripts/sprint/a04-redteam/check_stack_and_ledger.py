"""Two equivalence checks the report states for the full test split (synthetic PaySim-shaped data, 45,000 rows):

1. `adaptive_attack.Ledger` reproduces the stored account-history columns of every test row;
2. the "deployed" `Stack` built from `models/best.joblib` gives the same decision and raw score as `predict.score`.

The unit tests check both on a 4,000-row toy world only; this script runs them on the published artifacts.
Output: experiments/results/a04-redteam/check_stack_and_ledger.json.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adaptive_attack as aa
from fraud_detection import config
from fraud_detection.features import matrix
from fraud_detection.predict import score

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"


def main():
    t0 = time.time()
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    ledger, _ = aa.ledger_from_splits()

    h = ledger.history(test[aa.RAW], group=None)
    hist_mismatch = {c: int((np.abs(h[c].to_numpy(float) - test[c].to_numpy(float)) > 1e-6).sum()) for c in aa.HISTORY}

    st = aa.stack_from_bundle(best, "deployed")
    s = st.score(matrix(best, test[aa.RAW + aa.HISTORY]))
    ref = score(test.drop(columns=[config.TARGET]), best)
    names = np.array(["legit", "review", "fraud"])[s["level"]]
    decision_mismatch = int((names != ref["decision"].to_numpy()).sum())
    raw_max_abs_diff = float(np.max(np.abs(np.asarray(s["raw"]) - ref["fraud_probability"].to_numpy())))

    out = {"rows": int(len(test)), "history_mismatched_rows_by_column": hist_mismatch,
           "stack_vs_predict_score_decision_mismatches": decision_mismatch,
           "stack_vs_predict_score_raw_max_abs_diff": raw_max_abs_diff,
           "decision_counts": pd.Series(names).value_counts().to_dict(), "seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "check_stack_and_ledger.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
