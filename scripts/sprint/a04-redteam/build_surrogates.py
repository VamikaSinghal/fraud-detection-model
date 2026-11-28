"""Build the attacker's surrogate stacks from attacker-side data only (disjoint synthetic draws, other seeds).

For each seed: generate 300,000 rows with `synth.generate(seed=...)`, process them like the published pipeline,
train the published model class and hyperparameters, tune its threshold and fit its calibrator on the attacker's
own validation split, fit an OOD detector on the attacker's own training rows, and harden a copy with the published
`adversarial.harden`. The review bands are the published ones (the attacker knows them). Nothing here reads the
defender's training, validation or test data.

    PY=.../py; $PY scripts/sprint/a04-redteam/build_surrogates.py --seeds 1001 1002 1003

Writes models/a04_surrogates/seed<S>.joblib (gitignored) and experiments/results/a04-redteam/surrogates.json
(surrogate quality on the attacker's own validation split, and agreement with the defender's stack on the
defender's test transactions, which the attacker could not compute; it is reported only to describe transfer).
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import adaptive_attack as aa
from fraud_detection import config
from fraud_detection.features import matrix

OUT_DIR = config.MODELS_DIR / "a04_surrogates"
RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003])
    p.add_argument("--rows", type=int, default=300_000)
    a = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    hard = joblib.load(config.MODELS_DIR / "hardened.joblib")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    hard_band = tuple(aa.refit_decision({**hard, "ood": best["ood"]}, val)["review_band"])
    summary = {"hardened_refit_band": hard_band, "seeds": {}}
    Xte = matrix(best, test)
    target = aa.stack_from_bundle(best, "target")
    tgt_level = target.score(Xte)["level"]
    for seed in a.seeds:
        t0 = time.time()
        sur = aa.build_surrogate(best, seed, rows=a.rows, harden=True, band=tuple(best["review_band"]))
        # the hardened surrogate gets the band the defender's hardened stack would use after a promotion
        sur["hardened"] = {**sur["hardened"], "review_band": list(hard_band)}
        joblib.dump(sur, OUT_DIR / f"seed{seed}.joblib")
        _, _, sval, _ = aa.attacker_world(seed, a.rows)
        sv = sur["base"]["model"].predict_proba(matrix(sur["base"], sval))[:, 1]
        s_level = aa.stack_from_bundle(sur["base"], "s").score(Xte)["level"]
        summary["seeds"][seed] = {
            "seconds": round(time.time() - t0, 1),
            "attacker_val_pr_auc": float(average_precision_score(sval[config.TARGET], sv)),
            "attacker_threshold": float(sur["base"]["threshold"]),
            "attacker_ood_cutoff": float(sur["base"]["ood"]["cutoff"]),
            "agreement_with_target_decision_on_test_rows": float((s_level == tgt_level).mean()),
            "agreement_on_test_frauds": float((s_level == tgt_level)[test[config.TARGET].to_numpy() == 1].mean()),
        }
        print(seed, summary["seeds"][seed], flush=True)
    (RESULTS / "surrogates.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"wrote {OUT_DIR} and {RESULTS / 'surrogates.json'}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
