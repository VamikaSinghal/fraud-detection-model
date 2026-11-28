"""Dynamic operational study: retraining on delayed, selective labels while fraud changes.

A long synthetic stream (31-day months from `synth.generate`, new seeds) is run through the project's pipeline
(HGB with the tuned parameters, isotonic calibration, the cost threshold, a review band within a 0.5% budget and the
OOD detector, all refitted on the labels available), with a review queue, 90% analysts and periodic retraining.
Absolute-time features (step, dayOfMonth) are dropped because they are meaningless beyond one month (AUD-07).

d1  A new archetype from day 90: half the frauds become colluding-merchant PAYMENTs, a pattern the generator never
    labels as fraud. Label processes compared: instant truth (oracle); the bank's labels (analyst verdicts,
    chargebacks after 7/30/60 days for 90% of executed frauds, complaints from 30% of declined customers, "no news"
    becomes legitimate after 60 days, an undisputed decline becomes fraud after 7) trained on everything known
    ("known") or only on rows past the 60-day maturity ("matured"); and the two assumptions `feedback.py` makes
    (flagged_only, implicit_negative). Plus a model that is never retrained. Capacity 1% of daily volume (the
    deployed rule's own review load is about 1.25%), and unlimited for three of the regimes, once with a 1% random
    audit of would-be-allowed rows on top.
d2  Adaptive fraudsters: from the warm-up on, each period the fraud mix over {base, partial_drain, small_amounts,
    merchant_collusion} moves towards the archetypes that got through (multiplicative weights, eta 4, 5% uniform
    exploration). Policies: the deployed rule (risk-ordered queue), the plain threshold, expected loss.

Outputs (experiments/results/a06-operations/dynamic/): runs.csv (one row per run and 28-day window), retrains.csv,
mix.csv (d2). Usage: $PY scripts/sprint/a06-operations/dynamic_labels.py [--parts d1 d2] [--seeds 0 1 2]
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection import ops_sim as ops

OUT = config.ROOT / "experiments" / "results" / "a06-operations" / "dynamic"
WINDOW = 28
BASE = ops.Scenario(days=240, warmup=60, rows_per_day=2000, fraud_rate=0.0013, novel_start=90, novel_share=0.5)
OP = ops.Operation(policy="deployed_risk", capacity_share=0.01, tpr=0.9, tnr=0.9, overflow="fallback",
                   retrain_every=14)
REALISTIC = ops.LabelProcess(regime="realistic", delay=30, maturity=60)

D1 = {  # name: (operation, label process)
    "no_retrain": (replace(OP, retrain_every=None), REALISTIC),
    "oracle": (OP, ops.LabelProcess(regime="oracle")),
    "bank_delay7": (OP, replace(REALISTIC, delay=7)),
    "bank_delay30": (OP, REALISTIC),
    "bank_delay60": (OP, replace(REALISTIC, delay=60)),
    "bank_delay30_matured": (replace(OP, train_on="matured"), REALISTIC),
    "flagged_only": (OP, ops.LabelProcess(regime="flagged_only")),
    "implicit_negative": (OP, ops.LabelProcess(regime="implicit_negative")),
    "oracle_unlimited": (replace(OP, capacity_share=None), ops.LabelProcess(regime="oracle")),
    "bank_delay30_unlimited": (replace(OP, capacity_share=None), REALISTIC),
    "flagged_only_unlimited": (replace(OP, capacity_share=None), ops.LabelProcess(regime="flagged_only")),
    "bank_delay30_unlimited_audit1": (replace(OP, capacity_share=None, audit_rate=0.01), REALISTIC),
}
D2 = {
    "deployed_risk": replace(OP, policy="deployed_risk"),
    "threshold": replace(OP, policy="threshold"),
    "expected_loss": replace(OP, policy="expected_loss"),
}


def windows(rows: pd.DataFrame, start: int, end: int, width: int = WINDOW) -> list[dict]:
    """Per-window outcomes from the sampled states (analyst draws are common to every run of a seed)."""
    out = []
    for w in range(start, end, width):
        r = rows[(rows.day >= w) & (rows.day < min(w + width, end))]
        fraud = r.y.to_numpy() == 1
        state = r.state.to_numpy()
        executed, declined = np.isin(state, ops.EXECUTED), np.isin(state, ops.DECLINED)
        reviewed = np.isin(state, (ops.REVIEW_RELEASE, ops.REVIEW_BLOCK))
        amt = r.amount.to_numpy()
        rec = {"window_start": w, "n": len(r), "frauds": int(fraud.sum()), "reviews": int(reviewed.sum()),
               "false_declines": int((~fraud & declined).sum()), "frauds_executed": int((fraud & executed).sum()),
               "fraud_value": float(amt[fraud].sum()), "fraud_loss": float(amt[fraud & executed].sum())}
        for arch in ops.ARCHETYPES:
            m = fraud & (r.archetype.to_numpy() == arch)
            rec[f"{arch}_frauds"] = int(m.sum())
            rec[f"{arch}_stopped"] = int((m & declined).sum())
            rec[f"{arch}_value"] = float(amt[m].sum())
            rec[f"{arch}_loss"] = float(amt[m & executed].sum())
        parts = ops.realised_costs(state, r.y.to_numpy(), amt, r.decided_day.to_numpy() - r.day.to_numpy(), ops.MONEY)
        rec["money_cost"] = float(sum(parts[k].sum() for k in ops.COST_PARTS))
        rec["count_cost"] = 10.0 * rec["frauds_executed"] + rec["false_declines"]
        out.append(rec)
    return out


def run_part(part: str, seeds, out: Path) -> None:
    runs, retrains, mixes = [], [], []
    configs = ({k: (v[0], v[1], BASE) for k, v in D1.items()} if part == "d1" else
               {k: (v, REALISTIC, replace(BASE, novel_start=None, adaptive=True)) for k, v in D2.items()})
    for seed in seeds:
        for name, (op, lp, sc) in configs.items():
            t0 = time.time()
            sc = replace(sc, seed=seed)
            res = ops.run_dynamic(sc, op, lp)
            meta = {"part": part, "config": name, "seed": seed, "policy": op.policy, "capacity": op.capacity_share,
                    "regime": lp.regime, "delay": lp.delay, "train_on": op.train_on,
                    "retrain_every": op.retrain_every, "runtime_s": round(time.time() - t0, 1)}
            runs += [{**meta, **w} for w in windows(res.rows, sc.warmup, sc.days)]
            retrains += [{**meta, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}}
                         for r in res.retrains]
            mixes += [{**meta, **m} for m in res.mix]
            print(f"{part} seed {seed} {name}: {meta['runtime_s']}s", flush=True)
            # write as we go: a long run that is interrupted keeps what it finished
            pd.DataFrame(runs).to_csv(out / f"{part}_runs.csv", index=False)
            pd.DataFrame(retrains).to_csv(out / f"{part}_retrains.csv", index=False)
            if mixes:
                pd.DataFrame(mixes).to_csv(out / f"{part}_mix.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", nargs="*", default=["d1", "d2"], choices=["d1", "d2"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (out / "meta.json").write_text(json.dumps({"scenario": asdict(BASE), "operation": asdict(OP),
                                               "labels": asdict(REALISTIC), "window_days": WINDOW,
                                               "seeds": a.seeds, "parts": a.parts}, indent=2, default=str))
    for part in a.parts:
        run_part(part, a.seeds, out)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
