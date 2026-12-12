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
    merchant_collusion} moves towards the archetypes that got through (exponential weights on log-weights, eta 4,
    5% uniform exploration). Policies: the deployed rule (risk-ordered queue), the plain threshold, expected loss,
    each retrained on instant true labels (`_oracle`: the best case for the defender) and on the bank's labels past
    the 60-day maturity (`_matured`: the regime that did not run away in d1), plus the deployed rule never
    retrained. (Training on every known bank label is left out on purpose: d1 shows it runs away by itself, which
    would hide what the fraudsters do.)
d3  Mechanism checks for d1 with OOD and review diagnostics per window: a 2 x 2 around `bank_delay30` (undisputed
    declines recorded as fraud or left unlabelled; allowed transactions unlabelled for 60 days or recorded as
    legitimate at once and corrected by the chargeback), and reruns of two d1 configurations (deterministic, so they
    must reproduce d1's numbers) that add the diagnostic columns.

d5  d2 with fraudsters who chase money instead of approvals (`adapt_objective="value"`: the mix moves towards the
    archetypes that took the most money per attempt). A check on d2, whose fraudsters count a small fraud that went
    through as much as a large one.
d4  The sensitivity cube with retraining in the loop: review capacity {0.5%, 1%, unlimited} x analyst accuracy
    {0.75, 0.9, 1.0} x label delay L {0, 30, 60 days}, d1's scenario (the new archetype from day 90). L = 0 is
    instant true labels; for L > 0 the bank's label process with chargebacks after L days and training only on rows
    at least L days old (the regime that did not run away in d1), so L is both the chargeback delay and the age at
    which "no news" counts as legitimate.

d6  A mechanism check for one cell of the cube. With 75% analysts and a 30-day maturity the automatic declines of
    legitimate transactions grow late in the stream, in the regime d1 found safe at 90%. The same cell is run with
    undisputed automatic declines left unlabelled (`confirm_declines=False`). An analyst's own decline keeps the
    analyst's label either way (corrected only by a complaint). So if the growth is the refit learning from its own
    automatic declines, it disappears; if the analysts' wrong verdicts are enough, it stays.

Outputs (experiments/results/a06-operations/dynamic/): <part>_runs.csv (one row per run and 28-day window),
<part>_retrains.csv, d2_mix.csv, <part>_meta.json.
Usage: $PY scripts/sprint/a06-operations/dynamic_labels.py [--parts d1 d2 d3 d4 d5 d6] [--seeds 0 1 2] [--resume]
       [--only CONFIG ...]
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
    # the same audit as a source of labels in the regime that does not run away (added in the third session)
    "bank_delay30_matured_unlimited": (replace(OP, capacity_share=None, train_on="matured"), REALISTIC),
    "bank_delay30_matured_unlimited_audit1": (replace(OP, capacity_share=None, train_on="matured", audit_rate=0.01),
                                              REALISTIC),
}
D3 = {  # mechanism checks for d1, with OOD and review diagnostics per window.
    # A 2 x 2 around d1's `bank_delay30` (chargebacks after 30 days, everything known is used for training), which
    # has both ingredients of the false-decline loop: (a) an undisputed decline is recorded as fraud, and (b) an
    # allowed transaction has no label for 60 days, so the recent training and validation rows are only the reviewed,
    # the declined and the reported. `noconfirm` removes (a): an undisputed decline stays unlabelled. `provisional`
    # removes (b): an allowed transaction is recorded as legitimate at once and corrected when its chargeback arrives.
    "bank_delay30_noconfirm": (OP, replace(REALISTIC, confirm_declines=False)),
    "bank_delay30_provisional": (OP, replace(REALISTIC, maturity=0)),
    "bank_delay30_provisional_noconfirm": (OP, replace(REALISTIC, maturity=0, confirm_declines=False)),
    # reruns of two d1 configurations (deterministic: they must reproduce d1's numbers) with the extra columns
    "bank_delay7_rerun": (OP, replace(REALISTIC, delay=7)),
    "flagged_only_rerun": (OP, ops.LabelProcess(regime="flagged_only")),
}
ORACLE = ops.LabelProcess(regime="oracle")
D2 = {  # name: (operation, label process); the scenario is BASE without the scripted archetype, fraudsters adaptive
    "deployed_risk_oracle": (OP, ORACLE),
    "threshold_oracle": (replace(OP, policy="threshold"), ORACLE),
    "expected_loss_oracle": (replace(OP, policy="expected_loss"), ORACLE),
    "deployed_risk_matured": (replace(OP, train_on="matured"), REALISTIC),
    "threshold_matured": (replace(OP, policy="threshold", train_on="matured"), REALISTIC),
    "expected_loss_matured": (replace(OP, policy="expected_loss", train_on="matured"), REALISTIC),
    "deployed_risk_no_retrain": (replace(OP, retrain_every=None), REALISTIC),
    # the recommended variant (novelty may raise an allow to a review, never unblock) against the same fraudsters
    "escalate_risk_oracle": (replace(OP, policy="escalate_risk"), ORACLE),
    "escalate_risk_matured": (replace(OP, policy="escalate_risk", train_on="matured"), REALISTIC),
}


D4 = {  # capacity x analyst accuracy x label delay (see the module docstring)
    f"cap{'inf' if c is None else c}_acc{a}_L{L}": (
        replace(OP, capacity_share=c, tpr=a, tnr=a, train_on="matured" if L else "known"),
        ORACLE if L == 0 else replace(REALISTIC, delay=L, maturity=L))
    for c in (0.005, 0.01, None) for a in (0.75, 0.9, 1.0) for L in (0, 30, 60)
}
D6 = {  # the cube cell with 75% analysts, 1% capacity and L = 30, with and without booking undisputed declines
    "acc0.75_L30_confirm": D4["cap0.01_acc0.75_L30"],  # the cube cell again (deterministic: must reproduce it)
    "acc0.75_L30_noconfirm": (D4["cap0.01_acc0.75_L30"][0],
                              replace(D4["cap0.01_acc0.75_L30"][1], confirm_declines=False)),
    "acc0.9_L30_noconfirm": (D4["cap0.01_acc0.9_L30"][0],
                             replace(D4["cap0.01_acc0.9_L30"][1], confirm_declines=False)),
}
PARTS = {"d1": D1, "d3": D3, "d4": D4, "d6": D6}
D5 = {k: D2[k] for k in ("deployed_risk_oracle", "threshold_oracle", "deployed_risk_matured", "threshold_matured",
                         "expected_loss_matured", "escalate_risk_matured", "deployed_risk_no_retrain")}
ADAPTIVE = {"d2": (D2, replace(BASE, novel_start=None, adaptive=True)),
            "d5": (D5, replace(BASE, novel_start=None, adaptive=True, adapt_objective="value"))}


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
        rec.update({k: float(parts[k].sum()) for k in ops.COST_PARTS if k != "fraud_loss"})  # the other components
        rec["count_cost"] = 10.0 * rec["frauds_executed"] + rec["false_declines"]
        ood, p_cal = r.ood.to_numpy(bool), r.p_cal.to_numpy(float)
        novel = fraud & (r.archetype.to_numpy() == "merchant_collusion")
        rec.update({"ood_rate": float(ood.mean()) if len(r) else 0.0, "novel_ood": int((novel & ood).sum()),
                    "novel_reviewed": int((novel & reviewed).sum()),
                    "novel_mean_p_cal": float(p_cal[novel].mean()) if novel.any() else float("nan"),
                    "legit_mean_p_cal": float(p_cal[~fraud].mean()) if (~fraud).any() else float("nan"),
                    "legit_auto_declined": int((~fraud & np.isin(state, (ops.AUTO_BLOCK, ops.OVERFLOW_BLOCK))).sum())})
        out.append(rec)
    return out


def _previous(path: Path) -> list[dict]:
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def run_part(part: str, seeds, out: Path, resume: bool = False, only=None) -> None:
    """Run every configuration of a part for every seed. With `resume`, the rows already in the part's files are
    kept and their (configuration, seed) pairs skipped: runs are deterministic given the configuration and the
    seed, so a run finished before an interruption is the run that would be repeated (part d3 checks this)."""
    runs, retrains, mixes = [], [], []
    if resume:
        runs, retrains = _previous(out / f"{part}_runs.csv"), _previous(out / f"{part}_retrains.csv")
        mixes = _previous(out / f"{part}_mix.csv")
    done = {(r["config"], r["seed"]) for r in runs}
    if part in PARTS:
        configs = {k: (v[0], v[1], BASE) for k, v in PARTS[part].items()}
    else:
        configs = {k: (v[0], v[1], ADAPTIVE[part][1]) for k, v in ADAPTIVE[part][0].items()}
    if only:
        configs = {k: v for k, v in configs.items() if k in only}
    for seed in seeds:
        for name, (op, lp, sc) in configs.items():
            if (name, seed) in done:
                print(f"{part} seed {seed} {name}: already in {part}_runs.csv, skipped", flush=True)
                continue
            t0 = time.time()
            sc = replace(sc, seed=seed)
            res = ops.run_dynamic(sc, op, lp)
            meta = {"part": part, "config": name, "seed": seed, "policy": op.policy, "capacity": op.capacity_share,
                    "regime": lp.regime, "delay": lp.delay, "train_on": op.train_on,
                    "retrain_every": op.retrain_every, "runtime_s": round(time.time() - t0, 1),
                    "accuracy": op.tpr, "maturity": lp.maturity}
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
    p.add_argument("--parts", nargs="*", default=["d1", "d2"], choices=["d1", "d2", "d3", "d4", "d5", "d6"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--resume", action="store_true", help="keep finished (configuration, seed) runs and skip them")
    p.add_argument("--only", nargs="*", default=None, help="run only these configurations of the part")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for part in a.parts:
        run_part(part, a.seeds, out, a.resume, a.only)
        seeds = sorted(set(pd.read_csv(out / f"{part}_runs.csv").seed.tolist()))
        scenario = ADAPTIVE[part][1] if part in ADAPTIVE else BASE
        (out / f"{part}_meta.json").write_text(json.dumps({"scenario": asdict(scenario), "operation": asdict(OP),
                                                           "labels": asdict(REALISTIC), "window_days": WINDOW,
                                                           "seeds": seeds, "part": part}, indent=2, default=str))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
