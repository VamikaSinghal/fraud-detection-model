"""Does the novelty review's reach on the constructed new fraud type depend on how many merchants the frauds share?

Section 6.7 of docs/operational_realism_audit.md builds its new fraud type (colluding-merchant PAYMENTs) with five
merchant accounts shared by about 190 frauds a month. The independent verification of the audit found, on month 3001
alone, that the share of those frauds the deployed rule sends to review falls from 57% to 39% when the merchants are
not shared, while the share of their value that reaches review stays near 86%. This script repeats that check with
the audit's own code on all three novel months (seeds 3001-3003), for pools of 5 merchants (the audit's
construction), 50 merchants, and one merchant per fraud. The same frauds are converted in every variant; only the
destination accounts differ. Nothing is fitted: the deployed bundle scores every month.

For each (month, pool) it writes one row to experiments/results/a06-operations/verification/novel_merchant_pool.csv:
  how many new-type frauds the deployed rule sends to review, and what share of their value;
  how many of them the novelty detector flags, and how many of the *same* frauds it flagged before the conversion;
  the money cost of the month at the reference condition (1% capacity, risk order, the model decides unreviewed
  cases, 90% flat analysts) for the deployed rule, the escalate-only override and the plain threshold.
The five-merchant rows must reproduce static/composition.csv exactly (checked here; the script stops otherwise).

Usage: $PY scripts/sprint/a06-operations/novel_pool.py        # about 3 minutes, under 1 GB
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from static_policies import REFERENCE, _with_collusion  # noqa: E402

from fraud_detection import config  # noqa: E402
from fraud_detection import ops_sim as ops  # noqa: E402

RES = config.ROOT / "experiments" / "results" / "a06-operations"
OUT = RES / "verification"
MONTHS = (3001, 3002, 3003)
POOLS = (ops.MERCHANT_POOL, 50, None)  # None: one merchant per fraud


def pool_rows(bundle: dict, seed: int) -> list[dict]:
    params = ops.PolicyParams.from_bundle(bundle)
    base = ops.fresh_month(seed)
    before = ops.scored_frame(bundle, base, np.random.default_rng(seed))
    legit_payment = ((base["type"] == "PAYMENT") & (base[config.TARGET] == 0)).to_numpy()
    rows = []
    for pool in POOLS:
        df = _with_collusion(base, seed, pool)
        frame = ops.scored_frame(bundle, df, np.random.default_rng(seed))
        y, amt, day = frame["y"].to_numpy(), frame["amount"].to_numpy(), frame["day"].to_numpy()
        nov = (df["archetype"].to_numpy() == "merchant_collusion") & (y == 1)
        act = ops.actions("deployed_fifo", frame, params).action
        review = act == ops.REVIEW
        rec = {"month": seed, "merchants": "one per fraud" if pool is None else str(pool),
               "distinct_merchants": int(df.loc[nov, "nameDest"].nunique()),
               "novel_frauds": int(nov.sum()), "novel_value": float(amt[nov].sum()),
               "novel_sent_to_review": int((nov & review).sum()),
               "novel_review_share": float((nov & review).sum() / nov.sum()),
               "novel_value_share_in_review": float(amt[nov & review].sum() / amt[nov].sum()),
               "novel_ood_flagged_share": float(frame["ood"].to_numpy()[nov].mean()),
               "same_frauds_ood_flagged_before_conversion": float(before["ood"].to_numpy()[nov].mean()),
               "novel_blocked_by_threshold": int((nov & (frame["p_raw"].to_numpy() >= params.raw_threshold)).sum()),
               "novel_median_amount": float(np.median(amt[nov])),
               "legit_payment_median_amount": float(np.median(base["amount"].to_numpy(float)[legit_payment])),
               "review_share_of_traffic": float(review.mean())}
        cap = REFERENCE["capacity"]
        capacity = int(round(cap * len(frame) / frame["day"].nunique()))
        flat = ops.difficulty(frame["p_cal"].to_numpy(), "flat")
        for pol, ovf in (("deployed_risk", "fallback"), ("escalate_risk", "fallback"), ("threshold", "allow")):
            q = ops.simulate_policy(frame, pol, params, ops.Queue(capacity=capacity, overflow=ovf), cap, seed=seed)
            s = ops.summary_grid(q, y, amt, day, {"money": ops.MONEY}, (REFERENCE["accuracy"],), flat)[0]
            a = REFERENCE["accuracy"]
            rev, ex = q["reviewed"], np.isin(q["state"], (ops.AUTO_ALLOW, ops.OVERFLOW_ALLOW))
            rec[f"money_cost_{pol}"] = s["total_cost"]
            rec[f"loss_share_{pol}"] = s["loss_share"]
            rec[f"novel_value_lost_share_{pol}"] = float((amt[nov & ex].sum() + (1 - a) * amt[nov & rev].sum())
                                                         / amt[nov].sum())
            rec[f"novel_executed_share_{pol}"] = float(((nov & ex).sum() + (1 - a) * (nov & rev).sum()) / nov.sum())
        rows.append(rec)
    return rows


def check_against_static(table: pd.DataFrame) -> None:
    """The five-merchant rows are the audit's own novel months: they must equal static/composition.csv."""
    comp = pd.read_csv(RES / "static" / "composition.csv")
    comp = comp[(comp.scenario == "novel") & (comp.rule == "deployed_fifo")].set_index("month")
    five = table[table.merchants == str(ops.MERCHANT_POOL)].set_index("month")
    for month in five.index:
        stored = int(comp.loc[month, "novel_frauds_review"])
        got = int(five.loc[month, "novel_sent_to_review"])
        total = int(comp.loc[month, ["novel_frauds_blocked", "novel_frauds_review", "novel_frauds_allowed"]].sum())
        if (got, int(five.loc[month, "novel_frauds"])) != (stored, total):
            raise SystemExit(f"month {month}: five-merchant row gives {got} of {five.loc[month, 'novel_frauds']} "
                             f"in review, static/composition.csv has {stored} of {total}")


def main():
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    rows = []
    for seed in MONTHS:
        t0 = time.time()
        rows += pool_rows(bundle, seed)
        print(f"month {seed}: {time.time() - t0:.0f}s", flush=True)
    table = pd.DataFrame(rows)
    check_against_static(table)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "novel_merchant_pool.csv", index=False)
    show = ["month", "merchants", "novel_frauds", "novel_sent_to_review", "novel_review_share",
            "novel_value_share_in_review", "novel_ood_flagged_share", "same_frauds_ood_flagged_before_conversion",
            "money_cost_deployed_risk", "money_cost_escalate_risk", "money_cost_threshold"]
    print(table[show].round(3).to_string(index=False))
    summary = (table.groupby("merchants", sort=False)
               .agg(months=("month", "size"), novel_frauds=("novel_frauds", "sum"),
                    novel_sent_to_review=("novel_sent_to_review", "sum"),
                    review_share_min=("novel_review_share", "min"), review_share_max=("novel_review_share", "max"),
                    value_share_min=("novel_value_share_in_review", "min"),
                    value_share_max=("novel_value_share_in_review", "max"),
                    money_cost_deployed_risk=("money_cost_deployed_risk", "mean"),
                    money_cost_escalate_risk=("money_cost_escalate_risk", "mean"),
                    money_cost_threshold=("money_cost_threshold", "mean")).reset_index())
    summary.to_csv(OUT / "novel_merchant_pool_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
