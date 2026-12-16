"""Static operational study: the deployed model (models/best.joblib) on fresh synthetic months, under every policy,
review capacity, overflow rule, analyst accuracy and cost model.

Fresh months are new draws from `synth.generate` (300,000 rows, 31 days, seeds the model never saw), scored once.
Three scenarios:
  base   seeds 1001-1005, 0.13% fraud, the generator's own patterns
  surge  seeds 2001-2003, the fraud rate tripled (0.39%): a fraud wave against the same staffing
  novel  seeds 3001-3003, half the frauds are a colluding-merchant PAYMENT (an archetype the model never saw)
Nothing here is fitted: the operating points are the deployed ones (chosen on validation by the pipeline); the
expected-loss policy uses a stated cost model and believes analysts are 90% accurate whatever they really are.

Outputs (experiments/results/a06-operations/static/):
  composition.csv   per month and rule: frauds and fraud value auto-blocked / reviewed / auto-allowed, OOD share
  grid.csv.gz       one row per (scenario, month, policy, capacity, overflow_rule, analyst model, accuracy, cost
                    model): metrics; `overflow` is the number of held cases nobody reviewed in time
  daily.csv.gz      daily expected cost per (month, policy) at the reference condition, for paired bootstraps

Usage: $PY scripts/sprint/a06-operations/static_policies.py [--months 5] [--quick]
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection import ops_sim as ops

OUT = config.ROOT / "experiments" / "results" / "a06-operations" / "static"
CAPACITIES = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, None)
ACCURACIES = (0.6, 0.75, 0.85, 0.9, 0.95, 1.0)
COST_MODELS = {
    "count": ops.COUNT,
    "count_review025": replace(ops.COUNT, review=0.25),
    "money": ops.MONEY,
    "money_cap10k": replace(ops.MONEY, loss_cap=10_000.0),
    "money_decline4x": replace(ops.MONEY, decline_fixed=80.0, decline_frac=0.08),
    "money_review50": replace(ops.MONEY, review=50.0),
}
HELD = ("deployed_fifo", "deployed_risk", "deployed_value", "band_only", "escalate_risk",
        "random_audit")  # policies that hold cases: the overflow rule matters
RANKED = ("topk", "review_random")  # unselected rows take their fallback; the overflow rule is irrelevant
FIXED = ("allow_all", "threshold", "threshold_cal")  # no queue
KEEP = ("n", "frauds", "fraud_exposure", "frauds_executed_expected", "false_declines_expected", "reviews",
        "reviews_per_day", "legit_reviews", "frauds_reviewed", "overflow", "frauds_overflowed",
        "fraud_value_overflowed", "fraud_loss", "decline_cost", "review_cost", "friction_cost", "total_cost",
        "loss_share", "auto_block", "auto_allow")
REFERENCE = {"capacity": 0.01, "overflow": "allow", "accuracy": 0.9}
LATENCY_COSTS = replace(ops.MONEY, wait=5.0)
ANALYST_MODELS = ("flat", "clear_cases")


def months(scenario: str, k: int):
    seeds = {"base": range(1001, 1001 + k), "surge": range(2001, 2001 + min(k, 3)),
             "novel": range(3001, 3001 + min(k, 3))}[scenario]
    for s in seeds:
        if scenario == "surge":
            df = ops.fresh_month(s, fraud_rate=0.0039)
        else:
            df = ops.fresh_month(s)
        if scenario == "novel":
            df = _with_collusion(df, s)
        yield s, df


def _with_collusion(df: pd.DataFrame, seed: int, n_merchants: int | None = ops.MERCHANT_POOL) -> pd.DataFrame:
    """Half the frauds become colluding-merchant PAYMENTs; account history is recomputed on the changed stream.
    The same frauds are picked whatever the size of the merchant pool (novel_pool.py varies it)."""
    from fraud_detection.sequence import add_account_history, history_columns

    rng = np.random.default_rng(seed)
    raw = df.drop(columns=history_columns("dest") + history_columns("orig"))
    fr = raw.index[(raw[config.TARGET] == 1).to_numpy() & (rng.random(len(raw)) < 0.5)]
    raw.loc[fr, raw.columns] = ops.merchant_collusion(raw.loc[fr], rng, n_merchants)
    out = add_account_history(raw)
    out["archetype"] = "base"
    out.loc[fr, "archetype"] = "merchant_collusion"
    return out


def composition(frame: pd.DataFrame, params: ops.PolicyParams, scenario: str, seed: int) -> list[dict]:
    rows = []
    y, amt = frame["y"].to_numpy(), frame["amount"].to_numpy()
    for rule in ("deployed_fifo", "escalate_risk", "band_only", "threshold"):
        act = ops.actions(rule, frame, params).action
        f = y == 1
        rec = {"scenario": scenario, "month": seed, "rule": rule, "rows": len(frame), "frauds": int(f.sum()),
               "fraud_value": float(amt[f].sum()), "review_share": float((act == ops.REVIEW).mean()),
               "reviews_per_day": float((act == ops.REVIEW).sum() / frame["day"].nunique())}
        for name, code in (("blocked", ops.BLOCK), ("review", ops.REVIEW), ("allowed", ops.ALLOW)):
            m = f & (act == code)
            rec[f"frauds_{name}"] = int(m.sum())
            rec[f"value_share_{name}"] = float(amt[m].sum() / amt[f].sum())
            rec[f"legit_{name}"] = int((~f & (act == code)).sum())
        if rule == "deployed_fifo":
            ood = frame["ood"].to_numpy()
            rec["ood_share_of_reviews"] = float((ood & (act == ops.REVIEW)).sum() / max((act == ops.REVIEW).sum(), 1))
            rec["fraud_rate_ood_reviews"] = float(y[ood].mean()) if ood.any() else float("nan")
            band = (act == ops.REVIEW) & ~ood
            rec["fraud_rate_band_reviews"] = float(y[band].mean()) if band.any() else float("nan")
            rec["value_share_ood_frauds"] = float(amt[f & ood].sum() / amt[f].sum())
            p_cal = frame["p_cal"].to_numpy()
            hi, lo = p_cal >= params.band[1], p_cal < params.band[0]
            rec["ood_frauds_with_pcal_ge_band_hi"] = int((f & ood & hi).sum())
            rec["ood_legit_with_pcal_ge_band_hi"] = int((~f & ood & hi).sum())
            rec["non_ood_legit_with_pcal_ge_band_hi"] = int((~f & ~ood & hi).sum())
            rec["non_ood_frauds_with_pcal_ge_band_hi"] = int((f & ~ood & hi).sum())
            # does novelty carry information the score does not? fraud rate below the band, with and without it
            rec["fraud_rate_ood_below_band"] = float(y[ood & lo].mean()) if (ood & lo).any() else float("nan")
            rec["fraud_rate_non_ood_below_band"] = float(y[~ood & lo].mean())
            rec["frauds_ood_below_band"] = int((f & ood & lo).sum())
            rec["rows_ood_below_band"] = int((ood & lo).sum())
        if "archetype" in frame:
            nov = f & (frame["archetype"].to_numpy() == "merchant_collusion")
            for name, code in (("blocked", ops.BLOCK), ("review", ops.REVIEW), ("allowed", ops.ALLOW)):
                rec[f"novel_frauds_{name}"] = int((nov & (act == code)).sum())
        rows.append(rec)
    return rows


def run(k: int, quick: bool):
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    base_params = ops.PolicyParams.from_bundle(bundle)
    grid, comp, daily, latency, novel = [], [], [], [], []
    # cross-check on the project's own test split (a 15% sample of each day, so only the composition is comparable;
    # audit E01 reported 12 auto-blocked, 43 reviewed and 3 auto-allowed of its 58 frauds)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    comp += composition(ops.scored_frame(bundle, test, np.random.default_rng(0)), base_params, "test_split", 42)
    scenarios = ("base",) if quick else ("base", "surge", "novel")
    caps = (0.005, 0.01, None) if quick else CAPACITIES
    for scenario in scenarios:
        for seed, df in months(scenario, k):
            t0 = time.time()
            frame = ops.scored_frame(bundle, df, np.random.default_rng(seed))
            if "archetype" in df:
                frame["archetype"] = df["archetype"].to_numpy()
            comp += composition(frame, base_params, scenario, seed)
            y, amt, day = frame["y"].to_numpy(), frame["amount"].to_numpy(), frame["day"].to_numpy()
            per_day = len(frame) / frame["day"].nunique()
            runs = []  # (policy label, policy name, params, capacity share, overflow, cost models it is scored on)
            for pol in FIXED:
                runs.append((pol, pol, base_params, None, "allow", tuple(COST_MODELS)))
            for cap in caps:
                for pol in HELD:
                    for ovf in ops.OVERFLOW_RULES:
                        runs.append((pol, pol, base_params, cap, ovf, tuple(COST_MODELS)))
                for pol in RANKED:
                    runs.append((pol, pol, base_params, cap, "fallback", tuple(COST_MODELS)))
                for cm in COST_MODELS:  # expected loss, optimising each cost model it is scored on
                    p = replace(base_params, el_costs=COST_MODELS[cm])
                    runs.append(("expected_loss", "expected_loss", p, cap, "fallback", (cm,)))
                # expected loss with the default money model, scored under the other money models (misspecified)
                runs.append(("expected_loss_fixed", "expected_loss", base_params, cap, "fallback",
                             tuple(c for c in COST_MODELS if c.startswith("money"))))
            hard = {m: ops.difficulty(frame["p_cal"].to_numpy(), m) for m in ANALYST_MODELS}
            for label, pol, params, cap, ovf, cms in runs:
                capacity = None if cap is None else int(round(cap * per_day))
                q = ops.simulate_policy(frame, pol, params, ops.Queue(capacity=capacity, overflow=ovf), cap,
                                        seed=seed)
                main_cms = {c: COST_MODELS[c] for c in cms if c in ("money", "count")}
                other_cms = {c: COST_MODELS[c] for c in cms if c not in ("money", "count")}
                for am, cm_set, accs in (("flat", main_cms, ACCURACIES), ("flat", other_cms, (0.9,)),
                                         ("clear_cases", main_cms, (0.75, 0.9))):
                    if not cm_set:
                        continue
                    for s in ops.summary_grid(q, y, amt, day, cm_set, accs, hard[am]):
                        grid.append({"scenario": scenario, "month": seed, "policy": label, "capacity": cap,
                                     "capacity_per_day": capacity, "overflow_rule": ovf, "analyst_model": am,
                                     **{key: s[key] for key in ("accuracy", "cost_model", *KEEP)}})
                if "archetype" in frame and (cap in (REFERENCE["capacity"], None) or pol in FIXED):
                    nov = (frame["archetype"].to_numpy() == "merchant_collusion") & (y == 1)
                    rev, ex = q["reviewed"], np.isin(q["state"], (ops.AUTO_ALLOW, ops.OVERFLOW_ALLOW))
                    for a in (0.9, 1.0):
                        novel.append({"scenario": scenario, "month": seed, "policy": label, "capacity": cap,
                                      "overflow_rule": ovf, "cost_models": ",".join(cms), "accuracy": a,
                                      "novel_frauds": int(nov.sum()), "novel_value": float(amt[nov].sum()),
                                      "novel_executed": float((nov & ex).sum() + (1 - a) * (nov & rev).sum()),
                                      "novel_value_lost": float(amt[nov & ex].sum() + (1 - a) * amt[nov & rev].sum()),
                                      "novel_reviewed": int((nov & rev).sum()),
                                      "novel_timed_out": int((nov & q["timed_out"]).sum())})
                ref = ((cap == REFERENCE["capacity"] or pol in FIXED)
                       and (ovf in (REFERENCE["overflow"], "fallback") or pol not in HELD))
                for cm in (c for c in ("money", "count", "money_cap10k") if c in cms and ref):
                    queue = ops.Queue(capacity=capacity, tpr=REFERENCE["accuracy"], tnr=REFERENCE["accuracy"],
                                      overflow=ovf)
                    dc = ops.daily_cost(q, y, amt, day, COST_MODELS[cm], queue, hard["flat"])
                    daily += [{"scenario": scenario, "month": seed, "policy": label, "overflow_rule": ovf,
                               "cost_model": cm, "day": int(d), "cost": float(c)} for d, c in dc.items()]
            if scenario == "base":  # review latency: a held case may wait up to max_wait days, each day costing 5
                for cap in (0.01, 0.0125, 0.015):
                    capacity = int(round(cap * per_day))
                    for pol in ("deployed_fifo", "deployed_risk"):
                        for mw in (0, 1, 3):
                            for ovf in ("allow", "fallback"):
                                queue = ops.Queue(capacity=capacity, overflow=ovf, max_wait=mw)
                                q = ops.simulate_policy(frame, pol, base_params, queue, cap, seed=seed)
                                for s in ops.summary_grid(q, y, amt, day, {"money_wait5": LATENCY_COSTS}, (0.9,)):
                                    vals = {k: s[k] for k in (*KEEP, "mean_wait_legit")}
                                    latency.append({"month": seed, "policy": pol, "capacity": cap, "max_wait": mw,
                                                    "overflow_rule": ovf, **vals})
            print(f"{scenario} month {seed}: {len(runs)} queue runs in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(grid), pd.DataFrame(comp), pd.DataFrame(daily), pd.DataFrame(latency), pd.DataFrame(novel)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--months", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="base scenario, three capacities (smoke test)")
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    t0 = time.time()
    grid, comp, daily, latency, novel = run(a.months, a.quick)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / "grid.csv.gz", index=False, float_format="%.6g")
    comp.to_csv(out / "composition.csv", index=False)
    daily.to_csv(out / "daily.csv.gz", index=False, float_format="%.6g")
    latency.to_csv(out / "latency.csv", index=False)
    novel.to_csv(out / "novel.csv", index=False)
    meta = {"months": a.months, "quick": a.quick, "capacities": CAPACITIES, "accuracies": ACCURACIES,
            "cost_models": {k: asdict(v) for k, v in COST_MODELS.items()}, "reference": REFERENCE,
            "runtime_s": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {len(grid):,} grid rows to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
