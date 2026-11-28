"""Summaries, intervals and registry records for the a06-operations experiments.

Reads experiments/results/a06-operations/{static,dynamic}/ and writes summary tables (CSV and a JSON of headline
numbers) to experiments/results/a06-operations/summary/, prints markdown tables, and with --record writes the
headline experiments to the registry (fraud_detection.tracking).

Intervals: across-month t-intervals (5 base months, 3 surge / novel months; 2 dynamic seeds give no interval, 3 give
a wide one) and, for paired policy comparisons, a day-block bootstrap: the 155 (month, day) blocks are resampled
with replacement and the ratio of the two policies' summed costs recomputed (2,000 replicates). Both policies see the
same days, the same transactions and the same analyst randomness, so the comparison is paired.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from fraud_detection import config

RES = config.ROOT / "experiments" / "results" / "a06-operations"
OUT = RES / "summary"
B = 2000


def md(t: pd.DataFrame) -> str:
    def cell(v):
        if isinstance(v, float):
            return f"{v:,.4g}" if abs(v) < 1e4 else f"{v:,.0f}"
        return str(v)

    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def tci(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def fmt(m, lo, hi, scale=1.0, digits=0, pct=False):
    if pct:
        return f"{100 * m:.{digits}f}% [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"
    return f"{m / scale:,.{digits}f} [{lo / scale:,.{digits}f}, {hi / scale:,.{digits}f}]"


def ratio_boot(daily: pd.DataFrame, a: str, b: str, cost_model: str, scenario: str = "base",
               overflow_a: str | None = None, overflow_b: str | None = None, seed: int = 0,
               exclude_months=()) -> dict:
    """Day-block bootstrap of sum(cost a) / sum(cost b) over the scenario's (month, day) blocks."""
    d = daily[(daily.scenario == scenario) & (daily.cost_model == cost_model) & ~daily.month.isin(exclude_months)]

    def series(pol, ovf):
        s = d[d.policy == pol]
        if ovf is not None:
            s = s[s.overflow == ovf]
        if s.duplicated(["month", "day"]).any():
            raise ValueError(f"{pol}: more than one run per day; name its overflow rule")
        return s.set_index(["month", "day"]).cost

    sa, sb = series(a, overflow_a), series(b, overflow_b)
    j = sa.index.intersection(sb.index)
    va, vb = sa.loc[j].to_numpy(), sb.loc[j].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(j), (B, len(j)))
    r = va[idx].sum(1) / vb[idx].sum(1)
    return {"a": a, "b": b, "cost_model": cost_model, "scenario": scenario, "ratio": float(va.sum() / vb.sum()),
            "lo": float(np.quantile(r, 0.025)), "hi": float(np.quantile(r, 0.975)), "days": int(len(j)),
            "share_days_a_cheaper": float((va < vb).mean())}


def static_tables(head: dict) -> dict:
    g = pd.read_csv(RES / "static" / "grid.csv.gz")
    comp = pd.read_csv(RES / "static" / "composition.csv")
    daily = pd.read_csv(RES / "static" / "daily.csv.gz")
    g["capacity"] = g["capacity"].astype(object).where(g["capacity"].notna(), "unlimited")
    tables = {}

    # T1 composition of the deployed decision on clean fresh months
    rows = []
    for (sc, rule), c in comp.groupby(["scenario", "rule"], sort=False):
        rec = {"scenario": sc, "rule": rule, "months": len(c)}
        for k in ("value_share_blocked", "value_share_review", "value_share_allowed", "review_share"):
            rec[k] = fmt(*tci(c[k]), pct=True, digits=2 if k == "review_share" else 1)
        for k in ("frauds_blocked", "frauds_review", "frauds_allowed", "frauds", "reviews_per_day"):
            rec[k] = f"{c[k].mean():.1f}"
        if rule == "deployed_fifo":
            for k in ("ood_share_of_reviews", "fraud_rate_ood_reviews", "fraud_rate_band_reviews",
                      "value_share_ood_frauds"):
                rec[k] = fmt(*tci(c[k]), pct=True, digits=1)
            for k in ("ood_frauds_with_pcal_ge_band_hi", "ood_legit_with_pcal_ge_band_hi",
                      "non_ood_frauds_with_pcal_ge_band_hi", "non_ood_legit_with_pcal_ge_band_hi",
                      "frauds_ood_below_band", "rows_ood_below_band"):
                rec[k] = f"{c[k].mean():.1f}"
            for k in ("fraud_rate_ood_below_band", "fraud_rate_non_ood_below_band"):
                rec[k] = fmt(*tci(c[k]), pct=True, digits=3)
        rows.append(rec)
    tables["T1_composition"] = pd.DataFrame(rows)
    base = comp[comp.scenario == "base"].set_index(["rule", "month"])
    head["value_share_blocked_deployed"] = tci(base.loc["deployed_fifo"].value_share_blocked)
    head["value_share_blocked_band_only"] = tci(base.loc["band_only"].value_share_blocked)
    head["value_share_review_deployed"] = tci(base.loc["deployed_fifo"].value_share_review)
    head["ood_share_of_reviews"] = tci(base.loc["deployed_fifo"].ood_share_of_reviews)
    head["fraud_rate_ood_reviews"] = tci(base.loc["deployed_fifo"].fraud_rate_ood_reviews)
    head["fraud_rate_band_reviews"] = tci(base.loc["deployed_fifo"].fraud_rate_band_reviews)
    head["reviews_per_day_deployed"] = tci(base.loc["deployed_fifo"].reviews_per_day)
    head["review_share_deployed"] = tci(base.loc["deployed_fifo"].review_share)

    # T2 reference condition: capacity 1%, flat 90% analysts; held policies under each overflow rule
    ref = g[(g.scenario == "base") & (g.accuracy == 0.9) & (g.analyst_model == "flat")
            & ((g.capacity == 0.01) | g.policy.isin(["allow_all", "threshold", "threshold_cal"]))]
    for cm in ("money", "count", "money_cap10k"):
        r = ref[ref.cost_model == cm]
        rows = []
        for (pol, ovf), x in r.groupby(["policy", "overflow"]):
            rows.append({"policy": pol, "overflow": ovf, "months": len(x),
                         "total_cost": fmt(*tci(x.total_cost), scale=1e3 if cm.startswith("money") else 1),
                         "loss_share": fmt(*tci(x.loss_share), pct=True, digits=1),
                         "frauds_executed": f"{x.frauds_executed_expected.mean():.1f}",
                         "false_declines": f"{x.false_declines_expected.mean():.0f}",
                         "reviews_per_day": f"{x.reviews_per_day.mean():.0f}",
                         "overflow_per_day": f"{x.overflow.mean() / 31:.1f}",
                         "frauds_overflowed": f"{x.frauds_overflowed.mean():.1f}",
                         "_mean": x.total_cost.mean()})
        tables[f"T2_reference_{cm}"] = pd.DataFrame(rows).sort_values("_mean").drop(columns="_mean")

    # T3 paired day-block bootstraps at the reference condition
    pairs = [("deployed_fifo", "threshold", "allow", "allow"), ("deployed_risk", "threshold", "allow", "allow"),
             ("deployed_risk", "threshold", "fallback", "allow"), ("deployed_fifo", "deployed_risk", "allow", "allow"),
             ("band_only", "threshold", "allow", "allow"), ("escalate_risk", "threshold", "fallback", "allow"),
             ("escalate_risk", "deployed_risk", "fallback", "fallback"), ("expected_loss", "threshold", "fallback",
                                                                           "allow"),
             ("expected_loss", "deployed_fifo", "fallback", "allow"), ("topk", "threshold", "fallback", "allow"),
             ("threshold_cal", "threshold", "allow", "allow")]
    boots = []
    for cm in ("money", "count", "money_cap10k"):
        for a, b, oa, ob in pairs:
            for excl in ((), (1001,)):  # month 1001 was looked at while the policies were being designed
                rec = ratio_boot(daily, a, b, cm, overflow_a=oa, overflow_b=ob, exclude_months=excl)
                boots.append({**rec, "overflow_a": oa, "overflow_b": ob, "excluded": ",".join(map(str, excl))})
    tables["T3_paired"] = pd.DataFrame(boots)

    # T4 capacity x accuracy (money and count), flat analysts, base months
    sens = g[(g.scenario == "base") & (g.analyst_model == "flat")]
    keep = {("deployed_fifo", "allow"), ("deployed_risk", "fallback"), ("escalate_risk", "fallback"),
            ("band_only", "fallback"), ("threshold", "allow"), ("threshold_cal", "allow"),
            ("expected_loss", "fallback"), ("topk", "fallback")}
    sens = sens[[(p, o) in keep for p, o in zip(sens.policy, sens.overflow, strict=True)]]
    for cm in ("money", "count"):
        s = sens[sens.cost_model == cm]
        piv = s.groupby(["policy", "capacity", "accuracy"]).total_cost.mean().unstack("accuracy")
        tables[f"T4_capacity_accuracy_{cm}"] = piv.reset_index()
        best = s.groupby(["capacity", "accuracy", "policy"]).total_cost.mean().reset_index()
        best = best.loc[best.groupby(["capacity", "accuracy"]).total_cost.idxmin()]
        tables[f"T4_best_{cm}"] = best.pivot(index="capacity", columns="accuracy", values="policy").reset_index()

    # T5 overflow rule x queue order for the deployed rule
    s = g[(g.scenario == "base") & (g.analyst_model == "flat") & (g.accuracy == 0.9) & (g.cost_model == "money")
          & g.policy.isin(["deployed_fifo", "deployed_risk", "deployed_value", "escalate_risk"])]
    tables["T5_overflow_order"] = (s.groupby(["policy", "overflow", "capacity"]).loss_share.mean()
                                   .unstack("capacity").reset_index())

    # T6 break-even analyst accuracy, count costs, unlimited capacity: total(a) = A + (1 - a) * Bc
    s = g[(g.scenario == "base") & (g.cost_model == "count") & (g.capacity == "unlimited")]
    rows = []
    for am in ("flat", "clear_cases"):
        for pol in ("deployed_fifo", "band_only", "escalate_risk"):
            for m, x in s[(s.policy == pol) & (s.analyst_model == am)].groupby("month"):
                # expected cost is linear in (1 - a): two accuracies give the whole line
                a_lo, a_hi = x.accuracy.min(), x.accuracy.max()
                c_lo, c_hi = x[x.accuracy == a_lo].total_cost.mean(), x[x.accuracy == a_hi].total_cost.mean()
                slope = (c_lo - c_hi) / (a_hi - a_lo)  # extra cost per point of accuracy lost
                c1 = c_hi - slope * (1.0 - a_hi)  # cost with perfect analysts
                for vs in ("threshold", "threshold_cal"):
                    ref_c = g[(g.scenario == "base") & (g.cost_model == "count") & (g.policy == vs)
                              & (g.month == m) & (g.analyst_model == am)].total_cost.mean()
                    rows.append({"analyst_model": am, "policy": pol, "vs": vs, "month": m,
                                 "break_even": 1 - (ref_c - c1) / slope if slope > 0 else float("nan")})
    be = pd.DataFrame(rows)
    tables["T6_break_even"] = (be.groupby(["analyst_model", "policy", "vs"]).break_even
                               .agg(lambda v: fmt(*tci(v), pct=True, digits=1)).reset_index())
    for pol in ("deployed_fifo", "band_only"):
        for vs in ("threshold", "threshold_cal"):
            head[f"break_even_{pol}_vs_{vs}"] = tci(be[(be.analyst_model == "flat") & (be.policy == pol)
                                                       & (be.vs == vs)].break_even)

    # T7 cost-model sensitivity at the reference condition
    s = g[(g.scenario == "base") & (g.analyst_model == "flat") & (g.accuracy == 0.9)
          & ((g.capacity == 0.01) | g.policy.isin(["threshold", "threshold_cal", "allow_all"]))]
    s = s[[(p, o) in keep | {("deployed_fifo", "fallback"), ("expected_loss_fixed", "fallback")}
           for p, o in zip(s.policy, s.overflow, strict=True)]]
    tables["T7_cost_models"] = (s.groupby(["cost_model", "policy", "overflow"]).total_cost.mean()
                                .unstack("cost_model").reset_index())

    # T8 surge and novel scenarios at the reference condition
    s = g[g.scenario.isin(["surge", "novel"]) & (g.analyst_model == "flat") & (g.accuracy == 0.9)
          & (g.cost_model == "money")
          & ((g.capacity == 0.01) | g.policy.isin(["threshold", "threshold_cal", "allow_all"]))]
    s = s[[(p, o) in keep for p, o in zip(s.policy, s.overflow, strict=True)]]
    rows = []
    for (sc, pol), x in s.groupby(["scenario", "policy"]):
        rows.append({"scenario": sc, "policy": pol, "months": len(x), "loss_share": fmt(*tci(x.loss_share),
                     pct=True, digits=1), "total_cost_k": fmt(*tci(x.total_cost), scale=1e3),
                     "reviews_per_day": f"{x.reviews_per_day.mean():.0f}",
                     "overflow_per_day": f"{x.overflow.mean() / 31:.1f}", "_m": x.total_cost.mean()})
    tables["T8_surge_novel"] = pd.DataFrame(rows).sort_values(["scenario", "_m"]).drop(columns="_m")

    # T9 analyst model: the reference table under clear-case analysts (money)
    s = g[(g.scenario == "base") & (g.analyst_model == "clear_cases") & (g.accuracy == 0.9)
          & (g.cost_model == "money") & ((g.capacity == 0.01) | g.policy.isin(["threshold", "threshold_cal"]))]
    s = s[[(p, o) in keep | {("deployed_fifo", "fallback"), ("deployed_risk", "allow")}
           for p, o in zip(s.policy, s.overflow, strict=True)]]
    tables["T9_clear_case_analysts"] = (s.groupby(["policy", "overflow"])
                                        .agg(total_cost_k=("total_cost", lambda v: fmt(*tci(v), scale=1e3)),
                                             loss_share=("loss_share", lambda v: fmt(*tci(v), pct=True, digits=1)))
                                        .reset_index())
    nv = pd.read_csv(RES / "static" / "novel.csv")
    nv["capacity"] = nv["capacity"].astype(object).where(nv["capacity"].notna(), "unlimited")
    nv = nv[nv.cost_models.str.contains("money") | (nv.policy != "expected_loss")]
    nv = nv[(nv.policy != "expected_loss") | (nv.cost_models == "money")]
    rows = []
    for (pol, cap, ovf, a), x in nv.groupby(["policy", "capacity", "overflow", "accuracy"]):
        rows.append({"policy": pol, "capacity": cap, "overflow": ovf, "accuracy": a, "months": len(x),
                     "novel_frauds_per_month": f"{x.novel_frauds.mean():.0f}",
                     "novel_executed_share": fmt(*tci(x.novel_executed / x.novel_frauds), pct=True, digits=0),
                     "novel_value_lost_share": fmt(*tci(x.novel_value_lost / x.novel_value), pct=True, digits=0),
                     "novel_timed_out": f"{x.novel_timed_out.mean():.0f}"})
    tables["T11_novel_archetype"] = pd.DataFrame(rows)
    lat = pd.read_csv(RES / "static" / "latency.csv")
    tables["T10_latency"] = (lat.groupby(["policy", "capacity", "overflow", "max_wait"])
                             .agg(loss_share=("loss_share", "mean"),
                                  total_cost_k=("total_cost", lambda v: v.mean() / 1e3),
                                  overflow_per_day=("overflow", lambda v: v.mean() / 31),
                                  mean_wait_legit_days=("mean_wait_legit", "mean"),
                                  reviews_per_day=("reviews_per_day", "mean")).reset_index())
    for name in ("deployed_fifo", "deployed_risk", "threshold", "expected_loss", "escalate_risk", "band_only"):
        x = ref[(ref.policy == name) & (ref.cost_model == "money")
                & ((ref.overflow == "allow") | ~ref.policy.isin(["deployed_fifo", "deployed_risk", "escalate_risk",
                                                                  "band_only"]))]
        head[f"ref_money_total_{name}"] = tci(x.total_cost)
        head[f"ref_money_loss_share_{name}"] = tci(x.loss_share)
    return tables, boots


def dynamic_tables(head: dict) -> dict:
    tables = {}
    p = RES / "dynamic" / "d1_runs.csv"
    if p.exists():
        r = pd.read_csv(p)
        r["novel_stop"] = r.merchant_collusion_stopped / r.merchant_collusion_frauds.replace(0, np.nan)
        r["base_stop"] = r.base_stopped / r.base_frauds.replace(0, np.nan)
        late = r[r.window_start >= 144]  # from about two months after the archetype appears
        rows = []
        for cfg, x in late.groupby("config", sort=False):
            per_seed = x.groupby("seed").agg(nf=("merchant_collusion_frauds", "sum"),
                                             ns=("merchant_collusion_stopped", "sum"),
                                             nv=("merchant_collusion_value", "sum"),
                                             nl=("merchant_collusion_loss", "sum"),
                                             bf=("base_frauds", "sum"), bs=("base_stopped", "sum"),
                                             fd=("false_declines", "sum"), rv=("reviews", "sum"),
                                             mc=("money_cost", "sum"), cc=("count_cost", "sum"))
            rows.append({"config": cfg, "seeds": len(per_seed),
                         "novel_stopped": fmt(*tci(per_seed.ns / per_seed.nf), pct=True, digits=0),
                         "novel_value_lost": fmt(*tci(per_seed.nl / per_seed.nv), pct=True, digits=0),
                         "base_stopped": fmt(*tci(per_seed.bs / per_seed.bf), pct=True, digits=0),
                         "false_declines": f"{per_seed.fd.mean():.0f}", "reviews": f"{per_seed.rv.mean():.0f}",
                         "money_cost_k": fmt(*tci(per_seed.mc), scale=1e3), "count_cost": fmt(*tci(per_seed.cc))})
        tables["D1_late"] = pd.DataFrame(rows)
        curve = (r[r.window_start >= 88].groupby(["config", "window_start"])
                 .apply(lambda x: x.merchant_collusion_stopped.sum() / max(x.merchant_collusion_frauds.sum(), 1),
                        include_groups=False).unstack("window_start"))
        tables["D1_novel_stop_curve"] = curve.reset_index()
        for cfg in ("oracle", "bank_delay30", "flagged_only", "no_retrain", "bank_delay30_matured"):
            x = late[late.config == cfg].groupby("seed")
            if len(x):
                head[f"d1_late_novel_stopped_{cfg}"] = tci(x.merchant_collusion_stopped.sum()
                                                           / x.merchant_collusion_frauds.sum())
    p = RES / "dynamic" / "d1_retrains.csv"
    if p.exists():
        t = pd.read_csv(p)
        tables["D1_retrains"] = (t.groupby("config", sort=False)
                                 .agg(retrains=("day", "count"), wrong_labels=("wrong_labels", "mean"),
                                      deployed_rows=("deployed_rows", "mean"),
                                      deployed_frauds=("deployed_frauds", "mean")).reset_index())
    p = RES / "dynamic" / "d2_runs.csv"
    if p.exists():
        r = pd.read_csv(p)
        rows = []
        for cfg, x in r.groupby("config", sort=False):
            late = x[x.window_start >= 144].groupby("seed")
            rows.append({"config": cfg, "seeds": x.seed.nunique(),
                         "loss_share_late": fmt(*tci(late.fraud_loss.sum() / late.fraud_value.sum()), pct=True,
                                                digits=0),
                         "frauds_executed_late": f"{late.frauds_executed.sum().mean():.0f}",
                         "false_declines_late": f"{late.false_declines.sum().mean():.0f}",
                         "money_cost_late_k": fmt(*tci(late.money_cost.sum()), scale=1e3)})
        tables["D2_adaptive"] = pd.DataFrame(rows)
    p = RES / "dynamic" / "d2_mix.csv"
    if p.exists():
        m = pd.read_csv(p)
        last = m[m.period_start == m.period_start.max()]
        tables["D2_final_mix"] = last.groupby("config")[["base", "partial_drain", "small_amounts",
                                                          "merchant_collusion"]].mean().reset_index()
    return tables


def record(head: dict, boots: list) -> None:
    from fraud_detection import tracking

    static = RES / "static"
    meta = json.loads((static / "meta.json").read_text())
    ci = {k: [v[1], v[2]] for k, v in head.items() if isinstance(v, tuple | list) and len(v) == 3}
    metrics = {k: v[0] for k, v in head.items() if isinstance(v, tuple | list) and len(v) == 3}
    tracking.record("static_policy_comparison", study="a06-operations", dataset="synthetic_paysim",
                    dataset_fingerprint="fresh synth.generate months, seeds 1001-1005 (base), 2001-2003 (surge), "
                                        "3001-3003 (novel); 300,000 rows each",
                    split="fresh months (never used for fitting or selection)", seeds=list(range(1001, 1006)),
                    config=meta, model="models/best.joblib (hist_gradient_boosting, deployed bundle)",
                    defense="deployed rule and alternatives", metrics={k: v for k, v in metrics.items()
                                                                       if not k.startswith("d1_")},
                    ci={k: v for k, v in ci.items() if not k.startswith("d1_")}, runtime_s=meta.get("runtime_s"),
                    artifacts=[static / "grid.csv.gz", static / "composition.csv", static / "daily.csv.gz"],
                    notes="paired day-block bootstrap ratios: " + json.dumps(boots)[:4000])
    dyn = RES / "dynamic"
    if (dyn / "d1_runs.csv").exists():
        dm = json.loads((dyn / "meta.json").read_text())
        tracking.record("dynamic_label_regimes", study="a06-operations", dataset="synthetic_paysim",
                        dataset_fingerprint="ops_sim.base_stream: 240 days x 2,000 rows/day, synth.generate months "
                                            "with seeds 10000*(seed+1)+m",
                        split="time-ordered stream; retrain every 14 days on labels known that day",
                        seeds=dm.get("seeds", []), config=dm, model="hist_gradient_boosting (refitted)",
                        attack="merchant_collusion from day 90 on 50% of frauds",
                        metrics={k: v[0] for k, v in head.items() if k.startswith("d1_")},
                        ci={k: [v[1], v[2]] for k, v in head.items() if k.startswith("d1_")},
                        artifacts=[dyn / "d1_runs.csv", dyn / "d1_retrains.csv"]
                        + ([dyn / "d2_runs.csv", dyn / "d2_mix.csv"] if (dyn / "d2_runs.csv").exists() else []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    head: dict = {}
    tables, boots = static_tables(head)
    tables.update(dynamic_tables(head))
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n### {name}\n")
        print(md(t))
    (OUT / "headline.json").write_text(json.dumps({k: list(v) if isinstance(v, tuple) else v
                                                   for k, v in head.items()}, indent=2))
    if a.record:
        record(head, boots)
        print("recorded")


if __name__ == "__main__":
    main()
