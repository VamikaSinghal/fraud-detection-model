"""Summaries, intervals and registry records for the a06-operations experiments.

Reads experiments/results/a06-operations/{static,dynamic}/ and writes summary tables (CSV and a JSON of headline
numbers) to experiments/results/a06-operations/summary/, prints markdown tables, and with --record writes the
headline experiments to the registry (fraud_detection.tracking).

Intervals: across-month t-intervals (7 base months, 3 surge / novel months; 3 dynamic seeds give a wide one) and,
for paired policy comparisons, a day-block bootstrap: the 217 (month, day) blocks of the base months are resampled
with replacement and the ratio of the two policies' summed costs recomputed (2,000 replicates). Both policies see the
same days, the same transactions and the same analyst randomness, so the comparison is paired. A t-interval over 3
months or 3 seeds is wide and assumes normality; read it as a range, not a test.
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
DYNAMIC_KEYS = ("d1_", "d2_", "d3_", "d4_", "d5_", "d6_")  # headline keys that belong to the dynamic records
FIRST_SET = ("These runs were made on branch sprint/a06-operations-r2 (commit f5f212e and earlier), before the merge "
             "with worktree-sprint; the commit recorded here is where the tables were regenerated. At the merged head "
             "85 of 186 reruns are identical; the second set is recorded as dynamic_second_set_merged_head "
             "(docs/operational_realism_audit.md, 6.11)")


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
            s = s[s.overflow_rule == ovf]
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


def per_month_ratios(daily: pd.DataFrame, pairs, cost_models=("money", "count"), scenario: str = "base"
                     ) -> pd.DataFrame:
    """The cost ratio a / b of each month by itself, next to the pooled ratio that `ratio_boot` reports.

    A pooled ratio of summed costs is dominated by the months in which the denominator is large, so "a costs r times
    b" can hold on the pool and fail in single months (the independent verification found one base month in which
    the plain threshold cost more than the deployed rule, and that the expected-loss rule's pooled 0.47 comes from
    two months). One row per (pair, cost model, month)."""
    d = daily[daily.scenario == scenario]
    rows = []
    for cm in cost_models:
        for a, b, oa, ob in pairs:
            sa = d[(d.cost_model == cm) & (d.policy == a) & (d.overflow_rule == oa)].groupby("month").cost.sum()
            sb = d[(d.cost_model == cm) & (d.policy == b) & (d.overflow_rule == ob)].groupby("month").cost.sum()
            j = sa.index.intersection(sb.index)
            for month in j:
                rows.append({"a": a, "overflow_a": oa, "b": b, "overflow_b": ob, "cost_model": cm, "scenario": scenario,
                             "month": int(month), "cost_a": float(sa[month]), "cost_b": float(sb[month]),
                             "ratio": float(sa[month] / sb[month]),
                             "pooled_ratio": float(sa.loc[j].sum() / sb.loc[j].sum()),
                             "months_a_cheaper": int((sa.loc[j] < sb.loc[j]).sum()), "months": int(len(j))})
    return pd.DataFrame(rows)


WINDOW, STREAM_DAYS = 28, 240  # the dynamic stream is cut into 28-day windows from day 60; the last has 12 days


def window_peaks(x: pd.DataFrame, col: str = "false_declines", window: int = WINDOW,
                 stream_days: int = STREAM_DAYS) -> dict:
    """The worst full window of one run and, separately, the final window when it is shorter than a full one.

    `peak_window_<col>` is the maximum over full windows only: a 12-day count is not comparable with 28-day counts.
    Leaving the short final window out is not neutral, though (the independent verification found a run whose
    highest daily rate is in it), so it is reported next to the peak: its length in days, its count, and that count
    scaled to a full window. `peak_rate_<col>_per_window` is the larger of the full-window peak and the scaled
    final window; the document quotes the peak and names the final window wherever it is the larger one."""
    x = x.sort_values("window_start")
    days = np.minimum(window, stream_days - x.window_start.to_numpy())
    full = days == window
    peak = float(x[col].to_numpy()[full].max())
    out = {f"peak_window_{col}": int(peak)}
    if (~full).any():
        last_days, last = int(days[~full][-1]), float(x[col].to_numpy()[~full][-1])
        scaled = last * window / last_days
        out.update({"final_window_days": last_days, f"final_window_{col}": int(last),
                    f"final_window_{col}_per_{window}_days": round(scaled, 1),
                    f"peak_rate_{col}_per_window": round(max(peak, scaled), 1)})
    else:
        out.update({"final_window_days": window, f"final_window_{col}": int(x[col].to_numpy()[-1]),
                    f"final_window_{col}_per_{window}_days": float(x[col].to_numpy()[-1]),
                    f"peak_rate_{col}_per_window": peak})
    return out


def paired_seed_table(per_seed: pd.DataFrame, pairs, cols) -> pd.DataFrame:
    """Per-seed differences a - b for configurations that saw the same stream and the same random draws: the mean,
    a t-interval over the seeds (three seeds: read it as a range) and the per-seed values themselves."""
    ps = per_seed.set_index(["config", "seed"])
    names = set(ps.index.get_level_values(0))
    rows = []
    for a, b in pairs:
        if a not in names or b not in names:
            continue
        xa, xb = ps.loc[a], ps.loc[b]
        j = xa.index.intersection(xb.index)
        if len(j) < 2:
            continue
        rec = {"a": a, "b": b, "seeds": len(j)}
        for col, digits in cols:
            d = (xa.loc[j, col] - xb.loc[j, col]).to_numpy(float)
            m, lo, hi = tci(d)
            rec[f"diff_{col}"], rec[f"diff_{col}_lo"], rec[f"diff_{col}_hi"] = (round(m, digits), round(lo, digits),
                                                                             round(hi, digits))
            rec[f"diff_{col}_per_seed"] = " / ".join(f"{v:.{digits}f}" for v in d)
        rows.append(rec)
    return pd.DataFrame(rows)


def static_tables(head: dict) -> dict:
    g = pd.read_csv(RES / "static" / "grid.csv.gz")
    comp = pd.read_csv(RES / "static" / "composition.csv")
    daily = pd.read_csv(RES / "static" / "daily.csv.gz")
    g["capacity"] = g["capacity"].fillna(np.inf)  # unlimited capacity = inf (keeps the column numeric)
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
        for (pol, ovf), x in r.groupby(["policy", "overflow_rule"]):
            rows.append({"policy": pol, "overflow_rule": ovf, "months": len(x),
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
             ("threshold_cal", "threshold", "allow", "allow"), ("deployed_fifo", "deployed_fifo", "fallback", "allow")]
    boots = []
    for cm in ("money", "count", "money_cap10k"):
        for a, b, oa, ob in pairs:
            for excl in ((), (1001,)):  # month 1001 was looked at while the policies were being designed
                rec = ratio_boot(daily, a, b, cm, overflow_a=oa, overflow_b=ob, exclude_months=excl)
                boots.append({**rec, "overflow_a": oa, "overflow_b": ob, "excluded": ",".join(map(str, excl))})
        for sc in ("surge", "novel"):  # 3 months each (93 day blocks): the override and the threshold rule
            for a, b, oa, ob in (("escalate_risk", "deployed_risk", "fallback", "fallback"),
                                 ("deployed_risk", "threshold", "fallback", "allow"),
                                 ("escalate_risk", "threshold", "fallback", "allow"),
                                 ("expected_loss", "threshold", "fallback", "allow")):
                rec = ratio_boot(daily, a, b, cm, scenario=sc, overflow_a=oa, overflow_b=ob)
                boots.append({**rec, "overflow_a": oa, "overflow_b": ob, "excluded": ""})
    tables["T3_paired"] = pd.DataFrame(boots)
    tables["T3_per_month"] = per_month_ratios(daily, pairs, cost_models=("money", "count", "money_cap10k"))
    for rec in boots:
        if not rec["excluded"]:
            key = (f"cost_ratio_{rec['cost_model']}_{rec['scenario']}_{rec['a']}_{rec['overflow_a']}"
                   f"_vs_{rec['b']}_{rec['overflow_b']}")
            head[key] = (rec["ratio"], rec["lo"], rec["hi"])

    # T4 capacity x accuracy (money and count), flat analysts, base months
    sens = g[(g.scenario == "base") & (g.analyst_model == "flat")]
    keep = {("deployed_fifo", "allow"), ("deployed_risk", "fallback"), ("escalate_risk", "fallback"),
            ("band_only", "fallback"), ("threshold", "allow"), ("threshold_cal", "allow"),
            ("expected_loss", "fallback"), ("topk", "fallback")}
    sens = sens[[(p, o) in keep for p, o in zip(sens.policy, sens.overflow_rule, strict=True)]]
    # policies without a queue cost the same at every capacity: repeat them so each capacity compares everything
    fixed = sens[sens.policy.isin(["threshold", "threshold_cal"])]
    caps = sorted(c for c in sens.capacity.unique() if np.isfinite(c))
    sens = pd.concat([sens] + [fixed.assign(capacity=c) for c in caps], ignore_index=True)
    for cm in ("money", "count"):
        s = sens[sens.cost_model == cm]
        piv = s.groupby(["policy", "capacity", "accuracy"]).total_cost.mean().unstack("accuracy")
        tables[f"T4_capacity_accuracy_{cm}"] = piv.reset_index()
        best = s.groupby(["capacity", "accuracy", "policy"]).total_cost.mean().reset_index()
        best = best.loc[best.groupby(["capacity", "accuracy"]).total_cost.idxmin()]
        tables[f"T4_best_{cm}"] = best.pivot(index="capacity", columns="accuracy", values="policy").reset_index()

    # T12 the outcome components behind T4: capacity x analyst accuracy -> fraud loss, false declines, review cost
    # and friction (money model, flat analysts, base months; mean and t-interval over the months)
    rows = []
    comp_keep = {("deployed_fifo", "allow"), ("deployed_risk", "fallback"), ("escalate_risk", "fallback"),
                 ("expected_loss", "fallback")}
    s = g[(g.scenario == "base") & (g.analyst_model == "flat") & (g.cost_model == "money")
          & g.capacity.isin([0.0025, 0.005, 0.01, 0.02, np.inf]) & g.accuracy.isin([0.75, 0.9, 1.0])]
    s = s[[(p, o) in comp_keep for p, o in zip(s.policy, s.overflow_rule, strict=True)]]
    for (pol, ovf, cap, acc), x in s.groupby(["policy", "overflow_rule", "capacity", "accuracy"]):
        rows.append({"policy": pol, "overflow_rule": ovf, "capacity": cap, "accuracy": acc, "months": len(x),
                     "loss_share": fmt(*tci(x.loss_share), pct=True, digits=1),
                     "fraud_loss_k": fmt(*tci(x.fraud_loss), scale=1e3),
                     "false_declines": fmt(*tci(x.false_declines_expected)),
                     "decline_cost_k": fmt(*tci(x.decline_cost), scale=1e3, digits=1),
                     "review_cost_k": fmt(*tci(x.review_cost), scale=1e3, digits=1),
                     "friction_cost_k": fmt(*tci(x.friction_cost), scale=1e3, digits=1),
                     "total_cost_k": fmt(*tci(x.total_cost), scale=1e3)})
    tables["T12_components"] = pd.DataFrame(rows)

    # T5 overflow rule x queue order for the deployed rule
    s = g[(g.scenario == "base") & (g.analyst_model == "flat") & (g.accuracy == 0.9) & (g.cost_model == "money")
          & g.policy.isin(["deployed_fifo", "deployed_risk", "deployed_value", "escalate_risk"])]
    tables["T5_overflow_order"] = (s.groupby(["policy", "overflow_rule", "capacity"]).loss_share.mean()
                                   .unstack("capacity").reset_index())

    # T6 break-even analyst accuracy, unlimited capacity: expected cost is linear in (1 - a), total(a) = A + (1-a) B
    rows = []
    for cm in ("count", "money"):
        s = g[(g.scenario == "base") & (g.cost_model == cm) & np.isinf(g.capacity)]
        for am in ("flat", "clear_cases"):
            for pol in ("deployed_fifo", "band_only", "escalate_risk"):
                for m, x in s[(s.policy == pol) & (s.analyst_model == am)].groupby("month"):
                    a_lo, a_hi = x.accuracy.min(), x.accuracy.max()  # two accuracies give the whole line
                    c_lo, c_hi = x[x.accuracy == a_lo].total_cost.mean(), x[x.accuracy == a_hi].total_cost.mean()
                    slope = (c_lo - c_hi) / (a_hi - a_lo)  # extra cost per point of accuracy lost
                    c1 = c_hi - slope * (1.0 - a_hi)  # cost with perfect analysts
                    for vs in ("threshold", "threshold_cal"):
                        ref_c = g[(g.scenario == "base") & (g.cost_model == cm) & (g.policy == vs)
                                  & (g.month == m) & (g.analyst_model == am)].total_cost.mean()
                        be_ = 1 - (ref_c - c1) / slope if slope > 0 else float("nan")
                        rows.append({"cost_model": cm, "analyst_model": am, "policy": pol, "vs": vs, "month": m,
                                     "break_even": min(be_, 1.0) if ref_c > c1 else float("nan"),
                                     "never": bool(ref_c <= c1)})
    be = pd.DataFrame(rows)
    tables["T6_break_even"] = (be.groupby(["cost_model", "analyst_model", "policy", "vs"])
                               .agg(break_even=("break_even", lambda v: fmt(*tci(v.dropna()), pct=True, digits=1)
                                                if v.notna().any() else "never"),
                                    months_never=("never", "sum")).reset_index())
    for cm in ("count", "money"):
        for pol in ("deployed_fifo", "band_only", "escalate_risk"):
            for vs in ("threshold", "threshold_cal"):
                v = be[(be.cost_model == cm) & (be.analyst_model == "flat") & (be.policy == pol)
                       & (be.vs == vs)].break_even.dropna()
                if len(v):
                    head[f"break_even_{cm}_{pol}_vs_{vs}"] = tci(v)

    # T7 cost-model sensitivity at the reference condition
    s = g[(g.scenario == "base") & (g.analyst_model == "flat") & (g.accuracy == 0.9)
          & ((g.capacity == 0.01) | g.policy.isin(["threshold", "threshold_cal", "allow_all"]))]
    s = s[[(p, o) in keep | {("deployed_fifo", "fallback"), ("expected_loss_fixed", "fallback")}
           for p, o in zip(s.policy, s.overflow_rule, strict=True)]]
    tables["T7_cost_models"] = (s.groupby(["cost_model", "policy", "overflow_rule"]).total_cost.mean()
                                .unstack("cost_model").reset_index())

    # T8 surge and novel scenarios at the reference condition
    s = g[g.scenario.isin(["surge", "novel"]) & (g.analyst_model == "flat") & (g.accuracy == 0.9)
          & (g.cost_model == "money")
          & ((g.capacity == 0.01) | g.policy.isin(["threshold", "threshold_cal", "allow_all"]))]
    s = s[[(p, o) in keep for p, o in zip(s.policy, s.overflow_rule, strict=True)]]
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
           for p, o in zip(s.policy, s.overflow_rule, strict=True)]]
    tables["T9_clear_case_analysts"] = (s.groupby(["policy", "overflow_rule"])
                                        .agg(total_cost_k=("total_cost", lambda v: fmt(*tci(v), scale=1e3)),
                                             loss_share=("loss_share", lambda v: fmt(*tci(v), pct=True, digits=1)))
                                        .reset_index())
    nv = pd.read_csv(RES / "static" / "novel.csv")
    nv["capacity"] = nv["capacity"].fillna(np.inf)
    nv = nv[nv.cost_models.str.contains("money") | (nv.policy != "expected_loss")]
    nv = nv[(nv.policy != "expected_loss") | (nv.cost_models == "money")]
    rows = []
    for (pol, cap, ovf, a), x in nv.groupby(["policy", "capacity", "overflow_rule", "accuracy"]):
        rows.append({"policy": pol, "capacity": cap, "overflow_rule": ovf, "accuracy": a, "months": len(x),
                     "novel_frauds_per_month": f"{x.novel_frauds.mean():.0f}",
                     "novel_executed_share": fmt(*tci(x.novel_executed / x.novel_frauds), pct=True, digits=0),
                     "novel_value_lost_share": fmt(*tci(x.novel_value_lost / x.novel_value), pct=True, digits=0),
                     "novel_timed_out": f"{x.novel_timed_out.mean():.0f}"})
    tables["T11_novel_archetype"] = pd.DataFrame(rows)
    for pol, ovf in (("deployed_risk", "fallback"), ("escalate_risk", "fallback"), ("band_only", "fallback"),
                     ("topk", "fallback"), ("expected_loss", "fallback"), ("threshold", "allow")):
        x = nv[(nv.policy == pol) & (nv.overflow_rule == ovf) & (nv.accuracy == 0.9)
               & ((nv.capacity == 0.01) | (pol == "threshold"))]
        if len(x):
            head[f"novel_executed_share_{pol}"] = tci(x.novel_executed / x.novel_frauds)
    lat = pd.read_csv(RES / "static" / "latency.csv")
    lat["legit_wait_days"] = lat.mean_wait_legit * (lat.n - lat.frauds)  # customer-days held, per month
    lat["wait_per_reviewed_legit"] = lat.legit_wait_days / lat.legit_reviews.clip(lower=1)
    tables["T10_latency"] = (lat.groupby(["policy", "capacity", "overflow_rule", "max_wait"])
                             .agg(loss_share=("loss_share", "mean"),
                                  total_cost_k=("total_cost", lambda v: v.mean() / 1e3),
                                  overflow_per_day=("overflow", lambda v: v.mean() / 31),
                                  legit_wait_days_per_month=("legit_wait_days", "mean"),
                                  wait_days_per_reviewed_legit=("wait_per_reviewed_legit", "mean"),
                                  reviews_per_day=("reviews_per_day", "mean")).reset_index())
    for name in ("deployed_fifo", "deployed_risk", "threshold", "expected_loss", "escalate_risk", "band_only"):
        x = ref[(ref.policy == name) & (ref.cost_model == "money")
                & ((ref.overflow_rule == "allow") | ~ref.policy.isin(["deployed_fifo", "deployed_risk", "escalate_risk",
                                                                  "band_only"]))]
        head[f"ref_money_total_{name}"] = tci(x.total_cost)
        head[f"ref_money_loss_share_{name}"] = tci(x.loss_share)
    return tables, boots


def dynamic_tables(head: dict, dyn=None) -> dict:
    dyn = dyn or RES / "dynamic"
    tables = {}
    p = dyn / "d1_runs.csv"
    if p.exists():
        r = pd.concat([pd.read_csv(f) for f in (p, dyn / "d3_runs.csv") if f.exists()],
                      ignore_index=True)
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
        tables["D1_false_decline_curve"] = (r.groupby(["config", "window_start"]).false_declines.mean()
                                            .unstack("window_start").reset_index())
        for cfg in r.config.unique():
            x = late[late.config == cfg].groupby("seed")
            if len(x):
                head[f"d1_late_novel_stopped_{cfg}"] = tci(x.merchant_collusion_stopped.sum()
                                                           / x.merchant_collusion_frauds.sum())
                head[f"d1_late_false_declines_{cfg}"] = tci(x.false_declines.sum())
                head[f"d1_late_money_cost_{cfg}"] = tci(x.money_cost.sum())
        # three seeds: show each of them. "late" = days 144-239; a "window" is 28 days (the last one, 228, has 12).
        # The peak is over full windows; the 12-day window is reported beside it (`window_peaks`), last columns
        rows = []
        for (cfg, seed), x in r.groupby(["config", "seed"], sort=False):
            lt, wp = x[x.window_start >= 144], window_peaks(x)
            rows.append({"config": cfg, "seed": seed,
                         "late_novel_frauds": int(lt.merchant_collusion_frauds.sum()),
                         "late_novel_stopped": lt.merchant_collusion_stopped.sum()
                         / max(lt.merchant_collusion_frauds.sum(), 1),
                         "late_base_stopped": lt.base_stopped.sum() / max(lt.base_frauds.sum(), 1),
                         "late_value_lost": lt.fraud_loss.sum() / max(lt.fraud_value.sum(), 1),
                         "first_window_false_declines": int(x[x.window_start == 60].false_declines.sum()),
                         "peak_window_false_declines": wp.pop("peak_window_false_declines"),
                         "late_false_declines": int(lt.false_declines.sum()),
                         "late_reviews": int(lt.reviews.sum()),
                         "late_money_cost_k": lt.money_cost.sum() / 1e3, "late_count_cost": lt.count_cost.sum(),
                         **wp})
        per_seed = pd.DataFrame(rows)
        tables["D1_per_seed"] = per_seed
        # paired contrasts: every configuration of a seed sees the same stream and the same analyst, report and
        # complaint draws, so the per-seed difference is the comparison. Three seeds: a range, not a test.
        pairs = (("oracle", "no_retrain"), ("bank_delay30_matured", "no_retrain"), ("implicit_negative", "oracle"),
                 ("flagged_only", "no_retrain"), ("flagged_only", "oracle"), ("bank_delay30", "oracle"),
                 ("bank_delay30", "bank_delay30_matured"), ("bank_delay30_matured", "oracle"),
                 ("bank_delay7", "bank_delay30"), ("bank_delay60", "bank_delay30"), ("oracle_unlimited", "oracle"),
                 ("bank_delay30_unlimited_audit1", "bank_delay30_unlimited"),
                 ("bank_delay30_matured_unlimited_audit1", "bank_delay30_matured_unlimited"),
                 ("bank_delay30_matured_unlimited", "bank_delay30_matured"),
                 ("bank_delay30_noconfirm", "bank_delay30"), ("bank_delay30_provisional", "bank_delay30"),
                 ("bank_delay30_noconfirm", "oracle"), ("bank_delay30_provisional", "oracle"),
                 ("bank_delay30_provisional_noconfirm", "oracle"))
        cols = (("late_novel_stopped", 3), ("late_false_declines", 0), ("late_money_cost_k", 0),
                ("late_count_cost", 0))
        tables["D1_paired"] = paired_seed_table(per_seed, pairs, cols)
        for rec in tables["D1_paired"].to_dict("records"):
            for col in ("late_novel_stopped", "late_false_declines"):
                head[f"d1_paired_{col}_{rec['a']}_minus_{rec['b']}"] = (rec[f"diff_{col}"], rec[f"diff_{col}_lo"],
                                                                        rec[f"diff_{col}_hi"])
    p = dyn / "d1_retrains.csv"
    if p.exists():
        t = pd.concat([pd.read_csv(f) for f in (p, dyn / "d3_retrains.csv") if f.exists()],
                      ignore_index=True)
        tables["D1_retrains"] = (t.groupby("config", sort=False)
                                 .agg(retrains=("day", "count"), wrong_labels=("wrong_labels", "mean"),
                                      deployed_rows=("deployed_rows", "mean"),
                                      deployed_frauds=("deployed_frauds", "mean")).reset_index())
        tables["D1_wrong_labels_curve"] = (t.groupby(["config", "day"]).wrong_labels.mean().unstack("day")
                                           .reset_index())
        # the operating points each retrain chose: the raw threshold and the review band, per seed
        t["band_lo"] = [json.loads(b)[0] if isinstance(b, str) else np.nan for b in t.band]
        t["band_hi"] = [json.loads(b)[1] if isinstance(b, str) else np.nan for b in t.band]
        tables["D1_threshold_curve"] = (t.pivot_table(index=["config", "seed"], columns="day", values="threshold")
                                        .round(4).reset_index())
        tables["D1_band_curve"] = (t.groupby(["config", "day"])[["band_lo", "band_hi"]].mean().round(4)
                                   .reset_index())
        tables["D1_wrong_labels_per_seed"] = (t[t.day == t.day.max()]
                                              .pivot_table(index="config", columns="seed", values="wrong_labels")
                                              .reset_index())
        last = t[t.day == t.day.max()]
        for cfg, x in last.groupby("config"):
            head[f"d1_wrong_labels_day{int(t.day.max())}_{cfg}"] = tci(x.wrong_labels)
            head[f"d1_labelled_frauds_day{int(t.day.max())}_{cfg}"] = tci(x.frauds)
            head[f"d1_true_frauds_day{int(t.day.max())}_{cfg}"] = tci(x.true_frauds)
    p3 = dyn / "d3_runs.csv"
    if p3.exists() and (dyn / "d1_runs.csv").exists():
        d3 = pd.read_csv(p3)
        d1 = pd.read_csv(dyn / "d1_runs.csv")
        # the reruns are deterministic copies of d1 configurations: their shared columns must agree exactly
        shared = ["seed", "window_start", "n", "frauds", "reviews", "false_declines", "frauds_executed"]
        checks = []
        for rerun, orig in (("bank_delay7_rerun", "bank_delay7"), ("flagged_only_rerun", "flagged_only")):
            a_ = d3[d3.config == rerun][shared].sort_values(["seed", "window_start"])
            b_ = d1[(d1.config == orig) & d1.seed.isin(a_.seed.unique())][shared].sort_values(["seed", "window_start"])
            same = a_.shape == b_.shape and bool(np.array_equal(a_.to_numpy(float), b_.to_numpy(float)))
            checks.append({"rerun": rerun, "original": orig, "seeds": ",".join(map(str, sorted(a_.seed.unique()))),
                           "rows": len(a_), "identical": same})
        tables["D3_reproducibility"] = pd.DataFrame(checks)
        diag = ["false_declines", "legit_auto_declined", "reviews", "ood_rate", "novel_ood", "novel_reviewed",
                "novel_mean_p_cal", "legit_mean_p_cal"]
        tables["D3_diagnostics"] = (d3.groupby(["config", "window_start"])[diag].mean().reset_index())
        late = d3[d3.window_start >= 144]
        for cfg, x in late.groupby("config"):
            head[f"d1_late_false_declines_{cfg}"] = tci(x.groupby("seed").false_declines.sum())
        # the 2 x 2 on the label process (d1's bank_delay30 is the cell with both ingredients), per seed
        both = pd.concat([d1[d1.config.isin(["bank_delay30", "oracle"])], d3], ignore_index=True)
        both = both[~both.config.str.endswith("_rerun")]
        cell = {"bank_delay30": ("fraud after 7 days", "unlabelled for 60 days"),
                "bank_delay30_noconfirm": ("unlabelled", "unlabelled for 60 days"),
                "bank_delay30_provisional": ("fraud after 7 days", "legitimate at once, corrected"),
                "bank_delay30_provisional_noconfirm": ("unlabelled", "legitimate at once, corrected"),
                "oracle": ("true label at once", "true label at once")}
        rows = []
        for (cfg, seed), x in both.groupby(["config", "seed"]):
            lt, wp = x[x.window_start >= 144], window_peaks(x)
            rows.append({"config": cfg, "undisputed_decline": cell[cfg][0], "allowed_no_news": cell[cfg][1],
                         "seed": seed, "first_window_false_declines": int(x[x.window_start == 60].false_declines.sum()),
                         "peak_window_false_declines": wp.pop("peak_window_false_declines"),
                         "late_false_declines": int(lt.false_declines.sum()),
                         "late_reviews": int(lt.reviews.sum()),
                         "late_novel_stopped": lt.merchant_collusion_stopped.sum()
                         / max(lt.merchant_collusion_frauds.sum(), 1), **wp})
        tables["D3_two_by_two"] = pd.DataFrame(rows)
    p = dyn / "d4_runs.csv"
    if p.exists():
        # the cube with retraining in the loop: capacity x analyst accuracy x label delay, whole deployment
        # (days 60-239), mean and t-interval over the seeds (three: a range). Costs are from sampled verdicts.
        r = pd.read_csv(p)
        r["capacity"] = r["capacity"].fillna(np.inf)
        r["label_delay"] = np.where(r.regime == "oracle", 0, r.delay)
        rows, seed_rows = [], []
        for (cap, acc, lag), x in r.groupby(["capacity", "accuracy", "label_delay"]):
            g_ = x.groupby("seed")
            per = pd.DataFrame({
                "loss_share": g_.fraud_loss.sum() / g_.fraud_value.sum(),
                "fraud_loss": g_.fraud_loss.sum(), "false_declines": g_.false_declines.sum(),
                "decline_cost": g_.decline_cost.sum(), "review_cost": g_.review_cost.sum(),
                "friction_cost": g_.friction_cost.sum(), "money_cost": g_.money_cost.sum(),
                "count_cost": g_.count_cost.sum(), "reviews": g_.reviews.sum(),
                "novel_stopped": g_.merchant_collusion_stopped.sum() / g_.merchant_collusion_frauds.sum(),
                "base_stopped": g_.base_stopped.sum() / g_.base_frauds.sum()})
            rows.append({"capacity": cap, "accuracy": acc, "label_delay": lag, "seeds": len(per),
                         "loss_share": fmt(*tci(per.loss_share), pct=True, digits=1),
                         "fraud_loss_k": fmt(*tci(per.fraud_loss), scale=1e3),
                         "false_declines": fmt(*tci(per.false_declines)),
                         "decline_cost_k": fmt(*tci(per.decline_cost), scale=1e3, digits=1),
                         "review_cost_k": fmt(*tci(per.review_cost), scale=1e3, digits=1),
                         "friction_cost_k": fmt(*tci(per.friction_cost), scale=1e3, digits=1),
                         "money_cost_k": fmt(*tci(per.money_cost), scale=1e3),
                         "count_cost": fmt(*tci(per.count_cost)),
                         "novel_stopped": fmt(*tci(per.novel_stopped), pct=True, digits=0),
                         "base_stopped": fmt(*tci(per.base_stopped), pct=True, digits=0)})
            for seed, v in per.iterrows():
                seed_rows.append({"capacity": cap, "accuracy": acc, "label_delay": lag, "seed": seed,
                                  **v.round(4).to_dict()})
            key = f"d4_cap{cap}_acc{acc}_L{lag}"
            head[f"{key}_money_cost"] = tci(per.money_cost)
            head[f"{key}_loss_share"] = tci(per.loss_share)
            head[f"{key}_false_declines"] = tci(per.false_declines)
        tables["D4_cube"] = pd.DataFrame(rows)
        ps = pd.DataFrame(seed_rows)
        tables["D4_per_seed"] = ps
        # main effects, paired within seed: each factor's levels averaged over the other two factors
        rows = []
        for factor in ("capacity", "accuracy", "label_delay"):
            m_ = ps.groupby([factor, "seed"])[["money_cost", "count_cost", "loss_share", "false_declines",
                                               "novel_stopped"]].mean()
            levels = sorted(ps[factor].unique())
            for lev in levels[1:]:
                d = m_.loc[lev] - m_.loc[levels[0]]
                rec = {"factor": factor, "level": lev, "vs": levels[0], "seeds": len(d)}
                for col, scale, digits in (("money_cost", 1e3, 0), ("count_cost", 1, 0), ("loss_share", 0.01, 2),
                                           ("false_declines", 1, 0), ("novel_stopped", 0.01, 1)):
                    mm, lo, hi = tci(d[col].to_numpy(float) / scale)
                    rec[f"diff_{col}"] = f"{mm:,.{digits}f} [{lo:,.{digits}f}, {hi:,.{digits}f}]"
                    rec[f"diff_{col}_per_seed"] = " / ".join(f"{v:,.{digits}f}" for v in d[col].to_numpy(float) / scale)
                rows.append(rec)
        tables["D4_main_effects"] = pd.DataFrame(rows)
        # the same contrasts cell by cell (the other two factors and the seed held fixed): in how many of the 27
        # paired cells does the outcome fall, stay or rise, and by how much
        key = {"capacity": ["accuracy", "label_delay", "seed"], "accuracy": ["capacity", "label_delay", "seed"],
               "label_delay": ["capacity", "accuracy", "seed"]}
        rows = []
        for factor, hi_, lo_ in (("capacity", 0.01, 0.005), ("capacity", np.inf, 0.01), ("accuracy", 0.9, 0.75),
                                 ("accuracy", 1.0, 0.9), ("label_delay", 30, 0), ("label_delay", 60, 0),
                                 ("label_delay", 60, 30)):
            for col in ("money_cost", "count_cost", "false_declines", "novel_stopped", "loss_share"):
                d = (ps[ps[factor] == hi_].set_index(key[factor])[col]
                     - ps[ps[factor] == lo_].set_index(key[factor])[col])
                rows.append({"factor": factor, "level": hi_, "vs": lo_, "outcome": col, "cells": len(d),
                             "lower": int((d < 0).sum()), "equal": int((d == 0).sum()),
                             "higher": int((d > 0).sum()), "min": d.min(), "median": d.median(), "max": d.max(),
                             "mean": d.mean()})
        tables["D4_cell_contrasts"] = pd.DataFrame(rows)
        # legitimate transactions declined automatically (not by an analyst) per 28-day window: the signature of a
        # refit that has learned from its own wrong declines (6.8), by analyst accuracy and label delay
        auto = (r.groupby(["accuracy", "label_delay", "capacity", "seed", "window_start"]).legit_auto_declined.sum()
                .reset_index())
        # here the maximum is over every window, the final 12-day one included as a raw (unscaled) count, so a run
        # whose worst days are the last twelve is understated, never overstated
        worst = auto.groupby(["accuracy", "label_delay", "capacity", "seed"]).legit_auto_declined.max().reset_index()
        tables["D4_auto_declines"] = (worst.pivot_table(index=["accuracy", "label_delay", "capacity"],
                                                        columns="seed", values="legit_auto_declined")
                                      .rename(columns=lambda c: f"worst_window_seed{c}").reset_index())
        d1p = dyn / "d1_runs.csv"
        if d1p.exists():
            # two cells of the cube are d1 configurations under another name: they must agree exactly
            d1 = pd.read_csv(d1p)
            shared = ["seed", "window_start", "n", "frauds", "reviews", "false_declines", "frauds_executed",
                      "fraud_loss", "money_cost", "merchant_collusion_stopped"]
            checks = []
            for cell, orig in (("cap0.01_acc0.9_L0", "oracle"), ("capinf_acc0.9_L0", "oracle_unlimited")):
                a_ = r[r.config == cell][shared].sort_values(["seed", "window_start"])
                b_ = d1[d1.config == orig][shared].sort_values(["seed", "window_start"])
                same = a_.shape == b_.shape and bool(np.array_equal(a_.to_numpy(float), b_.to_numpy(float)))
                checks.append({"cube_cell": cell, "d1_config": orig, "rows": len(a_), "columns": len(shared),
                               "identical": same})
            tables["D4_reproducibility"] = pd.DataFrame(checks)
    p = dyn / "d6_runs.csv"
    if p.exists():
        # the mechanism check for the cube cell with 75% analysts and a 30-day maturity (see dynamic_labels.py)
        r6 = pd.read_csv(p)
        rows = []
        for (cfg, seed), x in r6.groupby(["config", "seed"], sort=False):
            lt = x[x.window_start >= 144]
            rows.append({"config": cfg, "seed": seed, "false_declines": int(x.false_declines.sum()),
                         "auto_declines_first_window": int(x[x.window_start == 60].legit_auto_declined.sum()),
                         "auto_declines_worst_window": int(x.legit_auto_declined.max()),
                         "auto_declines_late": int(lt.legit_auto_declined.sum()),
                         "novel_stopped": (x.merchant_collusion_stopped.sum()
                                           / max(x.merchant_collusion_frauds.sum(), 1)),
                         "loss_share": x.fraud_loss.sum() / max(x.fraud_value.sum(), 1),
                         "money_cost_k": x.money_cost.sum() / 1e3, "count_cost": x.count_cost.sum()})
        tables["D6_confirm_declines"] = pd.DataFrame(rows)
        p4 = dyn / "d4_runs.csv"
        if p4.exists():
            r4 = pd.read_csv(p4)
            shared = ["seed", "window_start", "n", "frauds", "reviews", "false_declines", "frauds_executed",
                      "fraud_loss", "money_cost", "legit_auto_declined"]
            a_ = r6[r6.config == "acc0.75_L30_confirm"][shared].sort_values(["seed", "window_start"])
            b_ = r4[(r4.config == "cap0.01_acc0.75_L30") & r4.seed.isin(a_.seed.unique())][shared]
            b_ = b_.sort_values(["seed", "window_start"])
            tables["D6_reproducibility"] = pd.DataFrame([{
                "rerun": "acc0.75_L30_confirm", "cube_cell": "cap0.01_acc0.75_L30", "rows": len(a_),
                "columns": len(shared),
                "identical": a_.shape == b_.shape and bool(np.array_equal(a_.to_numpy(float), b_.to_numpy(float)))}])
    for part, pre in (("d2", "D2"), ("d5", "D5")):  # adaptive fraudsters chasing approvals (d2) or money (d5)
        p = dyn / f"{part}_runs.csv"
        if p.exists():
            r = pd.read_csv(p)
            rows, seed_rows = [], []
            arch = ("base", "partial_drain", "small_amounts", "merchant_collusion")
            for cfg, x in r.groupby("config", sort=False):
                late = x[x.window_start >= 144].groupby("seed")
                first = x[x.window_start == 60].groupby("seed")  # the first window: the mix has barely moved
                rows.append({"config": cfg, "seeds": x.seed.nunique(),
                             "executed_share_first_window": fmt(*tci(first.frauds_executed.sum() / first.frauds.sum()),
                                                                pct=True, digits=0),
                             "executed_share_late": fmt(*tci(late.frauds_executed.sum() / late.frauds.sum()), pct=True,
                                                        digits=0),
                             "loss_share_first_window": fmt(*tci(first.fraud_loss.sum() / first.fraud_value.sum()),
                                                            pct=True, digits=0),
                             "loss_share_late": fmt(*tci(late.fraud_loss.sum() / late.fraud_value.sum()), pct=True,
                                                    digits=0),
                             "fraud_value_late_k": fmt(*tci(late.fraud_value.sum()), scale=1e3),
                             "fraud_loss_late_k": fmt(*tci(late.fraud_loss.sum()), scale=1e3),
                             "frauds_executed_late": f"{late.frauds_executed.sum().mean():.0f}",
                             "false_declines_late": f"{late.false_declines.sum().mean():.0f}",
                             "reviews_late": f"{late.reviews.sum().mean():.0f}",
                             "money_cost_late_k": fmt(*tci(late.money_cost.sum()), scale=1e3),
                             "count_cost_late": fmt(*tci(late.count_cost.sum()))})
                head[f"{part}_late_loss_share_{cfg}"] = tci(late.fraud_loss.sum() / late.fraud_value.sum())
                head[f"{part}_late_executed_share_{cfg}"] = tci(late.frauds_executed.sum() / late.frauds.sum())
                head[f"{part}_late_money_cost_{cfg}"] = tci(late.money_cost.sum())
                head[f"{part}_late_count_cost_{cfg}"] = tci(late.count_cost.sum())
                for seed, lt in x[x.window_start >= 144].groupby("seed"):
                    rec = {"config": cfg, "seed": seed, "late_frauds": int(lt.frauds.sum()),
                           "late_executed_share": lt.frauds_executed.sum() / max(lt.frauds.sum(), 1),
                           "late_loss_share": lt.fraud_loss.sum() / max(lt.fraud_value.sum(), 1),
                           "late_fraud_loss_k": lt.fraud_loss.sum() / 1e3,
                           "late_false_declines": int(lt.false_declines.sum()),
                           "late_money_cost_k": lt.money_cost.sum() / 1e3, "late_count_cost": lt.count_cost.sum()}
                    for a_ in arch:
                        nf = lt[f"{a_}_frauds"].sum()
                        rec[f"{a_}_frauds"] = int(nf)
                        rec[f"{a_}_executed_share"] = 1 - lt[f"{a_}_stopped"].sum() / nf if nf else float("nan")
                    seed_rows.append(rec)
            tables[f"{pre}_adaptive"] = pd.DataFrame(rows)
            tables[f"{pre}_per_seed"] = pd.DataFrame(seed_rows)
            tables[f"{pre}_loss_share_curve"] = (r.groupby(["config", "window_start"])
                                             .apply(lambda x: x.fraud_loss.sum() / max(x.fraud_value.sum(), 1),
                                                    include_groups=False).unstack("window_start").reset_index())
            tables[f"{pre}_executed_share_curve"] = (r.groupby(["config", "window_start"])
                                                 .apply(lambda x: x.frauds_executed.sum() / max(x.frauds.sum(), 1),
                                                        include_groups=False).unstack("window_start").reset_index())
            pairs = (("deployed_risk_oracle", "threshold_oracle"), ("expected_loss_oracle", "threshold_oracle"),
                     ("deployed_risk_matured", "threshold_matured"), ("expected_loss_matured", "threshold_matured"),
                     ("deployed_risk_oracle", "deployed_risk_no_retrain"),
                     ("deployed_risk_matured", "deployed_risk_no_retrain"),
                     ("deployed_risk_matured", "deployed_risk_oracle"), ("threshold_matured", "threshold_oracle"),
                     ("expected_loss_matured", "expected_loss_oracle"),
                     ("expected_loss_oracle", "deployed_risk_oracle"),
                     ("expected_loss_matured", "deployed_risk_matured"),
                     ("escalate_risk_oracle", "deployed_risk_oracle"),
                     ("escalate_risk_matured", "deployed_risk_matured"),
                     ("escalate_risk_oracle", "threshold_oracle"), ("escalate_risk_matured", "threshold_matured"))
            cols = (("late_executed_share", 3), ("late_loss_share", 3), ("late_money_cost_k", 0),
                    ("late_count_cost", 0), ("late_false_declines", 0))
            tables[f"{pre}_paired"] = paired_seed_table(tables[f"{pre}_per_seed"], pairs, cols)
            # the whole deployment (days 60-239): when the fraudsters find what works differs between seeds and
            # objectives, so a fixed late period catches some runs before and some after the model has learned it
            whole = []
            for (cfg, seed), x in r.groupby(["config", "seed"], sort=False):
                whole.append({"config": cfg, "seed": seed, "frauds": int(x.frauds.sum()),
                              "executed_share": x.frauds_executed.sum() / max(x.frauds.sum(), 1),
                              "fraud_value_k": x.fraud_value.sum() / 1e3, "fraud_loss_k": x.fraud_loss.sum() / 1e3,
                              "loss_share": x.fraud_loss.sum() / max(x.fraud_value.sum(), 1),
                              "false_declines": int(x.false_declines.sum()), "reviews": int(x.reviews.sum()),
                              "money_cost_k": x.money_cost.sum() / 1e3, "count_cost": x.count_cost.sum()})
            whole = pd.DataFrame(whole)
            tables[f"{pre}_whole_per_seed"] = whole
            cols = (("executed_share", 3), ("loss_share", 3), ("fraud_value_k", 0), ("fraud_loss_k", 0),
                    ("money_cost_k", 0), ("count_cost", 0), ("false_declines", 0))
            tables[f"{pre}_whole_paired"] = paired_seed_table(whole, pairs, cols)
            for rec in tables[f"{pre}_whole_paired"].to_dict("records"):
                for col in ("money_cost_k", "count_cost", "loss_share"):
                    head[f"{part}_whole_{col}_{rec['a']}_minus_{rec['b']}"] = (
                        rec[f"diff_{col}"], rec[f"diff_{col}_lo"], rec[f"diff_{col}_hi"])
            for cfg, x in whole.groupby("config"):
                head[f"{part}_whole_money_cost_k_{cfg}"] = tci(x.money_cost_k)
                head[f"{part}_whole_loss_share_{cfg}"] = tci(x.loss_share)
                head[f"{part}_whole_executed_share_{cfg}"] = tci(x.executed_share)
        p = dyn / f"{part}_mix.csv"
        if p.exists():
            m = pd.read_csv(p)
            last = m[m.period_start == m.period_start.max()]
            arch = ["base", "partial_drain", "small_amounts", "merchant_collusion"]
            tables[f"{pre}_final_mix"] = last.groupby("config")[arch].mean().round(3).reset_index()
            tables[f"{pre}_final_mix_per_seed"] = last[["config", "seed", *arch]].round(3)
            tables[f"{pre}_mix_curve"] = m.groupby(["config", "period_start"])[arch].mean().round(3).reset_index()
    return tables


def record(head: dict, boots: list) -> None:
    from fraud_detection import tracking

    static = RES / "static"
    meta = json.loads((static / "meta.json").read_text())
    ci = {k: [v[1], v[2]] for k, v in head.items() if isinstance(v, tuple | list) and len(v) == 3}
    metrics = {k: v[0] for k, v in head.items() if isinstance(v, tuple | list) and len(v) == 3}
    tracking.record("static_policy_comparison", study="a06-operations", dataset="synthetic_paysim",
                    dataset_fingerprint="fresh synth.generate months, seeds 1001-1007 (base), 2001-2003 (surge), "
                                        "3001-3003 (novel); 300,000 rows each",
                    split="fresh months (never used for fitting or selection)", seeds=list(range(1001, 1008)),
                    config=meta, model="models/best.joblib (hist_gradient_boosting, deployed bundle)",
                    defense="deployed rule and alternatives", metrics={k: v for k, v in metrics.items()
                                                                       if not k.startswith(DYNAMIC_KEYS)},
                    ci={k: v for k, v in ci.items() if not k.startswith(DYNAMIC_KEYS)},
                    runtime_s=meta.get("runtime_s"),
                    artifacts=[static / "grid.csv.gz", static / "composition.csv", static / "daily.csv.gz",
                               static / "novel.csv", static / "latency.csv", OUT / "T3_paired.csv",
                               OUT / "headline.json"],
                    notes=f"{len(boots)} paired day-block bootstrap cost ratios are in summary/T3_paired.csv; "
                          "expected costs over analyst verdicts; synthetic data only. Run on branch "
                          "sprint/a06-operations-r2 (before the merge with worktree-sprint); a rerun at the merged "
                          "head gave files with identical content (docs/operational_realism_audit.md, 6.11)")
    dyn = RES / "dynamic"
    if (dyn / "d1_runs.csv").exists():
        meta_path = dyn / "d1_meta.json" if (dyn / "d1_meta.json").exists() else dyn / "meta.json"
        dm = json.loads(meta_path.read_text())
        tracking.record("dynamic_label_regimes", study="a06-operations", dataset="synthetic_paysim",
                        dataset_fingerprint="ops_sim.base_stream: 240 days x 2,000 rows/day, synth.generate months "
                                            "with seeds 10000*(seed+1)+m",
                        split="time-ordered stream; retrain every 14 days on labels known that day",
                        seeds=dm.get("seeds", []), config=dm, model="hist_gradient_boosting (refitted)",
                        attack="merchant_collusion from day 90 on 50% of frauds",
                        metrics={k: v[0] for k, v in head.items() if k.startswith("d1_")},
                        ci={k: [v[1], v[2]] for k, v in head.items() if k.startswith("d1_")},
                        artifacts=[f for f in (dyn / "d1_runs.csv", dyn / "d1_retrains.csv", dyn / "d3_runs.csv",
                                               dyn / "d3_retrains.csv", OUT / "D1_per_seed.csv",
                                               OUT / "D1_paired.csv", OUT / "D3_two_by_two.csv") if f.exists()],
                        notes="parts d1 (label regimes) and d3 (2 x 2 on the label process, deterministic reruns); "
                              "three seeds, so every interval is a range; synthetic data only. " + FIRST_SET)
    for part, name, attack, note in (
            ("d2", "dynamic_adaptive_fraudsters", "fraud mix re-weighted every 14 days towards the archetypes that "
             "got through (exponential weights, eta 4, 5% exploration)", "adaptive fraudsters; four policies under "
             "instant and matured bank labels, and the deployed rule never retrained"),
            ("d5", "dynamic_money_seeking_fraudsters", "fraud mix re-weighted every 14 days towards the archetypes "
             "that took the most money per attempt (exponential weights, eta 4, 5% exploration)",
             "adaptive fraudsters chasing money instead of approvals"),
            ("d4", "dynamic_capacity_accuracy_delay", "merchant_collusion from day 90 on 50% of frauds",
             "review capacity x analyst accuracy x label delay with retraining in the loop")):
        if (dyn / f"{part}_runs.csv").exists():
            dm = json.loads((dyn / f"{part}_meta.json").read_text())
            keys = [k for k in head if k.startswith(f"{part}_")]
            tracking.record(name, study="a06-operations", dataset="synthetic_paysim",
                            dataset_fingerprint="ops_sim.base_stream: 240 days x 2,000 rows/day, synth.generate "
                                                "months with seeds 10000*(seed+1)+m",
                            split="time-ordered stream; retrain every 14 days on labels known that day",
                            seeds=dm.get("seeds", []), config=dm, model="hist_gradient_boosting (refitted)",
                            attack=attack, metrics={k: head[k][0] for k in keys},
                            ci={k: [head[k][1], head[k][2]] for k in keys},
                            artifacts=[f for f in (dyn / f"{part}_runs.csv", dyn / f"{part}_retrains.csv",
                                                   dyn / f"{part}_mix.csv") if f.exists()],
                            notes=note + "; three seeds, so every interval is a range; synthetic data only. "
                                  + FIRST_SET)


def record_variant(head: dict, variant: str, tables: dict) -> None:
    """One registry record for a second set of dynamic runs (every part, rerun at the commit recorded)."""
    from fraud_detection import tracking

    dyn, out = RES / f"dynamic_{variant}", RES / f"summary_{variant}"
    metrics = {k: v[0] for k, v in head.items() if isinstance(v, tuple | list) and len(v) == 3}
    ci = {k: [v[1], v[2]] for k, v in head.items() if isinstance(v, tuple | list) and len(v) == 3}
    runs = out / "REPLICATION_runs.csv"
    if runs.exists():
        r = pd.read_csv(runs)
        metrics["runs_in_both_sets"] = int(r.runs_in_both.sum())
        metrics["runs_identical_to_first_set"] = int(r.identical.sum())
    d6 = tables.get("D6_confirm_declines")
    if d6 is not None:
        for cfg, x in d6.groupby("config"):
            metrics[f"d6_{cfg}_auto_declines_worst_window"] = float(x.auto_declines_worst_window.mean())
            ci[f"d6_{cfg}_auto_declines_worst_window"] = [float(x.auto_declines_worst_window.min()),
                                                           float(x.auto_declines_worst_window.max())]
    dm = json.loads((dyn / "d4_meta.json").read_text())
    tracking.record(f"dynamic_second_set_{variant}_head", study="a06-operations", dataset="synthetic_paysim",
                    dataset_fingerprint="ops_sim.base_stream: 240 days x 2,000 rows/day, synth.generate months with "
                                        "seeds 10000*(seed+1)+m",
                    split="time-ordered stream; retrain every 14 days on labels known that day",
                    seeds=dm.get("seeds", []), config=dm, model="hist_gradient_boosting (refitted)",
                    attack="merchant_collusion from day 90 (d1, d3, d4, d6); adaptive fraudsters (d2, d5)",
                    metrics=metrics, ci=ci,
                    artifacts=sorted(dyn.glob("d*_runs.csv")) + [out / "REPLICATION.csv", runs],
                    notes="every dynamic part (d1-d6) run again after the merge with worktree-sprint, which changed "
                          "sequence.add_history and calibration.selective_table; the d6 intervals are the range over "
                          "three seeds; other intervals are t-intervals over three seeds (a range); synthetic data "
                          "only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--variant", default=None, help="analyse dynamic_<variant>/ into summary_<variant>/ (dynamic only)")
    a = p.parse_args()
    head: dict = {}
    if a.variant:
        # a second set of dynamic runs (e.g. `dynamic_merged`, the replication after the merge with the sprint
        # branch): the same dynamic tables from that folder, written to summary_<variant>/; nothing is recorded
        out = RES / f"summary_{a.variant}"
        out.mkdir(parents=True, exist_ok=True)
        tables = dynamic_tables(head, RES / f"dynamic_{a.variant}")
        for name, t in tables.items():
            t.to_csv(out / f"{name}.csv", index=False)
        (out / "headline.json").write_text(json.dumps({k: list(v) if isinstance(v, tuple) else v
                                                       for k, v in head.items()}, indent=2))
        print(f"{len(tables)} tables written to {out}")
        if a.record:
            record_variant(head, a.variant, tables)
            print("recorded")
        return
    OUT.mkdir(parents=True, exist_ok=True)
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
