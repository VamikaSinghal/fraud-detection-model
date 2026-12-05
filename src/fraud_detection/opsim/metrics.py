"""Cost model and metrics, per day and per run.

Cost model (units: one false decline = 1; `CostConfig` holds the values and their sources):

    total = c_fn x frauds approved                      (fraud loss, the repository's 10:1 convention)
          + c_fp x legitimate transactions declined     (automatically, by a reviewer, or by the overflow rule)
          + c_review x cases reviewed                   (analyst time)
          + c_hold_hour x hours legitimate payments were held
          + c_label x post-hoc audit labels
          + c_churn x customers who left

`fraud_loss_amount` is also reported in currency (the PaySim amounts of approved frauds); it is not in `total` so
that one large ticket does not decide a comparison, but the report checks the ranking with it.

Groupings used in the report: operating cost = review + audit-label cost; friction cost = declines + holds + churn;
fraud cost = c_fn x missed frauds. A fraud counts as caught when it is declined by any route (automatically, by a
reviewer, or by an overflow decline); a held fraud that is later approved counts as missed. Daily metrics are
attributed to the day the transaction arrived, except workload (reviews done, overflow, waits), which belongs to the
day the work happened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.opsim.config import SimConfig

AUTO_APPROVE, AUTO_DECLINE, REVIEW_APPROVE, REVIEW_DECLINE, OVERFLOW_APPROVE, OVERFLOW_DECLINE, SKIPPED = range(7)
APPROVED = (AUTO_APPROVE, REVIEW_APPROVE, OVERFLOW_APPROVE)
DECLINED = (AUTO_DECLINE, REVIEW_DECLINE, OVERFLOW_DECLINE)
HELD = (REVIEW_APPROVE, REVIEW_DECLINE, OVERFLOW_APPROVE, OVERFLOW_DECLINE)
REVIEWED = (REVIEW_APPROVE, REVIEW_DECLINE)


def _bincount(day: np.ndarray, mask: np.ndarray, n: int, weights=None) -> np.ndarray:
    w = None if weights is None else np.asarray(weights, float)[mask]
    return np.bincount(day[mask], weights=w, minlength=n)[:n]


def daily_table(cfg: SimConfig, tx: dict, day_log: list[dict]) -> pd.DataFrame:
    n = cfg.days
    lg, fr = tx["legit"], tx["fraud"]
    lday, lo = lg["day"].astype(int), lg["outcome"]
    fday, fo = fr["day"].astype(int), fr["outcome"]
    occurred = lo != SKIPPED
    d = pd.DataFrame({"day": np.arange(n)})
    d["legit"] = _bincount(lday, occurred, n)
    d["legit_skipped"] = _bincount(lday, lo == SKIPPED, n)
    d["frauds"] = _bincount(fday, np.ones(len(fday), bool), n)
    d["novel_frauds"] = _bincount(fday, fr["novel"], n)
    d["fraud_caught"] = _bincount(fday, np.isin(fo, DECLINED), n)
    d["fraud_missed"] = _bincount(fday, np.isin(fo, APPROVED), n)
    d["fraud_loss_amount"] = _bincount(fday, np.isin(fo, APPROVED), n, fr["amount"])
    d["novel_caught"] = _bincount(fday, np.isin(fo, DECLINED) & fr["novel"], n)
    d["legit_declined"] = _bincount(lday, np.isin(lo, DECLINED), n)
    d["legit_declined_auto"] = _bincount(lday, lo == AUTO_DECLINE, n)
    d["legit_declined_review"] = _bincount(lday, lo == REVIEW_DECLINE, n)
    d["legit_declined_overflow"] = _bincount(lday, lo == OVERFLOW_DECLINE, n)
    d["legit_held"] = _bincount(lday, np.isin(lo, HELD), n)
    d["legit_hold_hours"] = _bincount(lday, np.isin(lo, HELD), n, lg["wait"])
    d["sent_to_review"] = _bincount(lday, np.isin(lo, HELD), n) + _bincount(fday, np.isin(fo, HELD), n)
    d["fraud_held"] = _bincount(fday, np.isin(fo, HELD), n)
    # workload, by the day the work happened
    d["reviews_done"] = [tx["reviewed_by_day"].get(i, 0) for i in range(n)]
    d["capacity"] = tx["capacity"]
    d["utilisation"] = d["reviews_done"] / tx["capacity"]
    res_day_l = np.where(np.isnan(lg["resolve_time"]), -1, lg["resolve_time"] // 24).astype(int)
    res_day_f = np.where(np.isnan(fr["resolve_time"]), -1, fr["resolve_time"] // 24).astype(int)
    for name, codes in (("overflow_approved", (OVERFLOW_APPROVE,)), ("overflow_declined", (OVERFLOW_DECLINE,))):
        ml, mf = np.isin(lo, codes) & (res_day_l >= 0), np.isin(fo, codes) & (res_day_f >= 0)
        d[name] = (np.bincount(np.clip(res_day_l[ml], 0, n - 1), minlength=n)[:n]
                   + np.bincount(np.clip(res_day_f[mf], 0, n - 1), minlength=n)[:n])
    waits = np.concatenate([lg["wait"][np.isin(lo, REVIEWED)], fr["wait"][np.isin(fo, REVIEWED)]])
    wdays = np.concatenate([res_day_l[np.isin(lo, REVIEWED)], res_day_f[np.isin(fo, REVIEWED)]])
    wf = pd.DataFrame({"day": np.clip(wdays, 0, n - 1), "wait": waits}).groupby("day")["wait"]
    d["mean_wait_hours"] = d["day"].map(wf.mean()).astype(float)
    d["p95_wait_hours"] = d["day"].map(wf.quantile(0.95)).astype(float)
    labels = tx["labels"]
    arr_day = (labels["arrival"].to_numpy() // 24).astype(int)
    d["labels_arrived"] = np.bincount(np.clip(arr_day, 0, n - 1), minlength=n)[:n] if len(labels) else 0
    d["audit_labels"] = tx["audit_labels"][:n]
    log = pd.DataFrame(day_log).drop(columns=["weights"], errors="ignore")
    d = d.merge(log, on="day", how="left")
    c = cfg.costs
    d["cost_fraud"] = c.c_fn * d["fraud_missed"]
    d["cost_declines"] = c.c_fp * d["legit_declined"]
    d["cost_reviews"] = c.c_review * d["reviews_done"]
    d["cost_holds"] = c.c_hold_hour * d["legit_hold_hours"]
    d["cost_labels"] = c.c_label * d["audit_labels"]
    churn_days = tx["churn_day"][tx["churn_day"] >= 0]
    d["churned"] = np.bincount(np.clip(churn_days - 1, 0, n - 1), minlength=n)[:n]  # churn caused that day
    d["cost_churn"] = c.c_churn * d["churned"]
    d["cost_total"] = d[["cost_fraud", "cost_declines", "cost_reviews", "cost_holds", "cost_labels",
                         "cost_churn"]].sum(axis=1)
    d["recall"] = d["fraud_caught"] / d["frauds"].where(d["frauds"] > 0)
    return d


def _first_day(days: np.ndarray, start: int) -> int | None:
    after = days[days >= start]
    return int(after.min() - start) if len(after) else None


def novel_detection(cfg: SimConfig, tx: dict, daily: pd.DataFrame) -> dict:
    """Time to detect each novel wave, four ways (days after the wave starts; None = not within the horizon)."""
    out = {}
    fr, labels = tx["fraud"], tx["labels"]
    for wave in cfg.drift.novel_waves():
        s = wave.start_day
        nv = fr["novel"] & (fr["strategy"] == wave.strategy)
        caught_days = fr["day"][nv & np.isin(fr["outcome"], DECLINED)]
        fraud_refs = set(np.where(nv)[0] + len(tx["legit"]["outcome"]))
        lab = labels[(labels["label"] == 1) & labels["ref"].isin(fraud_refs)] if len(labels) else labels
        label_days = (lab["arrival"].to_numpy() // 24).astype(int) if len(lab) else np.zeros(0, int)
        per_day = pd.DataFrame({"day": fr["day"][nv], "caught": np.isin(fr["outcome"][nv], DECLINED)})
        g = per_day.groupby("day")["caught"].agg(["sum", "count"]).reindex(range(cfg.days), fill_value=0)
        roll = g.rolling(7, min_periods=1).sum()
        ok = (roll["count"] >= 5) & (roll["sum"] / roll["count"].where(roll["count"] > 0) >= 0.5)
        learned = np.array([i for i in ok.index[ok] if i >= s])
        alerts = daily.loc[daily["verdict"] == "alert", "day"].to_numpy()
        out[wave.strategy] = {
            "start_day": s, "attempts": int(nv.sum()), "caught": int(np.isin(fr["outcome"][nv], DECLINED).sum()),
            "ttd_first_catch": _first_day(caught_days, s), "ttd_first_label": _first_day(label_days, s),
            "ttd_reliable": _first_day(learned, s) if len(learned) else None,
            "ttd_alarm": _first_day(alerts, s),
        }
    return out


def drift_events(cfg: SimConfig) -> list[tuple[str, int]]:
    ev = [(f"novel:{w.strategy}", w.start_day) for w in cfg.drift.novel]
    ev += [(f"legit:{s.kind}", s.start_day) for s in cfg.drift.legit]
    return sorted(ev, key=lambda e: e[1])


def summarize(cfg: SimConfig, tx: dict, daily: pd.DataFrame, events: list[dict], pop) -> dict:
    c = cfg.costs
    lg, fr = tx["legit"], tx["fraud"]
    lo, fo = lg["outcome"], fr["outcome"]
    n_legit = int((lo != SKIPPED).sum())
    n_fraud = int(len(fo))
    caught = int(np.isin(fo, DECLINED).sum())
    missed = int(np.isin(fo, APPROVED).sum())
    legit_declined = int(np.isin(lo, DECLINED).sum())
    legit_held = int(np.isin(lo, HELD).sum())
    reviews = int(daily["reviews_done"].sum())
    hold_hours = float(lg["wait"][np.isin(lo, HELD)].sum())
    audit = int(tx["audit_labels"].sum())
    churned = int((tx["churn_day"] >= 0).sum())
    friction_customers = int(len(np.unique(lg["customer"][np.isin(lo, DECLINED + HELD)])))
    costs = {"cost_fraud": c.c_fn * missed, "cost_declines": c.c_fp * legit_declined,
             "cost_reviews": c.c_review * reviews, "cost_holds": c.c_hold_hour * hold_hours,
             "cost_labels": c.c_label * audit, "cost_churn": c.c_churn * churned}
    total = float(sum(costs.values()))
    operating = costs["cost_reviews"] + costs["cost_labels"]
    friction = costs["cost_declines"] + costs["cost_holds"] + costs["cost_churn"]
    declines = legit_declined + caught
    weeks = (daily["day"] // 7).to_numpy()
    wk = daily.groupby(weeks)[["fraud_caught", "frauds"]].sum()
    week_recall = (wk["fraud_caught"] / wk["frauds"].where(wk["frauds"] > 0)).tolist()
    retrain_gain = []
    for e in events:
        if e["kind"] != "retrain":
            continue
        r = e["day"]
        cols = ["fraud_caught", "frauds", "legit_declined", "legit"]
        before = daily[(daily.day >= r - 7) & (daily.day < r)][cols].sum()
        after = daily[(daily.day >= r) & (daily.day < r + 7)][cols].sum()
        if before.frauds and after.frauds:
            retrain_gain.append({"day": r, "recall_before": before.fraud_caught / before.frauds,
                                 "recall_after": after.fraud_caught / after.frauds,
                                 "fpr_before": before.legit_declined / max(before.legit, 1),
                                 "fpr_after": after.legit_declined / max(after.legit, 1)})
    evs = drift_events(cfg)
    first_event = evs[0][1] if evs else cfg.days
    pre = daily[daily.day < first_event]
    alarm_lag = {}
    alerts = daily.loc[daily["verdict"] == "alert", "day"].to_numpy()
    for name, s in evs:
        alarm_lag[name] = _first_day(alerts, s)
    w = daily["utilisation"]
    out = {
        "days": cfg.days, "legit": n_legit, "legit_skipped": int((lo == SKIPPED).sum()), "frauds": n_fraud,
        "fraud_caught": caught, "fraud_missed": missed, "recall": caught / max(n_fraud, 1),
        "fraud_loss_amount": float(fr["amount"][np.isin(fo, APPROVED)].sum()),
        "fraud_attempt_amount": float(fr["amount"].sum()),
        "legit_declined": legit_declined, "legit_declined_auto": int((lo == AUTO_DECLINE).sum()),
        "legit_declined_review": int((lo == REVIEW_DECLINE).sum()),
        "legit_declined_overflow": int((lo == OVERFLOW_DECLINE).sum()),
        "legit_held": legit_held, "legit_hold_hours": hold_hours,
        "decline_precision": caught / max(declines, 1),
        "declines_per_1k_legit": 1000 * legit_declined / max(n_legit, 1),
        "friction_per_1k_legit": 1000 * (legit_declined + legit_held) / max(n_legit, 1),
        "customers_with_friction": friction_customers, "churned_customers": churned,
        "reviews": reviews, "sent_to_review": int(np.isin(lo, HELD).sum() + np.isin(fo, HELD).sum()),
        "fraud_reviewed": int(np.isin(fo, REVIEWED).sum()), "utilisation": float(w.mean()),
        "capacity_per_day": int(tx["capacity"]), "max_backlog": int(tx["max_queue"]),
        "mean_queue_end": float(daily["queue_end"].mean()),
        "overflow_approved": int(np.isin(lo, (OVERFLOW_APPROVE,)).sum() + np.isin(fo, (OVERFLOW_APPROVE,)).sum()),
        "overflow_declined": int(np.isin(lo, (OVERFLOW_DECLINE,)).sum() + np.isin(fo, (OVERFLOW_DECLINE,)).sum()),
        "fraud_overflow_approved": int((fo == OVERFLOW_APPROVE).sum()),
        "mean_wait_hours": float(np.nanmean(np.concatenate([lg["wait"][np.isin(lo, REVIEWED)],
                                                             fr["wait"][np.isin(fo, REVIEWED)]]))) if reviews else 0.0,
        "audit_labels": audit, "labels_total": int(len(tx["labels"])),
        **costs, "cost_total": total, "cost_operating": operating, "cost_friction": friction,
        "cost_per_prevented_fraud": (operating + friction) / max(caught, 1),
        "week_recall": week_recall,
        "recall_first_week": week_recall[0] if week_recall else None,
        "recall_last_week": week_recall[-1] if week_recall else None,
        "retrains": [e for e in events if e["kind"] == "retrain"],
        "retrain_effect": retrain_gain,
        "mean_retrain_recall_gain": float(np.mean([g["recall_after"] - g["recall_before"] for g in retrain_gain]))
        if retrain_gain else None,
        "novel": novel_detection(cfg, tx, daily),
        "alarm_days": int((daily["verdict"] == "alert").sum()),
        "false_alarm_rate": float((pre["verdict"] == "alert").mean()) if len(pre) else None,
        "alarm_lag": alarm_lag,
        "final_weights": pop.strategy_weights(),
        "strategy_mix": pd.Series(fr["strategy"]).value_counts().to_dict() if n_fraud else {},
        "strategy_recall": {s: float(np.isin(fo[fr["strategy"] == s], DECLINED).mean())
                            for s in np.unique(fr["strategy"])} if n_fraud else {},
    }
    return out
