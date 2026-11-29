"""Calibrate label-free monitors on null windows, check their false-alarm rate on held-out worlds, and measure power.

    $PY scripts/sprint/a07-observability/analyse.py

Reads the window tables written by run_worlds.py and writes experiments/results/a07-observability/analysis.json
and the figure power.png. Data: synthetic PaySim-shaped only.

The calibrated battery. Each of thirteen signals is transformed (counts: Anscombe 2*sqrt(k + 3/8); means, PSI, KS,
chi-square: log) and standardised with the mean and SD of that transform over the calibration null windows of the
same size. Rate and mean signals are two-sided (|z|), distribution-distance signals one-sided (z). The window
statistic is T = max over signals, and the alarm threshold c is the ceil((M + 1)(1 - alpha))-th smallest T over
the M calibration windows (alpha = 1%): a max-statistic (Westfall-Young) correction across signals that accounts
for their correlation. Calibration worlds are never used for any reported false-alarm rate or power.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

WORLDS = obs.RESULTS / "worlds"
ALPHA = 0.01
SIGNALS = {  # name -> (column, transform, sidedness)
    "alert_rate": ("k_alert", "count", "two"),
    "review_rate": ("k_review", "count", "two"),
    "block_rate": ("k_block", "count", "two"),
    "ood_rate": ("k_ood", "count", "two"),
    "disagreement_rate": ("k_disagree", "count", "two"),
    "mean_score": ("mean_score", "log", "two"),
    "calibrated_mean": ("cal_mean", "log", "two"),
    "score_psi": ("score_psi", "log", "upper"),
    "score_ks": ("score_ks", "log", "upper"),
    "feature_psi_max": ("feat_psi_max_nohour", "log", "upper"),
    "feature_ks_max": ("feat_ks_max_nohour", "log", "upper"),
    "hour_of_day_ks": ("ks_hourOfDay", "log", "upper"),
    "categorical_chi2": ("cat_chi2", "log", "upper"),
}
INPUT_SIGNALS = ("feature_psi_max", "feature_ks_max", "hour_of_day_ks", "categorical_chi2")
DAY0_SHARE = 24 / 743  # rows in the first day of a world, whose account history starts empty (excluded: burn-in)
FRAUD_SIGNED = ("alert_rate", "block_rate", "mean_score")  # their signed sum decides fraud shift vs adaptation
CLASSES = ["null", "legit", "calendar", "fraud", "adversarial"]
PREDICTED = ["no alarm", "legit drift", "fraud shift", "adversarial"]


def load_windows(burn_in: bool = True) -> pd.DataFrame:
    """All window tables, with the derived columns the battery uses. With `burn_in`, windows that overlap the first
    day of their world are dropped: a simulated world starts with no account history, which production traffic never
    does (every null alarm at 1k and 10k rows came from these windows before the exclusion)."""
    files = sorted(WORLDS.glob("windows_*.parquet"))
    if not files:
        raise SystemExit("no window tables; run run_worlds.py first")
    w = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    feats = [c[4:] for c in w.columns if c.startswith("psi_")]
    others = [f for f in feats if f != "hourOfDay"]
    w["feat_psi_max_nohour"] = w[[f"psi_{f}" for f in others]].max(axis=1)
    w["feat_ks_max_nohour"] = w[[f"ks_{f}" for f in others]].max(axis=1)
    rows = np.where(w.scenario == "legit_scale_x2", 600_000, 300_000)
    # the shipped test split is kept whole: it is a descriptive comparison, and its 45k window is the split itself
    w["overlaps_day0"] = (w.start < DAY0_SHARE * rows) & (w.role != "sameworld")
    # the shipped verdict with this sprint's two monitor fixes: two-sample alert z, hourOfDay skipped when a window
    # spans less than a day (span from the world's density: about rows / 743 rows per hourly step)
    span = w["size"].to_numpy() * 743 / np.where(w.role == "sameworld", 45_000, rows)
    psi_cols = [f"psi_{f}" for f in feats]
    levels = []
    for i, r in enumerate(w[["score_psi", "alert_z_two_sample", *psi_cols]].itertuples(index=False)):
        fp = {f: v for f, v in zip(feats, r[2:], strict=True) if not (f == "hourOfDay" and span[i] < 24)}
        levels.append(obs.shipped_level(r[0], r[1], fp))
    w["shipped_level_after_fixes"] = levels
    if burn_in:
        w = w[~w.overlaps_day0]
    return w.reset_index(drop=True)


def transform(df: pd.DataFrame) -> pd.DataFrame:
    g = {}
    for s, (col, how, _) in SIGNALS.items():
        x = df[col].to_numpy(dtype=float)
        g[s] = 2.0 * np.sqrt(x + 0.375) if how == "count" else np.log(np.maximum(x, 1e-12))
    return pd.DataFrame(g, index=df.index)


class Battery:
    """Thirteen label-free signals combined by a max statistic, calibrated on null windows of one size."""

    def __init__(self, null: pd.DataFrame, alpha: float = ALPHA):
        g = transform(null)
        self.mu, self.sd = g.mean(), g.std(ddof=1).replace(0.0, 1e-9)
        T = self.exceed(null).max(axis=1).to_numpy()
        M = len(T)
        k = math.ceil((M + 1) * (1 - alpha))
        self.c = float(np.sort(T)[k - 1]) if k <= M else float("inf")
        self.M, self.alpha = M, alpha
        e = self.exceed(null)
        self.single = {s: float(np.quantile(e[s], 1 - alpha, method="higher")) for s in SIGNALS}

    def z(self, df: pd.DataFrame) -> pd.DataFrame:
        return (transform(df) - self.mu) / self.sd

    def exceed(self, df: pd.DataFrame) -> pd.DataFrame:
        z = self.z(df)
        for s, (_, _, side) in SIGNALS.items():
            if side == "two":
                z[s] = z[s].abs()
        return z

    def alarm(self, df: pd.DataFrame) -> np.ndarray:
        return (self.exceed(df).max(axis=1) > self.c).to_numpy()

    def classify(self, df: pd.DataFrame) -> np.ndarray:
        """Pre-specified pattern rule (written before any scenario result was seen):
        no alarm if T <= c; otherwise 'legit drift' if an input-distribution signal is over c (only legitimate
        traffic, 99.9% of rows, can move input distributions detectably); otherwise the signed sum of the
        alert-rate, block-rate and mean-score z decides: positive = fraud shift, negative = adversarial."""
        e, z = self.exceed(df), self.z(df)
        alarm = e.max(axis=1) > self.c
        inputs = e[list(INPUT_SIGNALS)].max(axis=1) > self.c
        signed = z[list(FRAUD_SIGNED)].sum(axis=1)
        out = np.where(~alarm, "no alarm", np.where(inputs, "legit drift",
                                                    np.where(signed > 0, "fraud shift", "adversarial")))
        return out

    def to_dict(self) -> dict:
        return {"c": self.c, "M": self.M, "alpha": self.alpha, "mu": self.mu.round(6).to_dict(),
                "sd": self.sd.round(6).to_dict(), "single_signal_1pct": self.single}


def cluster_rate(hit: np.ndarray, groups: np.ndarray, B: int = 2000, seed: int = 0) -> dict:
    """Share of windows with `hit`, with a percentile bootstrap that resamples whole worlds (windows of one world are
    correlated; 45k windows overlap)."""
    hit = np.asarray(hit, dtype=float)
    u, inv = np.unique(groups, return_inverse=True)
    s, n = np.bincount(inv, hit, len(u)), np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (B, len(u)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    return {"rate": float(s.sum() / n.sum()), "ci95": ci, "windows": int(n.sum()), "worlds": int(len(u)),
            "hits": int(s.sum())}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def learned_confusion(bat: "Battery", rows: pd.DataFrame, truth: np.ndarray) -> dict:
    """Secondary, optimistic: a multinomial logistic regression on the thirteen signed z-scores, trained and tested
    leave-one-world-out on the same scenario types (so it knows which drifts exist; a real monitor would not)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Z = bat.z(rows).to_numpy()
    seeds = rows.seed.to_numpy()
    if len(np.unique(seeds)) < 3:
        return None
    pred = np.empty(len(rows), dtype=object)
    for s in np.unique(seeds):
        tr, te = seeds != s, seeds == s
        if len(np.unique(truth[tr])) < 2:
            pred[te] = truth[tr][0]
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
        clf.fit(Z[tr], truth[tr])
        pred[te] = clf.predict(Z[te])
    tab = pd.crosstab(pd.Categorical(truth, CLASSES), pd.Categorical(pred.astype(str), CLASSES), dropna=False)
    return {"rows_true": CLASSES, "cols_predicted": CLASSES, "counts": tab.to_numpy().tolist(),
            "accuracy": float((pred == truth).mean()), "validation": "leave one world out"}


def reference_bias() -> dict:
    """Alert and false-positive rates of the shipped model on fresh null worlds (day 0 excluded) against the
    validation split (the monitor's reference) and the test split, which come from the training world itself."""
    from scipy import stats

    d = pd.concat([pd.read_parquet(f) for f in sorted(WORLDS.glob("daily_*.parquet"))], ignore_index=True)
    d = d[(d.scenario == "null") & (d.day >= 1) & (d.role.isin(["calib", "verify", "scen"]))]
    g = d.groupby("seed").agg(n=("n", "sum"), frauds=("frauds", "sum"), caught=("caught", "sum"),
                              alerts=("alerts", "sum"), block=("block", "sum"), review=("review", "sum"),
                              ood=("ood", "sum"))
    g["fp"], g["legit"] = g.alerts - g.caught, g.n - g.frauds
    fpr_w = g.fp / g.legit
    ctx = obs.load_context()
    same = {}
    te = pd.read_parquet(obs.config.PROCESSED_DIR / "test.parquet")
    te["rid"] = np.arange(len(te))
    for name, rows in (("validation", ctx.ref_rows), ("test", obs.score_frame(ctx, te))):
        fp = int((rows.alert & (rows.y == 0)).sum())
        same[name] = {"rows": len(rows), "legit": int((rows.y == 0).sum()), "frauds": int(rows.y.sum()),
                      "alerts": int(rows.alert.sum()), "fp": fp, "tp": int((rows.alert & (rows.y == 1)).sum()),
                      "block": int(rows.block.sum()), "review": int(rows.review.sum()), "ood": int(rows.ood.sum())}
    fp_same = same["validation"]["fp"] + same["test"]["fp"]
    legit_same = same["validation"]["legit"] + same["test"]["legit"]
    fpr = float(g.fp.sum() / g.legit.sum())
    lam = fpr * legit_same
    between = float(max(fpr_w.var(ddof=1) - (fpr_w.mean() / g.legit.mean()), 0.0))  # world-to-world, net of noise
    z = (fp_same / legit_same - fpr) / np.sqrt(between + fpr / legit_same)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(g), (2000, len(g)))
    boot = g.fp.to_numpy()[idx].sum(1) / g.legit.to_numpy()[idx].sum(1)
    return {"fresh_worlds": int(len(g)), "fresh_rows": int(g.n.sum()),
            "fresh_alert_rate": float(g.alerts.sum() / g.n.sum()),
            "fresh_fpr": fpr, "fresh_fpr_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "fresh_recall": float(g.caught.sum() / g.frauds.sum()),
            "fresh_rates_per_row": {k: float(g[k].sum() / g.n.sum()) for k in ("block", "review", "ood")},
            "fresh_fpr_by_world_sd": float(fpr_w.std(ddof=1)), "between_world_fpr_var": between,
            "same_world": same, "same_world_fpr": fp_same / legit_same,
            "poisson_p_same_world_fp_this_low": float(stats.poisson.cdf(fp_same, lam)),
            "z_same_vs_fresh_with_between_world_var": float(z),
            "reference_alert_rate": same["validation"]["alerts"] / same["validation"]["rows"]}


def first_alarm_days(df: pd.DataFrame, alarm: np.ndarray) -> dict:
    """Trailing daily windows: per world, the first day whose window alarms (None = no alarm by day 31)."""
    d = df.assign(alarm=alarm)
    out = {}
    for seed, g in d.groupby("seed"):
        hit = g[g.alarm]
        out[int(seed)] = int(hit.widx.min()) if len(hit) else None
    return out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    w = load_windows()
    even = w[w.kind == "even"]
    res = {"alpha": ALPHA, "signals": {k: list(v) for k, v in SIGNALS.items()}, "sizes": {}}
    for size in sorted(even["size"].unique()):
        e = even[even["size"] == size]
        cal = e[(e.role == "calib") & (e.scenario == "null")]
        held = e[(e.role.isin(["verify", "scen"])) & (e.scenario == "null")]
        same = e[e.role == "sameworld"]
        bat = Battery(cal)
        r = {"battery": bat.to_dict(), "n_calibration_windows": len(cal),
             "calibration_worlds": int(cal.seed.nunique())}
        # null behaviour: shipped monitor, its alert-rate test with and without the reference's own variance
        nulls = {"calibration": cal, "held_out": held}
        if len(same):
            nulls["same_world_test_split"] = same
        r["null"] = {}
        for name, d in nulls.items():
            g = d.seed.to_numpy()
            r["null"][name] = {
                "shipped_warn_or_alert": cluster_rate(d.shipped_level >= 1, g),
                "shipped_alert": cluster_rate(d.shipped_level == 2, g),
                "after_fixes_warn_or_alert": cluster_rate(d.shipped_level_after_fixes >= 1, g),
                "after_fixes_alert": cluster_rate(d.shipped_level_after_fixes == 2, g),
                "shipped_alert_z_only": cluster_rate(d.alert_z_shipped.abs() > 3, g),
                "two_sample_alert_z": cluster_rate(d.alert_z_two_sample.abs() > 3, g),
                "battery_alarm": cluster_rate(bat.alarm(d), g),
                "mean_alerts": float(d.k_alert.mean()), "reference_expected_alerts": float(size * bat_ref_rate(w)),
                "mean_alert_z_shipped": float(d.alert_z_shipped.mean()),
                "sd_alert_z_shipped": float(d.alert_z_shipped.std(ddof=1)),
                "mean_score_psi": float(d.score_psi.mean()), "mean_feat_psi_max": float(d.feat_psi_max.mean()),
                "battery_per_signal_alarm_share": {s: float((bat.exceed(d)[s] > bat.c).mean()) for s in SIGNALS},
            }
        # power per scenario
        sc = e[(e.role == "scen") & (e.scenario != "null")]
        r["power"] = {}
        for name, d in sc.groupby("scenario"):
            g = d.seed.to_numpy()
            ex = bat.exceed(d)
            alarm = ex.max(axis=1).to_numpy() > bat.c
            zs = bat.z(d)
            r["power"][name] = {
                "class": d.cls.iloc[0],
                "battery": cluster_rate(alarm, g),
                "shipped_warn_or_alert": cluster_rate(d.shipped_level >= 1, g),
                "shipped_alert": cluster_rate(d.shipped_level == 2, g),
                "after_fixes_warn_or_alert": cluster_rate(d.shipped_level_after_fixes >= 1, g),
                "signals_over_c_share_of_windows": {s: float((ex[s] > bat.c).mean()) for s in SIGNALS},
                "single_signal_power_at_1pct": {s: float((ex[s] > bat.single[s]).mean()) for s in SIGNALS},
                "mean_signed_z": {s: float(zs[s].mean()) for s in SIGNALS},
                "window_recall_hindsight": float(d.caught.sum() / max(d.frauds.sum(), 1)),
                "mean_alerts": float(d.k_alert.mean()),
                "mean_frauds_per_window": float(d.frauds.mean()),
            }
        # confusion matrix: held-out null windows plus every scenario window
        conf_rows = pd.concat([held, sc[sc.scenario != "adv_slow_drift"]])
        truth = np.where(conf_rows.scenario == "null", "null", conf_rows.cls)
        pred = bat.classify(conf_rows)
        tab = pd.crosstab(pd.Categorical(truth, CLASSES), pd.Categorical(pred, PREDICTED), dropna=False)
        r["confusion"] = {"rows_true": CLASSES, "cols_predicted": PREDICTED, "counts": tab.to_numpy().tolist()}
        per = pd.crosstab(conf_rows.scenario.to_numpy(), pd.Categorical(pred, PREDICTED), dropna=False)
        r["confusion_by_scenario"] = {k: v for k, v in per.to_dict(orient="index").items()}
        r["learned_confusion"] = learned_confusion(bat, conf_rows, truth)
        res["sizes"][int(size)] = r
        print(f"\n=== window {size:,}: c = {bat.c:.2f} from {len(cal)} calibration windows "
              f"({cal.seed.nunique()} worlds)")
        for name, v in r["null"].items():
            print(f"  null {name:24s} shipped warn+ {v['shipped_warn_or_alert']['rate']:.3f} alert "
                  f"{v['shipped_alert']['rate']:.3f} | fixed warn+ {v['after_fixes_warn_or_alert']['rate']:.3f} "
                  f"alert {v['after_fixes_alert']['rate']:.3f} | z-only {v['shipped_alert_z_only']['rate']:.3f} "
                  f"two-sample {v['two_sample_alert_z']['rate']:.3f} | battery {v['battery_alarm']['rate']:.3f} "
                  f"{v['battery_alarm']['ci95']} | alerts {v['mean_alerts']:.1f} "
                  f"vs ref {v['reference_expected_alerts']:.1f}")
        for name, v in r["power"].items():
            top = sorted(v["signals_over_c_share_of_windows"].items(), key=lambda kv: -kv[1])[:3]
            print(f"  {name:24s} battery {v['battery']['rate']:.2f} {np.round(v['battery']['ci95'], 2)} shipped warn+ "
                  f"{v['shipped_warn_or_alert']['rate']:.2f} alert {v['shipped_alert']['rate']:.2f} fixed warn+ "
                  f"{v['after_fixes_warn_or_alert']['rate']:.2f} | top "
                  + ", ".join(f"{s} {x:.2f}" for s, x in top) + f" | recall {v['window_recall_hindsight']:.2f}")
        print("  confusion (rows true, cols predicted):", PREDICTED)
        for cl, row in zip(CLASSES, r["confusion"]["counts"], strict=True):
            print(f"    {cl:12s} {row}")

    # time to detect with trailing daily windows (slow drift, change points) against the null's first false alarm
    tr = w[(w.kind == "trailing") & (w.widx <= 30)]  # day 31 repeats day 30 (a month has days 0..30)
    res["trailing"] = {}
    for size in sorted(tr["size"].unique()):
        cal = even[(even["size"] == size) & (even.role == "calib") & (even.scenario == "null")]
        bat = Battery(cal)
        t = tr[tr["size"] == size]
        out = {}
        for name, d in t.groupby("scenario"):
            if name != "null":
                d = d[d.role == "scen"]
            else:
                d = d[d.role.isin(["verify", "scen"])]
            days = first_alarm_days(d, bat.alarm(d))
            vals = [v for v in days.values() if v is not None]
            out[name] = {"first_alarm_day_by_world": days, "worlds": len(days), "worlds_alarmed": len(vals),
                         "median_first_alarm_day": float(np.median(vals)) if vals else None,
                         "daily_alarm_share": float(bat.alarm(d).mean())}
        res["trailing"][int(size)] = out
        print(f"\ntrailing {size:,}:", {k: (v['worlds_alarmed'], v['worlds'], v['median_first_alarm_day'])
                                         for k, v in out.items()})
    res["reference_bias"] = reference_bias()
    rb = res["reference_bias"]
    print(f"\nreference bias: fresh alert rate {rb['fresh_alert_rate']:.5f} vs reference "
          f"{rb['reference_alert_rate']:.5f}; fresh FPR {rb['fresh_fpr']:.5f} {np.round(rb['fresh_fpr_ci95'], 6)} "
          f"vs same-world {rb['same_world_fpr']:.5f} (Poisson p {rb['poisson_p_same_world_fp_this_low']:.4f}, "
          f"z {rb['z_same_vs_fresh_with_between_world_var']:.2f})")
    (obs.RESULTS / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    plot(res, obs.RESULTS / "power.png")
    print(f"\nwrote {obs.RESULTS / 'analysis.json'}")


def bat_ref_rate(w: pd.DataFrame) -> float:
    """The shipped reference's alert rate (written by run_worlds.py)."""
    path = WORLDS / "reference.json"
    return json.loads(path.read_text())["alert_rate"] if path.exists() else float("nan")


def plot(res: dict, path: Path):
    import matplotlib.pyplot as plt

    sizes = sorted(res["sizes"])
    names = list(res["sizes"][sizes[-1]]["power"])
    fig, axes = plt.subplots(1, 3, figsize=(19, 0.38 * len(names) + 2), sharey=True)
    for ax, key, title in ((axes[0], "battery", "Calibrated battery (1% family-wise false alarms)"),
                           (axes[1], "shipped_warn_or_alert", "Shipped monitor as found (warn or alert)"),
                           (axes[2], "after_fixes_warn_or_alert", "Shipped monitor after the A07 fixes")):
        M = np.array([[res["sizes"][s]["power"].get(n, {}).get(key, {}).get("rate", np.nan) for s in sizes]
                      for n in names])
        ax.imshow(M, vmin=0, vmax=1, cmap="Greys", aspect="auto")
        for i in range(len(names)):
            for j in range(len(sizes)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="red" if M[i, j] > 0.5 else "k",
                        fontsize=8)
        ax.set_xticks(range(len(sizes)), [f"{s:,}" for s in sizes])
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set(title=title, xlabel="window (rows)")
        fa = [res["sizes"][s]["null"]["held_out"][key if key != "battery" else "battery_alarm"]["rate"] for s in sizes]
        ax.set_xlabel("window (rows); held-out null false-alarm rate: " + ", ".join(f"{x:.3f}" for x in fa))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
