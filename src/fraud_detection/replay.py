"""Streaming replay: how long until anyone notices the model has stopped working?

The held-out test period is replayed day by day through the whole decision stack (score, calibrated review band,
out-of-distribution flag) with a fixed analyst capacity, and a shift is injected part-way through. Every day
the label-free monitor runs on that day's traffic, and we record the day each signal first moves outside its
pre-shift range. Two shifts are replayed, chosen to bracket what monitoring can and cannot see:

- population: every transaction from the shift day is rescaled by 100 (a currency change, a feed in a different
  unit). Input distributions move, so a feature-PSI monitor should fire the same day.
- evasion: from the shift day, the frauds adapt (the combined evasion attack) and legitimate traffic is unchanged.
  Recall collapses, but frauds are 0.1% of traffic, so the score and feature distributions barely move. This is
  the shift that matters most and the one label-free signals are least able to see.

For each scenario the report gives the detection lag in days for the monitor verdict, score PSI, alert rate,
ensemble disagreement, the OOD flag rate, and for the one signal that does see evasion: labels arriving with a
delay. It also tracks the review queue, since a shift that floods review is a shift the analysts notice first.
"""

import argparse
import json
import math

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection import config, monitor
from fraud_detection.adversarial import ATTACKS
from fraud_detection.features import matrix
from fraud_detection.ood import MONEY
from fraud_detection.predict import score
from fraud_detection.train import load_split

REPLAY_PATH = config.ROOT / "reports" / "replay.md"
SCENARIOS = ("population", "evasion")
Z_DETECT = 3.0
CAPACITY_FACTOR = 1.5  # analyst capacity = this x the pre-shift mean daily review volume


def apply_shift(day: pd.DataFrame, scenario: str, rng: np.random.Generator) -> pd.DataFrame:
    if scenario == "population":
        out = day.copy(); out[MONEY] = out[MONEY] * 100.0
        return out
    if scenario == "evasion":
        frauds = day[day[config.TARGET] == 1]
        if frauds.empty:
            return day
        return pd.concat([day[day[config.TARGET] == 0], ATTACKS["combined"](frauds, rng)], ignore_index=True)
    raise ValueError(scenario)


def _day_record(bundle, ens, ref, day: pd.DataFrame, d: int, shifted: bool) -> dict:
    s = score(day.drop(columns=[config.TARGET]), bundle)
    y = day[config.TARGET].to_numpy()
    thr = bundle.get("threshold", 0.5)
    p = s["fraud_probability"].to_numpy()
    X = matrix(bundle, day)
    chk = monitor.check_features(bundle, X, ref)
    rec = {"day": d, "shifted": shifted, "n": len(day), "frauds": int(y.sum()),
           "caught": int(((p >= thr) & (y == 1)).sum()),
           "recall": float((p >= thr)[y == 1].mean()) if y.any() else float("nan"),
           "alert_rate": float((p >= thr).mean()), "mean_score": float(p.mean()),
           "review": int((s["decision"] == "review").sum()) if "decision" in s else int((p >= thr).sum()),
           "verdict": chk["verdict"], "score_psi": chk["score_psi"], "alert_z": chk["alert_rate_z"],
           "max_feature_psi": max(chk["top_feature_psi"].values()) if chk["top_feature_psi"] else 0.0,
           "ood_rate": float(s["is_ood"].mean()) if "is_ood" in s else float("nan")}
    if ens is not None:
        P = np.column_stack([m.predict_proba(X.reindex(columns=ens["columns"], fill_value=0))[:, 1]
                             for m in ens["members"]])
        rec["ens_std"] = float(P.std(1).mean())
    else:
        rec["ens_std"] = float("nan")
    return rec


def replay(bundle: dict, test: pd.DataFrame, ref: dict, scenario: str, shift_day: int, ens: dict | None = None,
           seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test = test.assign(day=test["step"] // 24)
    rows = []
    for d, day in test.groupby("day", sort=True):
        day = day.drop(columns=["day"])
        shifted = d >= shift_day
        if shifted:
            day = apply_shift(day, scenario, rng)
        rows.append(_day_record(bundle, ens, ref, day, int(d), shifted))
    df = pd.DataFrame(rows)
    pre = df[~df.shifted]
    capacity = max(1, math.ceil(CAPACITY_FACTOR * pre["review"].mean())) if len(pre) else 1
    backlog, b = 0, []
    for r in df.itertuples():
        backlog = max(0, backlog + r.review - capacity); b.append(backlog)
    df["capacity"] = capacity; df["backlog"] = b
    return df


def detection(df: pd.DataFrame, shift_day: int, label_lag: int) -> dict:
    """First day at or after the shift on which each signal leaves its pre-shift range; None = never."""
    pre, post = df[df.day < shift_day], df[df.day >= shift_day]
    out = {}

    def first(mask: pd.Series):
        hits = post[mask.loc[post.index]]
        return int(hits.day.iloc[0] - shift_day) if len(hits) else None

    out["monitor warn"] = first(df.verdict != "ok")
    out["monitor alert"] = first(df.verdict == "alert")
    for sig in ("score_psi", "alert_rate", "mean_score", "ens_std", "ood_rate", "review"):
        base = pre[sig].dropna()
        if len(base) < 3 or df[sig].isna().all():
            out[sig] = None; continue
        sd = max(base.std(ddof=1), 1e-9, 0.05 * abs(base.mean()))
        out[sig] = first((df[sig] - base.mean()).abs() > Z_DETECT * sd)
    out["backlog grows"] = first(df.backlog > 0)
    # labels: recall since the shift, known only `label_lag` days later
    pre_recall = pre.caught.sum() / max(pre.frauds.sum(), 1)
    lag = None
    for r in post.itertuples():
        known = post[post.day <= r.day - label_lag]
        if known.frauds.sum() >= 10 and known.caught.sum() / known.frauds.sum() < pre_recall - 0.2:
            lag = int(r.day - shift_day); break
    out[f"labels (lag {label_lag}d)"] = lag
    return out


def plot(results: dict[str, pd.DataFrame], shift_day: int, path):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.2), squeeze=False)
    for ax, (name, df) in zip(axes[0], results.items(), strict=True):
        ax.plot(df.day, df.recall, marker=".", label="recall (hindsight)")
        ax.plot(df.day, df.alert_rate / max(df.alert_rate.max(), 1e-9), label="alert rate (scaled)")
        ax.plot(df.day, (df.score_psi / max(df.score_psi.max(), 1e-9)), label="score PSI (scaled)")
        ax.plot(df.day, df.backlog / max(df.backlog.max(), 1), label="review backlog (scaled)")
        ax.axvline(shift_day - 0.5, color="k", ls="--", lw=1, label="shift")
        ax.set(title=f"{name} shift", xlabel="day", ylim=(-0.05, 1.1))
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(results: dict[str, pd.DataFrame], lags: dict[str, dict], shift_day: int, label_lag: int, path=None):
    path = path or REPLAY_PATH
    L = ["# Streaming replay: time to detect", "", f"_Data: {config.data_source()}._", "",
         f"The test period is replayed one day at a time; the shift starts on day {shift_day}. Analyst capacity is "
         f"{CAPACITY_FACTOR}x the pre-shift mean daily review volume. A signal counts as detecting the shift on the "
         f"first day it leaves its pre-shift mean by more than {Z_DETECT:.0f} standard deviations.", "",
         "## Detection lag in days (blank = never within the replay)", "",
         "| Signal | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for sig in next(iter(lags.values())):
        L.append(f"| {sig} | " + " | ".join("-" if lags[s][sig] is None else str(lags[s][sig]) for s in results) + " |")
    L += ["", "## What happened to the model", "", "| Scenario | Recall before | Recall after | Alert rate before | "
          "Alert rate after | Peak backlog | Days with alert |", "|---|---|---|---|---|---|---|"]
    for name, df in results.items():
        pre, post = df[~df.shifted], df[df.shifted]
        L.append(f"| {name} | {pre.caught.sum() / max(pre.frauds.sum(), 1):.2f} | "
                 f"{post.caught.sum() / max(post.frauds.sum(), 1):.2f} | {pre.alert_rate.mean():.3%} | "
                 f"{post.alert_rate.mean():.3%} | {df.backlog.max()} | {(df.verdict == 'alert').sum()} |")
    ev, pop = lags.get("evasion", {}), lags.get("population", {})
    L += ["", "## Reading it", ""]
    if pop:
        seen = [k for k, v in pop.items() if v is not None and not k.startswith("labels")]
        L.append(f"The population shift is visible without labels: {', '.join(seen) or 'no signal'} react"
                 + (f", the earliest on day {min(v for k, v in pop.items() if v is not None)}." if seen else "."))
    if ev:
        seen = [k for k, v in ev.items() if v is not None and not k.startswith("labels")]
        lab = ev.get(f"labels (lag {label_lag}d)")
        L.append("")
        L.append("The evasion shift is " + ("not seen by any label-free signal" if not seen else
                                               f"seen only by {', '.join(seen)}")
                  + ": the adapted frauds are a tenth of a percent of traffic, so distributions of scores and "
                    "features do not move while recall falls. "
                  + (f"Labels arriving {label_lag} days late detect it on day {lab}; " if lab is not None else
                     f"Even labels {label_lag} days late do not accumulate enough frauds to detect it in this window; ")
                  + "label latency, not monitoring statistics, is the real time-to-detect for an adaptive adversary. "
                    "The mitigations that help are the ones measured elsewhere in this project: adversarial training, "
                    "ensemble disagreement on the flagged cases, and sampling unflagged traffic for review.")
    L += ["", "Figure: `reports/figures/replay.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def load_reference(bundle: dict) -> dict:
    """The monitoring reference for this workspace (resolved at call time), or one built from validation."""
    path = monitor.reference_path()
    if path.exists():
        return json.loads(path.read_text())
    X_val, _ = load_split("val")
    return monitor.build_reference(bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--shift-day", type=int, default=None, help="default: middle of the test period")
    p.add_argument("--label-lag", type=int, default=14)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    a = p.parse_args()
    bundle = joblib.load(a.model)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    days = sorted((test["step"] // 24).unique())
    shift_day = a.shift_day if a.shift_day is not None else int(days[len(days) // 2])
    ref = load_reference(bundle)
    ens_path = config.MODELS_DIR / "ensemble.joblib"
    ens = joblib.load(ens_path) if ens_path.exists() else None

    results, lags = {}, {}
    for sc in a.scenarios:
        print(f"replaying {len(days)} days, {sc} shift from day {shift_day}")
        df = replay(bundle, test, ref, sc, shift_day, ens)
        results[sc] = df; lags[sc] = detection(df, shift_day, a.label_lag)
        print(df[["day", "frauds", "caught", "alert_rate", "verdict", "score_psi", "review", "backlog"]]
              .to_string(index=False))
        print("detection lags:", lags[sc])
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(results, shift_day, config.FIGURES_DIR / "replay.png")
    write_report(results, lags, shift_day, a.label_lag)
    (config.MODELS_DIR / "replay.json").write_text(json.dumps(
        {"shift_day": shift_day, "label_lag": a.label_lag, "lags": lags,
         "days": {k: v.to_dict(orient="records") for k, v in results.items()}}, indent=2, default=float))
    print(f"wrote {REPLAY_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
