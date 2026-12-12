"""Label delay and auditing: how long until a recall drop from 0.9 to 0.6 is detected with 80% power? (A07)

    $PY scripts/sprint/a07-observability/label_delay.py

Model. Frauds arrive as a Poisson process, f per day. Before the change the model alerts on a share R0 = 0.9 of
frauds, after it on R1 = 0.6. Alerted frauds are confirmed by the analysts who review alerts. A missed fraud becomes
known only if an audit of allowed (not alerted) traffic picks it. Labels arrive L days after the transaction. On
day t after the change the labelled transactions cover D = t - L days; with C alerted and M audited-missed frauds
among them, the test conditions on N = C + M:

    M | N ~ Binomial(N, theta),   theta = (1 - R) h / (R + (1 - R) h),

where h is the probability that a missed fraud is audited. A one-sided exact binomial test of theta0 against a
larger theta at level alpha; its power is summed exactly over N ~ Poisson(f D (R1 + (1 - R1) h1)). Conditioning on N
keeps the test valid if the fraud volume changes too. The test is a fixed-horizon test run once on day t; a team
that tests every day needs a sequential correction (see the study document).

Audit policies, same budget (a share r of allowed traffic per day):
- random: h = r for every missed fraud;
- targeted by score: the top-r allowed rows by fraud score, i.e. just below the alert threshold;
- targeted by uncertainty: the top-r allowed rows by ensemble disagreement (rows the ensemble was not run on have
  disagreement 0 and are audited at random once the others are exhausted).
For targeted audits h is the share of missed frauds above the cut-off, measured on fresh synthetic worlds: h0 from
clean missed frauds, h1 from the mixture after the change (a share phi of frauds adapted by the attack, phi chosen so
that the model's recall would fall to 0.6). Data: synthetic PaySim-shaped only.
"""

import argparse
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

WORLDS = obs.RESULTS / "worlds"
R0, R1, POWER, ALPHA = 0.9, 0.6, 0.8, 0.01
DELAYS = (1, 7, 14, 30)
DEADLINES = (7, 14, 30)
VOLUMES = {"world (300k rows / 31 days)": 390 / 31, "replay test split (45k / 31 days)": 58 / 31,
           "real PaySim volume (8,213 frauds / 31 days)": 8213 / 31}
ATTACKS = {"small_amounts": "adv_small_amounts", "combined": "adv_combined", "split": "adv_split"}
MAX_DAYS = 400


def critical_values(N: np.ndarray, theta0: float, alpha: float) -> np.ndarray:
    """Smallest k with P(Binomial(N, theta0) >= k) <= alpha (k = N + 1 if no such k: never reject)."""
    if theta0 <= 0:
        return np.ones_like(N)  # any audited miss is impossible under H0, so one is enough
    k = stats.binom.isf(alpha, N, theta0) + 1
    return np.minimum(k, N + 1)


def power(D: float, f: float, h0: float, h1: float, r0: float = R0, r1: float = R1, alpha: float = ALPHA) -> float:
    if D <= 0 or h1 <= 0:
        return 0.0
    th0 = (1 - r0) * h0 / (r0 + (1 - r0) * h0)
    th1 = (1 - r1) * h1 / (r1 + (1 - r1) * h1)
    lam = f * D * (r1 + (1 - r1) * h1)
    hi = int(lam + 12 * np.sqrt(lam) + 30)
    N = np.arange(0, hi + 1)
    pN = stats.poisson.pmf(N, lam)
    k = critical_values(N, th0, alpha)
    rej = stats.binom.sf(k - 1, N, th1)
    rej[k > N] = 0.0
    return float((pN * rej).sum())


@cache
def labelled_days_needed(f: float, h0: float, h1: float, target: float = POWER, alpha: float = ALPHA):
    """Smallest whole number of labelled post-change days D at which the test reaches the target power."""
    if power(MAX_DAYS, f, h0, h1, alpha=alpha) < target:
        return None
    lo, hi = 1, MAX_DAYS
    while lo < hi:  # power grows with D (up to the discreteness of the exact test; see check_monotone)
        mid = (lo + hi) // 2
        if power(mid, f, h0, h1, alpha=alpha) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def days_to_detect(L: int, f: float, h0: float, h1: float):
    """Days after the change until detection with 80% power: the label delay plus the labelled days needed."""
    d = labelled_days_needed(float(f), round(float(h0), 12), round(float(h1), 12))
    return None if d is None else L + d


def h_targeted(values: np.ndarray, cut: float, zero_share: float = 0.0, r: float = 0.0, by_std: bool = False):
    """Share of missed frauds an audit with this cut-off picks; for disagreement, ties at 0 are audited at random."""
    if len(values) == 0:
        return float("nan")
    if by_std and cut <= 0:
        nonzero = 1.0 - zero_share
        extra = max(0.0, (r - nonzero) / max(zero_share, 1e-12))  # random share of the zero-disagreement rows
        return float(np.mean(np.where(values > 0, 1.0, min(extra, 1.0))))
    return float(np.mean(values >= cut))


def load():
    frauds = pd.concat([pd.read_parquet(f) for f in sorted(WORLDS.glob("frauds_scen_*.parquet"))], ignore_index=True)
    grids = [json.loads(f.read_text())["audit_grid"] for f in sorted(WORLDS.glob("extra_scen_*.json"))]
    return frauds, grids


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    frauds, grids = load()
    rates = np.array(grids[0]["rates"])
    p_cut = np.median(np.array([g["p_cut"] for g in grids]), axis=0)  # cut-offs agree closely across worlds
    s_cut = np.median(np.array([g["std_cut"] for g in grids]), axis=0)
    zero_share = float(np.median([g["std_zero_share"] for g in grids]))
    clean = frauds[frauds.scenario == "null"]
    res = {"R0": R0, "R1": R1, "power": POWER, "alpha": ALPHA, "audit_rates": rates.tolist(),
           "p_cut": p_cut.tolist(), "std_cut": s_cut.tolist(), "std_zero_share": zero_share,
           "clean_recall": float(clean.alert.mean()), "attacks": {}, "volumes": VOLUMES}
    mc = clean[~clean.alert]
    h0 = {"random": rates,
          "targeted_score": np.array([h_targeted(mc.p.to_numpy(), c) for c in p_cut]),
          "targeted_uncertainty": np.array([h_targeted(mc["std"].to_numpy(), c, zero_share, r, True)
                                            for c, r in zip(s_cut, rates, strict=True)])}
    res["clean_missed_frauds"] = int(len(mc))
    for att, scen in ATTACKS.items():
        a = frauds[frauds.scenario == scen]
        Rc, Ra = float(clean.alert.mean()), float(a.alert.mean())
        phi = float(np.clip((Rc - R1) / (Rc - Ra), 0, 1)) if Rc > Ra else float("nan")
        ma = a[~a.alert]
        w_c, w_a = (1 - phi) * (1 - Rc), phi * (1 - Ra)
        h1 = {}
        for pol in h0:
            if pol == "random":
                h1[pol] = rates
                continue
            ha = (np.array([h_targeted(ma.p.to_numpy(), c) for c in p_cut]) if pol == "targeted_score" else
                  np.array([h_targeted(ma["std"].to_numpy(), c, zero_share, r, True)
                            for c, r in zip(s_cut, rates, strict=True)]))
            h1[pol] = (w_c * h0[pol] + w_a * ha) / (w_c + w_a)
        out = {"attack_recall": Ra, "phi": phi, "missed_adapted_frauds": int(len(ma)),
               "h0": {k: v.tolist() for k, v in h0.items()}, "h1": {k: v.tolist() for k, v in h1.items()},
               "days": {}, "min_rate": {}}
        for vol_name, f in VOLUMES.items():
            out["days"][vol_name] = {}
            out["min_rate"][vol_name] = {}
            for pol in h0:
                for L in DELAYS:
                    d = [days_to_detect(L, f, float(x0), float(x1)) for x0, x1 in zip(h0[pol], h1[pol], strict=True)]
                    out["days"][vol_name][f"{pol}|L={L}"] = d
                    mins = {}
                    for dl in DEADLINES:
                        ok = [r for r, t in zip(rates, d, strict=True) if t is not None and t <= dl]
                        mins[dl] = float(min(ok)) if ok else None
                    out["min_rate"][vol_name][f"{pol}|L={L}"] = mins
            full = days_to_detect(0, f, 1.0, 1.0)
            out["days"][vol_name]["all_misses_labelled|L=0"] = full
        res["attacks"][att] = out
        print(f"\n{att}: attack recall {Ra:.3f}, phi {phi:.2f}, missed adapted {len(ma)}; h at r=1%: "
              + ", ".join(f"{k} h0 {np.interp(0.01, rates, h0[k]):.3f} h1 {np.interp(0.01, rates, h1[k]):.3f}"
                          for k in h0))
        f = VOLUMES["world (300k rows / 31 days)"]
        for pol in h0:
            for L in DELAYS:
                print(f"  {pol:21s} L={L:2d}: min audit rate for 7/14/30 days: "
                      + " / ".join("-" if v is None else f"{v:.4f}"
                                   for v in out["min_rate"]["world (300k rows / 31 days)"][f"{pol}|L={L}"].values()))
        full = out["days"]["world (300k rows / 31 days)"]["all_misses_labelled|L=0"]
        print(f"  every miss labelled, L=0: {full} days at {f:.1f} frauds/day")
    res["monotonicity_check"] = check_monotone()
    (obs.RESULTS / "label_delay.json").write_text(json.dumps(res, indent=1, default=float))
    plot(res, obs.RESULTS / "label_delay.png")
    print(f"wrote {obs.RESULTS / 'label_delay.json'}")


def check_monotone() -> dict:
    """The bisection assumes power grows with D; report the largest dip found on a grid (exact tests are discrete)."""
    worst = 0.0
    for h in (0.001, 0.01, 0.1, 1.0):
        pw = [power(D, 390 / 31, h, h) for D in range(1, 120)]
        worst = max(worst, max(0.0, max(np.maximum.accumulate(pw) - pw)))
    return {"largest_power_dip_on_grid": worst}


def plot(res: dict, path: Path):
    import matplotlib.pyplot as plt

    rates = np.array(res["audit_rates"])
    vol = "world (300k rows / 31 days)"
    fig, axes = plt.subplots(len(res["attacks"]), 3, figsize=(15, 3.6 * len(res["attacks"])), sharex=True,
                             sharey=True, squeeze=False)
    for i, (att, out) in enumerate(res["attacks"].items()):
        for j, pol in enumerate(("random", "targeted_score", "targeted_uncertainty")):
            ax = axes[i, j]
            for L in DELAYS:
                d = np.array([np.nan if x is None else x for x in out["days"][vol][f"{pol}|L={L}"]], dtype=float)
                ax.plot(rates, d, marker=".", label=f"label delay {L} d")
            for dl in DEADLINES:
                ax.axhline(dl, color="grey", lw=0.6, ls=":")
            ax.set(xscale="log", yscale="log", ylim=(1, MAX_DAYS), title=f"{att}: {pol.replace('_', ' ')} audit",
                   xlabel="audit rate (share of allowed traffic)", ylabel="days to detect (80% power)")
            ax.legend(fontsize=7)
    fig.suptitle(f"Recall {R0} -> {R1}, {390 / 31:.1f} frauds/day, one-sided exact test at alpha={ALPHA} (synthetic)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
