"""Segment threshold policies out of sample, their frontier and their side effects (sprint a09-fairness).

Synthetic PaySim-shaped data only. Every policy is chosen on a validation-sized set (the shipped validation split or
one of 24 fresh draws) and scored on the 2.4M-row pool, which nothing is chosen on. Policies are thresholds.py's
(global, capped_fpr, per_segment_cost) plus capped variants that allow c times the global FPR, for the `type` and
`amount_band` segments, with bins fitted on the shipped training split. The shipped model is m0; m1..m4 are
full-pipeline replicates (7 draws each: own validation split + 6 fresh draws). Writes to
experiments/results/a09-fairness/policies/.

Sections: paired out-of-sample comparison vs the global threshold; the frontier of one global threshold swept over
the pool; oracle bounds (best global and best per-group thresholds chosen on the pool itself); who bears the false
positives; per-type recall; gaming (fraud picks its type; fraud caps its amount to land in another band);
per-segment calibration of the deployed calibrated probability; the type-flip counterfactual.

    $PY scripts/sprint/a09-fairness/analysis_policies.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from fraud_detection import config, fairness, thresholds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.RESULTS / "policies"
C_FN, C_FP = config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE
PER = 45_000  # report counts per 45,000 transactions (the size of the test split)
SEGMENTS = ("type", "amount_band")
CAPS = (1.5, 2.0, 3.0)


# --------------------------------------------------------------------------------------------- policy construction
def capped(val, p_val, segment, edges, c):
    """thresholds.py's capped_fpr with the cap at c x the global validation FPR (c = 1 is capped_fpr)."""
    base = thresholds.policies(val, p_val, segment, edges=edges)
    y = val[config.TARGET].to_numpy()
    groups = fairness.SEGMENTS[segment](val, edges).astype(str).to_numpy()
    g_thr = base["global"]["__all__"]
    return {g: max(g_thr, thresholds.threshold_for_fpr(p_val[(groups == g) & (y == 0)], c * base["_global_fpr"]))
            for g in np.unique(groups)}


def choose(val, p_val, edges) -> dict:
    """All policies for one validation draw: name -> (segment or None, per-group thresholds or global threshold)."""
    out = {}
    for seg in SEGMENTS:
        pols = thresholds.policies(val, p_val, seg, edges=edges)
        out.setdefault("global", (None, pols["global"]["__all__"]))
        out[f"capped_fpr[{seg}]"] = (seg, pols["capped_fpr"])
        out[f"per_segment_cost[{seg}]"] = (seg, pols["per_segment_cost"])
        for c in CAPS:
            out[f"capped_{c:g}x[{seg}]"] = (seg, capped(val, p_val, seg, edges, c))
    return out


# --------------------------------------------------------------------------------------------- fast pool scoring
class Scored:
    """A frame's labels, group codes per segment and false-positive / miss counting, vectorised."""

    def __init__(self, frame: pd.DataFrame, edges: dict, scale: float):
        self.y = frame[config.TARGET].to_numpy()
        self.scale = scale
        self.codes, self.names = {}, {}
        for seg in ("type", "amount_band", "origin_balance"):
            c, n = pd.factorize(fairness.SEGMENTS[seg](frame, edges).astype(str))
            self.codes[seg], self.names[seg] = c, [str(x) for x in n]
        self.legit_by = {s: np.bincount(self.codes[s][self.y == 0], minlength=len(self.names[s])) for s in self.codes}
        self.fraud_by = {s: np.bincount(self.codes[s][self.y == 1], minlength=len(self.names[s])) for s in self.codes}

    def thr_vector(self, seg, policy, default):
        lut = np.array([policy.get(n, default) for n in self.names[seg]], dtype=float)
        return lut[self.codes[seg]]

    def flags(self, p, policy_pair, default):
        seg, pol = policy_pair
        thr = pol if seg is None else self.thr_vector(seg, pol, default)
        return p >= thr

    def counts(self, flags) -> dict:
        """Additive counts (they sum across files): totals and, per segment and group, legit rows, false positives,
        frauds and frauds caught."""
        y = self.y
        out = {"fp": int((flags & (y == 0)).sum()), "fn": int((~flags & (y == 1)).sum()), "frauds": int((y == 1).sum()),
               "legit": int((y == 0).sum())}
        for seg in ("type", "amount_band", "origin_balance"):
            k = len(self.names[seg])
            fp_g = np.bincount(self.codes[seg][flags & (y == 0)], minlength=k)
            tp_g = np.bincount(self.codes[seg][flags & (y == 1)], minlength=k)
            for i, n in enumerate(self.names[seg]):
                out[f"fp[{seg}={n}]"] = int(fp_g[i])
                out[f"legit[{seg}={n}]"] = int(self.legit_by[seg][i])
                out[f"tp[{seg}={n}]"] = int(tp_g[i])
                out[f"frauds[{seg}={n}]"] = int(self.fraud_by[seg][i])
        return out

    def metrics(self, flags) -> dict:
        return derive(pd.Series(self.counts(flags)), self.scale)


def derive(c: pd.Series, scale: float) -> dict:
    """Metrics from (possibly summed) counts; cost, fp and fn are per 45,000 transactions (`scale` = 45,000 / rows)."""
    tp = c["frauds"] - c["fn"]
    out = {"cost": (C_FN * c["fn"] + C_FP * c["fp"]) * scale, "fp": c["fp"] * scale, "fn": c["fn"] * scale,
           "recall": tp / c["frauds"], "precision": tp / max(tp + c["fp"], 1)}
    overall = c["fp"] / c["legit"]
    for seg in ("type", "amount_band", "origin_balance"):
        groups = [k[len(f"fp[{seg}="):-1] for k in c.index if k.startswith(f"fp[{seg}=")]
        rates = {g: c[f"fp[{seg}={g}]"] / c[f"legit[{seg}={g}]"] for g in groups
                 if c[f"legit[{seg}={g}]"] >= fairness.MIN_GROUP}
        out[f"disparity[{seg}]"] = max(rates.values()) / overall if overall > 0 and len(rates) >= 2 else np.nan
        for g in groups:
            out[f"fp[{seg}={g}]"] = c[f"fp[{seg}={g}]"] * scale
            f = c[f"frauds[{seg}={g}]"]
            out[f"recall[{seg}={g}]"] = c[f"tp[{seg}={g}]"] / f if f else np.nan
    if "fp[type=TRANSFER]" in c and "fp[type=CASH_OUT]" in c and c["fp[type=CASH_OUT]"] > 0:
        out["fpr_ratio_TRANSFER_vs_CASH_OUT"] = ((c["fp[type=TRANSFER]"] / c["legit[type=TRANSFER]"])
                                                 / (c["fp[type=CASH_OUT]"] / c["legit[type=CASH_OUT]"]))
    return out


def paired(whole: pd.DataFrame, by_file: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per model and policy: mean over validation draws of (policy - global) on the whole pool, with a t interval over
    draws, the 5th/95th percentile across draws, the share of draws on which the policy is lower, and, for additive
    metrics, the pool's own error of that mean (SD over the 8 pool files of the per-file mean difference / sqrt 8)."""
    rows = []
    for (model, pol), part in whole.groupby(["model", "policy"]):
        if pol == "global":
            continue
        base = whole[(whole.model == model) & (whole.policy == "global")].set_index("draw")[metric]
        by_draw = (part.set_index("draw")[metric] - base).dropna()
        n = len(by_draw)
        m = float(by_draw.mean())
        sd = float(by_draw.std(ddof=1)) if n > 1 else np.nan
        tq = sps.t.ppf(0.975, n - 1) if n > 1 else np.nan
        pool_se = np.nan
        if metric in ("cost", "fp", "fn", "recall"):
            mine = by_file[by_file.model == model]
            f_part = mine[mine.policy == pol].set_index(["draw", "file"])[metric]
            f_base = mine[mine.policy == "global"].set_index(["draw", "file"])[metric]
            per_file = (f_part - f_base).groupby(level="file").mean()
            pool_se = float(per_file.std(ddof=1) / np.sqrt(len(per_file)))
        rows.append({"model": model, "policy": pol, "metric": metric, "draws": n, "mean_diff": m,
                     "ci_lo": m - tq * sd / np.sqrt(n), "ci_hi": m + tq * sd / np.sqrt(n),
                     "draw_p05": float(by_draw.quantile(0.05)), "draw_p95": float(by_draw.quantile(0.95)),
                     "share_draws_lower": float((by_draw < 0).mean()), "pool_se_of_mean": pool_se})
    return pd.DataFrame(rows)


def evaluate_draws(model: str, draws: list[pd.DataFrame], pool_by_file: dict, edges: dict) -> list[dict]:
    """Counts per (draw, policy, pool file); thresholds are recorded alongside."""
    rows = []
    for v in draws:
        pols = choose(v, v["p"].to_numpy(), edges)
        default = pols["global"][1]
        for name, pair in pols.items():
            thr = {f"thr[{k}]": t for k, t in pair[1].items()} if pair[0] else {"thr": pair[1]}
            for f, sc in pool_by_file.items():
                rows.append({"model": model, "draw": v["draw"].iloc[0], "file": f, "policy": name,
                             **sc.counts(sc.flags(sc.p[model], pair, default)), **thr})
    return rows


# --------------------------------------------------------------------------------------------- frontier and oracle
def frontier(pool_sc: Scored, p: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in grid:
        m = pool_sc.metrics(p >= t)
        rows.append({"threshold": t, **{k: v for k, v in m.items() if not k.startswith(("fp[", "recall["))}})
    return pd.DataFrame(rows)


def oracle(pool_sc: Scored, p: np.ndarray, seg: str) -> dict:
    """Best global threshold and best per-group thresholds, both chosen on the pool itself (an upper bound on what any
    threshold policy over this segment could gain with unlimited validation data)."""
    y = pool_sc.y
    cand = np.unique(np.r_[p[y == 1], np.nextafter(p.max(), np.inf)])

    def cost_curve(mask):
        lf, lp = np.sort(p[mask & (y == 1)]), np.sort(p[mask & (y == 0)])
        fn = np.searchsorted(lf, cand, side="left")
        fp = len(lp) - np.searchsorted(lp, cand, side="left")
        return C_FN * fn + C_FP * fp

    total = cost_curve(np.ones(len(y), bool))
    best_global = float(total.min()) * pool_sc.scale
    per_group = 0.0
    thr = {}
    for i, n in enumerate(pool_sc.names[seg]):
        c = cost_curve(pool_sc.codes[seg] == i)
        per_group += float(c.min())
        thr[n] = float(cand[int(np.argmin(c))])
    return {"segment": seg, "best_global_cost": best_global,
            "best_global_threshold": float(cand[int(np.argmin(total))]),
            "best_per_group_cost": per_group * pool_sc.scale, "per_group_thresholds": thr,
            "max_gain_from_segmenting": best_global - per_group * pool_sc.scale}


# --------------------------------------------------------------------------------------------- side effects
def threshold_of(seg, pol, default, group):
    """The threshold a policy applies to `group` (a global policy applies its one threshold to every group)."""
    return pol if seg is None else pol.get(group, default)


def gaming_type(pool_df: pd.DataFrame, pols: dict, default: float) -> dict:
    """Each TRANSFER / CASH_OUT fraud scored as it is and with its type flipped (the generator draws a fraud's type
    independently of everything else, so the flipped row is an equally valid fraud of the other type)."""
    fr = pool_df[(pool_df[config.TARGET] == 1) & pool_df["type"].isin(["TRANSFER", "CASH_OUT"])]
    p, pf, t = fr["p_m0"].to_numpy(), fr["pf_m0"].to_numpy(), fr["type"].to_numpy()
    out = {}
    for name, (seg, pol) in pols.items():
        if seg not in (None, "type"):
            continue
        tT, tC = threshold_of(seg, pol, default, "TRANSFER"), threshold_of(seg, pol, default, "CASH_OUT")
        own_thr = np.where(t == "TRANSFER", tT, tC)
        other_thr = np.where(t == "TRANSFER", tC, tT)
        caught_own, caught_flip = p >= own_thr, pf >= other_thr
        as_T = np.where(t == "TRANSFER", p, pf) >= tT
        as_C = np.where(t == "TRANSFER", pf, p) >= tC
        out[name] = {"recall_clean": float(caught_own.mean()), "recall_all_as_TRANSFER": float(as_T.mean()),
                     "recall_all_as_CASH_OUT": float(as_C.mean()),
                     "recall_fraud_picks_type": float((caught_own & caught_flip).mean()), "frauds": int(len(fr))}
    return out


def gaming_amount(pool_df: pd.DataFrame, gam: pd.DataFrame, pols: dict, default: float, edges: dict) -> dict:
    """A fraud caps its amount at the edge of band k (k = 1..4) and is judged by band k's threshold; staying in its
    own band is option 5. 'Picks band' = caught only if caught under every option it has."""
    fr = pool_df[pool_df[config.TARGET] == 1][["file", "row", "p_m0", "amount"]]
    g = fr.merge(gam.drop(columns=["amount"]), on=["file", "row"], how="left", validate="one_to_one")
    assert len(g) == len(fr) and g["pa1_m0"].notna().all()
    own_band = fairness.SEGMENTS["amount_band"](g, edges).astype(str).to_numpy()
    out = {}
    for name, (seg, pol) in pols.items():
        if seg not in (None, "amount_band"):
            continue
        lut = {lab: threshold_of(seg, pol, default, lab) for lab in fairness.AMOUNT_LABELS}
        caught_clean = g["p_m0"].to_numpy() >= np.array([lut[b] for b in own_band])
        res = {"recall_clean": float(caught_clean.mean()), "frauds": int(len(g))}
        caught_all = caught_clean.copy()
        for k, lab in enumerate(fairness.AMOUNT_LABELS[:4], start=1):
            above = g["amount"].to_numpy() > np.floor(edges["amount_band"][k - 1] * 100) / 100  # rows that must move
            ck = np.where(above, g[f"pa{k}_m0"].to_numpy() >= lut[lab], caught_clean)
            res[f"recall_cap_to_{lab}"] = float(ck.mean())
            res[f"amount_kept_cap_to_{lab}"] = float((g[f"amount{k}"] / g["amount"]).mean())
            caught_all &= ck
        res["recall_fraud_picks_band"] = float(caught_all.mean())
        out[name] = res
    return out


def calibration_by_group(frame: pd.DataFrame, edges: dict, min_frauds: int) -> pd.DataFrame:
    """Observed vs expected (sum of the calibrated probability) fraud count per group, exact Poisson interval for the
    observed count, for groups with at least `min_frauds` frauds; and the fraud rate inside each decision region."""
    y, pc = frame[config.TARGET].to_numpy(), frame["pc_m0"].to_numpy()
    lo, hi = common.load_shipped()["review_band"]  # the deployed band: review inside [lo, hi), block at or above hi
    regions = np.digitize(pc, [lo, 1 / 11, 0.5, hi])
    rnames = ["allow <0.0091", "review 0.0091-0.091", "review 0.091-0.5", "review 0.5-0.9", "block >=0.9"]
    assert abs(lo - 0.0091) < 1e-4 and abs(hi - 0.9) < 1e-9, (lo, hi)  # the column names quote the shipped band
    rows = []
    for seg in fairness.SEGMENTS:
        g = fairness.SEGMENTS[seg](frame, edges).astype(str).to_numpy()
        for k in sorted(pd.unique(g)):
            m = g == k
            o, e = int(y[m].sum()), float(pc[m].sum())
            if o < min_frauds:
                continue
            lo, hi = sps.chi2.ppf(0.025, 2 * o) / 2 if o else 0.0, sps.chi2.ppf(0.975, 2 * o + 2) / 2
            row = {"segment": seg, "group": k, "rows": int(m.sum()), "observed": o, "expected": e,
                   "o_over_e": o / e if e else np.nan, "o_over_e_lo": lo / e if e else np.nan,
                   "o_over_e_hi": hi / e if e else np.nan}
            for r, rn in enumerate(rnames):
                mr = m & (regions == r)
                row[f"rows[{rn}]"] = int(mr.sum())
                row[f"fraud_rate[{rn}]"] = float(y[mr].mean()) if mr.any() else np.nan
                row[f"mean_pc[{rn}]"] = float(pc[mr].mean()) if mr.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def type_flip(pool_df: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Legit and fraud TRANSFER / CASH_OUT rows scored as they are and with the type flipped."""
    rows = []
    for t in ("TRANSFER", "CASH_OUT"):
        for lab, yv in (("legit", 0), ("fraud", 1)):
            m = (pool_df["type"].to_numpy() == t) & (pool_df[config.TARGET].to_numpy() == yv)
            p = np.clip(pool_df["p_m0"].to_numpy()[m], 1e-12, 1 - 1e-12)
            pf = np.clip(pool_df["pf_m0"].to_numpy()[m], 1e-12, 1 - 1e-12)
            k, kf = int((p >= thr).sum()), int((pf >= thr).sum())
            lo, hi = common.wilson(np.array([k, kf]), np.array([m.sum(), m.sum()]))
            rows.append({"type": t, "label": lab, "rows": int(m.sum()), "flag_rate": k / m.sum(),
                         "flag_rate_lo": lo[0], "flag_rate_hi": hi[0], "flag_rate_type_flipped": kf / m.sum(),
                         "flipped_lo": lo[1], "flipped_hi": hi[1],
                         "median_logit_shift": float(np.median(np.log(pf / (1 - pf)) - np.log(p / (1 - p))))})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    edges = common.shipped_edges()
    pool = common.pool()
    pool_by_file = {}
    for s in common.POOL_SEEDS:
        part = pool[pool.file == s].reset_index(drop=True)
        sc = Scored(part, edges, PER / len(part))
        sc.p = {m: part[f"p_{m}"].to_numpy() for m in common.MODELS}
        pool_by_file[s] = sc
    print(f"pool ready: {len(pool):,} rows, {int(pool[config.TARGET].sum())} frauds, {time.time() - t0:.0f}s",
          flush=True)

    # ---- paired out-of-sample comparison
    draws_fresh = common.val_draws()
    rows = []
    shipped_val = common.read("shipped_val").rename(columns={"p_m0": "p"}).assign(draw="shipped")
    m0_draws = [shipped_val] + [d.rename(columns={"p_m0": "p"}) for d in draws_fresh]
    rows += evaluate_draws("m0", m0_draws, pool_by_file, edges)
    print(f"m0: {len(m0_draws)} draws evaluated, {time.time() - t0:.0f}s", flush=True)
    for s in common.TRAIN_SEEDS:  # one fixed group definition (shipped training edges) for every model
        key = f"m{s}"
        own = common.read(f"{key}_val").assign(draw="own")
        extra = [d.drop(columns=["p"], errors="ignore").rename(columns={f"p_{key}": "p"}) for d in draws_fresh[:6]]
        rows += evaluate_draws(key, [own] + extra, pool_by_file, edges)
        print(f"{key}: evaluated, {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    keys = ["model", "draw", "policy"]
    count_cols = [c for c in res.columns if not c.startswith("thr") and c not in keys + ["file"]]
    thr_cols = [c for c in res.columns if c.startswith("thr")]
    file_rows = len(pool) // len(common.POOL_SEEDS)
    by_file = pd.DataFrame([{**r[keys + ["file"]].to_dict(), **derive(r[count_cols], PER / file_rows)}
                            for _, r in res.iterrows()])
    summed = res.groupby(keys)[count_cols].sum()
    whole = pd.DataFrame([{**dict(zip(keys, k, strict=True)), **derive(r, PER / len(pool))}
                          for k, r in summed.iterrows()])
    whole = whole.merge(res.groupby(keys)[thr_cols].first().reset_index(), on=keys)
    whole.to_csv(OUT / "policy_draws.csv", index=False)
    summ = pd.concat([paired(whole, by_file, m) for m in ("cost", "fp", "fn", "recall", "disparity[type]",
                                                           "disparity[amount_band]", "fpr_ratio_TRANSFER_vs_CASH_OUT")])
    summ.to_csv(OUT / "paired_vs_global.csv", index=False)

    # ---- frontier and oracle (shipped model, whole pool)
    full = Scored(pool, edges, PER / len(pool))
    p0 = pool["p_m0"].to_numpy()
    grid = 1 / (1 + np.exp(-np.linspace(-3, 7, 121)))
    frontier(full, p0, grid).to_csv(OUT / "frontier_global_threshold.csv", index=False)
    common.write_json(OUT / "oracle.json", {seg: oracle(full, p0, seg) for seg in ("type", "amount_band",
                                                                                   "origin_balance")})
    print(f"frontier and oracle: {time.time() - t0:.0f}s", flush=True)

    # ---- side effects for the policies chosen on the shipped validation split, and averaged over draws
    pols_shipped = choose(shipped_val, shipped_val["p"].to_numpy(), edges)
    default = pols_shipped["global"][1]
    gam = common.pool_gaming()
    side = {"policies_on_shipped_validation": {k: (v[0], v[1]) for k, v in pols_shipped.items()},
            "gaming_type": gaming_type(pool, pols_shipped, default),
            "gaming_amount": gaming_amount(pool, gam, pols_shipped, default, edges)}
    over_draws = {"gaming_type": [], "gaming_amount": []}
    for v in m0_draws[1:]:
        pv = choose(v, v["p"].to_numpy(), edges)
        over_draws["gaming_type"].append(gaming_type(pool, pv, pv["global"][1]))
        over_draws["gaming_amount"].append(gaming_amount(pool, gam, pv, pv["global"][1], edges))
    side["gaming_over_fresh_draws"] = {
        sec: {pol: {k: [float(np.mean([d[pol][k] for d in lst])), float(np.min([d[pol][k] for d in lst])),
                        float(np.max([d[pol][k] for d in lst]))] for k in lst[0][pol]}
              for pol in lst[0]} for sec, lst in over_draws.items()}
    side["gaming_over_fresh_draws_note"] = "[mean, min, max] over 24 fresh validation draws"
    common.write_json(OUT / "side_effects.json", side)
    calibration_by_group(pool, edges, 50).to_csv(OUT / "calibration_by_group_pool.csv", index=False)
    calibration_by_group(common.read("shipped_test"), edges, 20).to_csv(OUT / "calibration_by_group_test.csv",
                                                                         index=False)
    type_flip(pool, float(common.load_shipped()["threshold"])).to_csv(OUT / "type_flip.csv", index=False)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
