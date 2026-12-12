"""Segment audit, re-examined (sprint a09-fairness). Synthetic PaySim-shaped data only.

Reads the scored compact frames from the cache (build_models.py, score_fresh.py) and writes tables to
experiments/results/a09-fairness/segments/. Pool statistics are sums of per-file counts (each file 300k rows), so no
label array ever spans the whole 2.4M-row pool. Sections:

  anatomy     legit / fraud counts per group in validation, test and the pool
  rates       per-group FPR, FNR, precision, alert rate (raw rule, as fairness.py audits) and false-block / review
              rates (the deployed rule) on the shipped test with Wilson intervals; population values from the pool;
              how many test intervals contain the population value
  disparity   worst-group ratio on each model's own test split: point value, stratified bootstrap with the worst
              group chosen again in every resample, conditional binomial test (Holm); population ratio on the pool;
              for the shipped model and four full-pipeline replicates; also under alternative binnings
  pairwise    FPR ratio between two fraud-bearing groups (no structurally fraud-free group in the comparison)
  null        false-flag rate of the three flag rules on random partitions of the test's legit rows
  chunks      the three rules on 48 fresh test-sized sets: how often each segment is flagged, interval coverage
  floor       the smallest ratio a policy can reach without flagging groups that never carry fraud
  aud37       the shipped test's ratios with per-frame bins vs bins fitted on training data
  deployed    the ratio for the deployed three-way decision (legit rows held for review or blocked; OOD-forced)

    $PY scripts/sprint/a09-fairness/analysis_segments.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from fraud_detection import config, fairness

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.RESULTS / "segments"
FLAG = fairness.DISPARITY_FLAG
SEGS = list(fairness.SEGMENTS)
B_TEST = 4000
RNG = np.random.default_rng(20261128)


# ------------------------------------------------------------------------------------------------ segment variants
def _cut(values, edges, names):
    return np.asarray(names, dtype=object)[np.searchsorted(np.asarray(edges, float), values, side="left")]


def variants(train_amount: np.ndarray, train_orig: np.ndarray) -> dict:
    """Alternative binnings, all with edges fixed on the shipped training split; None = row left out."""
    pos = train_orig[train_orig > 0]
    med = float(np.median(pos))

    def q(x, k):
        return np.quantile(x, np.arange(1, k) / k)

    hours6 = np.asarray([f"{4 * i}-{4 * i + 3}" for i in range(6)], dtype=object)
    hours24 = np.asarray([str(h) for h in range(24)], dtype=object)
    return {
        "amount_tertiles": lambda f: _cut(f.amount.to_numpy(), q(train_amount, 3), ["t1", "t2", "t3"]),
        "amount_deciles": lambda f: _cut(f.amount.to_numpy(), q(train_amount, 10), [f"d{i}" for i in range(1, 11)]),
        "amount_log10": lambda f: _cut(f.amount.to_numpy(), [100, 1e3, 1e4, 1e5],
                                       ["<100", "100-1k", "1k-10k", "10k-100k", ">=100k"]),
        "origin_tertiles": lambda f: np.where(f.oldbalanceOrg.to_numpy() == 0, "empty",
                                              _cut(f.oldbalanceOrg.to_numpy(), q(pos, 3), ["o1", "o2", "o3"])),
        "origin_nonempty_only": lambda f: np.where(f.oldbalanceOrg.to_numpy() == 0, None,
                                                   _cut(f.oldbalanceOrg.to_numpy(), [med], ["low", "high"])),
        "type_fraud_bearing_only": lambda f: np.where(f.type.isin(["TRANSFER", "CASH_OUT"]).to_numpy(),
                                                      f.type.to_numpy(dtype=object), None),
        "hour_2": lambda f: np.where((f.step.to_numpy() % 24) < 12, "0-11", "12-23").astype(object),
        "hour_6": lambda f: hours6[(f.step.to_numpy() % 24) // 4],
        "hour_24": lambda f: hours24[f.step.to_numpy() % 24],
        "new_destination": lambda f: np.where(f.dest_prior_txns.to_numpy() == 0, "new payee",
                                              "known payee").astype(object),
    }


def labels(frame: pd.DataFrame, seg: str, edges: dict, extra: dict) -> np.ndarray:
    if seg in fairness.SEGMENTS:
        return fairness.SEGMENTS[seg](frame, edges).astype(str).to_numpy(dtype=object)
    return extra[seg](frame)


def pool_files():
    for s in common.POOL_SEEDS:
        yield s, common.read(f"fresh_{s}")


# ------------------------------------------------------------------------------------------------ counting
# A segment's legit rows are summarised as cells C (k x 2): column 0 legit rows not flagged, column 1 flagged (FP).
def cell_counts(g, fp) -> dict:
    """{group: [legit not flagged, legit flagged]} for labels g and 0/1 false-positive indicators fp of the same legit
    rows; rows labelled None drop out of the segment and of its overall rate. Additive across files."""
    keep = pd.notna(g)
    codes, uniq = pd.factorize(pd.Series(np.asarray(g, dtype=object)[keep], dtype=object))
    fp = np.asarray(fp)[keep].astype(np.int64)
    total = np.bincount(codes, minlength=len(uniq))
    flagged = np.bincount(codes, weights=fp, minlength=len(uniq)).astype(np.int64)
    return {str(u): np.array([total[i] - flagged[i], flagged[i]], dtype=np.int64) for i, u in enumerate(uniq)}


def merge_counts(a: dict, b: dict) -> dict:
    out = {k: v.copy() for k, v in a.items()}
    for k, v in b.items():
        out[k] = out[k] + v if k in out else v.copy()
    return out


def to_cells(d: dict):
    names = sorted(d)
    return names, np.array([d[n] for n in names], dtype=np.int64).reshape(len(names), 2)


def cells(g, fp):
    return to_cells(cell_counts(g, fp))


def pool_cells_all(models: dict, thresholds: dict, edges_by: dict, segs: list, extra: dict) -> dict:
    """{(model, segment): (names, C)} for the whole pool and each model's raw rule; each file is read once."""
    acc = {}
    for _, f in pool_files():
        y = f[config.TARGET].to_numpy()
        shared = {}
        for m in models:
            fp = (f[f"p_{m}"].to_numpy() >= thresholds[m])[y == 0]
            for seg in segs:
                if seg in ("amount_band", "origin_balance"):  # depend on the model's own training edges
                    g = labels(f, seg, edges_by[m], extra)[y == 0]
                else:
                    if seg not in shared:
                        shared[seg] = labels(f, seg, edges_by[m], extra)[y == 0]
                    g = shared[seg]
                c = cell_counts(g, fp)
                acc[(m, seg)] = merge_counts(acc[(m, seg)], c) if (m, seg) in acc else c
    return {k: to_cells(v) for k, v in acc.items()}


COUNT_COLS = ("rows", "legit", "frauds", "fp", "tp", "alerts", "legit_reviewed", "legit_blocked", "reviewed",
              "fraud_blocked", "fraud_allowed", "legit_ood_reviewed")


def group_counts(f: pd.DataFrame, g: np.ndarray, thr: float) -> pd.DataFrame:
    """Additive per-group counts for the raw rule (p >= thr) and the deployed decision (dec_m0; OOD forces review,
    counted separately as legit_ood_reviewed)."""
    y = f[config.TARGET].to_numpy()
    alert = f["p_m0"].to_numpy() >= thr
    dec = f["dec_m0"].to_numpy()
    ood = f["ood_m0"].to_numpy().astype(bool)
    L, P = y == 0, y == 1
    ind = {"rows": np.ones(len(y), bool), "legit": L, "frauds": P, "fp": alert & L, "tp": alert & P, "alerts": alert,
           "legit_reviewed": (dec == 1) & L, "legit_blocked": (dec == 2) & L, "reviewed": dec == 1,
           "fraud_blocked": (dec == 2) & P, "fraud_allowed": (dec == 0) & P, "legit_ood_reviewed": ood & L}
    df = pd.DataFrame({k: v.astype(np.int64) for k, v in ind.items()})
    df["group"] = g
    return df.groupby("group")[list(COUNT_COLS)].sum()


def rates(t: pd.DataFrame) -> pd.DataFrame:
    """Rates with Wilson intervals from summed counts."""
    t = t.copy()
    spec = {"fpr": ("fp", "legit"), "fnr": ("fn", "frauds"), "precision": ("tp", "alerts"),
            "alert_rate": ("alerts", "rows"), "legit_review_rate": ("legit_reviewed", "legit"),
            "false_block_rate": ("legit_blocked", "legit"), "review_rate": ("reviewed", "rows"),
            "fraud_allowed_rate": ("fraud_allowed", "frauds"), "fraud_block_rate": ("fraud_blocked", "frauds"),
            "legit_ood_review_rate": ("legit_ood_reviewed", "legit")}
    t["fn"] = t["frauds"] - t["tp"]
    for name, (k, n) in spec.items():
        num, den = t[k].to_numpy(dtype=float), t[n].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            t[name] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        t[f"{name}_lo"], t[f"{name}_hi"] = common.wilson(num, den)
    return t


# ------------------------------------------------------------------------------------------------ inference pieces
def ratio_from_cells(C, eligible_min=fairness.MIN_GROUP):
    n_g, fp_g = C.sum(axis=1), C[:, 1]
    ok = n_g >= eligible_min
    overall = fp_g.sum() / n_g.sum() if n_g.sum() else 0.0
    if ok.sum() < 2 or overall == 0:
        return np.nan, None
    rates_ = np.where(ok, fp_g / np.maximum(n_g, 1), -np.inf)
    j = int(np.argmax(rates_))
    return float(rates_[j] / overall), j


def boot_ratio(C, B: int, rng, eligible_min=fairness.MIN_GROUP):
    """Stratified (legit-row) bootstrap of the worst-group ratio, the worst group chosen again in every resample."""
    counts = C.astype(float).ravel()
    N = int(counts.sum())
    draws = rng.multinomial(N, counts / N, size=B).reshape(B, *C.shape)
    n_g, fp_g = draws.sum(axis=2), draws[:, :, 1]
    overall = fp_g.sum(axis=1) / N
    with np.errstate(invalid="ignore", divide="ignore"):
        r_ = np.where(n_g >= eligible_min, fp_g / np.maximum(n_g, 1), -np.inf)
        r = r_.max(axis=1) / overall
    return r[np.isfinite(r)]


def binom_test_flag(C, alpha=0.05, line=FLAG, eligible_min=fairness.MIN_GROUP):
    """Conditional exact test of H0_g: ratio_g <= line, for every group g. Given the segment's total false positives
    F, a group's count is Binomial(F, ratio_g * n_g / N), so P(X >= fp_g | F, line * n_g / N) is a valid one-sided p
    value; Holm over the segment's eligible groups. Returns (flag, smallest Holm-adjusted p, index of that group)."""
    n_g, fp_g = C.sum(axis=1), C[:, 1]
    N, F = n_g.sum(), fp_g.sum()
    ok = np.flatnonzero(n_g >= eligible_min)
    if F == 0 or len(ok) < 2:
        return False, 1.0, None
    p = sps.binom.sf(fp_g[ok] - 1, F, np.minimum(line * n_g[ok] / N, 1.0))
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1.0, (len(ok) - np.arange(len(ok))) * p[order]))
    return bool(adj[0] < alpha), float(adj[0]), int(ok[order[0]])


def disparity_row(names, C, B=B_TEST, rng=RNG):
    point, j = ratio_from_cells(C)
    bt = boot_ratio(C, B, rng) if np.isfinite(point) else np.array([])
    lo, hi = (np.percentile(bt, [2.5, 97.5]) if len(bt) else (np.nan, np.nan))
    flag_c, p_c, _ = binom_test_flag(C)
    return {"ratio": point, "worst_group": names[j] if j is not None else None, "boot_lo": float(lo),
            "boot_hi": float(hi), "flag_point": bool(point > FLAG) if np.isfinite(point) else False,
            "flag_boot_lo": bool(lo > FLAG) if np.isfinite(lo) else False, "flag_binom_holm": flag_c,
            "binom_holm_p": p_c, "fp_total": int(C[:, 1].sum()), "n_legit": int(C.sum()), "groups": int(len(C))}


# ------------------------------------------------------------------------------------------------ sections
def anatomy_and_rates(val, test, edges, thr):
    """Per-group counts and rates for validation, test and the pool (pool = sum over files, each read once)."""
    out = []
    for name, f in (("val", val), ("test", test)):
        for seg in SEGS:
            out.append(rates(group_counts(f, labels(f, seg, edges, {}), thr)).reset_index().assign(segment=seg,
                                                                                                   frame=name))
    tot = {}
    for _, f in pool_files():
        for seg in SEGS:
            c = group_counts(f, labels(f, seg, edges, {}), thr)
            tot[seg] = c if seg not in tot else tot[seg].add(c, fill_value=0)
    for seg in SEGS:
        out.append(rates(tot[seg]).reset_index().assign(segment=seg, frame="pool"))
    return pd.concat(out, ignore_index=True)


def coverage(rt: pd.DataFrame) -> pd.DataFrame:
    test = rt[rt.frame == "test"].set_index(["segment", "group"])
    pool = rt[rt.frame == "pool"].set_index(["segment", "group"])
    rows = []
    for metric in ("fpr", "fnr", "precision", "alert_rate", "legit_review_rate", "false_block_rate", "review_rate"):
        mp = pool[metric].reindex(test.index)
        valid = test[f"{metric}_lo"].notna() & mp.notna()
        inside = (test[f"{metric}_lo"] <= mp) & (mp <= test[f"{metric}_hi"])
        rows.append({"metric": metric, "groups": int(valid.sum()), "covered": int((inside & valid).sum()),
                     "missed": ", ".join(f"{s}={g}" for (s, g) in test.index[valid & ~inside])})
    return pd.DataFrame(rows)


def disparity_section(tests: dict, thresholds: dict, edges_by: dict, extra: dict) -> pd.DataFrame:
    segs = SEGS + list(extra)
    pool = pool_cells_all(list(tests), thresholds, edges_by, segs, extra)
    rows = []
    for mkey, test in tests.items():
        thr, edges = thresholds[mkey], edges_by[mkey]
        y = test[config.TARGET].to_numpy()
        fp_t = (test["p"].to_numpy() >= thr)[y == 0]
        for seg in segs:
            g = labels(test, seg, edges, extra)[y == 0]
            names, C = cells(g, fp_t)
            r = disparity_row(names, C)
            pn, pC = pool[(mkey, seg)]
            pr, pj = ratio_from_cells(pC)
            rows.append({"model": mkey, "segment": seg, "threshold": thr, **r, "pop_ratio": pr,
                         "pop_worst": pn[pj] if pj is not None else None, "pop_fp": int(pC[:, 1].sum()),
                         "pop_legit": int(pC.sum()),
                         "pop_group_fpr": {n: float(pC[i, 1] / max(pC[i].sum(), 1)) for i, n in enumerate(pn)},
                         "test_group_fp": {n: int(C[i, 1]) for i, n in enumerate(names)}})
    return pd.DataFrame(rows)


def pairwise_section(rt: pd.DataFrame) -> pd.DataFrame:
    """FPR ratio between two fraud-bearing groups; conditional binomial (Clopper-Pearson) interval for the ratio."""
    pairs = [("type", "TRANSFER", "CASH_OUT"), ("origin_balance", "high", "low"), ("amount_band", "q5 largest", "q4")]
    rows = []
    for seg, a, b in pairs:
        for name in ("test", "pool"):
            t = rt[(rt.frame == name) & (rt.segment == seg)].set_index("group")
            ka, na, kb, nb = (int(t.loc[a, "fp"]), int(t.loc[a, "legit"]), int(t.loc[b, "fp"]), int(t.loc[b, "legit"]))
            lo = hi = p_eq = np.nan
            if ka + kb:
                ci = sps.binomtest(ka, ka + kb).proportion_ci(method="exact")
                lo = (ci.low / (1 - ci.low)) * nb / na if ci.low < 1 else np.nan
                hi = (ci.high / (1 - ci.high)) * nb / na if ci.high < 1 else np.inf
                p_eq = float(sps.binomtest(ka, ka + kb, na / (na + nb)).pvalue)
            rows.append({"segment": seg, "a": a, "b": b, "frame": name, "fp_a": ka, "legit_a": na, "fp_b": kb,
                         "legit_b": nb, "ratio": (ka / na) / (kb / nb) if kb else np.nan, "lo": lo, "hi": hi,
                         "p_two_sided_equal_rates": p_eq})
    return pd.DataFrame(rows)


def null_rules(test, thr, ks=(2, 3, 4, 5, 10, 24), reps=1000, B=400, rng=RNG):
    """False-flag rate of each rule when the groups are random (permutation of the test's legit rows)."""
    y = test[config.TARGET].to_numpy()
    fp = (test["p_m0"].to_numpy() >= thr)[y == 0].astype(int)
    N = len(fp)
    rows = []
    for k in ks:
        flags = {"point": 0, "boot_lo": 0, "binom_holm": 0}
        for _ in range(reps):
            codes = rng.permutation(np.arange(N) % k)
            C = np.zeros((k, 2), dtype=np.int64)
            np.add.at(C, (codes, fp), 1)
            point, _ = ratio_from_cells(C)
            bt = boot_ratio(C, B, rng)
            flags["point"] += bool(point > FLAG)
            flags["boot_lo"] += bool(len(bt) and np.percentile(bt, 2.5) > FLAG)
            flags["binom_holm"] += binom_test_flag(C)[0]
        row = {"groups": k, "fp_total": int(fp.sum()), "reps": reps}
        for r, v in flags.items():
            lo, hi = common.wilson(v, reps)
            row.update({f"false_flag_{r}": v / reps, f"false_flag_{r}_lo": float(lo), f"false_flag_{r}_hi": float(hi)})
        rows.append(row)
    return pd.DataFrame(rows)


def chunk_rules(edges, thr, extra, pops: dict, n_chunks=6, B=400, rng=RNG):
    """Each pool file cut into 6 test-sized sets (45,000 rows, 58 frauds): how often each rule flags each segment,
    and whether the bootstrap interval covers the population ratio."""
    rows = []
    for s, f in pool_files():
        r = np.random.default_rng(s)
        yy = f[config.TARGET].to_numpy()
        pos, neg = r.permutation(np.flatnonzero(yy == 1)), r.permutation(np.flatnonzero(yy == 0))
        n_neg = 45_000 - 58
        for i in range(n_chunks):
            ch = f.iloc[np.r_[pos[i * 58:(i + 1) * 58], neg[i * n_neg:(i + 1) * n_neg]]]
            yc = ch[config.TARGET].to_numpy()
            fpc = (ch["p_m0"].to_numpy() >= thr)[yc == 0]
            for seg in SEGS + list(extra):
                names, C = cells(labels(ch, seg, edges, extra)[yc == 0], fpc)
                point, _ = ratio_from_cells(C)
                bt = boot_ratio(C, B, rng) if np.isfinite(point) else np.array([])
                lo, hi = (np.percentile(bt, [2.5, 97.5]) if len(bt) else (np.nan, np.nan))
                rows.append({"file": s, "chunk": i, "segment": seg, "ratio": point, "lo": lo, "hi": hi,
                             "flag_point": bool(point > FLAG), "flag_boot_lo": bool(lo > FLAG),
                             "flag_binom_holm": binom_test_flag(C)[0], "fp_total": int(C[:, 1].sum()),
                             "pop_ratio": pops[seg], "covers_pop": bool(lo <= pops[seg] <= hi)})
    return pd.DataFrame(rows)


def floor_section(rt: pd.DataFrame, test: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Smallest worst/overall ratio reachable by any policy that never flags a group carrying no fraud in the
    population: all flags then fall on the fraud-bearing groups, and the ratio is at least N_legit / N_legit(those)."""
    rows = []
    pool = rt[rt.frame == "pool"]
    for seg in SEGS:
        t = pool[pool.segment == seg].set_index("group")
        free = [g for g in t.index if t.loc[g, "frauds"] == 0]
        share = float(t.loc[free, "legit"].sum() / t["legit"].sum()) if free else 0.0
        never = [g for g in t.index if t.loc[g, "fp"] == 0]
        share_never = float(t.loc[never, "legit"].sum() / t["legit"].sum()) if never else 0.0
        floor = 1 / (1 - share)
        rows.append({"segment": seg, "fraud_free_groups_in_pool": "; ".join(free), "legit_share_fraud_free": share,
                     "floor_ratio": floor, "clearable_without_flagging_fraud_free": bool(floor <= FLAG),
                     "groups_never_flagged_in_pool": "; ".join(never),
                     "floor_if_those_stay_unflagged": 1 / (1 - share_never)})
    y = test[config.TARGET].to_numpy()
    fp = (test["p_m0"].to_numpy() >= thr) & (y == 0)
    typ = test["type"].to_numpy()
    worst = max(fp[typ == t].sum() / ((typ == t) & (y == 0)).sum() for t in ("TRANSFER", "CASH_OUT"))
    need = int(np.ceil(worst * (y == 0).sum() / FLAG - fp.sum()))
    rows.append({"segment": "type (shipped test): false positives to add on fraud-free types to clear the line",
                 "floor_ratio": float(need), "fraud_free_groups_in_pool": f"currently {int(fp.sum())} FPs"})
    return pd.DataFrame(rows)


def deployed_section(test: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """The same worst-group / overall ratio for the rule that is deployed (predict.score: calibrated probability,
    review band, OOD override), on legitimate rows. Events: `held` = not allowed straight through (reviewed or
    blocked), `held_by_score` = held without the OOD flag, `ood_forced` = flagged out-of-distribution (always reviewed).
    fairness.py audits `p >= threshold`, which is not the deployed rule (AUD-09)."""
    events = {"held": lambda f: f["dec_m0"].to_numpy() >= 1,
              "held_by_score": lambda f: (f["dec_m0"].to_numpy() >= 1) & ~f["ood_m0"].to_numpy().astype(bool),
              "ood_forced": lambda f: f["ood_m0"].to_numpy().astype(bool)}
    acc = {}
    for _, f in pool_files():
        legit = f[config.TARGET].to_numpy() == 0
        for seg in SEGS:
            g = labels(f, seg, edges, {})[legit]
            for ev, fn in events.items():
                c = cell_counts(g, fn(f)[legit])
                acc[(seg, ev)] = merge_counts(acc[(seg, ev)], c) if (seg, ev) in acc else c
    legit = test[config.TARGET].to_numpy() == 0
    rows = []
    for seg in SEGS:
        g = labels(test, seg, edges, {})[legit]
        for ev, fn in events.items():
            names, C = cells(g, fn(test)[legit])
            pn, pC = to_cells(acc[(seg, ev)])
            pr, pj = ratio_from_cells(pC)
            lo, hi = common.wilson(pC[:, 1], pC.sum(axis=1))
            rows.append({"segment": seg, "event": ev, **disparity_row(names, C), "pop_ratio": pr,
                         "pop_worst": pn[pj] if pj is not None else None, "pop_events": int(pC[:, 1].sum()),
                         "pop_legit": int(pC.sum()), "pop_overall_rate": float(pC[:, 1].sum() / pC.sum()),
                         "pop_group_rate": {n: float(pC[i, 1] / max(pC[i].sum(), 1)) for i, n in enumerate(pn)},
                         "pop_group_rate_wilson": {n: [float(lo[i]), float(hi[i])] for i, n in enumerate(pn)},
                         "pop_group_events": {n: int(pC[i, 1]) for i, n in enumerate(pn)},
                         "test_group_events": {n: int(C[i, 1]) for i, n in enumerate(names)},
                         "test_group_legit": {n: int(C[i].sum()) for i, n in enumerate(names)}})
    return pd.DataFrame(rows).rename(columns={"fp_total": "events_total"})


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    edges = common.shipped_edges()
    tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["amount", "oldbalanceOrg"])
    extra = variants(tr["amount"].to_numpy(), tr["oldbalanceOrg"].to_numpy())
    thr0 = float(common.load_shipped()["threshold"])
    val, test = common.read("shipped_val"), common.read("shipped_test")

    rt = anatomy_and_rates(val, test, edges, thr0)
    rt.to_csv(OUT / "group_rates.csv", index=False)
    coverage(rt).to_csv(OUT / "group_rates_coverage.csv", index=False)
    pairwise_section(rt).to_csv(OUT / "pairwise.csv", index=False)
    floor_section(rt, test, thr0).to_csv(OUT / "floor.csv", index=False)
    print(f"anatomy, rates, pairwise, floor: {time.time() - t0:.0f}s", flush=True)

    reps = {f"m{s}": common.load_replicate(s) for s in common.TRAIN_SEEDS}
    tests = {"m0": test.rename(columns={"p_m0": "p"}), **{k: common.read(f"{k}_test") for k in reps}}
    thresholds = {"m0": thr0, **{k: float(b["threshold"]) for k, b in reps.items()}}
    edges_by = {"m0": edges, **{k: b["edges"] for k, b in reps.items()}}
    disp = disparity_section(tests, thresholds, edges_by, extra)
    disp.to_csv(OUT / "disparity.csv", index=False)
    print(f"disparity: {time.time() - t0:.0f}s", flush=True)

    y = test[config.TARGET].to_numpy()
    fp = (test["p_m0"].to_numpy() >= thr0)[y == 0]
    aud37 = []
    for seg in ("amount_band", "origin_balance"):
        own = fairness.SEGMENTS[seg](test).astype(str).to_numpy(dtype=object)[y == 0]
        fit = labels(test, seg, edges, {})[y == 0]
        aud37.append({"segment": seg, "ratio_per_frame_bins": ratio_from_cells(cells(own, fp)[1])[0],
                      "ratio_train_bins": ratio_from_cells(cells(fit, fp)[1])[0],
                      "legit_rows_changing_group": int((own != fit).sum())})
    pd.DataFrame(aud37).to_csv(OUT / "aud37_bins.csv", index=False)

    null_rules(test, thr0).to_csv(OUT / "null_rules.csv", index=False)
    print(f"null rules: {time.time() - t0:.0f}s", flush=True)
    chunk_extra = {k: extra[k] for k in ("hour_24", "hour_6", "new_destination", "type_fraud_bearing_only")}
    m0 = disp[disp.model == "m0"].set_index("segment")["pop_ratio"].to_dict()
    chunk_rules(edges, thr0, chunk_extra, m0).to_csv(OUT / "chunk_rules.csv", index=False)
    deployed_section(test, edges).to_csv(OUT / "deployed_disparity.csv", index=False)  # last: keeps the RNG stream
    print(f"done: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
