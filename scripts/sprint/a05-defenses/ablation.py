"""Defense ablation at the level of the deployed decision: is each defense worth having?

Every system here is the same classifier family plus a subset of the project's defenses, and is judged by what
happens to each test transaction: blocked, sent to an analyst, or allowed. Analysts decide reviewed cases correctly
with probability a (default 0.95); a missed fraud costs 10, a false block 1, and every review costs c_r (default
0.25, swept from 0 to 1). See decisions.py for the accounting.

Defenses (D10, the release gate, is evaluated by what its verdict would deploy):

  D1 cost-tuned raw threshold (vs 0.5)          D6 out-of-distribution detector -> review
  D2 isotonic calibration + Bayes threshold      D7 adversarial training (hardened model), with leave-one-out variants
  D3 review band (needs a score scale; deployed  D8 poisoning sanitiser (poison.sanitise), clean and poisoned training
     on D2's calibrated probability)             D9 segment-capped thresholds (thresholds.policies, by type)
  D4 conformal ambiguity -> review               D10 release gate (release.decide on base vs hardened)
  D5 ensemble std >= 0.10 -> review (api.STD_HIGH)

Baseline B = raw HGB + cost-tuned validation threshold (D1), two-way. DEPLOYED = what predict.score serves:
D2 + D3 + D6. FULL = every decision-time defense on the hardened model: D2 + D3 + D4 + D5 + D6 + D7 + D9.
Every operating point (thresholds, band, conformal alpha, OOD cutoff, segment caps, placebo volumes) is chosen on
validation; the test split only scores. Conditions: clean test; the test frauds replaced by their attacked copies
(small_amounts, combined, partial_drain, consistent_dest); a forward-in-time split (train early, test late); and a
poisoned training set for D8.

Intervals: paired Poisson bootstrap over test rows (2,000 replicates, the same row weights for every system, seed and
condition that share a test set), per training seed and pooled (the seed-average of the paired difference).
Two-sided bootstrap p-values, Holm-adjusted within each family of comparisons. Data: synthetic PaySim-shaped.

    PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
    $PY scripts/sprint/a05-defenses/train_components.py ...   (or run_all.py) first, then
    $PY scripts/sprint/a05-defenses/ablation.py [--boot 2000]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import adversarial, config, drift

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "experiments" / "results" / "a05-defenses" / "cache"
OUT = ROOT / "experiments" / "results" / "a05-defenses"


def _load_decisions():
    spec = importlib.util.spec_from_file_location("a05_decisions", HERE / "decisions.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a05_decisions"] = mod
    spec.loader.exec_module(mod)
    return mod


D = _load_decisions()
SEEDS = (42, 0, 1, 2, 3)
ATTACKS = ("small_amounts", "combined", "partial_drain", "consistent_dest")
CONDITIONS = ("clean", *ATTACKS, "temporal", "temporal_small_amounts", "temporal_combined", "poisoned")
CR_GRID = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
A_GRID = (0.80, 0.90, 0.95, 0.99)
WEIGHT_SEED = {"random": 20261128, "temporal": 20261129}
REPORT_METRICS = ("cost", "fraud_missed", "legit_blocked", "review_volume", "frauds_blocked", "frauds_reviewed",
                  "fraud_prevented", "cost_no_review_charge")


# ------------------------------------------------------------------------------------------ data
def load(seed: int, part: str) -> dict | None:
    path = CACHE / f"s{seed}_{part}.npz"
    return dict(np.load(path)) if path.exists() else None


def meta(seed: int, part: str) -> dict | None:
    path = CACHE / f"s{seed}_{part}.json"
    return json.loads(path.read_text()) if path.exists() else None


_FRAMES: dict = {}


def frames(split_kind: str):
    """(val, test) raw frames in the order train_components scored them."""
    if split_kind not in _FRAMES:
        parts = [pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test")]
        if split_kind == "random":
            _, va, te = parts
        else:
            _, va, te = drift.temporal_split(pd.concat(parts, ignore_index=True))
        _FRAMES[split_kind] = (va.reset_index(drop=True), te.reset_index(drop=True))
    return _FRAMES[split_kind]


def view(arr: dict, key: str, attack: str | None, fraud_pos: np.ndarray) -> np.ndarray:
    """Test-row array under a condition: an attack replaces the fraud rows by their attacked copies (same order)."""
    t = arr[key].copy()
    if attack is not None:
        att_key = f"att_{attack}" if key == "test" else key.replace("test", f"att_{attack}")
        t[fraud_pos] = arr[att_key]
    return t


def parse(cond: str) -> tuple[str, str | None]:
    split_kind = "temporal" if cond.startswith("temporal") else "random"
    attack = None
    for a in ATTACKS:
        if cond.endswith(a):
            attack = a
    return split_kind, attack


# ------------------------------------------------------------------------------------------ systems
_OPS: dict = {}


def variant(seed: int, part: str, split_kind: str, attack: str | None, fraud_pos, y_val, val_df):
    """One classifier's scores under a condition, with its operating points (chosen on clean validation, so they are
    the same under every attack condition and are cached per seed and model)."""
    arr = load(seed, part)
    if arr is None:
        return None
    p_val, p_te = arr["val"], view(arr, "test", attack, fraud_pos)
    if (seed, part) not in _OPS:
        _OPS[(seed, part)] = D.fit_ops(p_val, y_val, val_df)
    return {"p_val": p_val, "p_te": p_te, "ops": _OPS[(seed, part)]}


def ood_flags(seed: int, split_kind: str, attack: str | None, fraud_pos):
    o = load(seed, "temporal_ood" if split_kind == "temporal" else "ood")
    if o is None:
        return None, None, None
    cut = float(o["cutoff"][0])
    val = (o["val_score"] >= cut) | o["val_env"]
    te = (view(o, "test_score", attack, fraud_pos) >= cut) | view(o, "test_env", attack, fraud_pos)
    return val, te, o


def ensemble_std(seed: int, split_kind: str, attack: str | None, fraud_pos):
    if split_kind == "temporal":
        return None, None
    e = load(seed, "ensemble")
    if e is None:
        return None, None
    return e["val"].std(1), view(e, "test", attack, fraud_pos).std(1)


def systems_for(seed: int, cond: str) -> tuple[dict, np.ndarray, dict] | None:
    split_kind, attack = parse(cond)
    val_df, test_df = frames(split_kind)
    y_val, y_te = val_df[config.TARGET].to_numpy(), test_df[config.TARGET].to_numpy()
    fraud_pos = np.flatnonzero(y_te == 1)
    types_te = test_df["type"].astype(str).to_numpy()
    pre = "temporal_" if split_kind == "temporal" else ""
    base_part = "poison" if cond == "poisoned" else f"{pre}base"
    base = variant(seed, base_part, split_kind, attack, fraud_pos, y_val, val_df)
    if base is None:
        return None
    hard = variant(seed, f"{pre}hardened", split_kind, attack, fraud_pos, y_val, val_df) if cond != "poisoned" else None
    ood_val, ood_te, _ = ood_flags(seed, split_kind, attack, fraud_pos)
    std_val, std_te = ensemble_std(seed, split_kind, attack, fraud_pos)
    p, ops, pv = base["p_te"], base["ops"], base["p_val"]
    S, info = {}, {"seed": seed, "condition": cond, "t1": ops.t1, "band": ops.band, "band_raw": ops.band_raw,
                   "alpha": ops.alpha, "caps": ops.caps, "ood": ood_te is not None, "ensemble": std_te is not None}

    # what the calibrated band means on the raw score: the lowest validation score at each calibrated edge
    pc_val = ops.iso.predict(pv)
    info["isotonic_levels"] = int(len(np.unique(pc_val)))
    info["band_raw_equivalent"] = [float(pv[pc_val >= e].min()) if (pc_val >= e).any() else None
                                   for e in (ops.band[0], ops.t2, ops.band[1])]
    S["S0: threshold 0.5"] = D.compose(p, ops, threshold="0.5", band=False)
    S["B: tuned threshold (D1)"] = B = D.compose(p, ops, threshold="D1", band=False)
    S["B+D2: calibrated Bayes threshold"] = D.compose(p, ops, threshold="D2", band=False)
    S["B+D2+D3: review band"] = D.compose(p, ops, threshold="D2", band=True)
    S["B+D3 on raw score (no D2)"] = D.compose(p, ops, threshold="D1", band=True)
    # proposal (not deployed): the same band grid, chosen for the validation cost of the whole decision
    band_tc = D.band_total_cost(y_val, ops.iso.predict(pv), ops.t2)
    S["PROPOSAL: band chosen for total cost"] = D.three_way(ops.iso.predict(p), ops.t2, band_tc)
    info["band_total_cost"] = band_tc
    S["B+D4: conformal router"] = D.compose(p, ops, threshold="D1", band=False, conformal_router=True)
    n4 = int(D.conformal_ambiguous(pv, ops.q).sum())
    S["B+placebo(D4 volume)"] = D.route(B, D.near_threshold(pv, p, ops.t1, n4))
    S["B+D9: segment caps"] = D.compose(p, ops, threshold="D1", band=False, types=types_te)
    info["val_review"] = {"D4": n4}
    if std_te is not None:
        S["B+D5: ensemble router"] = D.compose(p, ops, threshold="D1", band=False, ens_std=std_te)
        n5 = int((std_val >= D.STD_HIGH).sum())
        S["B+placebo(D5 volume)"] = D.route(B, D.near_threshold(pv, p, ops.t1, n5))
        info["val_review"]["D5"] = n5
    if ood_te is not None:
        S["B+D6: OOD router"] = D.compose(p, ops, threshold="D1", band=False, ood_flag=ood_te)
        n6 = int(ood_val.sum())
        S["B+placebo(D6 volume)"] = D.route(B, D.near_threshold(pv, p, ops.t1, n6))
        info["val_review"]["D6"] = n6
        S["DEPLOYED: D2+D3+D6"] = D.compose(p, ops, threshold="D2", band=True, ood_flag=ood_te)
        S["DEPLOYED, OOD escalates allows only"] = D.compose(p, ops, threshold="D2", band=True, ood_flag=ood_te,
                                                            ood_only_allowed=True)
        # the same total validation review volume, all given to the band (AUD-26)
        dep_val = D.compose(pv, ops, threshold="D2", band=True, ood_flag=ood_val)
        rate = float((dep_val == D.REVIEW).mean())
        band_m = D.band_on(y_val, ops.iso.predict(pv), ops.t2, rate)
        S["band only at DEPLOYED's review volume"] = D.three_way(ops.iso.predict(p), ops.t2, band_m)
        info["deployed_val_review_rate"] = rate
        info["band_at_deployed_volume"] = band_m
    if hard is not None:
        ph, oh = hard["p_te"], hard["ops"]
        S["B+D7: hardened model"] = D.compose(ph, oh, threshold="D1", band=False)
        info["t1_hardened"] = oh.t1
        if ood_te is not None:
            S["DEPLOYED+D7 (hardened, own calibration)"] = D.compose(ph, oh, threshold="D2", band=True, ood_flag=ood_te)
        for lo in ("loao_small", "loao_family"):
            v = variant(seed, lo, split_kind, attack, fraud_pos, y_val, val_df) if split_kind == "random" else None
            if v is not None:
                S[f"B+D7 without {lo[5:]} attacks"] = D.compose(v["p_te"], v["ops"], threshold="D1", band=False)
                if ood_te is not None:
                    S[f"DEPLOYED+D7 without {lo[5:]} attacks"] = D.compose(v["p_te"], v["ops"], threshold="D2",
                                                                         band=True, ood_flag=ood_te)
        full_kw = {"conformal_router": True, "ens_std": std_te, "ood_flag": ood_te, "types": types_te}
        S["FULL"] = D.compose(ph, oh, threshold="D2", band=True, **full_kw)
        S["FULL-D1"] = D.compose(ph, oh, threshold="D2", band=True, **full_kw)  # D2 supersedes D1: a no-op
        S["FULL-D2"] = D.compose(ph, oh, threshold="D1", band=True, **full_kw)
        S["FULL-D3"] = D.compose(ph, oh, threshold="D2", band=False, **full_kw)
        S["FULL-D4"] = D.compose(ph, oh, threshold="D2", band=True, **{**full_kw, "conformal_router": False})
        if std_te is not None:
            S["FULL-D5"] = D.compose(ph, oh, threshold="D2", band=True, **{**full_kw, "ens_std": None})
        if ood_te is not None:
            S["FULL-D6"] = D.compose(ph, oh, threshold="D2", band=True, **{**full_kw, "ood_flag": None})
        S["FULL-D7"] = D.compose(p, ops, threshold="D2", band=True, **full_kw)
        S["FULL-D9"] = D.compose(ph, oh, threshold="D2", band=True, **{**full_kw, "types": None})
    if split_kind == "random" and cond != "poisoned":
        san = variant(seed, "sanitised_clean", split_kind, attack, fraud_pos, y_val, val_df)
        if san is not None:
            S["B+D8: sanitised training (no poison)"] = D.compose(san["p_te"], san["ops"], threshold="D1", band=False)
            if ood_te is not None:
                S["DEPLOYED+D8 (no poison)"] = D.compose(san["p_te"], san["ops"], threshold="D2", band=True,
                                                         ood_flag=ood_te)
    if cond == "poisoned":
        clean = variant(seed, "base", split_kind, None, fraud_pos, y_val, val_df)
        san = variant(seed, "sanitised_poison", split_kind, None, fraud_pos, y_val, val_df)
        if clean is not None:
            S["clean-trained B (reference)"] = D.compose(clean["p_te"], clean["ops"], threshold="D1", band=False)
            if ood_te is not None:
                S["clean-trained DEPLOYED (reference)"] = D.compose(clean["p_te"], clean["ops"], threshold="D2",
                                                                    band=True, ood_flag=ood_te)
        if san is not None:
            S["B+D8: sanitised training"] = D.compose(san["p_te"], san["ops"], threshold="D1", band=False)
            if ood_te is not None:
                S["DEPLOYED+D8"] = D.compose(san["p_te"], san["ops"], threshold="D2", band=True, ood_flag=ood_te)
    gate = meta(seed, "gate") if split_kind == "random" else None
    if gate is not None and hard is not None and ood_te is not None:
        verdict = gate["gate"]["test"]["verdict"]
        info["gate_verdict_test"], info["gate_verdict_val"] = verdict, gate["gate"]["val"]["verdict"]
        S["DEPLOYED via gate (D10)"] = (S["DEPLOYED+D7 (hardened, own calibration)"] if verdict == "promote"
                                        else S["DEPLOYED: D2+D3+D6"])
    info["target_mask"] = (types_te == "CASH_OUT") & (y_te == 1)
    info["types"] = types_te
    return S, y_te, info


# comparisons: (family, system, reference). Positive delta = the system costs more than the reference.
def comparisons(names: set[str]) -> list[tuple[str, str, str]]:
    B = "B: tuned threshold (D1)"
    single = [("single", "B: tuned threshold (D1)", "S0: threshold 0.5")] + [
        ("single", n, B) for n in sorted(names) if n.startswith("B+D")]
    single += [("increment", "B+D2+D3: review band", "B+D2: calibrated Bayes threshold")]
    placebo = [("placebo", f"B+D{k}: {r}", f"B+placebo(D{k} volume)")
               for k, r in (("4", "conformal router"), ("5", "ensemble router"), ("6", "OOD router"))]
    placebo += [("placebo", "DEPLOYED: D2+D3+D6", "band only at DEPLOYED's review volume")]
    deployed = [("deployed", "DEPLOYED: D2+D3+D6", B), ("deployed", "DEPLOYED: D2+D3+D6", "B+D2+D3: review band"),
                ("deployed", "DEPLOYED, OOD escalates allows only", "DEPLOYED: D2+D3+D6"),
                ("deployed", "DEPLOYED+D7 (hardened, own calibration)", "DEPLOYED: D2+D3+D6"),
                ("deployed", "DEPLOYED+D7 without small attacks", "DEPLOYED: D2+D3+D6"),
                ("deployed", "DEPLOYED+D7 without family attacks", "DEPLOYED: D2+D3+D6"),
                ("deployed", "DEPLOYED+D8 (no poison)", "DEPLOYED: D2+D3+D6"),
                ("deployed", "DEPLOYED via gate (D10)", "DEPLOYED+D7 (hardened, own calibration)"),
                ("deployed", "FULL", B), ("deployed", "FULL", "DEPLOYED: D2+D3+D6")]
    minus = [("full-minus-one", n, "FULL") for n in sorted(names) if n.startswith("FULL-")]
    minus += [("proposal", "PROPOSAL: band chosen for total cost", B),
              ("proposal", "PROPOSAL: band chosen for total cost", "B+D2+D3: review band")]
    poisoned = [("poison", "B: tuned threshold (D1)", "clean-trained B (reference)"),
                ("poison", "B+D8: sanitised training", "B: tuned threshold (D1)"),
                ("poison", "DEPLOYED: D2+D3+D6", "clean-trained DEPLOYED (reference)"),
                ("poison", "DEPLOYED+D8", "DEPLOYED: D2+D3+D6")]
    return [c for c in single + placebo + deployed + minus + poisoned if c[1] in names and c[2] in names]


# ------------------------------------------------------------------------------------------ run
def type_disparity(dec: np.ndarray, y: np.ndarray, types: np.ndarray, min_group: int = 200) -> float:
    """fairness.audit's disparity for segment `type`, on automatic blocks: worst group's false-block rate over the
    overall false-block rate (groups with at least `min_group` rows). NaN when nothing legitimate is blocked."""
    legit = y == 0
    fb = (dec == D.BLOCK) & legit
    overall = fb.sum() / max(legit.sum(), 1)
    if overall == 0:
        return float("nan")
    rates = [fb[(types == g) & legit].sum() / max(((types == g) & legit).sum(), 1)
             for g in np.unique(types) if (types == g).sum() >= min_group]
    return float(max(rates) / overall) if rates else float("nan")


def seed_delta(c_sys, c_ref, metric, a=D.A_DEFAULT, cr=D.CR_DEFAULT):
    """System minus reference on one metric; works on point counts (5,) and bootstrap counts (B, 5) alike."""
    return D.metrics(c_sys, a, cr)[metric] - D.metrics(c_ref, a, cr)[metric]


def sensitivity(row: dict, pairs, boot_pairs) -> list[dict]:
    """Seed-averaged cost difference over the analyst-accuracy x review-cost grid, and the break-even review cost."""
    out = []
    for a in A_GRID:
        for cr in CR_GRID:
            d = np.mean([seed_delta(x, r, "cost", a, cr) for x, r in boot_pairs], axis=0)
            lo, hi = D.ci(d)
            out.append({**row, "a": a, "c_r": cr, "p": D.boot_p(d), "ci_lo": lo, "ci_hi": hi,
                        "delta_cost": float(np.mean([seed_delta(x, r, "cost", a, cr) for x, r in pairs]))})
    be = np.mean([D.break_even_review_cost(x, r) for x, r in boot_pairs], axis=0)
    lo, hi = D.ci(be) if np.isfinite(be).mean() > 0.9 else (float("nan"), float("nan"))
    out.append({**row, "a": D.A_DEFAULT, "c_r": "break_even", "p": float("nan"), "ci_lo": lo, "ci_hi": hi,
                "delta_cost": float(np.mean([D.break_even_review_cost(x, r) for x, r in pairs]))})
    return out


OUTCOME = {D.BLOCK: "blocked", D.REVIEW: "reviewed", D.ALLOW: "allowed"}


def run(n_boot: int, seeds=SEEDS, conditions=CONDITIONS):
    point_rows, delta_rows, sens_rows, info_rows, target_rows, trans_rows = [], [], [], [], [], []
    boots: dict = {}
    for cond in conditions:
        split_kind, _ = parse(cond)
        per_seed = {}
        for s in seeds:
            built = systems_for(s, cond)
            if built is None:
                continue
            S, y, info = built
            per_seed[s] = (S, y, info)
            bc = D.bootstrap_counts(S, y, n_boot=n_boot, seed=WEIGHT_SEED[split_kind])
            for name, dec in S.items():
                c = D.counts(dec, y)
                m = D.metrics(c)
                point_rows.append({"condition": cond, "seed": s, "system": name,
                                   **dict(zip(D.COUNT_NAMES, c.astype(int).tolist(), strict=True)),
                                   "review_rate": float((dec == D.REVIEW).mean()),
                                   "type_disparity": type_disparity(dec, y, info["types"]),
                                   **{k: float(v) for k, v in m.items()}})
                tm = info["target_mask"]
                if tm.any():
                    target_rows.append({"condition": cond, "seed": s, "system": name, "target_frauds": int(tm.sum()),
                                        "blocked": int((dec[tm] == D.BLOCK).sum()),
                                        "reviewed": int((dec[tm] == D.REVIEW).sum()),
                                        "allowed": int((dec[tm] == D.ALLOW).sum())})
                boots[(cond, s, name)] = bc[name]
                base_dec = S["B: tuned threshold (D1)"]
                for label in (1, 0):
                    m = y == label
                    for b_out, s_out in ((D.BLOCK, D.REVIEW), (D.ALLOW, D.REVIEW), (D.BLOCK, D.ALLOW),
                                         (D.ALLOW, D.BLOCK), (D.REVIEW, D.BLOCK), (D.REVIEW, D.ALLOW)):
                        k = int((m & (base_dec == b_out) & (dec == s_out)).sum())
                        if k:
                            trans_rows.append({"condition": cond, "seed": s, "system": name,
                                               "label": "fraud" if label else "legit",
                                               "B_outcome": OUTCOME[b_out], "system_outcome": OUTCOME[s_out], "n": k})
            info_rows.append({k: (v if not isinstance(v, np.ndarray) else None) for k, v in info.items()})
            print(f"{cond:24s} seed {s:2d}: {len(S)} systems", flush=True)
        if not per_seed:
            continue
        names = set.union(*(set(S) for S, _, _ in per_seed.values()))
        for family, sys_name, ref in comparisons(names):
            have = [s for s, (S, _, _) in per_seed.items() if sys_name in S and ref in S]  # seeds with both systems
            for scope in [*have, "pooled"]:
                seeds_in = have if scope == "pooled" else [scope]
                pairs = [(D.counts(per_seed[s][0][sys_name], per_seed[s][1]),
                          D.counts(per_seed[s][0][ref], per_seed[s][1])) for s in seeds_in]
                boot_pairs = [(boots[(cond, s, sys_name)], boots[(cond, s, ref)]) for s in seeds_in]
                row = {"condition": cond, "family": family, "system": sys_name, "reference": ref}
                for metric in REPORT_METRICS:
                    per = [seed_delta(x, r, metric) for x, r in pairs]
                    dist = np.mean([seed_delta(x, r, metric) for x, r in boot_pairs], axis=0)
                    lo, hi = D.ci(dist)
                    delta_rows.append({**row, "scope": str(scope), "n_seeds": len(seeds_in), "metric": metric,
                                       "delta": float(np.mean(per)), "ci_lo": lo, "ci_hi": hi, "p": D.boot_p(dist),
                                       "seed_points": [float(v) for v in per] if scope == "pooled" else None})
                if scope == "pooled":
                    sens_rows += sensitivity(row, pairs, boot_pairs)
    deltas = pd.DataFrame(delta_rows)
    if len(deltas):
        deltas["p_holm"] = np.nan
        m = (deltas.scope == "pooled") & (deltas.metric == "cost")
        for (_, _), g in deltas[m].groupby(["condition", "family"]):
            deltas.loc[g.index, "p_holm"] = D.holm(g.p.tolist())
    return (pd.DataFrame(point_rows), deltas, pd.DataFrame(sens_rows), info_rows, pd.DataFrame(target_rows),
            pd.DataFrame(trans_rows))


def _plain(x):
    return x.tolist() if hasattr(x, "tolist") else str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    t0 = time.time()
    points, deltas, sens, info, target, trans = run(a.boot, a.seeds, a.conditions)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    points.to_csv(out / "outcomes.csv", index=False)
    trans.to_csv(out / "transitions.csv", index=False)
    deltas.to_csv(out / "deltas.csv", index=False)
    sens.to_csv(out / "sensitivity.csv", index=False)
    target.to_csv(out / "target_pattern.csv", index=False)
    (out / "operating_points.json").write_text(json.dumps(info, indent=1, default=_plain))
    print(f"wrote {out}/outcomes.csv, deltas.csv, sensitivity.csv in {time.time() - t0:.0f} s")
    _ = adversarial  # attacks are applied in train_components; imported so a reader can find them


if __name__ == "__main__":
    main()
