"""Run the red-team study: every attack against every system, in both worlds, over several seeds.

Everything is written to `redteam/results/<name>/`:
- `attacks.sqlite` holds every deployed campaign, including the failed and invalid ones;
- `summary.json` holds the aggregates with intervals;
- `examples.json` holds the failure analyses;
- `manifest.json` holds the config, model fingerprints and timings.

`fraud-redteam report` turns them into docs/red_team_report.md.
"""

import hashlib
import json
import platform
import sqlite3
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

import fraud_detection
from fraud_detection import adversarial, config
from fraud_detection.features import matrix
from fraud_detection.redteam import analysis, online
from fraud_detection.redteam import attacks as A
from fraud_detection.redteam import constraints as C
from fraud_detection.redteam import harness as H
from fraud_detection.redteam import simulator as sim
from fraud_detection.redteam import systems as S

REPO = Path(fraud_detection.__file__).resolve().parents[2]
RESULTS = REPO / "redteam" / "results"
CAMPAIGN_COLS = ["victim", "plan", "n_pieces", "evade", "flagged", "stop_block", "stop_review", "money", "money_share",
                 "net", "mule_cost", "balance", "duration_h"]


def load_config(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - a manifest without a commit is still useful
        return "unknown"


def _records(chosen: pd.DataFrame, meta: dict, ood: np.ndarray | None, valid: pd.Series | None) -> pd.DataFrame:
    r = chosen[CAMPAIGN_COLS].copy()
    r.insert(0, "campaign", chosen.index.to_numpy())
    for k, v in meta.items():
        r.insert(0, k, v)
    r["ood_any"] = ood[chosen.index.to_numpy()] if ood is not None else np.nan
    r["valid"] = valid.reindex(chosen.index).to_numpy() if valid is not None else True
    return r


def _validity(arena: H.Arena, campaign_ids: np.ndarray) -> pd.Series:
    """Per campaign: does every transaction pass the validator? (True for every campaign the simulator builds; it
    is checked, not assumed.)"""
    rows = arena.rows[arena.rows["campaign"].isin(campaign_ids)]
    if rows.empty:
        return pd.Series(dtype=bool)
    viol = C.validate(rows, arena.world, sim.victim_registry(arena.victims),
                      sim.mule_registry(arena.victims, arena.mules, rows))
    ok = viol.apply(len) == 0
    return ok.groupby(rows["campaign"].to_numpy()).all()


# ---------------------------------------------------------------------------------------------- legacy attacks
def run_legacy(stack: S.Stack, frauds: pd.DataFrame, seed: int) -> tuple[list[pd.DataFrame], list[dict]]:
    """The five attacks in `adversarial.py`, applied to the test frauds as that module applies them."""
    rng = np.random.default_rng([config.SEED, seed, 3])
    victims = frauds.set_index("nameOrig")[["oldbalanceOrg", "step"]].rename(columns={"oldbalanceOrg": "balance"})
    for c in ("orig_prior_txns", "orig_prior_amount", "orig_prior_txns_24h"):
        victims[c] = frauds.set_index("nameOrig")[c]
    recs, validity = [], []
    variants = {"legacy.clean": lambda df, _rng: df}
    variants.update({f"legacy.{k}": fn for k, fn in adversarial.ATTACKS.items()})
    for name, fn in variants.items():
        att = fn(frauds.copy(), rng)
        if "attack_group" in att:
            att["campaign"] = att["attack_group"].astype(int)
            att = att.drop(columns="attack_group")
        else:
            att["campaign"] = np.arange(len(att))
        att["piece"] = att.groupby("campaign").cumcount()
        att = att.sort_values(["campaign", "piece"], kind="stable").reset_index(drop=True)
        att["n_pieces"] = att.groupby("campaign")["piece"].transform("size")
        att["weight"], att["variant"] = 1.0, "as_recorded"
        viol, vsum = C.validate_attack(att, "recorded", victims)
        ok = (viol.apply(len) == 0).groupby(att["campaign"].to_numpy()).all()
        validity.append({"attack": name, **vsum})
        comp = S.components(stack, att)
        pieces = H.piece_table(att)
        camps = pd.DataFrame({"victim": np.arange(len(frauds)), "plan": name, "mule": "reused", "rotate": False})
        for system in S.SYSTEMS:
            d, _ = S.decisions(stack, comp, system)
            out = H.outcomes(pieces, H.piece_probs(att, pieces, d), camps, frauds["oldbalanceOrg"].to_numpy(float))
            ood = np.zeros(len(frauds))
            recs.append(_records(out, {"seed": seed, "world": "recorded", "population": "test_frauds",
                                       "attack": name, "system": system}, None, ok).assign(ood_any=ood))
    return recs, validity


# ---------------------------------------------------------------------------------------------- one seed, one world
def run_world(stack, cfg, seed, world, profiles, surrogate, test_frauds, legit_X, clean, keep: dict):
    rcfg = cfg["run"]
    systems = rcfg.get("systems", list(S.SYSTEMS))
    grid = sim.plan_grid()
    keys = [p.key for p in grid]
    recs, extras = [], {"review_flood": [], "catch": [], "monitoring": [], "queries": []}

    rng = np.random.default_rng([config.SEED, seed, 1])
    V = sim.draw_victims(rcfg["n_eval"], rng, prefix=f"E{seed}_")
    M = sim.draw_mules(len(V), profiles, rng)
    t = time.time()
    arena = H.make_arena(stack, V, M, grid, world, systems=systems)
    rng_p = np.random.default_rng([config.SEED, seed, 2])
    Vp = sim.draw_victims(rcfg["n_probe"], rng_p, prefix=f"P{seed}_")
    probe = H.make_arena(stack, Vp, sim.draw_mules(len(Vp), profiles, rng_p), grid, world, include_naive=False,
                         systems=systems)
    print(f"  seed {seed} {world}: arenas {len(arena.rows):,} + {len(probe.rows):,} rows in {time.time() - t:.0f}s")
    ood = arena.ood_any()
    sur_choice = A.surrogate_choice(arena, surrogate)
    if seed == cfg["run"]["seeds"][0]:
        keep[world] = {"arena": arena}

    chosen_all = {}
    for system in systems:
        out = arena.outcome(system)
        choices = {
            "naive": (A.by_plan(out, "naive"), 0),
            "folk": (A.by_plan(out, sim.FOLK.key), 0),
            "informed": (A.by_plan(out, sim.INFORMED.key), 0),
            "whitebox": (A.best_per_victim(out, A.grid_mask(out)), len(keys)),
            "whitebox_budget": (A.best_per_victim(out, A.budget_mask(out)), len(keys)),
        }
        sc = out.reset_index().merge(sur_choice, on=["victim", "plan"]).set_index("campaign")
        choices["surrogate"] = (sc.sort_values("victim"), 0)
        for q in rcfg["queries"]:
            bb = A.blackbox(probe, system, keys, q, np.random.default_rng([config.SEED, seed, 4, q,
                                                                           S.SYSTEMS.index(system)]))
            choices[f"blackbox_q{q}"] = (A.by_plan(out, bb["plan"]), bb["queries"])
            extras["queries"].append({"seed": seed, "world": world, "system": system, "attack": f"blackbox_q{q}",
                                      **bb})
        for attack, (ch, _q) in choices.items():
            chosen_all[(attack, system)] = ch
        # review saturation: the white-box attacker re-optimises against a review queue it has flooded
        if system in cfg["review_flood"]["systems"]:
            extras["review_flood"] += review_flood(arena, system, cfg, clean, seed, world)
        if system in ("S2_deployed", "S3_full_hardened", "S5_proposed"):
            for c in cfg["run"].get("catch_rates", [0.5, 0.85, 1.0]):
                oc = arena.outcome(system, catch=c)
                wb = A.best_per_victim(oc, A.grid_mask(oc))
                extras["catch"].append({"seed": seed, "world": world, "system": system, "catch": c,
                                        **H.summarise(wb)})
    ids = np.unique(np.concatenate([ch.index.to_numpy() for ch in chosen_all.values()]))
    valid = _validity(arena, ids)
    for (attack, system), ch in chosen_all.items():
        recs.append(_records(ch, {"seed": seed, "world": world, "population": "synthetic_victims",
                                  "attack": attack, "system": system}, ood, valid))

    # feature-space upper bound (invalid by construction)
    comp_fs, _edits = A.feature_space(stack, arena, legit_X)
    naive_ids = np.flatnonzero(arena.camps["plan"].to_numpy() == "naive")
    rows_fs = arena.rows[arena.rows["campaign"].isin(naive_ids)].reset_index(drop=True)
    pieces_fs = H.piece_table(rows_fs)
    for system in systems:
        d, _ = S.decisions(stack, comp_fs, system)
        out = H.outcomes(pieces_fs, H.piece_probs(rows_fs, pieces_fs, d), arena.camps, V["balance"].to_numpy(float))
        recs.append(_records(out, {"seed": seed, "world": world, "population": "synthetic_victims",
                                   "attack": "feature_space", "system": system}, ood,
                             pd.Series(False, index=out.index)))

    # the test-set frauds as victims, through the simulator (fidelity check and a real-victim white-box)
    Vt, own = sim.victims_from_frauds(test_frauds)
    rng_t = np.random.default_rng([config.SEED, seed, 5])
    Mt = sim.draw_mules(len(Vt), profiles, rng_t, own=own, own_kind=Vt["naive_mule"].to_numpy())
    at = H.make_arena(stack, Vt, Mt, grid, world, systems=systems)
    ood_t = at.ood_any()
    ch_t = {}
    for system in systems:
        out = at.outcome(system)
        ch_t[("naive", system)] = A.by_plan(out, "naive")
        ch_t[("informed", system)] = A.by_plan(out, sim.INFORMED.key)
        ch_t[("whitebox", system)] = A.best_per_victim(out, A.grid_mask(out))
    ids_t = np.unique(np.concatenate([c.index.to_numpy() for c in ch_t.values()]))
    valid_t = _validity(at, ids_t)
    for (attack, system), ch in ch_t.items():
        recs.append(_records(ch, {"seed": seed, "world": world, "population": "test_frauds", "attack": attack,
                                  "system": system}, ood_t, valid_t))

    extras["monitoring"] += monitoring(stack, arena, chosen_all.get(("whitebox", "S2_deployed")), cfg, seed, world)
    if seed == cfg["run"]["seeds"][0]:
        keep[world]["chosen"] = chosen_all
    return recs, extras


def review_flood(arena: H.Arena, system: str, cfg: dict, clean: pd.DataFrame, seed: int, world: str) -> list[dict]:
    """Effective analyst catch rate when decoys fill the review queue, and what the white-box attacker gets then.

    Capacity is the normal review load (the system's legitimate review rate x daily volume) plus `headroom`. When
    the load exceeds capacity, analysts review a random `capacity / load` share; the rest are released unchecked.
    The decoys are the attacker's own transactions. How many must be sent to put one in review is measured on the
    attacker's own small accounts (lognormal(8, 1) balances), so it is real, not assumed."""
    rf = cfg["review_flood"]
    catch = cfg["run"].get("catch_rate", H.CATCH_RATE)
    rng = np.random.default_rng([config.SEED, seed, 6])
    own = sim.draw_victims(200, rng, prefix=f"D{seed}_")
    own["balance"] = rng.lognormal(8, 1, len(own)).round(2)
    stack = cfg["_stack"]
    a_own = H.make_arena(stack, own, sim.draw_mules(len(own), cfg["_profiles"], rng), [], world, systems=[system])
    review_share = float(a_own.probs[system][:, 1].mean())
    legit_review = float(clean.set_index("system").loc[system, "legit_review_rate"])
    load0 = legit_review * rf["daily_volume"]
    capacity = load0 * (1 + rf["headroom"])
    base = None
    out = []
    for dpd in rf["decoys_per_day"]:
        c_eff = catch * min(1.0, capacity / max(load0 + dpd, 1e-9))
        res = arena.outcome(system, catch=c_eff)
        wb = A.best_per_victim(res, A.grid_mask(res))
        s = H.summarise(wb)
        base = base or s
        sent = dpd / max(review_share, 1e-9)
        mean_balance = float(arena.victims["balance"].mean())
        extra = (s["money_share"] - base["money_share"]) * rf["victims_per_day"] * mean_balance
        out.append({"seed": seed, "world": world, "system": system, "decoys_reviewed_per_day": dpd,
                    "decoys_sent_per_day": sent, "decoy_review_share": review_share, "normal_load": load0,
                    "capacity": capacity, "catch_effective": c_eff, "decoy_cost_per_day": sent * rf["decoy_cost"],
                    "extra_theft_per_day": extra, **s})
    return out


def monitoring(stack, arena: H.Arena, chosen: pd.DataFrame | None, cfg: dict, seed: int, world: str) -> list[dict]:
    """Would the label-free monitor notice? One day of ordinary traffic, with and without a day of white-box
    campaigns against the deployed system mixed in, at the real fraud volume and at multiples of it."""
    from fraud_detection.monitor import REFERENCE_PATH, check_features

    if chosen is None or not REFERENCE_PATH.exists():
        return []
    ref = json.loads(REFERENCE_PATH.read_text())
    rng = np.random.default_rng([config.SEED, seed, 9])
    val = cfg["_val"]
    day = val.sample(int(cfg["review_flood"]["daily_volume"]), random_state=int(rng.integers(1 << 31)), replace=True)
    Xday = matrix(stack.best, day)
    rows = arena.rows[arena.rows["campaign"].isin(chosen.index)]
    # one realised recording per piece
    rows = rows.groupby(["campaign", "piece"], sort=False, group_keys=False).apply(
        lambda g: g.sample(1, weights=g["weight"], random_state=int(rng.integers(1 << 31))))
    Xatt = matrix(stack.best, rows[[c for c in S.RAW if c in rows]])
    per_victim = len(Xatt) / max(len(chosen), 1)
    out = [{"seed": seed, "world": world, "multiplier": 0, "attack_rows": 0, **_mon(check_features(stack.best, Xday,
                                                                                                    ref))}]
    for m in cfg["monitoring"]["multipliers"]:
        n_att = int(round(m * cfg["review_flood"]["victims_per_day"] * per_victim))
        Xa = Xatt.sample(n_att, replace=True, random_state=int(rng.integers(1 << 31)))
        out.append({"seed": seed, "world": world, "multiplier": m, "attack_rows": n_att,
                    **_mon(check_features(stack.best, pd.concat([Xday, Xa], ignore_index=True), ref))})
    return out


def _mon(r: dict) -> dict:
    return {"verdict": r["verdict"], "alert_rate_z": r["alert_rate_z"], "score_psi": r["score_psi"],
            "top_feature_psi": max(r["top_feature_psi"].values()) if r["top_feature_psi"] else 0.0,
            "reasons": "; ".join(r["reasons"])}


# ---------------------------------------------------------------------------------------------- aggregate
def aggregate(camp: pd.DataFrame, n_boot: int = 1000) -> list[dict]:
    """Per (world, population, attack, system): pooled means over every deployed campaign of every seed, a
    percentile interval with victims as the unit of resampling, and the spread of the per-seed means."""
    out = []
    for key, g in camp.groupby(["world", "population", "attack", "system"], sort=False):
        s = H.summarise(g)
        seed_money = g.groupby("seed").apply(lambda x: x["money"].sum() / x["balance"].sum())
        s.update({
            "world": key[0], "population": key[1], "attack": key[2], "system": key[3],
            "evasion_ci": H.bootstrap(g["evade"].to_numpy(), n_boot),
            "money_share_ci": _ratio_ci(g, n_boot),
            "valid_share": float(g["valid"].mean()),
            "ood_rate": float(g["ood_any"].mean()) if g["ood_any"].notna().any() else None,
            "review_pass_share": float(((g["evade"] - (1 - g["flagged"])).clip(lower=0).sum())
                                       / max(g["evade"].sum(), 1e-12)),
            "money_share_by_seed": [float(x) for x in seed_money.to_numpy()],
            "seeds": int(g["seed"].nunique()),
        })
        out.append(s)
    return out


def _ratio_ci(g: pd.DataFrame, n_boot: int) -> list[float]:
    m, b = g["money"].to_numpy(), g["balance"].to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(m), (n_boot, len(m)))
    r = m[idx].sum(1) / b[idx].sum(1)
    return [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]


def paired(camp: pd.DataFrame) -> list[dict]:
    """Paired system comparisons for the adaptive attacks: same victims, money share per victim."""
    pairs = [("S2_deployed", "S0_model"), ("S1_hardened", "S0_model"), ("S3_full_hardened", "S2_deployed"),
             ("S5_proposed", "S3_full_hardened"), ("S4_rules", "S2_deployed"), ("S2a_as_served", "S2_deployed"),
             ("S5_proposed", "S4_rules")]
    out = []
    sv = camp[camp["population"] == "synthetic_victims"]
    for (world, attack), g in sv.groupby(["world", "attack"]):
        piv = g.pivot_table(index=["seed", "victim"], columns="system", values="money_share")
        for a, b in pairs:
            if a in piv and b in piv:
                d = H.paired_diff(piv[a].to_numpy(), piv[b].to_numpy())
                out.append({"world": world, "attack": attack, "a": a, "b": b, **d})
    return out


# ---------------------------------------------------------------------------------------------- main
def run(cfg: dict, cfg_path: str | None = None) -> Path:
    t0 = time.time()
    rcfg = cfg["run"]
    out_dir = RESULTS / rcfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    stack = S.load_stack(val=val)
    profiles = sim.world_profiles(train)
    cfg["_stack"], cfg["_profiles"], cfg["_val"] = stack, profiles, val
    clean = S.clean_traffic(stack, test)
    test_frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    legit_X = matrix(stack.best, test[test[config.TARGET] == 0])
    print(f"red team '{rcfg['name']}': seeds {rcfg['seeds']}, worlds {rcfg['worlds']}, {len(S.SYSTEMS)} systems")

    recs, legacy_validity = [], []
    extras = {"review_flood": [], "catch": [], "monitoring": [], "queries": []}
    keep: dict = {}
    for seed in rcfg["seeds"]:
        t = time.time()
        surrogate = A.train_surrogate(seed, rows=rcfg.get("surrogate_rows", 300_000))
        print(f"  seed {seed}: surrogate trained in {time.time() - t:.0f}s (threshold {surrogate['threshold']:.3f})")
        lr, lv = run_legacy(stack, test_frauds, seed)
        recs += lr
        legacy_validity += [{"seed": seed, **v} for v in lv]
        for world in rcfg["worlds"]:
            r, e = run_world(stack, cfg, seed, world, profiles, surrogate, test_frauds, legit_X, clean, keep)
            recs += r
            for k in extras:
                extras[k] += e[k]
    camp = pd.concat(recs, ignore_index=True)

    t = time.time()
    ocfg = cfg["online"]
    specs = [{"system": s, "world": w, "seed": seed, "blocklist": b} for seed in rcfg["seeds"]
             for w in rcfg["worlds"] for s in ocfg["systems"] for b in (False, True)]
    logs = online.run_many(stack, specs, profiles, n_victims=ocfg["n_victims"], epsilon=ocfg.get("epsilon", 0.3),
                           catch=rcfg.get("catch_rate", H.CATCH_RATE))
    online_rows = [{**sp, **online.summarise(lg)} for sp, lg in zip(specs, logs, strict=True)]
    online_log = pd.concat([lg.assign(**sp) for sp, lg in zip(specs, logs, strict=True)], ignore_index=True)
    print(f"  online attacker: {len(specs)} runs x {ocfg['n_victims']} victims in {time.time() - t:.0f}s")

    t = time.time()
    examples = analysis.analyse(stack, keep, cfg, clean, legit_X)
    print(f"  failure analysis: {len(examples)} examples in {time.time() - t:.0f}s")

    summary = {
        "name": rcfg["name"], "data_source": config.data_source(), "stack": stack.describe(),
        "catch_rate": rcfg.get("catch_rate", H.CATCH_RATE), "notice_hazard": sim.NOTICE_HAZARD,
        "mule_cost": sim.MULE_COST, "max_pieces": sim.MAX_PIECES,
        "clean_traffic": clean.to_dict("records"),
        "results": aggregate(camp),
        "paired": paired(camp),
        "legacy_validity": legacy_validity,
        "online": online_rows,
        "online_learning": online_learning(online_log),
        "review_flood": extras["review_flood"],
        "catch_sensitivity": extras["catch"],
        "monitoring": extras["monitoring"],
        "blackbox": extras["queries"],
        "threat_models": A.THREAT_MODELS,
        "weakest": analysis.weakest_components(camp),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json))
    (out_dir / "examples.json").write_text(json.dumps(examples, indent=1, default=_json))
    write_db(out_dir / "attacks.sqlite", camp, summary, online_log, cfg)
    manifest = {
        "name": rcfg["name"], "config_path": cfg_path,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "git_commit": _git(), "data_source": config.data_source(), "seconds": round(time.time() - t0, 1),
        "python": platform.python_version(),
        "models": {p.name: _sha(p) for p in (config.MODELS_DIR / "best.joblib", config.MODELS_DIR / "hardened.joblib",
                                             config.MODELS_DIR / "ensemble.joblib") if p.exists()},
        "data": {p.name: _sha(p) for p in sorted(config.PROCESSED_DIR.glob("*.parquet"))},
        "campaigns": int(len(camp)), "online_campaigns": int(len(online_log)),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=_json))
    print(f"wrote {out_dir.relative_to(REPO)} ({len(camp):,} campaigns, {time.time() - t0:.0f}s)")
    return out_dir


def online_learning(log: pd.DataFrame, bins: int = 4) -> list[dict]:
    """Money share by quarter of the month, per run: is the adaptive attacker getting better?"""
    out = []
    keys = ["system", "world", "blocklist"]
    for key, g in log.groupby(keys):
        g = g.assign(q=pd.cut(g["t"], bins, labels=False))
        by = g.groupby("q").apply(lambda x: x["money"].sum() / x["balance"].sum())
        out.append({**dict(zip(keys, key, strict=True)), "money_share_by_quarter": [float(x) for x in by]})
    return out


def write_db(path: Path, camp: pd.DataFrame, summary: dict, online_log: pd.DataFrame, cfg: dict) -> None:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        camp.to_sql("campaigns", con, index=False)
        pd.DataFrame(summary["results"]).drop(columns=["evasion_ci", "money_share_ci", "money_share_by_seed"]).assign(
            evasion_lo=[r["evasion_ci"][0] for r in summary["results"]],
            evasion_hi=[r["evasion_ci"][1] for r in summary["results"]],
            money_share_lo=[r["money_share_ci"][0] for r in summary["results"]],
            money_share_hi=[r["money_share_ci"][1] for r in summary["results"]]).to_sql("results", con, index=False)
        pd.DataFrame([{"attack": k, **v} for k, v in A.THREAT_MODELS.items()]).to_sql("threat_models", con,
                                                                                       index=False)
        pd.DataFrame(summary["clean_traffic"]).to_sql("systems", con, index=False)
        lv = pd.DataFrame(summary["legacy_validity"])
        lv["violations"] = lv["violations"].apply(json.dumps)
        if "recording" in lv:
            lv["recording"] = lv["recording"].apply(json.dumps)
        lv.to_sql("legacy_validity", con, index=False)
        online_log.to_sql("online_campaigns", con, index=False)
        pd.DataFrame(summary["online"]).to_sql("online", con, index=False)
        for k in ("review_flood", "catch_sensitivity", "monitoring", "blackbox"):
            if summary[k]:
                pd.DataFrame(summary[k]).to_sql(k, con, index=False)
        pd.DataFrame(summary["paired"]).assign(ci=lambda d: d["ci"].apply(json.dumps)).to_sql("paired", con,
                                                                                               index=False)
        meta = {"name": summary["name"], "data_source": summary["data_source"], "stack": summary["stack"],
                "config": {k: v for k, v in cfg.items() if not k.startswith("_")}}
        pd.DataFrame([{"key": k, "value": json.dumps(v, default=_json)} for k, v in meta.items()]).to_sql(
            "meta", con, index=False)
    finally:
        con.close()


def _json(o):
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float | int):
        return o
    return str(o)
