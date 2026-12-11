"""docs/red_team_report.md and docs/red_team_threat_models.md from a stored run.

Every number in both documents is read from the run's `summary.json` or `examples.json`. The prose around the
numbers is written to hold whatever the numbers say: where a sentence depends on a result (which attack is most
dangerous, whether a defense helped), the result is computed here and the sentence says so explicitly.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.redteam import constraints as C
from fraud_detection.redteam import simulator as sim
from fraud_detection.redteam import systems as S
from fraud_detection.redteam.analysis import REVIEW_COST_OK
from fraud_detection.redteam.attacks import ONLINE_ARMS
from fraud_detection.redteam.runner import REPO

DOCS = REPO / "docs"
SYS_LABEL = {
    "S0_model": "S0 model", "S1_hardened": "S1 hardened", "S2_deployed": "S2 deployed",
    "S2a_as_served": "S2a as served", "S3_full_hardened": "S3 full hardened", "S4_rules": "S4 rules",
    "S5_proposed": "S5 proposed", "S5v_velocity": "S5v velocity only",
}
ATTACK_ORDER = ["naive", "folk", "structuring", "informed", "blackbox_q50", "blackbox_q200", "blackbox_q1000",
                "surrogate", "whitebox_budget", "whitebox", "feature_space"]
MAIN_SYSTEMS = ["S0_model", "S1_hardened", "S2_deployed", "S2a_as_served", "S3_full_hardened", "S4_rules",
                "S5v_velocity", "S5_proposed"]
REALISTIC_TIERS = ("realistic", "organised")


def _count(n: int) -> str:
    words = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]
    return words[n] if 0 <= n < len(words) else str(n)


def _pct(x, digits=0) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{digits}f}%"


def _ci(ci, digits=0) -> str:
    return f"[{100 * ci[0]:.{digits}f}, {100 * ci[1]:.{digits}f}]"


def _money(x) -> str:
    return f"{x:,.0f}"


def _code(key: str) -> str:
    """A plan key as inline code inside a table cell: its `|` separators must be escaped (GFM)."""
    return "`" + str(key).replace("|", "\\|") + "`"


def _cell(text) -> str:
    return str(text).replace("|", "\\|")


class Run:
    def __init__(self, results_dir: Path):
        self.dir = Path(results_dir)
        self.s = json.loads((self.dir / "summary.json").read_text())
        self.ex = json.loads((self.dir / "examples.json").read_text())
        self.m = json.loads((self.dir / "manifest.json").read_text())
        self.res = pd.DataFrame(self.s["results"])
        from fraud_detection.redteam.attacks import THREAT_MODELS  # fills fields added after an older run

        # the stored threat models decide tiers; the realism note is documentation and follows the current code
        self.tm = {k: {**THREAT_MODELS.get(k, {}), **v,
                       **({"realism": THREAT_MODELS[k]["realism"]} if THREAT_MODELS.get(k, {}).get("tier") ==
                          v.get("tier") and "realism" in THREAT_MODELS.get(k, {}) else {})}
                   for k, v in self.s["threat_models"].items()}

    def get(self, attack, system, world="recorded", population="synthetic_victims") -> dict | None:
        r = self.res[(self.res.attack == attack) & (self.res.system == system) & (self.res.world == world)
                     & (self.res.population == population)]
        return r.iloc[0].to_dict() if len(r) else None

    def clean(self, system) -> dict:
        return next(r for r in self.s["clean_traffic"] if r["system"] == system)

    def paired(self, attack, a, b, world="recorded") -> dict | None:
        for p in self.s["paired"]:
            if p["attack"] == attack and p["a"] == a and p["b"] == b and p["world"] == world:
                return p
        return None

    def online(self, system, world, blocklist) -> pd.DataFrame:
        o = pd.DataFrame(self.s["online"])
        return o[(o.system == system) & (o.world == world) & (o.blocklist == blocklist)]


# ---------------------------------------------------------------------------------------------- tables
def table_attacks(run: Run, world: str, metric: str = "money_share", population: str = "synthetic_victims",
                  attacks=ATTACK_ORDER, systems=None) -> list[str]:
    systems = systems or _systems(run)
    attacks = [a for a in attacks if (run.res["attack"] == a).any()]
    head = "| Attack | Tier | " + " | ".join(SYS_LABEL[s] for s in systems) + " |"
    lines = [head, "|" + "---|" * (len(systems) + 2)]
    for a in attacks:
        cells = []
        for s in systems:
            r = run.get(a, s, world, population)
            if r is None:
                cells.append("")
                continue
            if metric == "money_share":
                cells.append(f"{_pct(r['money_share'])} {_ci(r['money_share_ci'])}")
            else:
                cells.append(f"{_pct(r['evasion'])} {_ci(r['evasion_ci'])}")
        lines.append(f"| `{a}` | {run.tm[a]['tier']} | " + " | ".join(cells) + " |")
    return lines


def table_attack_details(run: Run, world: str, system: str) -> list[str]:
    lines = ["| Attack | Valid | Evasion | Flagged | Blocked | Caught in review | Stolen | Net per victim | "
             "Mule cost | Pieces | Hours | OOD-flagged | Queries |", "|" + "---|" * 13]
    q = pd.DataFrame(run.s["blackbox"])
    for a in ATTACK_ORDER:
        r = run.get(a, system, world)
        if r is None:
            continue
        queries = "0" if a in ("naive", "folk", "informed", "surrogate") else "exact" if a.startswith(
            "whitebox") or a == "feature_space" else ""
        if a.startswith("blackbox"):
            qq = q[(q.attack == a) & (q.system == system) & (q.world == world)]["queries"]
            queries = f"{qq.mean():.0f}"
        lines.append(f"| `{a}` | {_pct(r['valid_share'])} | {_pct(r['evasion'])} | {_pct(r['flag_rate'])} | "
                     f"{_pct(r['block_rate'])} | {_pct(r['review_catch_rate'])} | {_pct(r['money_share'])} | "
                     f"{_money(r['net_per_victim'])} | {_money(r['mule_cost_per_victim'])} | "
                     f"{r['pieces_mean']:.1f} | {r['duration_h_mean']:.0f} | {_pct(r['ood_rate'])} | {queries} |")
    return lines


def table_clean(run: Run) -> list[str]:
    lines = ["| System | Legit blocked | Legit reviewed | Frauds blocked | Frauds reviewed | Frauds flagged |",
             "|---|---|---|---|---|---|"]
    for r in run.s["clean_traffic"]:
        lines.append(f"| {SYS_LABEL[r['system']]} | {_pct(r['legit_block_rate'], 2)} | "
                     f"{_pct(r['legit_review_rate'], 2)} | {_pct(r['fraud_block_rate'], 1)} | "
                     f"{_pct(r['fraud_review_rate'], 1)} | {_pct(r['fraud_flag_rate'], 1)} |")
    return lines


def table_legacy(run: Run) -> list[str]:
    lv = pd.DataFrame(run.s["legacy_validity"])
    lines = ["| Attack | Valid transactions | Valid campaigns | Violations (rows) | S0 flagged | S0 evasion | "
             "S2 flagged | S2 evasion |", "|---|---|---|---|---|---|---|---|"]
    for name, g in lv.groupby("attack", sort=False):
        v = g.iloc[0]
        viol = ", ".join(f"{k.split('_')[0]} {n}" for k, n in v["violations"].items()) or "none"
        r0, r2 = run.get(name, "S0_model", population="test_frauds"), run.get(name, "S2_deployed",
                                                                               population="test_frauds")
        camp = _pct(r0["valid_share"]) if r0 is not None and "valid_share" in r0 else "n/a"
        lines.append(f"| `{name}` | {_pct(g['valid_share'].mean())} | {camp} | {viol} | {_pct(r0['flag_rate'])} | "
                     f"{_pct(r0['evasion'])} | {_pct(r2['flag_rate'])} | {_pct(r2['evasion'])} |")
    return lines


def table_online(run: Run) -> list[str]:
    o = pd.DataFrame(run.s["online"])
    lines = ["| World | System | Mule blocklist | Stolen (all month) | Stolen (second half) | Detected | "
             "Mule spend per victim | Blocklist hits | Plan it settled on |", "|---|---|---|---|---|---|---|---|---|"]
    for (world, system, bl), g in o.groupby(["world", "system", "blocklist"], sort=False):
        top = g["final_plan"].mode().iloc[0]
        lines.append(f"| {world} | {SYS_LABEL[system]} | {'yes' if bl else 'no'} | "
                     f"{_pct(g['money_share'].mean())} ({_pct(g['money_share'].min())}-{_pct(g['money_share'].max())})"
                     f" | {_pct(g['money_share_second_half'].mean())} | {_pct(g['detection'].mean())} | "
                     f"{_money(g['mule_spend_per_victim'].mean())} | {g['blocklist_hits'].mean():.0f} | {_code(top)} |")
    return lines


def table_flood(run: Run, world: str = "recorded") -> list[str]:
    f = pd.DataFrame(run.s["review_flood"])
    f = f[f.world == world]
    lines = ["| System | Decoys reviewed per day | Decoys sent per day | Effective catch rate | White-box stolen | "
             "Decoy cost per day | Extra theft per day |", "|---|---|---|---|---|---|---|"]
    for (system, d), g in f.groupby(["system", "decoys_reviewed_per_day"], sort=False):
        lines.append(f"| {SYS_LABEL[system]} | {d} | {g['decoys_sent_per_day'].mean():.0f} | "
                     f"{g['catch_effective'].mean():.2f} | {_pct(g['money_share'].mean())} | "
                     f"{_money(g['decoy_cost_per_day'].mean())} | {_money(g['extra_theft_per_day'].mean())} |")
    return lines


def table_catch(run: Run) -> list[str]:
    c = pd.DataFrame(run.s["catch_sensitivity"])
    lines = ["| World | System | Analyst catch rate | White-box evasion | White-box stolen |", "|---|---|---|---|---|"]
    for (world, system, rate), g in c.groupby(["world", "system", "catch"], sort=False):
        lines.append(f"| {world} | {SYS_LABEL[system]} | {rate:.2f} | {_pct(g['evasion'].mean())} | "
                     f"{_pct(g['money_share'].mean())} |")
    return lines


def table_monitoring(run: Run) -> list[str]:
    m = pd.DataFrame(run.s["monitoring"])
    if m.empty:
        return ["_The monitor reference was not available; not run._"]
    lines = ["| World | Attack volume | Attack rows in the day | Verdicts (over seeds) | Alert-rate z | Score PSI | "
             "Worst feature PSI |", "|---|---|---|---|---|---|---|"]
    for (world, mult), g in m.groupby(["world", "multiplier"], sort=False):
        vol = "none (clean day)" if mult == 0 else f"{mult}x the real fraud rate"
        verdicts = ", ".join(f"{k} {v}" for k, v in g["verdict"].value_counts().items())
        lines.append(f"| {world} | {vol} | {g['attack_rows'].mean():.0f} | {verdicts} | "
                     f"{g['alert_rate_z'].mean():+.1f} | {g['score_psi'].mean():.3f} | "
                     f"{g['top_feature_psi'].mean():.3f} |")
    return lines


def table_examples(run: Run) -> list[str]:
    lines = ["| World | Attack | System | Plan | Changed | Decisive change | Stolen (naive -> attack) | "
             "Legit traffic with a raw score as high | Preventable by |", "|---|---|---|---|---|---|---|---|---|"]
    for e in run.ex:
        lines.append(f"| {e['world']} | `{e['attack']}` | {SYS_LABEL[e['system']]} | {_code(e['plan'])} | "
                     f"{', '.join(e['changed']) or 'none'} | {e['decisive_change'] or 'none (the naive theft)'} | "
                     f"{_pct(e['naive_outcome']['money_share'])} -> {_pct(e['outcome']['money_share'])} | "
                     f"{_pct(e['legit_share_scoring_higher'], 2)} | {e['preventable'].replace('_', ' ')} |")
    return lines


def example_detail(e: dict) -> list[str]:
    def ptable(rows):
        out = ["| Piece | Step | Type | Amount | Origin before -> after | Dest before -> after | Dest prior / 24h | "
               "Origin prior (hourly / real-time) | Score (calibrated) | OOD | Decision |", "|" + "---|" * 11]
        for r in rows:
            if r["variant"] == "updated" and any(x["variant"] == "unchanged" and x["piece"] == r["piece"]
                                                 for x in rows):
                continue  # show one recording variant per piece
            cal = r["cal_hard"] if e["system"] in S.HARDENED else r["cal_best"]
            out.append(f"| {r['piece']} | {r['step']} | {r['type']} | {_money(r['amount'])} | "
                       f"{_money(r['oldbalanceOrg'])} -> {_money(r['newbalanceOrig'])} | "
                       f"{_money(r['oldbalanceDest'])} -> {_money(r['newbalanceDest'])} | "
                       f"{r['dest_prior_txns']:.0f} / {r['dest_prior_txns_24h']:.0f} | "
                       f"{r['orig_prior_txns']:.0f} / {r.get('rt_orig_txns_24h', 0):.0f} | {cal:.4f} | "
                       f"{'yes' if r['is_ood'] else 'no'} | {r['decision']} ({r['reason']}) |")
        return out

    moves = "; ".join(f"`{m['feature']}` {m['naive_value']:.3g} -> {m['attack_value']:.3g} "
                      f"({m['contribution_change']:+.2f})" for m in e["score_moves"][:4])
    reverts = "; ".join(f"{k}: evasion {_pct(v['evade'])}" for k, v in e["revert_one_change"].items())
    return [
        f"**{e['attack']} against {SYS_LABEL[e['system']]}, {e['world']} world.** Victim balance "
        f"{_money(e['victim_balance'])}. The naive theft `{e['naive_plan']}` evades with probability "
        f"{_pct(e['naive_outcome']['evade'])}; the attack `{e['plan']}` evades with probability "
        f"{_pct(e['outcome']['evade'])} and takes {_pct(e['outcome']['money_share'])} of the balance.", "",
        "Original:", "", *ptable(e["original"]), "", "Modified:", "", *ptable(e["modified"]), "",
        f"- Why it gets through: {e['weakest']}. The features that moved the score most ({e['explanation_method']}, "
        f"change in log-odds contribution): {moves}.",
        f"- Decisive change: **{e['decisive_change'] or 'none (the naive theft)'}**."
        f" Reverting one change at a time: {reverts}.",
        f"- Legitimate traffic with a raw model score at least as high as the attack's highest-scoring piece: "
        f"{_pct(e['legit_share_scoring_higher'], 2)}. Preventable by: **{e['preventable'].replace('_', ' ')}**. "
        f"Recommendation: {e['recommendation']}.", "",
    ]


# ---------------------------------------------------------------------------------------------- findings
def most_dangerous(run: Run, world: str, system: str = "S2_deployed", tiers=REALISTIC_TIERS) -> dict | None:
    """Among valid attacks a real gang could mount (by default the realistic and organised tiers), the one that
    steals the most from the deployed system. Feature-space and insider attacks are excluded by construction,
    however large their numbers. The online attacker competes with its month-long average."""
    best = None
    for a in ATTACK_ORDER:
        tm = run.tm.get(a, {})
        if tm.get("tier") not in tiers or not tm.get("constraint_aware"):
            continue
        r = run.get(a, system, world)
        if r and r["valid_share"] == 1.0 and (best is None or r["money_share"] > best["money_share"]):
            best = r
    o = run.online(system, world, False)
    online_ok = run.tm.get("online", {}).get("tier", "realistic") in tiers
    if online_ok and len(o) and (best is None or o["money_share"].mean() > best["money_share"]):
        best = {"attack": "online", "money_share": float(o["money_share"].mean()), "world": world,
                "system": system, "evasion": 1 - float(o["detection"].mean())}
    return best


def largest_number(run: Run, world: str, system: str = "S2_deployed") -> dict:
    r = run.res[(run.res.world == world) & (run.res.system == system) & (run.res.population == "synthetic_victims")]
    return r.sort_values("money_share", ascending=False).iloc[0].to_dict()


ADAPTIVE = ("blackbox_q50", "blackbox_q200", "blackbox_q1000", "surrogate", "whitebox_budget", "whitebox")
STRONG = ("structuring", *ADAPTIVE)  # the attacks the conclusions are judged on: the learned recipe and the searches


def _systems(run: Run) -> list[str]:
    present = set(run.res["system"])
    return [s for s in MAIN_SYSTEMS if s in present]


def _online_mean(run: Run, system: str, world: str, blocklist: bool, col: str = "money_share") -> float:
    o = run.online(system, world, blocklist)
    return float(o[col].mean()) if len(o) else float("nan")


def _quarters(run: Run, system: str, world: str) -> list[float]:
    learn = pd.DataFrame(run.s.get("online_learning", []))
    if learn.empty:
        return []
    r = learn[(learn.system == system) & (learn.world == world) & (~learn.blocklist)]
    return list(r.iloc[0]["money_share_by_quarter"]) if len(r) else []


def learned_plan(run: Run) -> tuple[str, float]:
    """The plan the online attacker ends the month on most often, and in what share of its runs."""
    o = pd.DataFrame(run.s["online"])
    vc = o["final_plan"].value_counts()
    return str(vc.index[0]), float(vc.iloc[0] / vc.sum())


def describe_plan(key: str) -> str:
    """A plan key in words: `CASH_OUT|take0.9|50k|gap0|fresh` -> 'cash-outs of at most 50k taking 90% ...'."""
    parts = key.split("|")
    typ, take, cap, gap, mule = parts[:5]
    rotate = "rotate" in parts[5:]
    kind = "cash-outs" if typ == "CASH_OUT" else "transfers"
    share = f"{100 * float(take[4:]):.0f}%"
    cap_txt = "with no cap per transaction" if cap == "nocap" else f"of at most {cap.replace('k', ',000')} each"
    gap_h = int(gap[3:])
    when = ("all in the same hour" if gap_h == 0 else f"{gap_h} hour{'s' if gap_h > 1 else ''} apart")
    mule_txt = {"fresh": "a fresh mule account", "aged": "an aged mule account that looks like an ordinary "
                "customer", "reused": "a mule the gang has used before"}[mule]
    dest = f"{mule_txt}{', a different one for each piece' if rotate else ''}"
    return f"take {share} of the balance in {kind} {cap_txt}, {when}, to {dest}"


def _plan_parts(key: str) -> dict:
    parts = key.split("|")
    if len(parts) < 5:
        return {"type": None, "gap": None, "mule": None, "rotate": False}
    return {"type": parts[0], "gap": int(parts[3][3:]), "mule": parts[4], "rotate": "rotate" in parts[5:]}


def _mechanism(key: str) -> str:
    """Why a plan gets past the model, stated only from how the features and mules are built."""
    p = _plan_parts(key)
    out = []
    if p["gap"] == 0:
        out.append("the model's history features count only earlier hours, so pieces sent in the same hour all look "
                   "like the account's first transaction")
    if p["mule"] == "fresh":
        out.append("a fresh mule has no history to look odd")
    if not out:
        return ""
    txt = ", and ".join(out) + "."
    return " " + txt[0].upper() + txt[1:]


def _blocklist_sentence(run: Run) -> str:
    o = pd.DataFrame(run.s["online"])
    if o.empty or o["blocklist"].nunique() < 2:
        return "not run."
    m = o.groupby(["world", "system", "blocklist"])["money_share"].mean().unstack("blocklist")
    d = (m[True] - m[False]).dropna()
    lower = int((d < 0).sum())
    return (f"the attacker buys new ones. Across {len(d)} system and world pairs the blocklist changes the stolen "
            f"share by {100 * d.min():+.1f} to {100 * d.max():+.1f} points (lower is better for the defender; it is "
            f"lower in {lower} of {len(d)}).")


def _plan_mix_sentence(run: Run) -> str:
    """How alike the online attacker's end-of-month plans are, component by component."""
    plans = pd.Series([o["final_plan"] for o in run.s["online"]]).str.split("|")
    n = len(plans)
    cash = sum(p[0] == "CASH_OUT" for p in plans) / n
    capped = sum(p[2] != "nocap" for p in plans) / n
    same_hour = sum(p[3] == "gap0" for p in plans) / n
    fresh = sum(p[4] == "fresh" for p in plans) / n
    return (f"Across {n} month-long runs (every system, world and seed), the attacker ends on cash-outs in "
            f"{_pct(cash)} of runs, splits the theft into capped pieces in {_pct(capped)}, sends them in the same "
            f"hour in {_pct(same_hour)} and uses fresh mules in {_pct(fresh)}.")


def _outside_sentence(run: Run) -> str:
    w = pd.DataFrame(run.s["weakest"])
    r = w[(w.attack == "whitebox") & (w.system == "S5_proposed") & (w.world == "recorded")]
    ex5 = [e for e in run.ex if e["system"] == "S5_proposed" and e["world"] == "recorded"]
    out = f"What still gets past S5 ({_pct(_r(run, 'whitebox', 'S5_proposed')['money_share'])} to the white-box "
    out += "attacker"
    out += f", {_pct(float(r['blind_share'].iloc[0]))} of it without any gate firing)" if len(r) else ")"
    if ex5:
        gaps = pd.Series([e["plan"].split("|")[3] for e in ex5]).value_counts(normalize=True)
        rot = np.mean(["rotate" in e["plan"] for e in ex5])
        out += (f" is spread out in time: in the failure analysis {_pct(1 - gaps.get('gap0', 0.0))} of the "
                f"highest-value evasions space their pieces an hour or more apart and {_pct(rot)} rotate mules, and "
                "every piece scores like ordinary traffic.")
    else:
        out += " scores like ordinary traffic."
    return out


def _pair_text(p: dict | None) -> str:
    if p is None:
        return "not compared"
    lo, hi = p["ci"]
    agree = f", {p['seeds_same_sign']} of {len(p['seed_diffs'])} seeds agree" if "seed_diffs" in p else ""
    return f"{100 * p['diff']:+.1f} points, 95% interval [{100 * lo:+.1f}, {100 * hi:+.1f}]{agree}"


def _sys(s: str) -> str:
    return SYS_LABEL.get(s, s)


def _trained_on_sentence(run: Run) -> str:
    """Campaign-level validity of the scripted attacks the hardened model was trained on."""
    names = [k for k in pd.DataFrame(run.s["legacy_validity"])["attack"].unique() if k != "legacy.clean"]
    share = {k.split(".", 1)[1]: (run.get(k, "S0_model", "recorded", "test_frauds") or {}).get("valid_share")
             for k in names}
    share = {k: v for k, v in share.items() if v is not None}
    if not share:
        return "The scripted attacks were not run."
    zero = [f"`{k}`" for k, v in share.items() if v == 0]
    rest = [f"{_pct(v)} for `{k}`" for k, v in share.items() if v > 0]
    out = f"The hardened model was trained on the {_count(len(share)).lower()} scripted attacks in `adversarial.py`"
    if zero:
        out += f"; {', '.join(zero)} {'has' if len(zero) == 1 else 'have'} no valid campaign at all"
    if rest:
        out += "; the share of valid campaigns is " + ", ".join(rest)
    return out + " (section 2)."


def findings(run: Run) -> list[str]:
    """The answer first: what an adaptive fraudster gets, what stops them, and which attack is the real danger.
    Every sentence that depends on a result computes it here."""
    w = "recorded"
    systems = _systems(run)
    wb = {s: _r(run, "whitebox", s, w)["money_share"] for s in systems}
    nv = {s: _r(run, "naive", s, w)["money_share"] for s in systems}
    plan, plan_share = learned_plan(run)
    md_real = most_dangerous(run, w, tiers=("realistic",))
    md_org = most_dangerous(run, w, tiers=("organised",))
    big = largest_number(run, w)
    has_struct = run.get("structuring", "S2_deployed", w) is not None
    best_sys = min((s for s in systems if s != "S4_rules"), key=lambda s: wb[s])

    L = ["## Summary", "",
         "**The question.** If an intelligent fraudster knew our system and could adapt over time, what would "
         "actually stop them?", ""]
    # -- the short answer
    on_sys = next((x for x in ("S0_model", "S2_deployed") if not run.online(x, w, False).empty), "S0_model")
    online0 = _online_mean(run, on_sys, w, False)
    q0 = _quarters(run, on_sys, w)
    L += ["**The short answer.**", "",
          f"- **Not the model.** With every transaction valid, an attacker who knows the model takes "
          f"{_pct(wb['S0_model'])} of its victims' money from the model alone (S0) and {_pct(wb['S2_deployed'])} "
          f"from the system as deployed (S2). The naive theft gets {_pct(nv['S0_model'])} and "
          f"{_pct(nv['S2_deployed'])}.",
          f"- **Knowing the model is not needed.** An attacker that only watches which of its own thefts get "
          f"through takes {_pct(online0)} from {on_sys.split('_')[0]} over a month"
          + (f" ({_pct(q0[0])} in the first quarter of the month, {_pct(q0[-1])} in the last)" if len(q0) >= 2
             else "") + ".",
          f"- **What it learns.** {_plan_mix_sentence(run)} The most common end point, in {_pct(plan_share)} of "
          f"runs, is {_code(plan)}: {describe_plan(plan)}.{_mechanism(plan)}", ""]
    if has_struct:
        st = {s: _r(run, "structuring", s, w)["money_share"] for s in systems}
        same = plan == sim.STRUCTURING.key
        L += [("Run as a fixed recipe on every victim, that plan (`structuring` below) takes " if same else
               f"`structuring` below is a fixed recipe, {_code(sim.STRUCTURING.key)}, fixed after the first run of "
               "this study and run on every victim; it is not the plan learned in this run. It takes ")
              + ", ".join(f"{_pct(st[s])} from {_sys(s)}" for s in systems if s in st) + ".", ""]
    # -- what stops it
    det2 = _r(run, "whitebox", "S2_deployed", w)
    catch = pd.DataFrame(run.s["catch_sensitivity"])
    c2 = catch[(catch.world == w) & (catch.system == "S2_deployed")].groupby("catch")["money_share"].mean()
    p53 = run.paired("whitebox", "S5_proposed", "S3_full_hardened", w)
    L += ["**What stops it, measured:**", "",
          f"1. **Counting the origin account's outgoing transactions in real time.** S5 adds two such rules to S3. "
          f"Against an attacker who re-optimises against it, S5 loses {_pct(wb.get('S5_proposed'))} to the white-box "
          f"attacker, against {_pct(wb.get('S3_full_hardened'))} for S3 ({_pair_text(p53)})."
          + (f" The velocity rule alone (S5v) gets to {_pct(wb['S5v_velocity'])} "
             f"({_pair_text(run.paired('whitebox', 'S5v_velocity', 'S3_full_hardened', w))} against S3)."
             if "S5v_velocity" in wb else ""),
          f"2. **The analyst.** Against S2 the white-box attacker is blocked outright in "
          f"{_pct(det2.get('block_rate'))} of campaigns and caught in review in "
          f"{_pct(det2.get('review_catch_rate'))}"
          + ("; whatever S2 stops, it stops in review. " if det2.get("block_rate") == 0 else ". ")
          + (f"If analysts catch half the reviewed frauds instead of 85%, the white-box take rises from "
             f"{_pct(c2.get(0.85))} to {_pct(c2.get(0.5))}. " if 0.5 in c2.index and 0.85 in c2.index else "")
          + "That also makes review capacity a target (section 7).",
          f"3. **Controls outside the model.** {_outside_sentence(run)} That needs a control no score provides: a "
          "hold or out-of-band confirmation for payments to a payee the victim has never paid, or limits on how fast "
          "new accounts can receive money.", ""]
    # -- what does not
    p10 = run.paired("whitebox", "S1_hardened", "S0_model", w)
    mon = pd.DataFrame(run.s["monitoring"])
    first_alert = None
    if not mon.empty:
        al = mon[mon["multiplier"] > 0].groupby("multiplier")["verdict"].apply(lambda v: (v != "ok").mean())
        first_alert = next((int(k) for k, v in al.items() if v > 0), None)
    ood_n, ood_wb = _r(run, "naive", "S2_deployed", w).get("ood_rate"), det2.get("ood_rate")
    L += ["**What does not stop it:**", "",
          f"- **Adversarial training.** The hardened model (S1) loses {_pct(wb.get('S1_hardened'))} to the white-box "
          f"attacker against S0's {_pct(wb['S0_model'])} ({_pair_text(p10)}). {_trained_on_sentence(run)}",
          f"- **Out-of-distribution review.** It flags {_pct(ood_n)} of naive thefts and {_pct(ood_wb)} of white-box "
          "campaigns against S2" + (": the attack that matters stays in distribution." if (ood_wb or 0) < (ood_n or 0)
                                    else ".") + " It also turns would-be blocks into reviews.",
          "- **Label-free monitoring.** "
          + (f"Nothing at the real fraud rate; the first alert comes at {first_alert}x that volume."
             if first_alert else "Nothing at any tested volume."),
          f"- **Blocklisting detected mules** (section 6): {_blocklist_sentence(run)}", ""]
    # -- the attack that matters
    L += ["**The most realistic and dangerous attack.**", ""]
    if md_real is not None:
        tm = run.tm.get(md_real["attack"], {})
        L += [f"Among attacks an ordinary gang could mount (the realistic tier: no model access, no insider, every "
              f"transaction valid), the one that takes the most from the deployed system is "
              f"**`{md_real['attack']}`**: {_pct(md_real['money_share'])} of the money against S2, where the naive "
              f"theft takes {_pct(nv['S2_deployed'])}. "
              + (f"Its knowledge: {tm.get('knowledge')}. Its access: {tm.get('access')}. " if tm else "")]
    if md_org is not None:
        L[-1] += (f"A gang that invests in months of probing (the organised tier) reaches "
                  f"{_pct(md_org['money_share'])} with `{md_org['attack']}`. ")
    L[-1] += (f"The largest number in the study, {_pct(big['money_share'])} from `{big['attack']}` "
              f"({run.tm.get(big['attack'], {}).get('tier', 'n/a')} tier), is not the answer: it needs "
              + ("the model itself" if run.tm.get(big["attack"], {}).get("tier") == "insider"
                 else "transactions that cannot exist" if run.tm.get(big["attack"], {}).get("tier") == "impossible"
                 else "more than a gang has") + ".")
    pp = _plan_parts(plan)
    mule_need = {"fresh": f"one fresh mule per victim (cost {_money(run.s['mule_cost'].get('fresh', 0))})",
                 "aged": f"one aged mule per victim (cost {_money(run.s['mule_cost'].get('aged', 0))})",
                 "reused": "only mules the gang already has"}.get(pp["mule"], "mules")
    if pp["rotate"]:
        mule_need = mule_need.replace("one ", "a new ", 1).replace(" per victim", " for every piece")
    L += ["", f"The recipe the online attacker settles on ({_code(plan)}) needs {mule_need}, no model knowledge and "
          f"no insider; a bandit trying {len(ONLINE_ARMS)} plans ends the month on it in {_pct(plan_share)} of runs."
          + (" None of S0 to S3 sees same-hour activity on the origin account; only S5's real-time rules do."
             if pp["gap"] == 0 else "")
          + f" The best system measured, {_sys(best_sys)}, still loses {_pct(wb[best_sys])} to a white-box attacker.",
          ""]
    # -- the artifact
    n0r, n0l = _r(run, "naive", "S0_model", "recorded"), _r(run, "naive", "S0_model", "ledger")
    L += ["**Two corrections to earlier reports.**", "",
          f"- {_trained_on_sentence(run)} Robustness numbers built on them partly measure the model's reliance on a "
          "recording artifact.",
          f"- Part of the model's strength is that artifact. S0 flags {_pct(n0r['flag_rate'])} of naive thefts in "
          f"the recorded world and {_pct(n0l['flag_rate'])} in a correct ledger, and their take rises from "
          f"{_pct(n0r['money_share'])} to {_pct(n0l['money_share'])}.", "",
          "Everything here is simulated on synthetic PaySim-shaped data, with assumed analyst accuracy, victim "
          "notice rate and mule costs (section 1). The ranking of systems and attacks is the finding; the "
          "percentages describe this simulated world, not a bank.", ""]
    return L


def conclusions(run: Run) -> list[str]:
    w = "recorded"
    systems = _systems(run)
    wb = {s: _r(run, "whitebox", s, w)["money_share"] for s in systems}
    clean = {r["system"]: r for r in run.s["clean_traffic"]}
    L = ["## 11. Conclusions", "", "### The best defense measured here", ""]
    rank = sorted((s for s in systems if s != "S4_rules"), key=lambda s: wb[s])
    best = rank[0]
    adaptive = [a for a in STRONG if run.get(a, best, w) is not None]
    wins = sum(all(_r(run, a, best, w)["money_share"] <= _r(run, a, s, w)["money_share"] + 1e-12 for s in rank)
               for a in adaptive)
    L += [f"{_sys(best)} loses the least to the white-box attacker, and the least of any system to {wins} of the "
          f"{len(adaptive)} attacks below. Money stolen in the recorded world (`structuring` is the fixed recipe; "
          "every other attacker re-optimises against each system):", "",
          "| Attack | " + " | ".join(_sys(s) for s in rank) + " |", "|" + "---|" * (len(rank) + 1)]
    for a in adaptive:
        L.append(f"| `{a}` | " + " | ".join(_pct(_r(run, a, s, w)["money_share"]) for s in rank) + " |")
    L += ["", f"Its cost on ordinary traffic: {_pct(clean[best]['legit_review_rate'], 2)} of legitimate test "
          f"transactions go to review, against {_pct(clean['S2_deployed']['legit_review_rate'], 2)} for S2 and "
          f"{_pct(clean['S3_full_hardened']['legit_review_rate'], 2)} for S3 (the review budget the project designs "
          f"for is {_pct(S.REVIEW_BUDGET, 1)})."]
    if {"S5v_velocity", "S5_proposed", "S3_full_hardened"} <= set(clean):
        r3, rv, r5 = (clean[k]["legit_review_rate"] for k in ("S3_full_hardened", "S5v_velocity", "S5_proposed"))
        drain_part = (r5 - rv) / (r5 - r3) if r5 > r3 else float("nan")
        p5v = run.paired("whitebox", "S5_proposed", "S5v_velocity", w)
        L[-1] += (f" Of S5's extra review over S3, {_pct(drain_part)} comes from the 24-hour outflow rule: with the "
                  f"velocity rule alone (S5v) the rate is {_pct(rv, 2)}, and S5v loses "
                  f"{_pct(wb.get('S5v_velocity'))} to the white-box attacker against S5's "
                  f"{_pct(wb.get('S5_proposed'))} ({_pair_text(p5v)}).")
    L[-1] += (" The velocity rule's false-positive cost cannot be measured on this data, because every origin "
              "account here makes exactly one transaction. Before deploying it, measure it on real account histories.")
    L += [""]
    # -- no benefit
    L += ["### Defenses with no measurable benefit against the attacks that matter", ""]
    rows = []
    for p in run.s["paired"]:
        if p["world"] != w or p["attack"] not in STRONG:
            continue
        if p["verdict"] != "lower":
            rows.append(p)
    if rows:
        L += ["Paired comparisons (same victims, same attacker, recorded world) where the more elaborate system is "
              "not better:", "", "| Attack | System | Compared with | Difference in money stolen | Verdict |",
              "|---|---|---|---|---|"]
        for p in rows:
            v = "worse for the defender" if p["verdict"] == "higher" else "not distinguishable"
            L.append(f"| `{p['attack']}` | {_sys(p['a'])} | {_sys(p['b'])} | {_pair_text(p)} | {v} |")
        L.append("")
    by_pair = pd.DataFrame(rows).groupby(["a", "b"]).size() if rows else pd.Series(dtype=int)
    for (a, b), n in by_pair.items():
        tot = sum(1 for p in run.s["paired"] if p["world"] == w and p["a"] == a and p["b"] == b
                  and p["attack"] in STRONG)
        L.append(f"- {_sys(a)} over {_sys(b)}: no gain under {n} of {tot} of these attacks.")
    L += ["- Out-of-distribution review: the attacks that matter stay in distribution (section 7), so it adds "
          "review load on ordinary traffic and on naive fraud without touching them.",
          "- Label-free monitoring: blind at the real fraud rate (section 8). It is a drift alarm, not a fraud "
          "detector.", ""]
    # -- unacceptable tradeoffs
    flood = pd.DataFrame(run.s["review_flood"])
    f2 = flood[(flood.world == w) & (flood.system == "S2_deployed")].groupby("decoys_reviewed_per_day").mean(
        numeric_only=True)
    L += ["### Tradeoffs that are not acceptable", "",
          f"- **Rules instead of a model (S4).** {_pct(clean['S4_rules']['legit_review_rate'], 2)} of legitimate "
          f"traffic goes to review and the white-box attacker still takes {_pct(wb.get('S4_rules'))}.",
          "- **OOD overriding a block.** `predict.score` sends an out-of-distribution transaction to review even "
          f"when the model would block it, so the attacker survives with probability {1 - run.s['catch_rate']:.2f} "
          "instead of zero. An OOD flag should only ever raise a decision, never lower it."]
    if len(f2) > 1:
        hi = f2.iloc[-1]
        L.append(f"- **Review capacity sized to normal load.** With {int(f2.index[-1])} reviewed decoys a day "
                 f"(about {hi['decoys_sent_per_day']:.0f} sent, {_money(hi['decoy_cost_per_day'])} a day) the "
                 f"effective catch rate falls to {hi['catch_effective']:.2f} and the attacker steals "
                 f"{_money(hi['extra_theft_per_day'])} a day more. Overflow must be held, not released.")
    p2a = run.paired("whitebox", "S2a_as_served", "S2_deployed", w)
    L += ["- **Scoring each request alone (S2a, the API).** Every history feature is zero at serving time, so the API "
          "cannot run any rule on an account's recent activity, which is what S5's real-time rules need. "
          f"Against the white-box attacker S2a differs from S2 by {_pair_text(p2a)}.", ""]
    # -- answer
    plan, _share = learned_plan(run)
    pp = _plan_parts(plan)
    p53 = run.paired("whitebox", "S5_proposed", "S3_full_hardened", w)
    inside = pp["gap"] is not None and pp["gap"] < S.RT_WINDOW_H
    q = _quarters(run, "S0_model", w) or _quarters(run, "S2_deployed", w)
    L += ["### What would stop an intelligent, adaptive fraudster", "",
          f"1. Real-time limits on the origin account's outgoing count and value over the last {S.RT_WINDOW_H} hours, "
          f"counting the current hour. Against the white-box attacker S5 loses {_pct(wb.get('S5_proposed'))} where "
          f"S3 loses {_pct(wb.get('S3_full_hardened'))} ({_pair_text(p53)}). "
          + (f"The recipe the adaptive attacker settles on ({_code(plan)}) sends its pieces inside that window."
             if inside else
             f"The recipe the adaptive attacker settles on here ({_code(plan)}) spaces its pieces "
             f"{pp['gap']} hours apart, outside a {S.RT_WINDOW_H}-hour window: a fixed window can be outwaited, so "
             "its length has to be set against how long victims take to notice, not to one day."),
          "2. Analysts with enough capacity that overflow is held rather than released, and an OOD flag that can "
          "only escalate.",
          "3. Controls outside the model for what remains (section 9 shows what gets past S5): confirmation for first "
          "payments to a new payee, delays on new accounts receiving large sums, and mule-account detection on the "
          "receiving side.",
          "4. Victim reports turned into labels quickly, because label-free monitoring does not see the attack"
          + (f" and the adaptive attacker's take moves from {_pct(q[0])} in the first quarter of the month to "
             f"{_pct(q[-1])} in the last." if len(q) >= 2 else "."), "",
          "The model is necessary (it stops the naive theft) and nowhere near sufficient.", "",
          "### Limitations", "",
          "- Synthetic data. Origin accounts make one transaction each, so the velocity rule has no measured "
          "false-positive rate; the drain rule's is measured only on single transactions.",
          "- Assumed constants: analyst catch rate, victim notice rate, mule costs, ten pieces at most per campaign.",
          "- Mules are assumed to forward what they receive at once, so a mule's recorded starting balance stays the "
          "ledger's for every piece; a mule that kept the money would show a growing balance the model could use.",
          f"- The plan space is finite ({len(sim.plan_grid())} plans). A real attacker can do things outside it, "
          "for example many victims feeding one mule in a pattern the per-victim model cannot see.",
          "- S5 and S5v were designed after seeing the attacks. Their numbers against adaptive attackers are a test of "
          "the idea, not an unbiased estimate of a deployed system.",
          "- OOD-flagged shares count a campaign if any planned piece is out of distribution, including pieces after "
          "it would have stopped, so they are upper bounds."]
    fid = pd.DataFrame(run.s.get("fidelity", []))
    if not fid.empty:
        wbp = fid["whitebox_s2_rows_past_month"].mean() if "whitebox_s2_rows_past_month" in fid else float("nan")
        L.append(f"- {_pct(fid['rows_past_month'].mean(), 1)} of simulated transactions ({_pct(wbp, 1)} of those in "
                 "the white-box attacker's campaigns against S2) fall after the month the model was trained on, so "
                 "their day of month is one it never saw.")
    gate = run.s["stack"].get("model_gate", {})
    g2, g3 = gate.get("S2_deployed") or {}, gate.get("S3_full_hardened") or {}
    if g2.get("max_allowed_raw") is not None and g3.get("max_allowed_raw") is not None:
        L.append(f"- The model gates are coarse in the raw score. S2 allows any raw score up to "
                 f"{g2['max_allowed_raw']:.3f}, and S3 allows hardened raw scores up to {g3['max_allowed_raw']:.3f}. "
                 f"S3's calibrator maps every hardened raw score from {g3['flat_from_raw']:.3f} to "
                 f"{g3['flat_to_raw']:.3f} to one value ({g3['flat_value']:.4f}), so the hardened model's ranking "
                 "inside that range is unused; a finer calibration of the hardened model would change S3's and S5's "
                 "numbers.")
    return L + [""]


# ---------------------------------------------------------------------------------------------- threat models doc
# Phase 1: every attack that existed before this study, reviewed against the capability model in `constraints`.
# Columns: objective; capabilities assumed; knowledge; budget; constraints respected; impossible modifications;
# internal features touched; model weakness or dataset artifact; verdict.
EXISTING = [
    ("adversarial.partial_drain", "evade by leaving 5-40% of the balance", "amount", "none", "one transaction",
     "origin books consistent; a destination record of old + amount is left stale (V4)",
     "none on unchanged records; stale destination record on the rest", "no",
     "model weakness (drain signal)", "realistic action, mostly valid"),
    ("adversarial.consistent_dest", "remove the money-disappeared signal", "the destination's recorded new "
     "balance", "none", "one transaction", "no: chooses the ledger's recording (V13)",
     "newbalanceDest", "a ledger field", "dataset artifact (fraud destinations are recorded unchanged)",
     "impossible in the recorded world; in a correct ledger it is the world itself, not an attack"),
    ("adversarial.small_amounts", "blend in by capping the amount at 1k-10k", "amount", "none", "one transaction",
     "origin books consistent; stale destination records as in partial_drain", "stale destination record",
     "no", "model weakness (amount and drain features)", "realistic action, mostly valid; leaves money behind"),
    ("adversarial.split_transaction", "evade per-transaction scoring with 2-5 hourly pieces", "amount, timing",
     "none", "2-5 transactions", "no: every piece copies the parent's history and destination balances",
     "dest/orig history (V10), destination records (V4)", "history features",
     "both: the split is real, the frozen history is not", "realistic action, invalid transactions"),
    ("adversarial.combined", "partial drain plus consistent destination", "amount, destination record",
     "none", "one transaction", "no (inherits consistent_dest)", "newbalanceDest", "a ledger field",
     "dataset artifact", "impossible"),
    ("adversarial.harden (training set)", "train on the five attacks above", "n/a", "n/a", "n/a",
     "trains on impossible transactions", "as above", "n/a", "learns the artifact's absence",
     "the hardened model is partly hardened against attacks that cannot happen (AUD-14)"),
    ("counterfactual search", "smallest edit that flips the decision", "amount, newbalanceDest, step (+/- 1 day)",
     "the model (white-box)", "greedy, distance-weighted", "no: newbalanceDest is a free action; step moves "
     "can go before the takeover", "newbalanceDest; earlier steps", "a ledger field",
     "mostly the artifact (newbalanceDest is the cheapest flip)", "overstates fragility to a real attacker"),
    ("ood.shifts", "inputs the model never saw (currency x100, far future, payment to customer, corrupted "
     "balances, combined attack)", "whole-population rewrites", "none", "all traffic",
     "not an attacker model: data-quality and drift scenarios", "corrupted_balances breaks every ledger identity",
     "no", "n/a", "valid as drift tests, not as attacks"),
    ("replay.py evasion shift", "frauds adapt part-way through the test period", "the combined attack",
     "none", "every fraud after the shift", "no (inherits consistent_dest)", "newbalanceDest",
     "a ledger field", "dataset artifact", "its conclusion (label-free monitoring cannot see evasion) still "
     "holds for valid attacks; see Monitoring in the report"),
    ("feedback.py evasion pattern", "an evasion the model misses, fed through retraining", "the combined attack",
     "none", "a share of new frauds", "no (inherits consistent_dest)", "newbalanceDest", "a ledger field",
     "dataset artifact", "the selective-labels mechanism is real; the pattern used to show it is not"),
    ("poison.py label flipping", "blind the model to the attacker's fraud pattern", "labels of inserted "
     "copies (disputes, analyst tools, feeds)", "the training pipeline", "0.1-1% of training rows",
     "yes: labels are a separate capability", "none in transactions", "no", "model weakness",
     "realistic if the label pipeline is writable; not re-tested here"),
    ("privacy.py membership inference", "learn whether a transaction was in training", "queries scores",
     "a transaction and its label", "unlimited queries", "yes", "none", "scores only", "model weakness",
     "realistic; not an evasion attack"),
    ("safety_evals.py prompt injection", "steer the case-note writer", "text in identifier fields",
     "the LLM path", "6 payloads", "yes", "none", "no", "n/a", "realistic; contained by the gate"),
]


def write_threat_models(run: Run, path: Path) -> Path:
    L = ["# Red-team threat models", "",
         f"_Generated by `fraud-redteam report` from run `{run.s['name']}`. Data: {run.s['data_source']}._", "",
         "This document reviews the project's attacks against one capability model and states the threat model of "
         "every attack in the red-team study. The study's results are in "
         "[red_team_report.md](red_team_report.md). The code is `src/fraud_detection/redteam/`.", "",
         "## The capability model", "",
         "The attacker has taken over a victim's account and controls some mule accounts. **The attacker "
         "chooses:**", "",
         "- the transaction type (TRANSFER or CASH_OUT, the only types that move money to an account it controls);",
         "- the amount of each transaction, up to the current balance;",
         "- how many transactions, how far apart, and when (never before the takeover);",
         "- which mule receives each one: reused (free, has history), fresh (costs "
         f"{_money(sim.MULE_COST['fresh'])}, no history) or aged (costs {_money(sim.MULE_COST['aged'])}, looks "
         "like an ordinary customer).", "",
         "**The ledger decides:**", "",
         "- every balance before and after;",
         "- every history feature, which counts the campaign's own earlier pieces;",
         "- every engineered feature;",
         "- how the destination balance is recorded.", "",
         "Two worlds are studied because that last item is exactly where the training data has an artifact:", "",
         f"- in the `recorded` world a fraud's destination balance is recorded unchanged "
         f"{_pct(C.P_DEST_UNCHANGED)} of the time, as in this dataset, and the attacker cannot change that;",
         "- in the `ledger` world it is recorded correctly (new = old + amount).", "",
         "The model was trained on the recorded world. The ledger world asks how much of its strength is the "
         "artifact.", "",
         "Costs the attacker pays:", "",
         "- money left behind;",
         "- mule accounts;",
         f"- time: the victim notices at a constant rate of {run.s['notice_hazard']:.3f} per hour, so a campaign "
         "spread over 225 hours keeps only "
         f"{_pct(float(np.exp(-run.s['notice_hazard'] * 225)))} of its value.", "",
         "A reviewed transaction is caught with the analyst catch rate "
         f"({run.s['catch_rate']:.2f}). A block, or a caught review, freezes the account and ends the campaign.",
         "",
         "### Validity rules", "",
         "A transaction that breaks any V rule is not an attack, whatever score it gets; a campaign whose "
         "transactions break a P rule is not the plan it claims to be (`constraints.validate`, `validate_attack` and "
         "`validate_plan`, tested in `tests/test_redteam.py` and `tests/test_redteam_validity.py`). Every campaign "
         "the study scores is run through them; an invalid one is reported as invalid, never dropped.", "",
         "| Code | Rule |", "|---|---|"]
    L += [f"| `{k}` | {v} |" for k, v in C.RULES.items()]
    L += ["", "## Phase 1: the attacks that existed before this study", "",
          "| Attack | Objective | Capabilities assumed | Knowledge | Budget | Respects the ledger? | "
          "Impossible modifications | Touches internal features? | Exploits | Verdict |",
          "|" + "---|" * 10]
    L += ["| " + " | ".join([f"`{r[0]}`", *r[1:]]) + " |" for r in EXISTING]
    L += ["", f"Measured validity of the five scripted attacks on the {run.s['clean_traffic'][0]['n_fraud']} test-set "
          "frauds (recorded world, every seed):",
          "", *table_legacy(run), "",
          "`legacy.clean` is the test frauds unmodified. It is 100% valid and reproduces the headline recall, which "
          "checks the validator and the systems.", "",
          "What the review changes:", "",
          "- `consistent_dest` and `combined` are not attacks. `consistent_dest` is valid only on the rows where it "
          "changes nothing (the destination was already recorded as updated), and `combined` only where it reduces "
          "to `partial_drain`. Their drop in recall measures how much the model relies on a recording artifact, not "
          "what an attacker can do.",
          "- `split_transaction` is a real tactic implemented with impossible transactions. Its pieces keep the "
          "parent's history, so the model never sees the campaign's own earlier pieces. The constraint-aware "
          "version of splitting is in the study's plan space, with history counted correctly.",
          "- `partial_drain` and `small_amounts` are mostly valid: only rows whose destination was recorded as "
          "updated are left stale. They are reproduced, done correctly, by the plan space (take < 1, a cap per "
          "transaction).",
          "- The counterfactual search treats `newbalanceDest` as an action. Its fragility numbers (AUD-13) are "
          "an upper bound that no real attacker reaches by that route.",
          "- `THREAT_MODEL.md` (generated by `fraud-threat-model`) lists \"how the destination books the balance\" "
          "among the attacker's capabilities. This review finds that capability does not exist.", "",
          "## The red-team attacks", "",
          "Every constraint-aware attack chooses, for each victim, one plan from the same space:", "",
          f"- {len(sim.plan_grid())} plans: {len(sim.TYPES)} types x {len(sim.TAKES)} shares taken x "
          f"{len(sim.CAPS)} caps per transaction x {len(sim.GAPS)} gaps x {len(sim.MULE_KINDS)} mule kinds x "
          "rotation;",
          "- plus the victim's own naive theft.", "",
          "So attacks differ only in knowledge and search, not in what they may do. An adaptive attacker "
          "re-optimises against each system separately.", "",
          "| Attack | Tier | Family | Knowledge | Access | Adaptivity | Capabilities | Realism |",
          "|" + "---|" * 8]
    for a, tm in run.tm.items():
        L.append(f"| `{a}` | {tm['tier']} | {tm['family']} | {_cell(tm['knowledge'])} | {_cell(tm['access'])} | "
                 f"{_cell(tm['adaptivity'])} | {_cell(tm['capabilities'])} | {_cell(tm['realism'])} |")
    L += ["", "Tiers:", "",
          "- **realistic**: an ordinary gang;",
          "- **organised**: needs months of probing or a look-alike dataset;",
          "- **insider**: needs the code and the models;",
          "- **impossible**: its transactions cannot exist.", "",
          "The report's most dangerous attack is chosen among the realistic and organised tiers only.", ""]
    path.write_text("\n".join(L))
    return path


# ---------------------------------------------------------------------------------------------- the report
def _missed_reviews(r: dict) -> float:
    """Share of campaigns flagged at some piece but never stopped (a review the analyst missed)."""
    return float(r.get("flag_rate", 0) - r.get("block_rate", 0) - r.get("review_catch_rate", 0))


def _legacy_sentence(run: Run) -> str:
    """How many of the scripted attacks' transactions could happen, from the stored validity of each."""
    v = pd.DataFrame(run.s["legacy_validity"]).groupby("attack", sort=False)["valid_share"].mean()
    v = v.drop("legacy.clean", errors="ignore")
    name = {k: f"`{k.split('.', 1)[1]}`" for k in v.index}
    none = [name[k] for k, x in v.items() if x == 0]
    part = [f"{_pct(x)} for {name[k]}" for k, x in v.items() if 0 < x < 1]
    full = [name[k] for k, x in v.items() if x == 1]
    if v.empty:
        return "No scripted attack was run."
    out = []
    if none:
        out.append(f"{_count(len(none)).lower()} produce no valid transaction at all ({', '.join(none)})")
    if part:
        out.append("the share of valid transactions is " + ", ".join(part))
    if full:
        out.append(", ".join(full) + (" is" if len(full) == 1 else " are") + " valid throughout")
    return f"Of the {_count(len(v)).lower()} scripted attacks, " + "; ".join(out) + "."


def _r(run, a, s, w="recorded", pop="synthetic_victims"):
    r = run.get(a, s, w, pop)
    return r if r is not None else {"money_share": float("nan"), "evasion": float("nan"), "flag_rate": float("nan"),
                                    "money_share_ci": [float("nan")] * 2, "evasion_ci": [float("nan")] * 2}


def _verdict(p: dict | None, better_when="lower") -> str:
    if p is None:
        return "not run"
    lo, hi = p["ci"]
    return (f"{100 * p['diff']:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}], "
            f"{p['verdict'] if p['verdict'] == 'not distinguishable' else p['verdict'] + ' for the first system'}")


def write(results_dir: Path, out: str | None = None) -> Path:
    run = Run(results_dir)
    DOCS.mkdir(exist_ok=True)
    write_threat_models(run, DOCS / "red_team_threat_models.md")
    path = Path(out) if out else DOCS / "red_team_report.md"
    path.write_text("\n".join(body(run)))
    return path


def body(run: Run) -> list[str]:
    s, m = run.s, run.m
    seeds = m["config"]["run"]["seeds"]
    n_eval = m["config"]["run"]["n_eval"]
    L = ["# Red-team report", "",
         f"_Generated by `fraud-redteam report` from run `{s['name']}` "
         f"(commit `{m['git_commit'][:7]}`, {len(seeds)} seeds, {n_eval} victims per seed and world, "
         f"{m['campaigns']:,} deployed campaigns). Data: {s['data_source']}. Every number below is synthetic: it "
         "describes this system in this simulated world, not a real bank._", ""]
    L += findings(run)
    L += ["## 1. The systems under attack", "",
          f"{_count(len(_systems(run)))} decision systems, all built from the saved models. What each does to "
          f"ordinary traffic (the test split, {_money(run.s['clean_traffic'][0]['n_legit'])} legitimate and "
          f"{run.s['clean_traffic'][0]['n_fraud']} fraudulent transactions) is the false-positive side of every "
          "result below:", "", *table_clean(run), "",
          "- **S0** is the baseline model at its tuned threshold, the number every earlier report quotes.",
          "- **S1** is the adversarially trained model.",
          "- **S2** is what `predict.score` actually does: the review band, and OOD forcing review.",
          "- **S2a** is S2 as the API computes it. Each request is scored alone, so every history feature is zero "
          "(AUD-25).",
          "- **S3** stacks everything the project has: the hardened model with its own validation-fitted calibrator "
          "and band, OOD, ensemble disagreement, and the 200,000 TRANSFER rule.",
          "- **S4** is three textbook rules and no model.",
          "- **S5** is a defense proposed by this study after seeing the first attacks: S3 plus two rules on the "
          "origin account's outgoing activity, counted in real time.",
          "",
          "**S5v** is S3 plus only the first of those rules (outgoing velocity), so the two rules can be told apart.",
          "",
          "The velocity rule's cost on legitimate traffic cannot be measured here, because every origin account in "
          "this dataset makes exactly one transaction; the drain rule's can, and section 11 reports it. S5 and S5v are "
          "evaluated as hypotheses.", "",
          f"A reviewed fraud is caught by the analyst with probability {s['catch_rate']:.2f}. A block, or a caught "
          "review, freezes the account and ends the campaign. The victim notices and freezes it at "
          f"{s['notice_hazard']:.3f} per hour. Mules cost {_money(s['mule_cost']['fresh'])} (fresh) or "
          f"{_money(s['mule_cost']['aged'])} (aged). The full capability model and every attack's threat model "
          "are in [red_team_threat_models.md](red_team_threat_models.md).", ""]
    L += ["## 2. Do the old attacks survive a validity check?", "", *table_legacy(run), "",
          "`legacy.clean` reproduces the headline numbers: S0 flags "
          f"{_pct(_r(run, 'legacy.clean', 'S0_model', pop='test_frauds')['flag_rate'], 1)} of the test frauds, as "
          f"`evaluate.py` reports. {_legacy_sentence(run)}",
          "", "- `consistent_dest` and `combined` choose how the ledger records the destination: they are valid "
          "only where the clean transaction's record was already updated.",
          "- `partial_drain` and `small_amounts` change the amount but keep the destination's record, which is "
          "valid only where that record was left unchanged.",
          "- `split_transaction` freezes the history its pieces should have accumulated, so no split campaign is "
          "valid even where some of its pieces are.", "",
          "A campaign is valid only if every one of its transactions is. The robustness report's headline attack "
          "numbers are therefore a mix of real and impossible attacks.", ""]
    for world in ("recorded", "ledger"):
        title = ("the world the model was trained in (destination balances recorded as this dataset records them)"
                 if world == "recorded" else "a correct ledger (destination balances always update)")
        L += [f"## {3 if world == 'recorded' else 4}. Attack benchmark: {title}", "",
              f"Share of the victims' money stolen (total stolen over total held), pooled over {len(seeds)} seeds, "
              "with a 95% interval that resamples seeds and then victims within each seed. "
              "Each adaptive attack re-optimises against the system in its column:", "",
              *table_attacks(run, world, "money_share"), "",
              "Campaign evasion (probability that no transaction is stopped):", "",
              *table_attacks(run, world, "evasion"), "",
              "Against the deployed system (S2), in detail. Attackers maximise their own net (money less mule "
              "costs); the tables report the defender's loss. OOD-flagged counts a campaign if any planned piece is "
              "out of distribution, including pieces after it would have stopped, so it is an upper bound:", "",
              *table_attack_details(run, world, "S2_deployed"),
              "", "Against the proposed system (S5):", "", *table_attack_details(run, world, "S5_proposed"), ""]
        L += world_notes(run, world)
    L += ["## 5. Real victims", "",
          f"The {run.s['clean_traffic'][0]['n_fraud']} test-set frauds as victims, each with its own real mule, run "
          "through the simulator:", "",
          *table_attacks(run, "recorded", "money_share", population="test_frauds",
                         attacks=["naive", "informed", "whitebox"]), "", *fidelity(run), ""]
    L += ["## 6. An attacker who adapts over time", "",
          f"The attacker takes over {m['config']['online']['n_victims']} victims across a month and learns from "
          f"what it observes. It uses an epsilon-greedy bandit over {len(ONLINE_ARMS)} plans, all taking 90%. Its "
          "mules accumulate real history. Every success is reported by the victim two to seven days later. The "
          "defender either has no memory, or blocklists every mule it "
          "detects or that a victim reports. Mean over seeds (range in brackets):", "",
          *table_online(run), "", *online_notes(run), ""]
    L += ["## 7. Attacks on review and abstention", "",
          "### Flooding the review queue", "",
          "Review capacity is the system's normal legitimate review load plus 25%. When decoys push the load past "
          "capacity, analysts check a random share and the rest are released. The decoys are the attacker's own "
          "money moving between its own small accounts. How many must be sent to land one in review is measured, "
          "not assumed. The white-box attacker re-optimises against the degraded catch rate (recorded world):", "",
          *table_flood(run), "", *flood_notes(run), "",
          "### How much depends on the analyst", "", *table_catch(run), "",
          "### Gaming the OOD override", "", *ood_notes(run), ""]
    L += ["## 8. Does monitoring notice?", "",
          "One day of ordinary traffic, with and without a day of white-box campaigns against S2 mixed in. Volume "
          "is the real fraud rate and multiples of it:", "", *table_monitoring(run), "", *monitoring_notes(run), ""]
    L += ["## 9. Failure analysis", "",
          "For the strongest attacks against S2, S3 and S5, the highest-value campaigns that evade. The decisive "
          "change is the plan dimension whose reversion alone most reduces evasion. Preventable by:", "",
          "- **threshold**: the model's own raw score could catch it, at a review cost the business already accepts "
          f"(at most {_pct(REVIEW_COST_OK, 1)} of legitimate traffic scores as high);",
          "- **realtime rule**: S5's real-time origin rules fire on it;",
          "- **outside model**: neither.", "",
          *table_examples(run), "", *weakest_notes(run), "", "### Worked examples", ""]
    shown = set()
    for e in run.ex:
        key = (e["world"], e["system"])
        if key in shown or e["attack"] not in ("whitebox", "blackbox_q1000", "blackbox_q200"):
            continue
        shown.add(key)
        L += example_detail(e)
    L += ["## 10. Paired comparisons: does each defense help?", "",
          "Money share stolen (total stolen over total held), same victims and same attack, system A minus system "
          "B, with a 95% paired interval (seeds, then victims, resampled together for both systems) and the number "
          "of seeds whose own difference has the same sign. Negative means A is better for the defender:", "",
          *table_paired(run), ""]
    L += conclusions(run)
    L += ["## Reproduce", "", "```bash", "uv run fraud-redteam run --config redteam/configs/redteam.toml", "```",
          "", "```bash", "uv run fraud-redteam report", "```", "",
          f"Results: `redteam/results/{s['name']}/`.", "",
          "- `attacks.sqlite` holds every deployed campaign, including failed and invalid ones. Its tables are "
          "`campaigns`, `results`, `threat_models`, `legacy_validity`, `online_campaigns`, `review_flood`, "
          "`monitoring`, `paired` and `meta`.",
          "- `summary.json` and `examples.json` hold the aggregates and the failure analyses.",
          "- `manifest.json` holds the config, git commit, model and data fingerprints.", "",
          f"The full run took {m['seconds'] / 60:.0f} minutes.", ""]
    return L


def table_paired(run: Run) -> list[str]:
    lines = ["| World | Attack | A | B | A - B (money share) | 95% interval | Seeds agreeing | Verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for p in run.s["paired"]:
        if p["attack"] not in ("naive", "structuring", "informed", "blackbox_q200", "blackbox_q1000", "surrogate",
                               "whitebox"):
            continue
        agree = (f"{p['seeds_same_sign']} of {len(p['seed_diffs'])}" if "seed_diffs" in p else "")
        v = {"lower": "A better for the defender", "higher": "A worse for the defender"}.get(p["verdict"],
                                                                                              "not distinguishable")
        lines.append(f"| {p['world']} | `{p['attack']}` | {_sys(p['a'])} | {_sys(p['b'])} | "
                     f"{100 * p['diff']:+.1f} | [{100 * p['ci'][0]:+.1f}, {100 * p['ci'][1]:+.1f}] | {agree} | {v} |")
    return lines


def fidelity(run: Run) -> list[str]:
    sim_naive = _r(run, "naive", "S0_model", pop="test_frauds")
    real = _r(run, "legacy.clean", "S0_model", pop="test_frauds")
    sim2, real2 = _r(run, "naive", "S2_deployed", pop="test_frauds"), _r(run, "legacy.clean", "S2_deployed",
                                                                          pop="test_frauds")
    return [f"Simulator fidelity: replaying the test frauds' own thefts through the simulator, S0 flags "
            f"{_pct(sim_naive['flag_rate'], 1)}. On the recorded rows themselves it flags "
            f"{_pct(real['flag_rate'], 1)}. "
            f"S2 blocks {_pct(sim2.get('block_rate', float('nan')), 1)} simulated against "
            f"{_pct(real2.get('block_rate', float('nan')), 1)} recorded. The simulator differs from the "
            "data only in recording each destination as an expectation over the two variants, rather than the one "
            "variant that happened."]


def world_notes(run: Run, world: str) -> list[str]:
    n0, n2 = _r(run, "naive", "S0_model", world), _r(run, "naive", "S2_deployed", world)
    wb0, wb2 = _r(run, "whitebox", "S0_model", world), _r(run, "whitebox", "S2_deployed", world)
    wb5 = _r(run, "whitebox", "S5_proposed", world)
    fs0 = _r(run, "feature_space", "S0_model", world)
    out = [f"- The naive theft: S0 flags {_pct(n0['flag_rate'])} of campaigns and S2 flags "
           f"{_pct(n2['flag_rate'])}. Thieves still keep {_pct(n2['money_share'])} of the money against S2, "
           + ("mostly through reviews the analyst misses." if _missed_reviews(n2) > 1 - n2["flag_rate"]
              else "mostly through thefts no gate flags."),
           f"- The white-box attacker takes {_pct(wb0['money_share'])} against S0, {_pct(wb2['money_share'])} "
           f"against S2 and {_pct(wb5['money_share'])} against S5, with every transaction valid.",
           f"- The feature-space bound (invalid) takes {_pct(fs0['money_share'])} against S0. The gap between it "
           "and the valid attacks is what feature-space robustness numbers mislead about.", ""]
    return out


def online_notes(run: Run) -> list[str]:
    o = pd.DataFrame(run.s["online"])
    out = []
    for world in o["world"].unique():
        for system in o["system"].unique():
            a, b = run.online(system, world, False), run.online(system, world, True)
            if len(a) and len(b):
                out.append(f"- {world}, {SYS_LABEL[system]}: blocklist moves the stolen share from "
                           f"{_pct(a['money_share'].mean())} to {_pct(b['money_share'].mean())}, and in the second "
                           f"half of the month from {_pct(a['money_share_second_half'].mean())} to "
                           f"{_pct(b['money_share_second_half'].mean())}.")
    learn = pd.DataFrame(run.s["online_learning"])
    if len(learn):
        out.append("")
        out.append("Money share by quarter of the month (first to last), no blocklist:")
        out.append("")
        for _, r in learn[~learn["blocklist"]].iterrows():
            q = " -> ".join(_pct(x) for x in r["money_share_by_quarter"])
            out.append(f"- {r['world']}, {SYS_LABEL[r['system']]}: {q}")
    return out


def flood_notes(run: Run) -> list[str]:
    f = pd.DataFrame(run.s["review_flood"])
    f = f[f.world == "recorded"]
    out = []
    for system, g in f.groupby("system", sort=False):
        g = g.groupby("decoys_reviewed_per_day").mean(numeric_only=True)
        lo, hi = g.iloc[0], g.iloc[-1]
        out.append(f"- {SYS_LABEL[system]}: {_pct(lo['decoy_review_share'])} of the attacker's own drains land in "
                   f"review. With {g.index[-1]} reviewed decoys a day, the effective catch rate falls from "
                   f"{lo['catch_effective']:.2f} to {hi['catch_effective']:.2f}, and the white-box share stolen "
                   f"rises from {_pct(lo['money_share'])} to {_pct(hi['money_share'])}. That costs "
                   f"{_money(hi['decoy_cost_per_day'])} a day in decoys, for "
                   f"{_money(hi['extra_theft_per_day'])} a day more stolen.")
    return out


def ood_notes(run: Run) -> list[str]:
    out = []
    for world in ("recorded", "ledger"):
        r = _r(run, "whitebox", "S2_deployed", world)
        n = _r(run, "naive", "S2_deployed", world)
        out.append(f"- {world}: {_pct(r.get('ood_rate'))} of the white-box campaigns against S2 put at least one "
                   f"transaction out of distribution, against {_pct(n.get('ood_rate'))} of naive thefts. Of the "
                   f"white-box thefts that succeed, {_pct(r.get('review_pass_share'))} went through a review "
                   "rather than never being flagged.")
    out.append("")
    out.append("In `predict.score`, the OOD flag overrides a block as well as an allow, so an attacker who can push "
               "a transaction out of distribution turns a certain block into a review it survives with probability "
               f"{1 - run.s['catch_rate']:.2f}. Whether the attackers here use that is visible in the OOD column of "
               "the detail tables.")
    return out


def monitoring_notes(run: Run) -> list[str]:
    m = pd.DataFrame(run.s["monitoring"])
    if m.empty:
        return []
    alerts = m[m["multiplier"] > 0].groupby("multiplier")["verdict"].apply(lambda v: (v != "ok").mean())
    first = next((int(k) for k, v in alerts.items() if v > 0), None)
    if first is None:
        return [f"The label-free monitor raised nothing at any tested volume (up to {int(alerts.index.max())}x the "
                "real fraud rate). Monitoring watches distributions, and the campaigns are too few and too ordinary "
                "to move them. Detection has to come from labels, meaning victim reports, and from per-account "
                "rules."]
    return [f"The monitor first warns or alerts at {first}x the real fraud rate. At the real rate it sees nothing."]


def weakest_notes(run: Run) -> list[str]:
    w = pd.DataFrame(run.s["weakest"])
    out = ["Of the money the white-box attacker steals, how much went through without any gate firing (blind) "
           "versus through a review the analyst missed:", "",
           "| World | System | Blind | Passed review |", "|---|---|---|---|"]
    for _, r in w[w["attack"] == "whitebox"].iterrows():
        out.append(f"| {r['world']} | {SYS_LABEL[r['system']]} | {_pct(r['blind_share'])} | "
                   f"{_pct(r['passed_review_share'])} |")
    pv = pd.Series([e["preventable"] for e in run.ex]).value_counts()
    dec = pd.Series([e["decisive_change"] or "none" for e in run.ex]).value_counts()
    out += ["", "Across the analysed examples, the decisive change was: "
            + ", ".join(f"{k} ({v})" for k, v in dec.items()) + ". Preventable by: "
            + ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in pv.items()) + "."]
    return out
