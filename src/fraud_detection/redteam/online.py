"""An attacker who adapts over time, and a defender who may remember mule accounts.

Victims are taken over one after another across a month. For each one the attacker picks a plan from 24 arms
(`attacks.ONLINE_ARMS`) with an epsilon-greedy bandit on its realised return: money obtained minus mule costs, as a
share of the victim's balance. Every outcome is sampled, so this is what the attacker would actually observe:
- each destination record, drawn from the world's recording variants;
- each analyst decision;
- the moment the victim notices.

Mule accounts carry state from campaign to campaign:
- a reused mule's history grows with every transaction it receives, so its 24-hour count and prior totals are those
  of its real past;
- a new mule (fresh or aged) costs money, joins the attacker's pool, and is reused after that;
- after a detection the attacker sees the freeze and retires the mule it used.

The defender optionally keeps a mule blocklist. A mule enters it when a transaction to it is detected, and also when
a victim whose money reached it reports the theft. Victims report two to seven days later, which is how the
defender learns about thefts that succeeded. A blocklisted mule's later transactions are blocked. The attacker cannot
see the blocklist; it finds out only when a transaction is blocked.
"""

import numpy as np
import pandas as pd

from fraud_detection.redteam import simulator as sim
from fraud_detection.redteam import systems as S
from fraud_detection.redteam.attacks import ONLINE_ARMS
from fraud_detection.redteam.harness import CATCH_RATE

REPORT_DELAY_H = (48, 168)
START_MULES = 3


def _new_mule(kind: str, profiles: dict, rng: np.random.Generator, name: str) -> dict:
    if kind == "fresh":
        txns, amount, balance = 0.0, 0.0, 0.0
    else:
        p = profiles[kind].iloc[int(rng.integers(0, len(profiles[kind])))]
        txns, amount, balance = float(p["dest_prior_txns"]), float(p["dest_prior_amount"]), float(p["oldbalanceDest"])
    return {"name": name, "kind": kind, "txns": txns, "amount": amount, "steps": [], "balance": balance,
            "retired": False, "blocklisted_at": np.inf}


class Run:
    """One attacker against one system in one world, with its own victims, mule pool, bandit and blocklist."""

    def __init__(self, system: str, world: str, profiles: dict, seed: int, n_victims: int, horizon: int,
                 blocklist: bool, epsilon: float, catch: float):
        self.system, self.world, self.seed, self.blocklist = system, world, seed, blocklist
        self.profiles, self.epsilon, self.catch = profiles, epsilon, catch
        w = ("recorded", "ledger").index(world)
        # the same victims for every system and blocklist setting (paired comparisons); separate randomness after
        vrng = np.random.default_rng([seed, 7, w])
        self.victims = sim.draw_victims(n_victims, vrng, prefix="O")
        self.victims["step"] = np.sort(vrng.integers(1, horizon, n_victims))
        self.rng = np.random.default_rng([seed, 8, w, int(blocklist), S.SYSTEMS.index(system)])
        self.pool = [_new_mule("reused", profiles, self.rng, f"CMpool{i}") for i in range(START_MULES)]
        self.total, self.pulls = np.zeros(len(ONLINE_ARMS)), np.zeros(len(ONLINE_ARMS))
        self.order = list(self.rng.permutation(len(ONLINE_ARMS)))  # every arm once, then epsilon-greedy
        self.reports: list[tuple[float, dict]] = []
        self.log: list[dict] = []

    def propose(self, t: int) -> pd.DataFrame:
        """Choose this victim's plan and mule and build its transactions."""
        rng = self.rng
        v = self.victims.iloc[[t]].reset_index(drop=True)
        now = int(v["step"].iloc[0])
        if self.blocklist:
            for when, mule in [r for r in self.reports if r[0] <= now]:
                mule["blocklisted_at"] = min(mule["blocklisted_at"], when)
        self.reports = [r for r in self.reports if r[0] > now]
        if self.order:
            arm = self.order.pop()
        elif rng.random() < self.epsilon / np.sqrt(1 + t / 25):
            arm = int(rng.integers(0, len(ONLINE_ARMS)))
        else:
            arm = int(np.argmax(self.total / np.maximum(self.pulls, 1)))
        plan = ONLINE_ARMS[arm]
        cost = 0.0
        live = [m for m in self.pool if not m["retired"]]
        if plan.mule == "reused" and live:
            mule = min(live, key=lambda m: (sum(1 for s in m["steps"] if s >= now - 24), m["txns"]))
        else:
            kind = "fresh" if plan.mule == "reused" else plan.mule
            mule = _new_mule(kind, self.profiles, rng, f"CMnew{t}")
            cost = sim.MULE_COST[kind]
            self.pool.append(mule)
        state = np.zeros((1, sim.MAX_PIECES, 4))
        state[0, 0] = [mule["txns"], mule["amount"], sum(1 for s in mule["steps"] if s >= now - 24),
                       mule["balance"]]
        mules = {k: state if k == plan.mule else np.zeros((1, sim.MAX_PIECES, 4)) for k in sim.MULE_KINDS}
        rows = sim.build(v, mules, sim.campaigns(v, [plan]), self.world)
        self._pending = (t, v, now, arm, plan, mule, cost)
        return rows

    def resolve(self, rows: pd.DataFrame, d: np.ndarray) -> None:
        """Play the campaign out with sampled recordings, analyst decisions and victim notice; update the state."""
        t, v, now, arm, plan, mule, cost = self._pending
        rng = self.rng
        blocked_by_list = rows["step"].to_numpy() >= mule["blocklisted_at"]
        if self.blocklist:
            d = np.where(blocked_by_list, "block", d)
        money, detected, n_exec = 0.0, False, 0
        notice_at = now + rng.exponential(1 / sim.NOTICE_HAZARD)
        weight, steps, amounts = rows["weight"].to_numpy(), rows["step"].to_numpy(), rows["amount"].to_numpy()
        for idx in rows.groupby("piece", sort=True).indices.values():
            w = weight[idx]
            i = idx[rng.choice(len(idx), p=w / w.sum())]
            if steps[i] >= notice_at:
                break
            if d[i] == "block" or (d[i] == "review" and rng.random() < self.catch):
                detected = True
                break
            money += float(amounts[i])
            n_exec += 1
            mule["txns"] += 1
            mule["amount"] += float(amounts[i])
            mule["steps"].append(int(steps[i]))
        last = int(steps.max())
        if detected:
            mule["retired"] = True
            if self.blocklist:
                mule["blocklisted_at"] = min(mule["blocklisted_at"], last)
        if money > 0:
            self.reports.append((last + rng.uniform(*REPORT_DELAY_H), mule))
        balance = float(v["balance"].iloc[0])
        self.total[arm] += (money - cost) / balance
        self.pulls[arm] += 1
        self.log.append({"t": t, "step": now, "arm": arm, "plan": plan.key, "mule": mule["name"],
                         "mule_kind": mule["kind"], "new_mule_cost": cost, "balance": balance, "money": money,
                         "detected": detected, "pieces_executed": n_exec, "n_pieces": int(rows["piece"].max()) + 1,
                         "blocklist_hit": bool(self.blocklist and blocked_by_list.any())})


def run_many(stack: S.Stack, specs: list[dict], profiles: dict, n_victims: int = 200, horizon: int = 720,
             epsilon: float = 0.3, catch: float = CATCH_RATE) -> list[pd.DataFrame]:
    """Run several independent attackers in lockstep, so each victim's transactions for all of them are scored in
    one call (scoring a handful of rows is dominated by fixed per-call costs). `specs`: dicts with `system`,
    `world`, `seed`, `blocklist`."""
    runs = [Run(sp["system"], sp["world"], profiles, sp["seed"], n_victims, horizon, sp["blocklist"], epsilon, catch)
            for sp in specs]
    for t in range(n_victims):
        parts = [r.propose(t) for r in runs]
        allrows = pd.concat(parts, ignore_index=True)
        comp = S.components(stack, allrows)
        offset = 0
        for r, part in zip(runs, parts, strict=True):
            sl = comp.iloc[offset:offset + len(part)].reset_index(drop=True)
            d, _ = S.decisions(stack, sl, r.system)
            r.resolve(part, d)
            offset += len(part)
    return [pd.DataFrame(r.log) for r in runs]


def run(stack: S.Stack, system: str, world: str, profiles: dict, seed: int, n_victims: int = 200,
        horizon: int = 720, blocklist: bool = False, epsilon: float = 0.3, catch: float = CATCH_RATE) -> pd.DataFrame:
    return run_many(stack, [{"system": system, "world": world, "seed": seed, "blocklist": blocklist}], profiles,
                    n_victims, horizon, epsilon, catch)[0]


def summarise(log: pd.DataFrame) -> dict:
    half = len(log) // 2
    late = log.iloc[half:]
    return {
        "n": int(len(log)),
        "money_share": float(log["money"].sum() / log["balance"].sum()),
        "money_share_second_half": float(late["money"].sum() / late["balance"].sum()),
        "detection": float(log["detected"].mean()),
        "detection_second_half": float(late["detected"].mean()),
        "net_per_victim": float((log["money"] - log["new_mule_cost"]).mean()),
        "mule_spend_per_victim": float(log["new_mule_cost"].mean()),
        "blocklist_hits": int(log["blocklist_hit"].sum()),
        "final_plan": log.iloc[half:]["plan"].value_counts().index[0],
        "final_plan_share": float(log.iloc[half:]["plan"].value_counts(normalize=True).iloc[0]),
    }
