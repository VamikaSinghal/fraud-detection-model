"""What an attacker can change, per dataset.

An attack *plan* sets each parameter of a dataset's surface to one of a few values; the identity plan changes nothing.
Applying a plan to a fraud yields one or more transactions (several if the fraud is split), each carrying:
- `attack_id`: the original fraud's row id (every piece excludes that original from its own history);
- `unit`: which fraud of the batch it belongs to; `piece`: its position in the sequence (pieces are an hour apart);
- `value_share`: the share of the original fraud's value this piece moves.

Plans have two costs to the attacker. Value: taking less (`amount_frac` < 1) leaves money behind, which the attack
outcome counts directly. Effort: each extra piece, a fresh mule account, a delay, a fabricated application detail;
budgets cap effort. Parameters are *realistic* (the fraudster controls them) or *unrealistic* (the bank records or
computes them); unrealistic ones are only open to the unconstrained adaptive attacker and the white-box bound.

Choices that need randomness (which terminal, which legitimate applicant to imitate) are fixed per fraud from a salted
hash, so every plan and every defended system sees the same choice for the same fraud.

Every surface states its assumptions in `notes`; `robust_drop` lists the native columns the robust-features defense
removes because a realistic attacker sets them at negligible cost.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

HOUR = 3600.0


@dataclass(frozen=True)
class Param:
    name: str
    values: tuple
    identity: object
    realistic: bool
    cost: float  # effort of a non-identity value; for `pieces` per extra piece, for `delay_h` per 24 hours


@dataclass
class Surface:
    key: str
    params: tuple[Param, ...]
    scripted: dict[str, dict]  # named fixed plans: the non-adaptive attacker's playbook
    notes: str
    robust_drop: tuple[str, ...] = ()
    approximate: bool = False
    reference: pd.DataFrame | None = None  # attacker's own legitimate rows (templates, terminals)
    salt: int = 0

    def identity(self) -> dict:
        return {p.name: p.identity for p in self.params}

    def plans(self, realistic_only: bool = False, exclude: tuple[str, ...] = ()) -> list[dict]:
        """Every plan in the grid, the identity plan first; `exclude` holds the named levers at identity."""
        axes = [(p.identity,) if ((realistic_only and not p.realistic) or p.name in exclude) else
                (p.identity, *[v for v in p.values if v != p.identity]) for p in self.params]
        return [dict(zip([p.name for p in self.params], combo, strict=True)) for combo in itertools.product(*axes)]

    def is_realistic(self, plan: dict) -> bool:
        return all(p.realistic or plan.get(p.name, p.identity) == p.identity for p in self.params)

    def effort(self, plan: dict) -> float:
        e = 0.0
        for p in self.params:
            v = plan.get(p.name, p.identity)
            if v == p.identity:
                continue
            if p.name == "pieces":
                e += p.cost * (int(v) - 1)
            elif p.name == "delay_h":
                e += p.cost * float(v) / 24.0
            else:
                e += p.cost
        return e

    def pieces(self, plan: dict) -> int:
        return int(plan.get("pieces", 1))

    def apply(self, rows: pd.DataFrame, plan: dict) -> pd.DataFrame:
        """All transactions the plan produces for `rows`, piece-major: piece 0 of every row, then piece 1, ..."""
        return APPLY[self.key](self, rows.reset_index(drop=True), plan)

    def _pick(self, attack_id: pd.Series, n: int, tag: str) -> np.ndarray:
        h = pd.util.hash_pandas_object(attack_id.astype(str) + f"#{self.salt}#{tag}", index=False).to_numpy()
        return (h % np.uint64(max(n, 1))).astype(np.int64)


def _pieces_frame(rows: pd.DataFrame, i: int) -> pd.DataFrame:
    r = rows.copy()
    r["attack_id"] = rows["row_id"].to_numpy()
    r["unit"] = np.arange(len(rows))
    r["piece"] = i
    if i > 0:
        r["row_id"] = -1
    return r


# ------------------------------------------------------------------------------------------------ PaySim-shaped
def _paysim_apply(s: Surface, rows, plan):
    frac, k = float(plan.get("amount_frac", 1.0)), int(plan.get("pieces", 1))
    delay, fresh = float(plan.get("delay_h", 0)), bool(plan.get("fresh_dst", 0))
    consistent = bool(plan.get("dest_consistent", 0))
    amount = rows["amount"].to_numpy(float)
    old_org = rows["raw__oldbalanceOrg"].to_numpy(float)
    total = np.minimum(amount * frac, np.where(old_org > 0, old_org, amount * frac))  # cannot move more than is there
    piece = np.round(total / k, 2)
    # the bank books the destination the way it booked the original: the same share of the amount lands there
    booked = np.clip((rows["raw__newbalanceDest"].to_numpy(float) - rows["raw__oldbalanceDest"].to_numpy(float))
                     / np.maximum(amount, 0.01), 0, 1)
    share = np.ones(len(rows)) if consistent else booked
    old_dest0 = np.zeros(len(rows)) if fresh else rows["raw__oldbalanceDest"].to_numpy(float)
    out = []
    for i in range(k):
        r = _pieces_frame(rows, i)
        r["amount"] = piece
        r["raw__oldbalanceOrg"] = np.round(np.maximum(old_org - piece * i, 0), 2)
        r["raw__newbalanceOrig"] = np.round(np.maximum(old_org - piece * (i + 1), 0), 2)
        r["raw__oldbalanceDest"] = np.round(old_dest0 + piece * share * i, 2)
        r["raw__newbalanceDest"] = np.round(old_dest0 + piece * share * (i + 1), 2)
        if fresh:
            r["dst_id"] = "Cfresh" + rows["row_id"].astype(str)
        r["event_time"] = rows["event_time"].to_numpy(float) + (delay + i) * HOUR
        r["value_share"] = piece / np.maximum(amount, 0.01)
        out.append(r)
    return pd.concat(out, ignore_index=True)


PAYSIM = Surface(
    key="synthetic_paysim",
    params=(Param("amount_frac", (1.0, 0.8, 0.6, 0.4), 1.0, True, 0.0),
            Param("pieces", (1, 2, 3, 5), 1, True, 0.1),
            Param("delay_h", (0, 6, 12, 18), 0, True, 0.05),
            Param("fresh_dst", (0, 1), 0, True, 0.3),
            Param("dest_consistent", (0, 1), 0, False, 0.0)),
    scripted={"partial_drain": {"amount_frac": 0.6}, "split_3": {"pieces": 3}, "fresh_mule": {"fresh_dst": 1},
              "delay_12h": {"delay_h": 12}, "combined": {"amount_frac": 0.8, "pieces": 2, "fresh_dst": 1}},
    notes="Realistic: take less than the balance, split into up to 5 transfers an hour apart, delay by up to 18 hours, "
          "send to a fresh mule account (no history, zero opening balance). Unrealistic: make the bank book the "
          "destination balance consistently; the sender does not write the recipient's ledger, and in this simulator "
          "an unbooked destination balance is the strongest fraud signal.",
    robust_drop=("hourOfDay",))


# ------------------------------------------------------------------------------------------------ Handbook
def _handbook_apply(s: Surface, rows, plan):
    frac, k = float(plan.get("amount_frac", 1.0)), int(plan.get("pieces", 1))
    delay, other = float(plan.get("delay_h", 0)), bool(plan.get("other_terminal", 0))
    terms = None if s.reference is None else s.reference["dst_id"].unique()
    term = None
    if other and terms is not None and len(terms):
        term = terms[s._pick(rows["row_id"], len(terms), "terminal")]  # one terminal per fraud, all pieces
    out = []
    for i in range(k):
        r = _pieces_frame(rows, i)
        r["amount"] = np.round(rows["amount"].to_numpy(float) * frac / k, 2)
        r["event_time"] = rows["event_time"].to_numpy(float) + (delay + i) * HOUR
        if term is not None:
            r["dst_id"] = term
        r["value_share"] = frac / k
        out.append(r)
    return pd.concat(out, ignore_index=True)


HANDBOOK = Surface(
    key="handbook_sim",
    params=(Param("amount_frac", (1.0, 0.75, 0.5), 1.0, True, 0.0),
            Param("pieces", (1, 2, 3, 5), 1, True, 0.1),
            Param("delay_h", (0, 6, 12, 18), 0, True, 0.05),
            Param("other_terminal", (0, 1), 0, True, 0.2)),
    scripted={"split_3": {"pieces": 3}, "split_5": {"pieces": 5}, "other_terminal": {"other_terminal": 1},
              "delay_12h": {"delay_h": 12}, "combined": {"pieces": 3, "other_terminal": 1}},
    notes="Realistic: take less, split the amount (for example to stay under the simulator's 220 rule), delay, use "
          "another terminal (one the attacker has seen in use). Nothing unrealistic is modelled: the victim's "
          "history and the terminals' delayed risk are outside the fraudster's control.",
    robust_drop=("is_night", "is_weekend"))


# ------------------------------------------------------------------------------------------------ ULB (approximate)
def _ulb_apply(s: Surface, rows, plan):
    frac, k = float(plan.get("amount_frac", 1.0)), int(plan.get("pieces", 1))
    out = []
    for i in range(k):
        r = _pieces_frame(rows, i)
        r["amount"] = np.round(rows["amount"].to_numpy(float) * frac / k, 2)
        r["event_time"] = rows["event_time"].to_numpy(float) + i * 60.0
        r["value_share"] = frac / k
        out.append(r)
    return pd.concat(out, ignore_index=True)


ULB = Surface(
    key="ulb_creditcard",
    params=(Param("amount_frac", (1.0, 0.75, 0.5, 0.25), 1.0, True, 0.0),
            Param("pieces", (1, 2, 3, 5), 1, True, 0.1)),
    scripted={"half_amount": {"amount_frac": 0.5}, "split_3": {"pieces": 3},
              "combined": {"amount_frac": 0.75, "pieces": 2}},
    notes="Approximate: only the amount can be edited. The 28 PCA components are held fixed because the original "
          "features are not published, although a different purchase would change them; results on this dataset "
          "bound what amount manipulation alone can do and say nothing about other levers.",
    robust_drop=("amount", "log_amount"), approximate=True)


# ------------------------------------------------------------------------------------------------ BAF
BAF_GROUPS = {  # group -> (raw fields copied from a legitimate applicant, realistic, effort)
    "identity": (("name_email_similarity", "email_is_free"), True, 0.1),
    "phones": (("phone_home_valid", "phone_mobile_valid"), True, 0.1),
    "session": (("keep_alive_session", "session_length_in_minutes"), True, 0.1),
    "request": (("proposed_credit_limit", "foreign_request", "intended_balcon_amount"), True, 0.1),
    "device": (("device_os", "source"), True, 0.1),
    "profile": (("customer_age", "income", "employment_status", "housing_status", "current_address_months_count",
                 "prev_address_months_count"), True, 0.2),
    "risk_score": (("credit_risk_score",), False, 0.1),
    "velocity": (("velocity_6h", "velocity_24h", "velocity_4w", "zip_count_4w", "bank_branch_count_8w"), False, 0.1),
    "linkage": (("date_of_birth_distinct_emails_4w", "device_distinct_emails_8w", "device_fraud_count"), False, 0.1),
}


def _baf_apply(s: Surface, rows, plan):
    r = _pieces_frame(rows, 0)
    ref = s.reference
    for g, (fields, _, _) in BAF_GROUPS.items():
        if plan.get(g, 0) and ref is not None and len(ref):
            pick = ref.iloc[s._pick(rows["row_id"], len(ref), g)]  # one legitimate applicant per fraud and group
            for f in fields:
                r[f"raw__{f}"] = pick[f"raw__{f}"].to_numpy()
    r["value_share"] = 1.0
    return r


BAF_CONTROLLED = tuple(f for fields, realistic, _ in BAF_GROUPS.values() if realistic for f in fields)

BAF = Surface(
    key="baf_base",
    params=tuple(Param(g, (0, 1), 0, realistic, cost) for g, (_, realistic, cost) in BAF_GROUPS.items()),
    scripted={"clean_identity": {"identity": 1, "phones": 1}, "normal_session": {"session": 1},
              "modest_request": {"request": 1}, "common_device": {"device": 1},
              "combined": {g: 1 for g, (_, realistic, _) in BAF_GROUPS.items() if realistic}},
    notes="Application fraud with a fabricated or stolen identity. Realistic: what the applicant types and how they "
          "behave (email, phones, session, requested limit and channel, device, self-reported profile), each group "
          "copied from one real legitimate applicant in the attacker's own data so the values stay jointly "
          "plausible. The profile group costs more because it must survive identity checks. Unrealistic: what the "
          "bank computes (credit risk score, application velocity, identity linkage counts).",
    robust_drop=BAF_CONTROLLED)  # expanded to one-hot column names in `robust_columns`

# the lever adversarial training's red team does not get in the generalisation control (`a`): the one a defender is
# most likely not to anticipate, and a different kind of action from the remaining ones
HOLDOUT = {"synthetic_paysim": "fresh_dst", "paysim": "fresh_dst", "handbook_sim": "other_terminal",
           "ulb_creditcard": "pieces", "baf_base": "profile"}

APPLY = {"synthetic_paysim": _paysim_apply, "paysim": _paysim_apply, "handbook_sim": _handbook_apply,
         "ulb_creditcard": _ulb_apply, "baf_base": _baf_apply}
SURFACES = {"synthetic_paysim": PAYSIM, "paysim": PAYSIM, "handbook_sim": HANDBOOK, "ulb_creditcard": ULB,
            "baf_base": BAF}


def surface_for(key: str, attacker_rows: pd.DataFrame, salt: int) -> Surface:
    """The dataset's surface with reference rows drawn from the attacker's own legitimate data only."""
    base = SURFACES[key]
    ref = attacker_rows[attacker_rows["label"] == 0].reset_index(drop=True)
    return Surface(base.key, base.params, base.scripted, base.notes, base.robust_drop, base.approximate, ref, salt)


def robust_columns(surface: Surface, native: list[str], extras: tuple[str, ...]) -> list[str]:
    """Native columns minus those a realistic attacker sets cheaply, plus the featurizer's robust extras."""
    drop = set(surface.robust_drop)
    keep = [c for c in native if c not in drop and c.split("=")[0] not in drop]
    return keep + [c for c in extras if c not in keep]
