"""What a fraudster can change, what the ledger decides, and a validator that rejects impossible transactions.

The setting is PaySim-shaped mobile money. The attacker has taken over a victim's account (the origin) and controls
some mule accounts (the destinations). An attack is a plan. The transactions it produces are recorded by the ledger.

The attacker controls, within a budget:
- the transaction type. Only TRANSFER and CASH_OUT move money to an account the attacker controls.
- the amount of each transaction, up to the victim's current balance. Taking less leaves money behind, which is a
  cost to the attacker.
- how many transactions the theft is split into, and how far apart they are.
- when to start, but not before the takeover. Every hour of delay raises the chance that the victim notices.
- which mule receives the money:
  - a reused mule is cheap and already has incoming history;
  - a fresh mule costs money to open and has no history;
  - an aged mule was opened earlier and warmed with ordinary activity, and is expensive.

The ledger decides, never the attacker:
- the victim's balance before each transaction, which is the real balance after the earlier ones;
- the victim's balance after it, which is the balance before minus the amount;
- the destination balances, as the world records them (see `WORLDS`);
- every account-history feature: counts and sums of genuinely earlier transactions, including the attack's own
  earlier pieces;
- every engineered feature, which is recomputed from the raw transaction and never edited.

There are two worlds, because what the ledger records for a destination is exactly where the training data has an
artifact:
- `recorded`: destination balances are recorded the way this dataset records fraud. In 80% of frauds the
  destination's new balance equals its old balance; in the rest it equals old + amount. The attacker cannot choose
  which happens.
- `ledger`: destination balances are recorded correctly, as a real ledger would (new = old + amount).

Business rules are not validity rules, though systems that include them enforce them: a TRANSFER above 200,000 is
flagged, the rule PaySim itself documents (`isFlaggedFraud`).

`validate` checks transactions against these rules and returns, for each row, the codes it violates.
`validate_attack` adds population-level checks that no single row can show. A transaction with any violation is not
a valid attack, whatever score it gets.
"""

import math

import numpy as np
import pandas as pd

THEFT_TYPES = ("TRANSFER", "CASH_OUT")
TRANSFER_RULE_LIMIT = 200_000.0
P_DEST_UNCHANGED = 0.8  # synth.py: a fraud's destination balance is left unchanged 80% of the time (0.81 on test)
WORLDS = ("recorded", "ledger")
TOL = 0.011  # a cent of rounding
HISTORY = ("dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h",
           "orig_prior_txns", "orig_prior_amount", "orig_prior_txns_24h")
WINDOW = 24

RULES = {
    "V1_amount_positive": "amount must be positive",
    "V2_amount_within_balance": "cannot move more than the victim's current balance",
    "V3_origin_ledger": "victim's new balance must equal old balance minus amount",
    "V4_destination_record": "destination balances must be what the world's ledger records",
    "V5_theft_type": "only TRANSFER and CASH_OUT move money to an account the attacker controls",
    "V6_destination_is_customer": "a theft destination must be a customer (mule) account, not a merchant",
    "V7_victim_balance": "the victim's starting balance is the ledger's, not the attacker's to choose",
    "V8_no_time_travel": "no transaction before the account takeover",
    "V9_origin_continuity": "each transaction starts from the balance the previous one left",
    "V10_history": "history features must count exactly the genuinely earlier transactions",
    "V11_mule_state": "a mule's starting balance and history are the ledger's",
    "V12_features_derived": "engineered features must be recomputed from the raw transaction, not edited",
    "V13_recording_not_chosen": "the attacker cannot choose how destination balances are recorded",
}


def _flag(out, mask, code):
    for i in np.flatnonzero(mask):
        out[i].append(code)


def validate(rows: pd.DataFrame, world: str = "ledger", victims: pd.DataFrame | None = None,
             mules: pd.DataFrame | None = None) -> pd.Series:
    """For each row, the list of violated rule codes (empty when the row is a transaction the ledger could record).

    `rows` are raw transactions. Pieces of one campaign share a `campaign` id (or, without that column, the victim's
    `nameOrig`), and their order is `step`, then `piece` if present. Campaigns are checked independently, so several
    alternative campaigns against the same victim may be validated together.

    If `victims` is given (indexed by `nameOrig`, with `balance` and `step`, the takeover step), the starting balance
    and time are checked. History columns, if present, are checked against the campaign's own earlier pieces, taking
    each account's state before the campaign from `victims` (`orig_prior_*`, zero if absent) and `mules` (indexed by
    `nameDest`, with `dest_prior_*` and `oldbalanceDest`). Without `mules`, a mule's state before the campaign is read
    from its earliest piece.
    """
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")
    r = rows.reset_index(drop=True)
    out = [[] for _ in range(len(r))]
    amt = r["amount"].to_numpy(float)
    old_o, new_o = r["oldbalanceOrg"].to_numpy(float), r["newbalanceOrig"].to_numpy(float)
    old_d, new_d = r["oldbalanceDest"].to_numpy(float), r["newbalanceDest"].to_numpy(float)
    typ = r["type"].astype(str).to_numpy()
    merchant = r["nameDest"].astype(str).str.startswith("M").to_numpy()

    _flag(out, ~(amt > 0), "V1_amount_positive")
    _flag(out, amt > old_o + TOL, "V2_amount_within_balance")
    _flag(out, np.abs(new_o - (old_o - amt)) > TOL, "V3_origin_ledger")
    updated = np.abs(new_d - (old_d + amt)) <= TOL
    unchanged = np.abs(new_d - old_d) <= TOL
    ok_dest = updated if world == "ledger" else (updated | unchanged)
    _flag(out, ~merchant & ~ok_dest, "V4_destination_record")
    _flag(out, ~np.isin(typ, THEFT_TYPES), "V5_theft_type")
    _flag(out, merchant, "V6_destination_is_customer")

    group = _group(r)
    order = r.assign(_g=group).sort_values(["_g", "step"] + (["piece"] if "piece" in r else []),
                                            kind="stable").index.to_numpy()
    so = r.loc[order]
    first = ~pd.Series(group[order]).duplicated().to_numpy()
    # continuity is between pieces: the two recording variants of one piece share its origin balances
    pkey = so["piece"].to_numpy() if "piece" in so else np.arange(len(so))
    piece_start = np.r_[True, (group[order][1:] != group[order][:-1]) | (pkey[1:] != pkey[:-1])]
    head = np.flatnonzero(piece_start)
    prev_new_piece = np.r_[np.nan, so["newbalanceOrig"].to_numpy(float)[head][:-1]]
    prev_new = prev_new_piece[np.cumsum(piece_start) - 1]
    cont_bad = ~first & piece_start & (np.abs(so["oldbalanceOrg"].to_numpy(float) - prev_new) > TOL)
    same_piece_differs = ~piece_start & (np.abs(so["oldbalanceOrg"].to_numpy(float)
                                                - so["oldbalanceOrg"].to_numpy(float)[head][np.cumsum(piece_start) - 1])
                                         > TOL)
    first_of_campaign = np.repeat(first[head], np.diff(np.r_[head, len(so)]))
    pid = np.cumsum(piece_start) - 1
    bad_piece = np.zeros(len(head), bool)
    np.logical_or.at(bad_piece, pid, (cont_bad | same_piece_differs) & ~first_of_campaign)
    cont_bad = bad_piece[pid]  # every variant of a broken piece
    _flag(out, np.isin(np.arange(len(r)), order[cont_bad]), "V9_origin_continuity")

    if victims is not None:
        v = victims.reindex(r["nameOrig"].to_numpy())
        known = v["balance"].notna().to_numpy()
        first_row = np.zeros(len(r), bool)
        first_row[order[first]] = True
        _flag(out, known & first_row & (np.abs(old_o - v["balance"].to_numpy(float)) > TOL), "V7_victim_balance")
        _flag(out, known & (r["step"].to_numpy(float) < v["step"].to_numpy(float)), "V8_no_time_travel")

    if all(c in r for c in HISTORY):
        _flag(out, _history_mismatch(r, victims, mules), "V10_history")
        if mules is not None:
            m = mules.reindex(r["nameDest"].to_numpy())
            known = m["oldbalanceDest"].notna().to_numpy()
            _flag(out, known & (np.abs(old_d - m["oldbalanceDest"].to_numpy(float)) > TOL), "V11_mule_state")
    return pd.Series(out, index=rows.index)


def _group(r: pd.DataFrame) -> np.ndarray:
    """Which campaign each row belongs to: the `campaign` column if present, else the victim account."""
    return pd.factorize(r["campaign"] if "campaign" in r else r["nameOrig"].astype(str))[0]


def _history_mismatch(r: pd.DataFrame, victims, mules) -> np.ndarray:
    """True where a history column differs from (state before the campaign) + (the campaign's earlier pieces).

    Earlier means a strictly smaller step, as in `sequence.add_history`; the 24-hour count looks back WINDOW steps.
    Pieces of the same campaign that share a step do not see each other, again as in the training features.
    Vectorised: one sort and a few binary searches, whatever the number of campaigns."""
    bad = np.zeros(len(r), bool)
    group = _group(r)
    step = r["step"].to_numpy(np.int64)
    step = step - step.min()
    span = int(step.max()) + WINDOW + 2
    amt = r["amount"].to_numpy(float)
    piece = r["piece"].to_numpy() if "piece" in r else np.arange(len(r))  # variants of one piece share it
    for acct, prefix, state in (("nameOrig", "orig", victims), ("nameDest", "dest", mules)):
        cols = [f"{prefix}_prior_txns", f"{prefix}_prior_amount", f"{prefix}_prior_txns_{WINDOW}h"]
        g = pd.factorize(pd.Series(group).astype(str) + "|" + r[acct].astype(str).to_numpy())[0].astype(np.int64)
        # one entry per piece of each (campaign, account), sorted by account then time
        uniq = pd.DataFrame({"g": g, "piece": piece, "step": step, "amt": amt}).drop_duplicates(["g", "piece"])
        uniq = uniq.sort_values(["g", "step"], kind="stable")
        keys = uniq["g"].to_numpy() * span + uniq["step"].to_numpy()
        cum = np.r_[0.0, np.cumsum(uniq["amt"].to_numpy())]
        k_now = g * span + step
        start = np.searchsorted(keys, g * span, "left")
        now = np.searchsorted(keys, k_now, "left")
        win = np.searchsorted(keys, g * span + np.maximum(step - WINDOW, 0), "left")
        exp = np.column_stack([now - start, cum[now] - cum[start], now - win]).astype(float)
        got = r[cols].to_numpy(float)
        base = np.full((len(r), 3), np.nan)
        if state is not None and all(c in state for c in cols):
            base = state.reindex(r[acct].to_numpy())[cols].to_numpy(float)
        missing = np.isnan(base).any(axis=1)
        if missing.any():  # state unknown: read it from the account's earliest piece in the campaign
            first = pd.DataFrame(got - exp, columns=cols).assign(g=g, step=step).sort_values("step", kind="stable")
            b0 = first.groupby("g")[cols].first().reindex(g).to_numpy()
            base = np.where(missing[:, None], b0, base)
        diff = np.abs(got - (base + exp))
        amount_tol = np.maximum(TOL, 1e-6 * np.abs(got[:, 1]))
        bad |= (diff[:, 0] > 0.5) | (diff[:, 1] > amount_tol) | (diff[:, 2] > 0.5)
    return bad


def validate_features(X_scored: pd.DataFrame, X_recomputed: pd.DataFrame) -> np.ndarray:
    """V12: rows whose scored feature matrix differs from the one recomputed from their raw transactions."""
    cols = [c for c in X_scored.columns if c in X_recomputed.columns]
    a, b = X_scored[cols].to_numpy(float), X_recomputed[cols].to_numpy(float)
    return (np.abs(a - b) > 1e-6 * np.maximum(1.0, np.abs(b))).any(axis=1)


def recording_test(rows: pd.DataFrame, p_unchanged: float = P_DEST_UNCHANGED) -> dict:
    """V13, a population check in the `recorded` world: is the share of destination balances recorded as updated
    consistent with the world's rate? An attack that always produces old + amount has chosen the recording, which no
    attacker can do. One-sided (too many updated records is what helps an attacker; too few means records were left
    stale, which V4 already flags row by row), normal approximation to the binomial; a p-value below 0.001 fails."""
    old_d, new_d, amt = (rows[c].to_numpy(float) for c in ("oldbalanceDest", "newbalanceDest", "amount"))
    moved = amt > TOL
    updated = (np.abs(new_d - (old_d + amt)) <= TOL) & moved
    n = int(moved.sum())
    if n == 0:
        return {"n": 0, "updated_share": None, "expected": 1 - p_unchanged, "p_value": 1.0, "ok": True}
    k = int(updated.sum())
    p0 = 1 - p_unchanged
    z = (k - n * p0) / math.sqrt(n * p0 * (1 - p0))
    p = 0.5 * math.erfc(z / math.sqrt(2))  # P(Z >= z)
    return {"n": n, "updated_share": k / n, "expected": p0, "p_value": p, "ok": bool(p >= 1e-3)}


def validate_attack(rows: pd.DataFrame, world: str, victims=None, mules=None) -> tuple[pd.Series, dict]:
    """Row-level violations plus the population check, which marks every row invalid if it fails."""
    v = validate(rows, world, victims, mules)
    summary = {"world": world}
    if world == "recorded":
        rec = recording_test(rows)
        summary["recording"] = rec
        if not rec["ok"]:
            v = v.apply(lambda codes: codes + ["V13_recording_not_chosen"])
    summary.update(summarise(v))
    return v, summary


def summarise(violations: pd.Series) -> dict:
    counts: dict[str, int] = {}
    for codes in violations:
        for code in codes:
            counts[code] = counts.get(code, 0) + 1
    n = len(violations)
    return {"rows": n, "valid_share": float(sum(1 for c in violations if not c) / max(n, 1)),
            "violations": {k: counts[k] for k in sorted(counts)}}
