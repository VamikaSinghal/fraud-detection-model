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
  earlier pieces. An account's state before the campaign is fixed at the campaign's first piece; its 24-hour count
  is visible only to pieces less than 24 hours after that, because those transactions are older than 24 hours by
  then;
- every engineered feature, which is recomputed from the raw transaction and never edited.

There are two worlds, because what the ledger records for a destination is exactly where the training data has an
artifact:
- `recorded`: destination balances are recorded the way this dataset records fraud. In 80% of frauds the
  destination's new balance equals its old balance; in the rest it equals old + amount. The attacker cannot choose
  which happens.
- `ledger`: destination balances are recorded correctly, as a real ledger would (new = old + amount).

A piece may be emitted as several recording variants (`simulator.build` emits both outcomes of the `recorded` world
with their probabilities in `weight`). Variants are one transaction: they may differ only in the destination record.

Business rules are not validity rules, though systems that include them enforce them: a TRANSFER above 200,000 is
flagged, the rule PaySim itself documents (`isFlaggedFraud`).

`validate` checks transactions against these rules and returns, for each row, the codes it violates.
`validate_attack` adds V13, which no row-level check can show without a reference: per row against each campaign's
clean parent when that is known, else a population test. `validate_plan` checks that a campaign's rows do what its
plan says (P rules). A transaction with any violation is not a valid attack, whatever score it gets.
"""

import math

import numpy as np
import pandas as pd

THEFT_TYPES = ("TRANSFER", "CASH_OUT")
TRANSFER_RULE_LIMIT = 200_000.0
P_DEST_UNCHANGED = 0.8  # synth.py: a fraud's destination balance is left unchanged 80% of the time (0.81 on test)
WORLDS = ("recorded", "ledger")
TOL = 0.011  # a cent of rounding
WEIGHT_TOL = 1e-9
HISTORY = ("dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h",
           "orig_prior_txns", "orig_prior_amount", "orig_prior_txns_24h")
REALTIME = ("rt_orig_txns_24h", "rt_orig_amount_24h")
WINDOW = 24
# everything a piece's recording variants must share: only newbalanceDest (and bookkeeping) may differ
SAME_ACROSS_VARIANTS = ("step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
                        "oldbalanceDest", *HISTORY, *REALTIME)

RULES = {
    "V1_amount_positive": "amount must be positive",
    "V2_amount_within_balance": "cannot move more than the victim's current balance",
    "V3_origin_ledger": "victim's new balance must equal old balance minus amount",
    "V4_destination_record": "destination balances must be what the world's ledger records",
    "V5_theft_type": "only TRANSFER and CASH_OUT move money to an account the attacker controls",
    "V6_destination_is_customer": "a theft destination must be a customer (mule) account, not a merchant",
    "V7_victim_balance": "the victim's starting balance is the ledger's, not the attacker's to choose",
    "V8_no_time_travel": "no transaction before the account takeover",
    "V9_origin_continuity": "each piece starts from the balance the previous one left, in every recording variant",
    "V10_history": "history features must count exactly the genuinely earlier transactions",
    "V11_mule_state": "a mule's starting balance and history are the ledger's",
    "V12_features_derived": "engineered features must be recomputed from the raw transaction, not edited",
    "V13_recording_not_chosen": "the attacker cannot choose how destination balances are recorded (per row against "
                                "the clean parent when known, else a population test)",
    "V14_variants_agree": "a piece's recording variants are one transaction: only the destination record may differ",
    "V15_variant_weights": "variant weights are probabilities summing to 1 per piece; in `recorded` a two-variant "
                           "piece is unchanged at the world's rate and updated otherwise",
    "V16_known_account": "with a registry, every origin and destination must be an account the ledger knows",
    "P0_plan_known": "every campaign has a plan",
    "P1_plan_cap": "no transaction carries more than the plan's cap",
    "P2_plan_type": "every transaction has the plan's type",
    "P3_plan_gap": "consecutive pieces are exactly the plan's gap apart",
    "P4_plan_pieces": "a campaign has at most simulator.MAX_PIECES pieces",
}


def _flag(out, mask, code):
    for i in np.flatnonzero(mask):
        out[i].append(code)


def validate(rows: pd.DataFrame, world: str = "ledger", victims: pd.DataFrame | None = None,
             mules: pd.DataFrame | None = None) -> pd.Series:
    """For each row, the list of violated rule codes (empty when the row is a transaction the ledger could record).

    `rows` are raw transactions. Pieces of one campaign share a `campaign` id (or, without that column, the victim's
    `nameOrig`), and their order is `step`, then `piece` if present. Rows that share a `piece` are recording variants
    of one transaction; without a `piece` column every row is its own piece. Campaigns are checked independently, so
    several alternative campaigns against the same victim may be validated together.

    If `victims` is given (indexed by `nameOrig`, with `balance` and `step`, the takeover step), every origin must be
    in it and the starting balance and time are checked. If `mules` is given (indexed by `nameDest`, with
    `dest_prior_*` and `oldbalanceDest`), every destination must be in it and its starting balance is checked.
    History columns, if present, are checked against the campaign's own earlier pieces, taking each account's state
    before the campaign from `victims` (`orig_prior_*`) and `mules`; without them, from the account's earliest piece.
    """
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")
    r = rows.reset_index(drop=True)
    n = len(r)
    out = [[] for _ in range(n)]
    if n == 0:
        return pd.Series(out, index=rows.index, dtype=object)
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
    g_s = group[order]
    first = ~pd.Series(g_s).duplicated().to_numpy()
    # continuity is between pieces: the recording variants of one piece share its origin balances
    pkey = so["piece"].to_numpy() if "piece" in so else np.arange(len(so))
    piece_start = np.r_[True, (g_s[1:] != g_s[:-1]) | (pkey[1:] != pkey[:-1])]
    head = np.flatnonzero(piece_start)
    run = np.cumsum(piece_start) - 1
    old_s = so["oldbalanceOrg"].to_numpy(float)
    prev_new = np.r_[np.nan, so["newbalanceOrig"].to_numpy(float)[head][:-1]][run]
    cont_bad = ~first & piece_start & (np.abs(old_s - prev_new) > TOL)
    same_piece_differs = np.abs(old_s - old_s[head][run]) > TOL  # every piece, the campaign's first included
    bad_run = np.zeros(len(head), bool)
    np.logical_or.at(bad_run, run, cont_bad | same_piece_differs)
    v9 = np.zeros(n, bool)
    v9[order] = bad_run[run]  # every variant of a broken piece
    _flag(out, v9, "V9_origin_continuity")
    first_piece = np.zeros(n, bool)
    first_piece[order] = first[head][run]  # every variant of the campaign's first piece

    pid = _piece_ids(r, group)
    _flag(out, _variants_disagree(r, pid), "V14_variants_agree")
    if "weight" in r:
        _flag(out, _bad_weights(r["weight"].to_numpy(float), pid, world, updated & ~unchanged,
                                unchanged & ~updated), "V15_variant_weights")

    unknown = np.zeros(n, bool)
    if victims is not None:
        known = r["nameOrig"].isin(victims.index).to_numpy()
        unknown |= ~known
        v = victims.reindex(r["nameOrig"].to_numpy())
        _flag(out, known & first_piece & (np.abs(old_o - v["balance"].to_numpy(float)) > TOL), "V7_victim_balance")
        _flag(out, known & (r["step"].to_numpy(float) < v["step"].to_numpy(float)), "V8_no_time_travel")
    if mules is not None:
        known = r["nameDest"].isin(mules.index).to_numpy()
        unknown |= ~known
        m = mules.reindex(r["nameDest"].to_numpy())
        _flag(out, known & (np.abs(old_d - m["oldbalanceDest"].to_numpy(float)) > TOL), "V11_mule_state")
    _flag(out, unknown, "V16_known_account")

    if all(c in r for c in HISTORY):
        _flag(out, _history_mismatch(r, victims, mules), "V10_history")
    return pd.Series(out, index=rows.index)


def _group(r: pd.DataFrame) -> np.ndarray:
    """Which campaign each row belongs to: the `campaign` column if present, else the victim account."""
    return pd.factorize(r["campaign"] if "campaign" in r else r["nameOrig"].astype(str))[0]


def _piece_ids(r: pd.DataFrame, group: np.ndarray) -> np.ndarray:
    """One id (0, 1, ...) per (campaign, piece). Without a `piece` column every row is its own piece."""
    if "piece" not in r:
        return np.arange(len(r))
    return (pd.DataFrame({"g": group, "p": r["piece"].to_numpy()})
            .groupby(["g", "p"], sort=False, dropna=False).ngroup().to_numpy())


def _variants_disagree(r: pd.DataFrame, pid: np.ndarray) -> np.ndarray:
    """V14: True for every row of a piece whose variants differ in anything but the destination record."""
    n_p = int(pid.max()) + 1
    head = np.unique(pid, return_index=True)[1][pid]  # the piece's first row
    diff = np.zeros(len(r), bool)
    for c in SAME_ACROSS_VARIANTS:
        if c not in r:
            continue
        if pd.api.types.is_numeric_dtype(r[c]):
            x = r[c].to_numpy(float)
            same = (np.abs(x - x[head]) <= np.maximum(TOL, 1e-9 * np.abs(x))) | (np.isnan(x) & np.isnan(x[head]))
            diff |= ~same
        else:
            x = r[c].astype(str).to_numpy()
            diff |= x != x[head]
    bad = np.zeros(n_p, bool)
    np.logical_or.at(bad, pid, diff)
    return bad[pid]


def _bad_weights(w: np.ndarray, pid: np.ndarray, world: str, updated: np.ndarray,
                 unchanged: np.ndarray) -> np.ndarray:
    """V15: True for every row of a piece whose variant weights are not the world's recording probabilities.

    Each weight is in [0, 1] and a piece's weights sum to 1. In `recorded`, a piece with two variants is exactly one
    unchanged record with weight P_DEST_UNCHANGED and one updated record with the rest; more than two is impossible
    (there are only two outcomes). `updated` and `unchanged` are the strict records (amount > 0)."""
    n_p = int(pid.max()) + 1
    bad = np.zeros(n_p, bool)
    np.logical_or.at(bad, pid, ~((w >= -WEIGHT_TOL) & (w <= 1 + WEIGHT_TOL)))  # NaN fails too
    total = np.bincount(pid, weights=w, minlength=n_p)
    bad |= ~(np.abs(total - 1) <= WEIGHT_TOL)
    if world == "recorded":
        count = np.bincount(pid, minlength=n_p)
        ok_u = unchanged & (np.abs(w - P_DEST_UNCHANGED) <= WEIGHT_TOL)
        ok_up = updated & (np.abs(w - (1 - P_DEST_UNCHANGED)) <= WEIGHT_TOL)
        n_u = np.bincount(pid, weights=ok_u.astype(float), minlength=n_p)
        n_up = np.bincount(pid, weights=ok_up.astype(float), minlength=n_p)
        bad |= (count > 2) | ((count == 2) & ~((n_u == 1) & (n_up == 1)))
    return bad[pid]


def _history_mismatch(r: pd.DataFrame, victims, mules) -> np.ndarray:
    """True where a history column differs from (state before the campaign) + (the campaign's earlier pieces).

    Earlier means a strictly smaller step, as in `sequence.add_history`; the 24-hour count looks back WINDOW steps.
    Pieces of the same campaign that share a step do not see each other, again as in the training features. The
    state before the campaign is fixed at the campaign's first piece, so its 24-hour count applies only to pieces less
    than WINDOW steps after that and is zero from then on.
    Vectorised: one sort and a few binary searches, whatever the number of campaigns."""
    bad = np.zeros(len(r), bool)
    group = _group(r)
    step = r["step"].to_numpy(np.int64)
    step = step - step.min()
    span = int(step.max()) + WINDOW + 2
    start_step = pd.Series(step).groupby(group).transform("min").to_numpy()
    state_in_window = (step - start_step) < WINDOW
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
            base = state.reindex(r[acct].to_numpy())[cols].to_numpy(float, copy=True)
        missing = np.isnan(base).any(axis=1)
        if missing.any():  # state unknown: read it from the account's earliest piece in the campaign
            first = pd.DataFrame(got - exp, columns=cols).assign(g=g, step=step).sort_values("step", kind="stable")
            b0 = first.groupby("g")[cols].first().reindex(g).to_numpy()
            base = np.where(missing[:, None], b0, base)
        base[:, 2] = np.where(state_in_window, base[:, 2], 0.0)
        diff = np.abs(got - (base + exp))
        amount_tol = np.maximum(TOL, 1e-6 * np.abs(got[:, 1]))
        bad |= ~(diff[:, 0] <= 0.5) | ~(diff[:, 1] <= amount_tol) | ~(diff[:, 2] <= 0.5)
    return bad


def validate_features(X_scored: pd.DataFrame, X_recomputed: pd.DataFrame) -> np.ndarray:
    """V12: rows whose scored feature matrix differs from the one recomputed from their raw transactions."""
    cols = [c for c in X_scored.columns if c in X_recomputed.columns]
    a, b = X_scored[cols].to_numpy(float), X_recomputed[cols].to_numpy(float)
    return (np.abs(a - b) > 1e-6 * np.maximum(1.0, np.abs(b))).any(axis=1)


def recording_test(rows: pd.DataFrame, p_unchanged: float = P_DEST_UNCHANGED) -> dict:
    """V13 as a population check in the `recorded` world: is the share of destination balances recorded as updated
    consistent with the world's rate? An attack that always produces old + amount has chosen the recording, which no
    attacker can do. One-sided (too many updated records is what helps an attacker; too few means records were left
    stale, which V4 already flags row by row), normal approximation to the binomial; a p-value below 0.001 fails.

    Each piece counts once: a row counts with its `weight` (1 without that column), so a piece emitted as both
    recording variants contributes its expected recording, not one observation per variant. The test sees only the
    share: it cannot tell which pieces were recorded as updated, so prefer the per-row parent check
    (`validate_attack(..., parents=...)`) whenever the clean transactions are known."""
    old_d, new_d, amt = (rows[c].to_numpy(float) for c in ("oldbalanceDest", "newbalanceDest", "amount"))
    w = rows["weight"].to_numpy(float) if "weight" in rows else np.ones(len(rows))
    moved = amt > TOL
    updated = (np.abs(new_d - (old_d + amt)) <= TOL) & moved
    n = float(w[moved].sum())
    p0 = 1 - p_unchanged
    n_out = int(round(n)) if abs(n - round(n)) < 1e-9 else n
    if n <= 0:
        return {"n": 0, "updated_share": None, "expected": p0, "p_value": 1.0, "ok": True}
    k = float(w[updated].sum())
    z = (k - n * p0) / math.sqrt(n * p0 * (1 - p0))
    p = 0.5 * math.erfc(z / math.sqrt(2))  # P(Z >= z)
    return {"n": n_out, "updated_share": k / n, "expected": p0, "p_value": p, "ok": bool(p >= 1e-3)}


def parent_recording_mismatch(rows: pd.DataFrame, parents: pd.DataFrame) -> np.ndarray:
    """V13 per row: True where a row's destination record is not its clean parent's recording outcome.

    `parents` holds the clean transaction each campaign was derived from, indexed by campaign id (the rows'
    `campaign` column, else `nameOrig`), with that transaction's `amount`, `oldbalanceDest` and `newbalanceDest`.
    A row whose parent was recorded unchanged must stay unchanged (new = old); a row whose parent was recorded updated
    must record old + this row's amount. A row whose campaign has no parent fails. A parent recorded neither way
    (or moving no money) imposes nothing here; V4 judges such rows."""
    camp = rows["campaign"] if "campaign" in rows else rows["nameOrig"]
    known = camp.isin(parents.index).to_numpy()
    p = parents.reindex(camp.to_numpy())
    p_old, p_new, p_amt = (p[c].to_numpy(float) for c in ("oldbalanceDest", "newbalanceDest", "amount"))
    p_unchanged = known & (p_amt > TOL) & (np.abs(p_new - p_old) <= TOL)
    p_updated = known & (p_amt > TOL) & (np.abs(p_new - (p_old + p_amt)) <= TOL)
    old_d, new_d, amt = (rows[c].to_numpy(float) for c in ("oldbalanceDest", "newbalanceDest", "amount"))
    stays_unchanged = np.abs(new_d - old_d) <= TOL
    records_update = np.abs(new_d - (old_d + amt)) <= TOL
    return ~known | (p_unchanged & ~stays_unchanged) | (p_updated & ~records_update)


def validate_attack(rows: pd.DataFrame, world: str, victims=None, mules=None,
                    parents: pd.DataFrame | None = None) -> tuple[pd.Series, dict]:
    """Row-level violations plus V13 in the `recorded` world.

    With `parents` (see `parent_recording_mismatch`), V13 is checked row by row against each campaign's clean
    parent. Without, it is the population test `recording_test`, which marks every row invalid if it fails."""
    v = validate(rows, world, victims, mules)
    summary = {"world": world}
    if world == "recorded":
        if parents is not None:
            bad = parent_recording_mismatch(rows, parents)
            summary["recording"] = {"method": "parents", "n": int(len(rows)), "mismatched": int(bad.sum()),
                                    "ok": bool(not bad.any())}
            v = pd.Series([codes + ["V13_recording_not_chosen"] if b else codes
                           for codes, b in zip(v, bad, strict=True)], index=v.index)
        else:
            rec = recording_test(rows) | {"method": "binomial"}
            summary["recording"] = rec
            if not rec["ok"]:
                v = v.apply(lambda codes: codes + ["V13_recording_not_chosen"])
    summary.update(summarise(v))
    return v, summary


def validate_plan(rows: pd.DataFrame, camps: pd.DataFrame) -> pd.Series:
    """Plan conformance: for each row, the P codes it violates (empty when the rows do what the plan says).

    `camps` is the campaigns frame (`type`, `take`, `cap`, `gap`, `mule`, `rotate`, `victim`, optionally `plan`),
    indexed by the campaign id in `rows['campaign']`. Checks: every transaction is at most the cap (P1) and of the
    plan's type (P2); consecutive pieces, in `piece` order, are exactly `gap` steps apart (P3); a campaign has at most
    simulator.MAX_PIECES pieces (P4). The naive plan (`plan == 'naive'`, or no cap) is checked only for P2 and P4.
    Recording variants of one piece share its `piece`; without a `piece` column each row is a piece, in step order."""
    from fraud_detection.redteam.simulator import MAX_PIECES  # lazy: simulator imports this module

    r = rows.reset_index(drop=True)
    out = [[] for _ in range(len(r))]
    if len(r) == 0:
        return pd.Series(out, index=rows.index, dtype=object)
    cid = r["campaign"].to_numpy()
    known = r["campaign"].isin(camps.index).to_numpy()
    _flag(out, ~known, "P0_plan_known")
    cap_c = pd.to_numeric(camps["cap"], errors="coerce").astype(float).fillna(np.inf)
    naive_c = ~np.isfinite(cap_c.to_numpy())
    if "plan" in camps:
        naive_c |= camps["plan"].astype(str).eq("naive").to_numpy()
    naive_c = pd.Series(naive_c, index=camps.index)
    plan = camps.reindex(cid)
    cap = cap_c.reindex(cid).to_numpy(float)
    checked = known & ~naive_c.reindex(cid, fill_value=True).to_numpy(bool)

    _flag(out, checked & ~(r["amount"].to_numpy(float) <= cap + TOL), "P1_plan_cap")
    _flag(out, known & (r["type"].astype(str).to_numpy() != plan["type"].astype(str).to_numpy()), "P2_plan_type")

    if "piece" in r:
        piece = r["piece"].to_numpy()
    else:
        piece = (r.assign(_i=np.arange(len(r))).sort_values(["campaign", "step"], kind="stable")
                 .groupby("campaign").cumcount().sort_index().to_numpy())
    pt = (pd.DataFrame({"campaign": cid, "piece": piece, "step": r["step"].to_numpy(float)})
          .drop_duplicates(["campaign", "piece"]).sort_values(["campaign", "piece"], kind="stable"))
    gap = pd.to_numeric(camps["gap"], errors="coerce").reindex(pt["campaign"].to_numpy()).to_numpy(float)
    d = pt.groupby("campaign")["step"].diff().to_numpy()
    bad_gap = ~np.isnan(d) & ~(np.abs(d - gap) < 0.5)
    rows_key = pd.MultiIndex.from_arrays([cid, piece])
    bad_key = pd.MultiIndex.from_arrays([pt["campaign"].to_numpy()[bad_gap], pt["piece"].to_numpy()[bad_gap]])
    _flag(out, checked & rows_key.isin(bad_key), "P3_plan_gap")

    n_pieces = pt.groupby("campaign").size()
    _flag(out, (n_pieces.reindex(cid).to_numpy() > MAX_PIECES), "P4_plan_pieces")
    return pd.Series(out, index=rows.index)


def summarise(violations: pd.Series) -> dict:
    counts: dict[str, int] = {}
    for codes in violations:
        for code in codes:
            counts[code] = counts.get(code, 0) + 1
    n = len(violations)
    return {"rows": n, "valid_share": float(sum(1 for c in violations if not c) / max(n, 1)),
            "violations": {k: counts[k] for k in sorted(counts)}}
