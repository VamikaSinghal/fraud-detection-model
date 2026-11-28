"""E5: review flooding and the label-free monitor (a small check).

Flooding. The deployed stack sends a transaction to review when the OOD envelope fires. On this data no training
origin made more than one earlier transaction inside 24 hours, so the envelope for orig_prior_txns_24h is
[-0.05, 1.05] and the third transfer of the day from any one account is out of distribution. A flood account
(the attacker's own, consistently booked, small amounts to the attacker's own fresh account) sends one transfer an
hour; we score its transfers with the real deployed stack and count reviews per account-day. Against a review
capacity of 1% of daily traffic we report the baseline review load (deployed rule on validation and test, per day)
and the flood needed to exhaust the capacity.

Monitor. `monitor.check_features` against a reference built in memory from validation (as `fraud-monitor
--reference` would), on 200 random 1,000-row windows of test traffic: clean, and with n rows replaced by flood
transfers (constant 10.00, or amounts drawn from legitimate TRANSFER amounts) or by allowed pieces of the white-box
attacker's plans.

    PY=.../py; $PY scripts/sprint/a04-redteam/e5_flood_monitor.py   # uses models/a04_cache/e3_grid_table.parquet

Writes experiments/results/a04-redteam/e5_flood_monitor.json. Synthetic data only.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adaptive_attack as aa
from fraud_detection import config, monitor
from fraud_detection.features import matrix

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"
CACHE = config.MODELS_DIR / "a04_cache"
CAPACITY = 0.01
STEPS_PER_DAY = 24


def flood_account(seed: int, step: int, n: int, amounts: np.ndarray, balance: float = 5_000.0) -> pd.DataFrame:
    """n transfers an hour apart from one attacker-owned account to its own fresh account, booked consistently."""
    total = float(np.sum(amounts))
    row = pd.Series({"step": step, "type": "TRANSFER", "amount": total, "nameOrig": f"Cflood{seed}",
                     "oldbalanceOrg": max(balance, total), "newbalanceOrig": max(balance, total) - total,
                     "nameDest": f"Cfloodsink{seed}", "oldbalanceDest": 0.0, "newbalanceDest": total})
    t = aa.realize(row, [aa.Plan(pieces=n, spacing=1, dest="fresh")], fraud_id=seed, tag=f"F{seed}",
                   exclude_original=False)  # the template is not a ledger transaction: nothing to remove
    t["amount"] = np.round(amounts, 2)  # unequal amounts: rebuild the chain and the consistent destination books
    t["oldbalanceOrg"] = row["oldbalanceOrg"] - np.r_[0, np.cumsum(t["amount"].to_numpy())[:-1]]
    t["newbalanceOrig"] = t["oldbalanceOrg"] - t["amount"]
    t["oldbalanceDest"] = np.r_[0, np.cumsum(t["amount"].to_numpy())[:-1]]
    t["newbalanceDest"] = t["oldbalanceDest"] + t["amount"]
    t["money"] = total
    return t


def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    ledger, _ = aa.ledger_from_splits()
    st = aa.stack_from_bundle(best, "deployed")
    out = {"capacity_share": CAPACITY}

    # ------------------------------------------------------------------ baseline review load
    load = {}
    for name, df in (("val", val), ("test", test)):
        lv = st.score(matrix(best, df))["level"]
        day = df["step"].to_numpy() // STEPS_PER_DAY
        per_day = pd.DataFrame({"day": day, "review": lv == aa.REVIEW}).groupby("day")["review"].mean()
        load[name] = {"review_share": float((lv == aa.REVIEW).mean()), "days": int(len(per_day)),
                      "days_over_capacity": int((per_day > CAPACITY).sum()),
                      "per_day_review_share_quantiles": [float(x) for x in per_day.quantile([0.1, 0.5, 0.9])]}
    daily_volume = 300_000 / (744 / STEPS_PER_DAY)  # the synthetic system's whole traffic per day
    out["baseline_review_load"] = load
    out["daily_volume_full_system"] = daily_volume

    # ------------------------------------------------------------------ flood accounts
    legit_amounts = val.loc[(val[config.TARGET] == 0) & (val["type"] == "TRANSFER"), "amount"].to_numpy()
    flood_runs = {}
    flood_rows = {}
    for label, amt_fn in (("constant_10", lambda n: np.full(n, 10.0)),
                          ("legit_like", lambda n: rng.choice(legit_amounts[legit_amounts < 2_000], n))):
        parts = [flood_account(s, int(rng.integers(1, 700)), 24, amt_fn(24)) for s in range(20)]
        t = aa.with_history(pd.concat(parts, ignore_index=True), ledger)
        sc = st.score(matrix(best, t[aa.RAW + aa.HISTORY]))
        t["level"], t["ood"] = sc["level"], sc["ood"]
        per_acct = t.groupby("fraud")["level"].apply(lambda x: int((x == aa.REVIEW).sum()))
        by_piece = t.groupby("piece")["level"].apply(lambda x: float((x == aa.REVIEW).mean()))
        flood_runs[label] = {"accounts": 20, "transfers_per_account_day": 24,
                             "reviews_per_account_day_mean": float(per_acct.mean()),
                             "reviews_per_account_day_min": int(per_acct.min()),
                             "review_share_by_piece_index": by_piece.round(3).tolist(),
                             "ood_share": float(t["ood"].mean()), "blocked": int((t["level"] == aa.BLOCK).sum()),
                             "money_moved_per_account_day": float(t.groupby("fraud")["amount"].sum().mean())}
        flood_rows[label] = t
    out["flood"] = flood_runs
    need = max(0.0, CAPACITY - load["test"]["review_share"]) * daily_volume
    per_acct = flood_runs["legit_like"]["reviews_per_account_day_mean"]
    out["flood_needed_per_day"] = {"reviews": float(need), "accounts_at_24_transfers": float(np.ceil(need / per_acct))
                                   if per_acct else None,
                                   "note": "zero when the baseline load already exceeds the capacity"}

    # ------------------------------------------------------------------ the monitor
    ref = monitor.build_reference(best, matrix(best, val))
    out["monitor_reference_features"] = sorted(ref["features"])
    Xte = matrix(best, test)
    flood_X = {k: matrix(best, v[aa.RAW + aa.HISTORY]) for k, v in flood_rows.items()}
    evasion_X = None
    tab_path = CACHE / "e3_grid_table.parquet"
    if tab_path.exists():
        tab = pd.read_parquet(tab_path)
        wb = aa.white_box(tab, "deployed")
        wb = wb[wb["success"]]
        frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
        plans = aa.grid_plans()
        pl = {int(f): [plans[int(p)]] for f, p in zip(wb["fraud"], wb["plan"], strict=True)}
        fr = frauds.iloc[sorted(pl)]
        txns = aa.candidates(fr, {j: pl[i] for j, i in enumerate(sorted(pl))}, ledger, tag="M")
        evasion_X = matrix(best, txns[aa.RAW + aa.HISTORY])
        out["evasion_rows_available"] = int(len(evasion_X))

    def windows(inject: pd.DataFrame | None, n: int, reps: int = 200):
        verdicts = []
        for _ in range(reps):
            idx = rng.choice(len(Xte), 1000, replace=False)
            W = Xte.iloc[idx].reset_index(drop=True)
            if inject is not None and n:
                W.iloc[:n] = inject.iloc[rng.choice(len(inject), n, replace=len(inject) < n)].to_numpy()
            verdicts.append(monitor.check_features(best, W, ref)["verdict"])
        v = pd.Series(verdicts)
        return {"ok": float((v == "ok").mean()), "warn": float((v == "warn").mean()),
                "alert": float((v == "alert").mean())}

    mon = {"clean": windows(None, 0)}
    for label, X in flood_X.items():
        for n in (10, 50, 100):
            mon[f"flood_{label}_n{n}"] = windows(X, n)
    if evasion_X is not None:
        for n in (5, 20, 50):
            mon[f"white_box_evasions_n{n}"] = windows(evasion_X, n)
    out["monitor_windows_1000"] = mon
    for k, v in mon.items():
        print(f"{k:32s} {v}")
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "e5_flood_monitor.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ("baseline_review_load", "flood", "flood_needed_per_day")}, indent=1))
    print(f"wrote e5_flood_monitor.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
