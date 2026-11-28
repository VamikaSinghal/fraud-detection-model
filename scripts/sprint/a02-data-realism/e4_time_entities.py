"""E4. Temporal artifacts and entity realism of the generator.

    $PY scripts/sprint/a02-data-realism/e4_time_entities.py

Synthetic PaySim-shaped data, default generator, seed 42 (the shipped data), full file of 300,000 rows.

Time: fraud rate by hour of day and by day of month (chi-square tests of independence), step distributions of fraud
and legit rows (two-sample KS), daily fraud counts (Poisson dispersion), and what a model restricted to time
features achieves (from models/ablation.json, 'only time').
Entities: transactions per origin and destination account by class and type, mule (fraud destination) reuse,
whether mules ever receive legitimate money, and what the destination-history features encode: among rows whose
destination has earlier transactions, how often an earlier transaction to that destination was a fraud (a label
lookup used here only to diagnose the feature, never as a model input).
Writes experiments/results/a02-data-realism/e4_time_entities.json.
"""

import json
import time

import common as C
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def time_artifacts(df: pd.DataFrame) -> dict:
    y = df["isFraud"].to_numpy()
    hour, day = df["step"] % 24, df["step"] // 24
    out = {}
    for name, key in (("hour_of_day", hour), ("day_of_month", day)):
        tab = pd.crosstab(key, y)
        chi2, p, dof, _ = stats.chi2_contingency(tab.to_numpy())
        rate = tab[1] / tab.sum(axis=1)
        out[name] = {"chi2": float(chi2), "dof": int(dof), "p_value": float(p), "bins": int(len(tab)),
                     "fraud_rate_min": float(rate.min()), "fraud_rate_max": float(rate.max()),
                     "max_over_min": float(rate.max() / max(rate.min(), 1e-12))}
    ks = stats.ks_2samp(df.loc[y == 1, "step"], df.loc[y == 0, "step"])
    out["step_ks_fraud_vs_legit"] = {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)}
    counts = df.loc[y == 1].groupby(day[y == 1]).size().reindex(range(int(day.max()) + 1), fill_value=0)
    disp = float(counts.var(ddof=1) / counts.mean())
    out["daily_fraud_counts"] = {"mean": float(counts.mean()), "variance_over_mean": disp,
                                 "poisson_dispersion_p": float(stats.chi2.sf(disp * (len(counts) - 1),
                                                                             len(counts) - 1))}
    legit_by_hour = df.loc[y == 0].groupby(hour[y == 0]).size()
    out["legit_volume_by_hour_max_over_min"] = float(legit_by_hour.max() / legit_by_hour.min())
    out["step_range"] = [int(df.step.min()), int(df.step.max())]
    abl = C.ROOT / "models" / "ablation.json"
    if abl.exists():
        rows = {r["variant"]: r for r in json.loads(abl.read_text())}
        out["shipped_ablation_only_time_test_pr_auc"] = rows.get("only time", {}).get("test_pr_auc")
        out["shipped_ablation_drop_time_delta"] = rows.get("drop time", {}).get("delta_test")
    out["base_rate"] = float(y.mean())
    return out


def entities(df: pd.DataFrame) -> dict:
    y = df["isFraud"].to_numpy()
    out = {"rows": int(len(df))}
    orig_counts = df["nameOrig"].value_counts()
    out["origin_unique"] = int(len(orig_counts))
    out["origin_accounts_seen_more_than_once"] = int((orig_counts > 1).sum())
    out["share_rows_whose_origin_repeats"] = float(df["nameOrig"].map(orig_counts).gt(1).mean())
    dest_counts = df["nameDest"].value_counts()
    out["destination_unique"] = int(len(dest_counts))
    merchant = df["nameDest"].str.startswith("M")
    fraud_dest = set(df.loc[y == 1, "nameDest"])
    legit_dest = set(df.loc[y == 0, "nameDest"])
    mule_counts = df.loc[y == 1, "nameDest"].value_counts()
    out["mules"] = {"fraud_destinations": int(len(mule_counts)),
                    "destinations_receiving_2plus_frauds": int((mule_counts >= 2).sum()),
                    "share_frauds_to_destination_with_2plus_frauds": float(
                        df.loc[y == 1, "nameDest"].map(mule_counts).ge(2).mean()),
                    "max_frauds_per_destination": int(mule_counts.max()),
                    "fraud_destinations_that_also_receive_legit": int(len(fraud_dest & legit_dest))}

    def degree(mask):
        d = df.loc[mask, "nameDest"].map(dest_counts)
        return {"rows": int(mask.sum()), "median_destination_degree": float(d.median()),
                "mean_destination_degree": float(d.mean()), "share_degree_1": float((d == 1).mean())}

    out["destination_degree"] = {"legit_merchant": degree(merchant & (y == 0)),
                                 "legit_customer": degree(~merchant & (y == 0)),
                                 "fraud": degree(y == 1)}
    # what the history feature encodes: earlier fraud at the same destination (strictly earlier step)
    s = df[["nameDest", "step", "isFraud", "amount"]].copy()
    s = s.sort_values(["nameDest", "step"], kind="stable")
    first_fraud_step = s[s.isFraud == 1].groupby("nameDest")["step"].min()
    s["dest_first_fraud_step"] = s["nameDest"].map(first_fraud_step)
    s["earlier_fraud_at_dest"] = s["dest_first_fraud_step"] < s["step"]
    hist = C.add_account_history(df.drop(columns=["isFlaggedFraud"], errors="ignore"))
    s["dest_prior_txns"] = hist.loc[s.index, "dest_prior_txns"]
    s["dest_prior_amount"] = hist.loc[s.index, "dest_prior_amount"]
    with_hist = s["dest_prior_txns"] > 0
    out["history"] = {
        "share_with_dest_history": {"fraud": float(with_hist[s.isFraud == 1].mean()),
                                    "legit": float(with_hist[s.isFraud == 0].mean())},
        "share_of_rows_with_history_whose_destination_had_an_earlier_fraud": {
            "fraud": float(s.loc[with_hist & (s.isFraud == 1), "earlier_fraud_at_dest"].mean()),
            "legit": float(s.loc[with_hist & (s.isFraud == 0), "earlier_fraud_at_dest"].mean())},
        "pr_auc_dest_prior_amount_all_rows": float(average_precision_score(s.isFraud, s.dest_prior_amount)),
        "roc_auc_dest_prior_amount_among_rows_with_history": float(roc_auc_score(
            s.loc[with_hist, "isFraud"], s.loc[with_hist, "dest_prior_amount"])),
        "pr_auc_earlier_fraud_at_dest_label_lookup": float(average_precision_score(
            s.isFraud, s.earlier_fraud_at_dest.astype(float))),
        "median_dest_prior_amount_with_history": {
            "fraud": float(s.loc[with_hist & (s.isFraud == 1), "dest_prior_amount"].median()),
            "legit": float(s.loc[with_hist & (s.isFraud == 0), "dest_prior_amount"].median())}}
    return out


def bookkeeping_profile(df: pd.DataFrame) -> dict:
    """Class-conditional shares of each exact identity, on all rows and on TRANSFER/CASH_OUT rows, plus the facts the
    generating-process section quotes."""
    y = df["isFraud"].to_numpy()
    flags = C.identity_flags(df).astype(bool)
    flags["dest_funded_unchanged"] = flags["dest_unchanged"] & ~flags["dest_zero_before"]
    tc = df["type"].astype(str).isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    debit = df["type"].astype(str).ne("CASH_IN").to_numpy()
    out = {}
    for scope, m in (("all_rows", np.ones(len(df), bool)), ("transfer_cash_out", tc)):
        out[scope] = {c: {"fraud": float(flags.loc[m & (y == 1), c].mean()),
                          "legit": float(flags.loc[m & (y == 0), c].mean())} for c in flags.columns}
    out["legit_debits_with_origin_error"] = float((~flags.loc[debit & (y == 0), "orig_consistent"]).mean())
    out["frauds_with_origin_error"] = float((~flags.loc[y == 1, "orig_consistent"]).mean())
    e_o = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    out["frauds_with_float_residue_in_origin_error"] = float(((e_o != 0) & (e_o.abs() < 0.005))[y == 1].mean())
    out["zero_amount_rows"] = {"fraud": int(((df["amount"] == 0) & (y == 1)).sum()),
                               "legit": int(((df["amount"] == 0) & (y == 0)).sum())}
    merchant = df["nameDest"].astype(str).str.startswith("M").to_numpy()
    out["merchant_rows_with_positive_new_balance"] = float((df.loc[merchant, "newbalanceDest"] > 0).mean())
    sig = flags["dest_funded_unchanged"].to_numpy()
    out["funded_unchanged_destination_counts"] = {"fraud": int((sig & (y == 1)).sum()),
                                                  "legit": int((sig & (y == 0)).sum())}
    out["median_amount"] = {"fraud": float(np.median(df.loc[y == 1, "amount"])),
                            "legit": float(np.median(df.loc[y == 0, "amount"]))}
    funded = df["oldbalanceOrg"] > 0
    out["median_funded_origin_balance"] = {"fraud": float(df.loc[funded & (y == 1), "oldbalanceOrg"].median()),
                                           "legit": float(df.loc[funded & (y == 0), "oldbalanceOrg"].median())}
    out["is_flagged_fraud"] = {"fraud": int(df.loc[y == 1, "isFlaggedFraud"].sum()),
                               "legit": int(df.loc[y == 0, "isFlaggedFraud"].sum())}
    out["type_share_legit"] = df.loc[y == 0, "type"].astype(str).value_counts(normalize=True).round(4).to_dict()
    out["type_count_fraud"] = df.loc[y == 1, "type"].astype(str).value_counts().to_dict()
    out["fraud_rate_within_type"] = {t: float(y[(df["type"].astype(str) == t).to_numpy()].mean())
                                     for t in ("TRANSFER", "CASH_OUT")}
    return out


def main():
    t0 = time.time()
    df = C.raw("default", 42)
    df["nameDest"] = df["nameDest"].astype(str)
    df["nameOrig"] = df["nameOrig"].astype(str)
    res = {"data": "synthetic PaySim-shaped, default generator, seed 42 (the shipped file)",
           "time": time_artifacts(df), "entities": entities(df),
           "bookkeeping": {"default": bookkeeping_profile(df)}}
    for v in ("consistent", "harder"):
        res["bookkeeping"][v] = bookkeeping_profile(C.raw(v, 42))
    res["seconds"] = round(time.time() - t0, 1)
    path = C.save("e4_time_entities.json", res)
    print(json.dumps(res, indent=1, default=float)[:4000])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
