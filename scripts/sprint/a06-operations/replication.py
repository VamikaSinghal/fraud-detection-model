"""Do the dynamic findings survive a rerun on the merged code?

The dynamic runs in experiments/results/a06-operations/dynamic/ were made before this branch merged the sprint
branch. The merge changed two functions the refits use (`sequence.add_history`: the prior amount is summed within
each account, which moves feature values in their last bits; `calibration.selective_table`: the candidate bands are
scored at the four decimals they are stored with), so a rerun at the merged head is not the same run: it is the
same experiment under a perturbation nobody chose. `dynamic_merged/` holds every dynamic part rerun at the merged
head. This script states each dynamic claim of the document as a quantity computed the same way from both sets of
summary tables and writes them side by side to summary_merged/REPLICATION.csv.

Usage:
  $PY scripts/sprint/a06-operations/analyze.py                    # summary/ from dynamic/
  $PY scripts/sprint/a06-operations/analyze.py --variant merged   # summary_merged/ from dynamic_merged/
  $PY scripts/sprint/a06-operations/replication.py
"""

import numpy as np
import pandas as pd

from fraud_detection import config

RES = config.ROOT / "experiments" / "results" / "a06-operations"


def slash(values, digits=0, scale=1.0, pct=False) -> str:
    if pct:
        return " / ".join(f"{100 * v:.0f}%" for v in values)
    return " / ".join(f"{v / scale:,.{digits}f}" for v in values)


def claims(summary) -> list[tuple[str, str, str]]:
    """(claim, quantity, value) rows from one folder of summary tables; a missing table gives no rows."""
    out: list[tuple[str, str, str]] = []

    def table(name):
        p = summary / f"{name}.csv"
        return pd.read_csv(p) if p.exists() else None

    d1 = table("D1_per_seed")
    if d1 is not None:
        d1 = d1.set_index(["config", "seed"])

        def col(cfg, c):
            return d1.loc[cfg][c].sort_index().to_numpy(float) if cfg in d1.index.get_level_values(0) else None

        oracle_peak = col("oracle", "peak_window_false_declines")
        peaks = [col(c, "peak_window_false_declines") for c in ("bank_delay7", "bank_delay30", "bank_delay60")]
        if oracle_peak is not None and all(p is not None for p in peaks):
            allp = np.concatenate(peaks)
            ratio = np.concatenate([p / oracle_peak for p in peaks])
            out.append(("OPS-05 runaway loop", "worst 28-day window of false declines, bank labels (9 runs)",
                        f"{allp.min():,.0f} to {allp.max():,.0f}"))
            out.append(("OPS-05 runaway loop", "the same with true labels (3 runs)", slash(oracle_peak)))
            out.append(("OPS-05 runaway loop", "runs whose worst window is over 5x the true-label run of the seed",
                        f"{int((ratio > 5).sum())} of {len(ratio)}"))
        for cfg, label in (("bank_delay30", "both rules"), ("bank_delay30_noconfirm", "declines left unlabelled"),
                           ("bank_delay30_provisional", "provisional negatives"),
                           ("bank_delay30_provisional_noconfirm", "neither"), ("oracle", "true labels")):
            v = col(cfg, "late_false_declines")
            if v is not None:
                out.append(("OPS-05 two-by-two", f"late false declines, {label}", slash(v)))
        m, o, n = (col(c, "late_novel_stopped") for c in ("bank_delay30_matured", "oracle", "no_retrain"))
        if m is not None and o is not None:
            out.append(("OPS-05 matured labels", "worst window of false declines, matured labels",
                        slash(col("bank_delay30_matured", "peak_window_false_declines"))))
            out.append(("OPS-05 matured labels", "new-type stop rate, matured minus true labels (points)",
                        slash(100 * (m - o), 0)))
        # the worst window above is over full 28-day windows; the stream's last window has 12 days and is left out
        # of it, so it is stated here (raw count in 12 days; multiply by 28 / 12 to compare with a full window)
        if "final_window_false_declines" in d1.columns:
            for cfg, label in (("bank_delay30_matured", "matured labels"), ("oracle", "true labels"),
                               ("flagged_only", "flagged rows only"), ("no_retrain", "never retrained")):
                v, pk = col(cfg, "final_window_false_declines"), col(cfg, "peak_window_false_declines")
                if v is not None:
                    out.append(("OPS-05 final 12-day window", f"false declines in days 228-239 (12 days), {label}",
                                slash(v)))
                    out.append(("OPS-05 final 12-day window", f"worst full 28-day window of false declines, {label}",
                                slash(pk)))
        i, f = col("implicit_negative", "late_novel_stopped"), col("flagged_only", "late_novel_stopped")
        if i is not None and o is not None:
            out.append(("OPS-06 labelling policies", "new-type stop rate, implicit negatives minus true labels "
                        "(points)", slash(100 * (i - o), 0)))
        if f is not None and n is not None:
            out.append(("OPS-06 labelling policies", "new-type stop rate, flagged-only minus never retrained "
                        "(points)", slash(100 * (f - n), 0)))
    for part, chase in (("D2", "approvals"), ("D5", "money")):
        w = table(f"{part}_whole_per_seed")
        if w is None:
            continue
        w = w.set_index(["config", "seed"])
        have = set(w.index.get_level_values(0))

        def cost(cfg, c="money_cost_k", w=w, have=have):
            return w.loc[cfg][c].sort_index().to_numpy(float) if cfg in have else None

        for regime, label in (("oracle", "true labels"), ("matured", "matured labels")):
            t, d = cost(f"threshold_{regime}"), cost(f"deployed_risk_{regime}")
            if t is not None and d is not None:
                out.append(("OPS-12 ranking reverses", f"threshold minus deployed, money cost (k), fraudsters chase "
                            f"{chase}, {label}", slash(t - d)))
            e = cost(f"escalate_risk_{regime}")
            if e is not None and d is not None:
                out.append(("OPS-08 escalate-only under adaptation", f"escalate-only minus deployed, money cost (k), "
                            f"{chase}, {label}", slash(e - d)))
            x = cost(f"expected_loss_{regime}")
            if x is not None and d is not None:
                out.append(("OPS-09 expected loss under adaptation", f"expected loss minus deployed, money cost (k), "
                            f"{chase}, {label}", slash(x - d)))
                out.append(("OPS-09 expected loss under adaptation", f"false declines, expected loss, {chase}, {label}",
                            slash(cost(f"expected_loss_{regime}", "false_declines"))))
        if "deployed_risk_no_retrain" in have:
            out.append(("OPS-13 counts and money", f"never-retrained deployed rule, frauds that went through, {chase}",
                        slash(cost("deployed_risk_no_retrain", "executed_share"), pct=True)))
            out.append(("OPS-13 counts and money", f"never-retrained deployed rule, fraud value lost, {chase}",
                        slash(cost("deployed_risk_no_retrain", "loss_share"), pct=True)))
        mix = table(f"{part}_final_mix_per_seed")
        if mix is not None:
            review = mix[mix.config.str.startswith(("deployed_risk", "escalate_risk"))]
            out.append(("OPS-13 counts and money", f"runs with a novelty review that end on small amounts (share >= "
                        f"0.7), {chase}", f"{int((review.small_amounts >= 0.7).sum())} of {len(review)}"))
            out.append(("OPS-13 counts and money", f"runs that end on merchant collusion (share >= 0.7), {chase}",
                        f"{int((mix.merchant_collusion >= 0.7).sum())} of {len(mix)}"))
    cc = table("D4_cell_contrasts")
    if cc is not None:
        for factor, hi, lo, outcome, label in (
                ("accuracy", 0.9, 0.75, "money_cost", "analysts 0.9 against 0.75, money cost"),
                ("accuracy", 1.0, 0.9, "money_cost", "analysts 1.0 against 0.9, money cost"),
                ("capacity", 0.01, 0.005, "money_cost", "capacity 1% against 0.5%, money cost"),
                ("capacity", 0.01, 0.005, "novel_stopped", "capacity 1% against 0.5%, new-type stop rate"),
                ("capacity", np.inf, 0.01, "money_cost", "capacity unlimited against 1%, money cost"),
                ("capacity", np.inf, 0.01, "false_declines", "capacity unlimited against 1%, false declines"),
                ("label_delay", 30, 0, "money_cost", "label delay 30 against 0, money cost"),
                ("label_delay", 60, 0, "money_cost", "label delay 60 against 0, money cost"),
                ("label_delay", 60, 0, "novel_stopped", "label delay 60 against 0, new-type stop rate"),
                ("label_delay", 60, 0, "count_cost", "label delay 60 against 0, count cost")):
            r = cc[(cc.factor == factor) & np.isclose(cc.level, hi) & np.isclose(cc.vs, lo) & (cc.outcome == outcome)]
            if len(r):
                r = r.iloc[0]
                out.append(("OPS-14 cube, paired cells", f"{label}: cells lower / equal / higher; median",
                            f"{r.lower} / {r.equal} / {r.higher}; {r['median']:,.3g}"))
    me = table("D4_main_effects")
    if me is not None:
        for r in me.to_dict("records"):
            out.append(("OPS-14 cube, main effects", f"{r['factor']} {r['level']:g} against {r['vs']:g}, money cost "
                        "(k), per seed", r["diff_money_cost_per_seed"]))
            out.append(("OPS-14 cube, main effects", f"{r['factor']} {r['level']:g} against {r['vs']:g}, new-type "
                        "stop rate (points), per seed", r["diff_novel_stopped_per_seed"]))
    ad = table("D4_auto_declines")
    if ad is not None:
        seeds = [c for c in ad.columns if c.startswith("worst_window_seed")]
        for acc, lag in ((0.75, 0), (0.75, 30), (0.75, 60), (0.9, 30), (0.9, 60)):
            x = ad[np.isclose(ad.accuracy, acc) & (ad.label_delay == lag)][seeds].to_numpy(float)
            if x.size:
                out.append(("OPS-15 matured labels with weak analysts", f"worst window of automatic declines of "
                            f"legitimate rows, analysts {acc:g}, label delay {lag} (9 runs)",
                            f"{x.min():,.0f} to {x.max():,.0f}"))
    d6 = table("D6_confirm_declines")
    if d6 is not None:
        for cfg, x in d6.groupby("config", sort=False):
            x = x.sort_values("seed")
            out.append(("OPS-15 mechanism (d6)", f"{cfg}: worst window of automatic declines of legitimate rows",
                        slash(x.auto_declines_worst_window)))
            out.append(("OPS-15 mechanism (d6)", f"{cfg}: false declines, whole deployment", slash(x.false_declines)))
    return out


CORE = ["n", "frauds", "reviews", "false_declines", "frauds_executed", "fraud_loss", "money_cost"]


def identical_runs() -> pd.DataFrame:
    """Per part and seed: how many (configuration, seed) runs exist in both sets, and how many of them agree
    window by window on the core outcome columns."""
    rows = []
    for f in sorted((RES / "dynamic_merged").glob("d*_runs.csv")):
        old_path = RES / "dynamic" / f.name
        if not old_path.exists():
            continue
        new, old = pd.read_csv(f), pd.read_csv(old_path)
        for seed, xs in new.groupby("seed"):
            both = same = 0
            for cfg, x in xs.groupby("config"):
                y = old[(old.config == cfg) & (old.seed == seed)].sort_values("window_start")
                if y.empty:
                    continue
                x = x.sort_values("window_start")
                both += 1
                same += int(len(x) == len(y) and np.array_equal(x[CORE].to_numpy(float), y[CORE].to_numpy(float)))
            rows.append({"part": f.name.split("_")[0], "seed": int(seed), "runs_in_both": both, "identical": same})
    return pd.DataFrame(rows)


def main():
    runs = identical_runs()
    if len(runs):
        runs.to_csv(RES / "summary_merged" / "REPLICATION_runs.csv", index=False)
        print(runs.pivot_table(index="part", columns="seed", values=["runs_in_both", "identical"]).to_string())
        print(f"identical runs: {int(runs.identical.sum())} of {int(runs.runs_in_both.sum())}\n")
    orig = pd.DataFrame(claims(RES / "summary"), columns=["claim", "quantity", "original"])
    merged = pd.DataFrame(claims(RES / "summary_merged"), columns=["claim", "quantity", "merged"])
    both = orig.merge(merged, on=["claim", "quantity"], how="outer", sort=False)
    out = RES / "summary_merged" / "REPLICATION.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    both.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 110, "display.max_rows", 200):
        print(both.to_string(index=False))


if __name__ == "__main__":
    main()
