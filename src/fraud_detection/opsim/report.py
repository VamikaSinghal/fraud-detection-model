"""Report for a stored run: `report.md`, `summary.json`, CSV tables and figures in `opsim/results/<name>/`.

Every number in the report is computed here from `results.sqlite`; nothing is typed in by hand. Sections appear
only for the experiments the run contains (validation, comparison, sensitivity, factorial). Statistics come from
`analysis.py`: seed means with t intervals, paired differences against the cheapest policy, a day-block bootstrap
for the main comparison, Pareto frontiers over (operating, fraud, friction) cost, the weight map, and a shallow
decision tree over the factorial cells.

Figures follow one convention: a policy keeps its colour in every figure; lines show at most five policies;
heatmaps use one blue ramp, light to dark; every point and cell that matters carries a text label.
"""

from __future__ import annotations

import json
import sqlite3
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.opsim import analysis
from fraud_detection.opsim import labels as labels_mod
from fraud_detection.opsim.config import get_dotted, make_config, to_dict
from fraud_detection.opsim.experiments import load_daily, load_runs
from fraud_detection.opsim.policies import POLICIES

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORED = ["static_threshold", "abstention", "hybrid", "review_band", "ensemble_disagreement", "conformal",
           "ood_review", "targeted_audit"]
POLICY_COLOR = {p: c for p, c in zip(COLORED, SERIES, strict=True)}
OTHER_COLOR = "#8a8a8a"  # cost_threshold, random_audit: drawn dashed in grey when shown
SHORT = {"static_threshold": "static", "cost_threshold": "cost-thr", "review_band": "band", "abstention": "abstain",
         "conformal": "conformal", "ood_review": "ood", "ensemble_disagreement": "ensemble",
         "random_audit": "rand-audit", "targeted_audit": "tgt-audit", "hybrid": "hybrid"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TABLE_METRICS = ["cost_total", "cost_fraud", "cost_friction", "cost_operating", "recall", "declines_per_1k_legit",
                 "reviews", "utilisation", "overflow_approved", "churned_customers", "labels_total"]
TIE_PRACTICAL = 0.05  # "within 5% of the cheapest": the practical tie used where seeds are too few for a paired CI
# The recommended policy of a scenario or cell is the simplest one within 5% of the cheapest: when policies cost the
# same within the precision of these runs, take the one with fewer moving parts. The order, simplest first, is a
# judgement (stated in docs/operations_simulation.md): no review, then review rules of growing machinery.
SIMPLICITY = ["static_threshold", "cost_threshold", "review_band", "abstention", "random_audit", "targeted_audit",
              "conformal", "ensemble_disagreement", "ood_review", "hybrid"]


def recommended(means: pd.Series) -> str:
    """The simplest policy whose mean cost is within TIE_PRACTICAL of the cheapest (`means`: mean cost by policy)."""
    best = means.min()
    near = [p for p in means.index if means[p] <= best * (1 + TIE_PRACTICAL)]
    return min(near, key=lambda q: SIMPLICITY.index(q) if q in SIMPLICITY else len(SIMPLICITY))


# --------------------------------------------------------------------------- helpers
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def _color(p: str) -> str:
    return POLICY_COLOR.get(p, OTHER_COLOR)


def _style(p: str) -> str:
    return "-" if p in POLICY_COLOR else "--"


def _hatch(p: str) -> str | None:
    """Fills of the two grey policies differ by texture: cost threshold solid, random audit hatched."""
    return "////" if p == "random_audit" else None


def _ink(hex_color: str) -> str:
    """Dark or white text, whichever contrasts more with the fill (WCAG relative luminance)."""
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lum = sum(w * (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
              for w, c in zip((0.2126, 0.7152, 0.0722), rgb, strict=True))
    return TEXT if lum > 0.2 else "white"


def _fmt(v, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, bool | np.bool_):
        return "yes" if v else ""
    if isinstance(v, int | np.integer):
        return f"{int(v):,}"
    if isinstance(v, float | np.floating):
        if abs(v) >= 100:
            return f"{v:,.0f}"
        return f"{v:.{digits}f}" if abs(v) >= 1 else f"{v:.3f}"
    return str(v)


def md_table(df: pd.DataFrame, digits: int = 1) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], digits) for c in cols) + " |")
    return "\n".join(lines)


def _shorts(csv: str) -> str:
    return ", ".join(SHORT[x] for x in csv.split(", ") if x)


def _pm(mean: float, hw: float) -> str:
    if hw is None or np.isnan(hw):
        return _fmt(mean)
    return f"{_fmt(mean)} ± {_fmt(hw)}"


def _load_meta(run_dir: Path) -> dict:
    con = sqlite3.connect(run_dir / "results.sqlite")
    meta = dict(con.execute("select k, v from meta").fetchall())
    u = pd.read_sql("select experiment, seconds, prepare_seconds, code_hash, finished from units", con)
    con.close()
    exp = tomllib.loads(meta["config"])
    for k in ("run", "base", "scenarios"):
        exp.setdefault(k, {})
    return {"exp": exp, "config_path": meta.get("config_path"), "units": u}


def _policy_order(runs: pd.DataFrame) -> list[str]:
    present = set(runs["policy"])
    return [p for p in POLICIES if p in present]


def _seed_means(runs: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    return runs.groupby(by)[metrics].mean().reset_index()


def _novel_stats(g: pd.DataFrame) -> dict:
    """Novel-wave detection over the seeds of one (variant, policy)."""
    att = caught = 0
    first, reliable, reached = [], [], 0
    for nested in g["nested"]:
        for w in (nested.get("novel") or {}).values():
            att += w["attempts"]
            caught += w["caught"]
            if w["ttd_first_catch"] is not None:
                first.append(w["ttd_first_catch"])
            if w["ttd_reliable"] is not None:
                reliable.append(w["ttd_reliable"])
                reached += 1
    if not att:
        return {}
    return {"novel_attempts": att, "novel_caught_share": caught / att,
            "ttd_first_catch_median": float(np.median(first)) if first else None,
            "ttd_reliable_median": float(np.median(reliable)) if reliable else None,
            "reliable_reached": f"{reached}/{len(g)}"}


# --------------------------------------------------------------------------- validation
def validation_section(runs: pd.DataFrame, exp: dict) -> tuple[str, dict]:
    from fraud_detection.opsim.models import Reference

    ref = Reference.load(exp["run"].get("primary_model", "best"))
    b = ref.primary
    p = b["model"].predict_proba(ref.X_test)[:, 1]
    y = ref.y_test
    dec = p >= float(b["threshold"])
    tp, fp = int((dec & (y == 1)).sum()), int((dec & (y == 0)).sum())
    n_fraud, n_legit = int(y.sum()), int((y == 0).sum())
    test = {"recall": tp / n_fraud, "precision": tp / max(tp + fp, 1), "fpr": fp / n_legit, "frauds": n_fraud,
            "legit": n_legit}
    v = runs[runs["policy"] == "static_threshold"]
    caught, frauds, declined, legit = (int(v[c].sum()) for c in ("fraud_caught", "frauds", "legit_declined", "legit"))
    sim = {"recall": caught / max(frauds, 1), "precision": caught / max(caught + declined, 1),
           "fpr": declined / max(legit, 1), "frauds": frauds, "legit": legit, "seeds": int(v["seed"].nunique())}

    def se(pr, n):
        return np.sqrt(max(pr * (1 - pr), 1e-12) / max(n, 1))

    rows, out = [], {"test_split": test, "simulated": sim, "checks": {}}
    for m, n_t, n_s in (("recall", n_fraud, frauds), ("precision", tp + fp, caught + declined),
                        ("fpr", n_legit, legit)):
        d = sim[m] - test[m]
        hw = 1.96 * np.sqrt(se(test[m], n_t) ** 2 + se(sim[m], n_s) ** 2)
        tol = 0.05 if m != "fpr" else 0.001
        ok = bool(abs(d) <= tol or abs(d) <= hw)
        out["checks"][m] = {"diff": d, "ci_halfwidth": hw, "tolerance": tol, "pass": ok}
        f = "{:.5f}" if m == "fpr" else "{:.3f}"  # the false-positive rate lives in the fourth decimal
        rows.append({"metric": m, "test split": f.format(test[m]), "simulated": f.format(sim[m]),
                     "difference": ("{:+.5f}" if m == "fpr" else "{:+.3f}").format(d),
                     "95% CI of difference": "± " + f.format(hw), "tolerance": tol, "consistent": ok})
    md = ["## Validation: the simulator against the model's own test split", "",
          "The replica scenario (`[validation]` in the config) runs the static threshold on traffic built the way the "
          "training data was built: the `classic` fraud recipe only, no adaptation, no drift, no retraining. If the "
          "simulator presents transactions to the model the way the data pipeline does, the static threshold's recall, "
          "decline precision and false-positive rate should match the test split. 'Consistent' means the gap is inside "
          "the 95% interval of two independent proportions or inside the tolerance (0.05; 0.001 for the "
          "false-positive rate).", "",
          f"Test split: {n_fraud} frauds, {n_legit:,} legitimate rows. Simulated: {frauds:,} frauds, {legit:,} "
          f"legitimate transactions over {sim['seeds']} seeds.", "", md_table(pd.DataFrame(rows), 3), ""]
    return "\n".join(md), out


# --------------------------------------------------------------------------- comparison
def comparison_tables(runs: pd.DataFrame, order: list[str]) -> dict:
    stats = analysis.summarize_metrics(runs, TABLE_METRICS)
    paired = analysis.paired_vs_best(runs)
    means = _seed_means(runs, ["variant", "policy"], list(analysis.OBJECTIVES) + ["cost_total"])
    pareto = analysis.pareto_table(means)
    wins = (runs.loc[runs.groupby(["variant", "seed"])["cost_total"].idxmin(), ["variant", "policy"]]
            .value_counts().rename("seeds_cheapest").reset_index())
    novel = []
    for (var, p), g in runs.groupby(["variant", "policy"]):
        s = _novel_stats(g)
        if s:
            novel.append({"variant": var, "policy": p, **s})
    ops_cols = ["mean_wait_hours", "max_backlog", "cost_per_prevented_fraud", "audit_labels", "labels_total",
                "recall_first_week", "recall_last_week", "mean_retrain_recall_gain", "alarm_days", "false_alarm_rate",
                "legit_held", "customers_with_friction", "fraud_loss_amount"]
    ops = runs.groupby(["variant", "policy"])[[c for c in ops_cols if c in runs]].mean().reset_index()
    return {"stats": stats, "paired": paired, "means": means, "pareto": pareto, "wins": wins,
            "novel": pd.DataFrame(novel), "ops": ops, "order": order}


def comparison_section(runs: pd.DataFrame, run_dir: Path, figdir: Path, scen_order: list[str]) -> tuple[str, dict]:
    order = _policy_order(runs)
    T = comparison_tables(runs, order)
    stats, paired = T["stats"], T["paired"]
    n_seeds = int(runs["seed"].nunique())
    days = int(runs["days"].max())
    md = ["## Policy comparison across the scenario library", "",
          f"Every policy ran on every scenario with {n_seeds} seeds ({days} simulated days each). Costs are totals "
          "over the horizon in units of one false decline (see the cost model in `metrics.py`). ± is the 95% t "
          "interval over seeds. 'Δ vs best' is the paired difference from the cheapest policy (same customers, same "
          "fraud draws); 'tied' means its 95% interval reaches zero.", ""]
    head = []
    for var in scen_order:
        pv = paired[paired["variant"] == var].sort_values("mean")
        if pv.empty:
            continue
        best = pv.iloc[0]
        second = pv.iloc[1] if len(pv) > 1 else None
        static = pv[pv["policy"] == "static_threshold"]
        head.append({"scenario": var, "cheapest": best["policy"], "cost": best["mean"],
                     "recommended": recommended(pv.set_index("policy")["mean"]),
                     "runner-up": second["policy"] if second is not None else "-",
                     "runner-up Δ": _pm(second["diff"], second["diff_ci"]) if second is not None else "-",
                     "tied with cheapest": ", ".join(SHORT[p] for p in pv.loc[pv["tied"], "policy"]),
                     "static threshold / cheapest":
                         float(static["mean"].iloc[0] / best["mean"]) if len(static) else None})
    md += ["### Headline", "", md_table(pd.DataFrame(head), 2), ""]
    # day-block bootstrap of the cheapest vs the runner-up (second opinion on the paired t interval)
    boot_rows = []
    for var in scen_order:
        pv = paired[paired["variant"] == var].sort_values("mean")
        if len(pv) < 2:
            continue
        daily = load_daily(run_dir, "comparison", var)
        b = analysis.block_bootstrap_diff(daily, pv.iloc[1]["policy"], pv.iloc[0]["policy"])
        boot_rows.append({"scenario": var, "runner-up - cheapest": b["diff"], "2.5%": b["lo"], "97.5%": b["hi"],
                          "separated": bool(b["lo"] > 0)})
    md += ["Day-block bootstrap (resampling (seed, week) blocks of daily cost, paired) of runner-up minus cheapest:",
           "", md_table(pd.DataFrame(boot_rows), 1), ""]
    # the same comparison in money: the currency value of approved frauds, kept out of the total (see metrics.py)
    money_rows, money = [], pd.DataFrame()
    if "fraud_loss_amount" in runs:
        money = (runs.groupby(["variant", "policy"])["fraud_loss_amount"].mean().unstack("variant")
                 .reindex(index=order, columns=[v for v in scen_order if v in set(runs["variant"])]))
        cheapest = {h["scenario"]: h["cheapest"] for h in head}
        for var in money.columns:
            col = money[var].dropna()
            if col.empty or var not in cheapest:
                continue
            b = cheapest[var]
            money_rows.append({"scenario": var, "least money lost": col.idxmin(), "amount": col.min(),
                               "cheapest by total cost": b, "its money lost": col[b], "ratio": col[b] / col.min()})
        md += ["Money lost to fraud: the PaySim amounts of approved frauds, mean per run. It is not part of the total "
               "cost, so that one large ticket cannot decide a comparison; this table is the check. The two rankings "
               "can disagree, because the total counts missed frauds and not their size.", "",
               md_table(pd.DataFrame(money_rows), 2), "",
               "<details><summary>Money lost by policy and scenario (millions)</summary>", "",
               md_table((money / 1e6).reset_index().rename(columns={"policy": "policy"}), 2), "", "</details>", ""]
    amt_rows = []
    if "cost_total_amt" in runs:
        pa = analysis.paired_vs_best(runs, "cost_total_amt")
        cheapest = {h["scenario"]: h["cheapest"] for h in head}
        for var in scen_order:
            g = pa[pa["variant"] == var].sort_values("mean")
            if g.empty:
                continue
            best = g.iloc[0]
            near = g[g["mean"] <= best["mean"] * (1 + TIE_PRACTICAL)]["policy"]
            cnt = g.set_index("policy").loc[cheapest[var]]
            static = g[g["policy"] == "static_threshold"]["mean"]
            amt_rows.append({"scenario": var, "cheapest (amount-weighted)": best["policy"], "cost": best["mean"],
                             "tied (paired CI)": ", ".join(SHORT[q] for q in g.loc[g["tied"], "policy"]),
                             "within 5%": ", ".join(SHORT[q] for q in near),
                             "count-based cheapest": cheapest[var], "its rank": int(cnt["rank"]),
                             "its cost / cheapest": float(cnt["mean"] / best["mean"]),
                             "static / cheapest": float(static.iloc[0] / best["mean"]) if len(static) else None})
        md += ["The same comparison with each missed fraud priced by its size (c_fn x its amount / the run's mean "
               "attempted fraud amount, so the average fraud keeps its price; `report.with_amount_weighted`):", "",
               md_table(pd.DataFrame(amt_rows), 2), ""]
    fig = heatmap_relative_cost(T["means"], paired, scen_order, order, figdir / "comparison_heatmap.png")
    md += [f"![cost relative to the cheapest policy]({fig})", ""]
    # per-scenario tables
    for var in scen_order:
        pv_var = paired[paired["variant"] == var][["policy", "diff", "diff_ci", "tied"]]
        st = stats[stats["variant"] == var].merge(pv_var,
                                                  on="policy").merge(T["wins"][T["wins"]["variant"] == var][
                                                      ["policy", "seeds_cheapest"]], on="policy", how="left")
        if st.empty:
            continue
        st = st.sort_values("cost_total")
        days_ = days
        tab = pd.DataFrame({
            "policy": st["policy"], "total cost": [_pm(m, h) for m, h in zip(st["cost_total"], st["cost_total_ci"],
                                                                              strict=True)],
            "Δ vs best": [_pm(m, h) for m, h in zip(st["diff"], st["diff_ci"], strict=True)], "tied": st["tied"],
            "seeds cheapest": st["seeds_cheapest"].fillna(0).astype(int),
            "fraud": st["cost_fraud"], "friction": st["cost_friction"], "operating": st["cost_operating"],
            "recall": st["recall"], "declines /1k legit": st["declines_per_1k_legit"],
            "reviews /day": st["reviews"] / days_, "utilisation": st["utilisation"],
            "overflow /day": st["overflow_approved"] / days_, "churned": st["churned_customers"]})
        md += [f"### Scenario `{var}`", "", md_table(tab, 2), ""]
        ops = T["ops"][T["ops"]["variant"] == var].set_index("policy").reindex(st["policy"]).reset_index()
        nov = T["novel"][T["novel"]["variant"] == var] if len(T["novel"]) else pd.DataFrame()
        o = pd.DataFrame({"policy": ops["policy"], "mean wait h": ops["mean_wait_hours"],
                          "max backlog": ops["max_backlog"], "cost / prevented fraud": ops["cost_per_prevented_fraud"],
                          "labels": ops["labels_total"], "recall wk 1": ops["recall_first_week"],
                          "recall last wk": ops["recall_last_week"],
                          "retrain recall gain": ops["mean_retrain_recall_gain"]})
        if len(nov):
            o = o.merge(nov[["policy", "novel_caught_share", "ttd_first_catch_median", "ttd_reliable_median",
                             "reliable_reached"]].rename(columns={
                                 "novel_caught_share": "novel caught", "ttd_first_catch_median": "days to 1st catch",
                                 "ttd_reliable_median": "days to ≥50% caught",
                                 "reliable_reached": "seeds reaching it"}),
                        on="policy", how="left")
        md += ["Operations:", "", md_table(o, 2), ""]
    traj = trajectories(run_dir, scen_order, T, figdir)
    md += traj
    out = {"headline": head, "bootstrap": boot_rows,
           "stats": stats.to_dict("records"), "paired": paired.to_dict("records"),
           "wins": T["wins"].to_dict("records"), "novel": T["novel"].to_dict("records"),
           "ops": T["ops"].to_dict("records"), "money": money_rows, "amount_weighted": amt_rows}
    pmd, pout = pareto_section(T["means"], T["pareto"], scen_order, figdir)
    md += pmd
    out.update(pout)
    for name, df in (("comparison_stats", stats), ("comparison_paired", paired), ("comparison_pareto", T["pareto"]),
                     ("comparison_ops", T["ops"]), ("comparison_novel", T["novel"])):
        df.to_csv(run_dir / f"{name}.csv", index=False)
    return "\n".join(md), out


def heatmap_relative_cost(means, paired, scen_order, order, path: Path) -> str:
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap

    piv = means.pivot_table(index="policy", columns="variant", values="cost_total").reindex(index=order,
                                                                                            columns=scen_order)
    rel = piv / piv.min(axis=0)
    tied = paired.pivot_table(index="policy", columns="variant", values="tied", aggfunc="first").reindex(
        index=order, columns=scen_order)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    shown = np.log2(rel.clip(upper=8).to_numpy(float))
    fig, ax = plt.subplots(figsize=(1.0 * len(scen_order) + 2.5, 0.42 * len(order) + 1.2))
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    ax.grid(False)
    for i in range(len(order)):
        for j in range(len(scen_order)):
            v = rel.iloc[i, j]
            if np.isnan(v):
                continue
            label = f"{v:.2f}" + (" *" if bool(tied.iloc[i, j]) else "")
            ax.text(j, i, label, ha="center", va="center", fontsize=7.5,
                    color="white" if shown[i, j] > 1.6 else TEXT)
    ax.set_xticks(range(len(scen_order)), scen_order, rotation=30, ha="right")
    ax.set_yticks(range(len(order)), [SHORT[p] for p in order])
    ax.set_title("Total cost relative to the cheapest policy in each scenario (* = tied with it)", fontsize=9,
                 color=TEXT, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return f"figures/{path.name}"


def trajectories(run_dir: Path, scen_order, T, figdir: Path) -> list[str]:
    """Weekly recall and weekly cost per policy, pooled over seeds, for every scenario (small multiples)."""
    plt = _plt()
    daily = load_daily(run_dir, "comparison")
    if daily.empty:
        return []
    daily["week"] = daily["day"] // 7
    wk = daily.groupby(["variant", "policy", "week"])[["fraud_caught", "frauds", "cost_total"]].sum().reset_index()
    n_seeds = daily.groupby("variant")["seed"].nunique()
    wk["recall"] = wk["fraud_caught"] / wk["frauds"].where(wk["frauds"] > 0)
    wk["cost"] = wk["cost_total"] / wk["variant"].map(n_seeds)
    # five policies: the static threshold plus the four cheapest overall (mean rank across scenarios)
    rank = T["paired"].groupby("policy")["rank"].mean().sort_values()
    shown = ["static_threshold"] + [p for p in rank.index if p != "static_threshold"][:4]
    shown = [p for p in POLICIES if p in shown]
    out = []
    for metric, ylabel, fname in (("recall", "share of fraud attempts stopped", "trajectory_recall.png"),
                                  ("cost", "cost per week (mean over seeds)", "trajectory_cost.png")):
        n = len(scen_order)
        cols = min(3, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.5 * rows), sharex=True, squeeze=False)
        for k, var in enumerate(scen_order):
            ax = axes[k // cols][k % cols]
            for p in shown:
                g = wk[(wk["variant"] == var) & (wk["policy"] == p)]
                ax.plot(g["week"] + 1, g[metric], _style(p), color=_color(p), lw=1.5, marker="o", ms=3.5,
                        label=SHORT[p])
            ax.set_title(var, fontsize=9, color=TEXT, loc="left")
            if k % cols == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            if metric == "recall":
                ax.set_ylim(0, 1)
        for k in range(n, rows * cols):
            axes[k // cols][k % cols].set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("week")
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(shown), bbox_to_anchor=(0.5, 1.03), fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / fname)
        plt.close(fig)
        out.append(f"figures/{fname}")
    return ["### Trajectories", "",
            "Weekly recall and weekly cost, pooled over seeds, for the static threshold and the four policies with the "
            "best mean rank across scenarios. Retraining happens at the end of the days set in the scenario; novel "
            "waves and legitimate drift start on the days listed in the scenario table.", "",
            f"![weekly recall]({out[0]})", "", f"![weekly cost]({out[1]})", ""]


def pareto_section(means, pareto, scen_order, figdir: Path) -> tuple[list[str], dict]:
    plt = _plt()
    md = ["## Pareto frontiers: operating cost, fraud loss, customer friction", "",
          "A policy is on the frontier of a scenario when no other policy is at least as cheap on all three of "
          "operating cost (reviews and audit labels), fraud cost (missed frauds) and friction cost (declines, holds, "
          "churn), and cheaper on one. Off-frontier policies are listed with the policies that dominate them.", ""]
    rows = []
    for var in scen_order:
        g = pareto[pareto["variant"] == var]
        if g.empty:
            continue
        rows.append({"scenario": var, "frontier": ", ".join(SHORT[p] for p in g.loc[g["pareto"], "policy"]),
                     "dominated": "; ".join(f"{SHORT[r.policy]} (by {_shorts(r.dominated_by)})"
                                            for r in g[~g["pareto"]].itertuples())})
    md += [md_table(pd.DataFrame(rows)), ""]
    n = len(scen_order)
    cols = min(3, n)
    nr = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(3.6 * cols, 3.0 * nr), squeeze=False)
    for k, var in enumerate(scen_order):
        ax = axes[k // cols][k % cols]
        g = pareto[pareto["variant"] == var]
        x = g["cost_fraud"].to_numpy()
        yv = (g["cost_operating"] + g["cost_friction"]).to_numpy()
        front = g["pareto"].to_numpy()
        ax.scatter(x[~front], yv[~front], s=22, color="#c9c9c9", edgecolor="white", linewidth=1, zorder=2)
        ax.scatter(x[front], yv[front], s=30, color=SERIES[0], edgecolor="white", linewidth=1, zorder=3)
        ax.set_yscale("log")  # one policy can cost ten times the rest; a log axis keeps the cheap cluster legible
        ax.margins(x=0.08, y=0.15)
        _place_labels(ax, x, yv, [SHORT[p] for p in g["policy"]], [TEXT if f else TEXT2 for f in front])
        ax.set_title(var, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("fraud cost", fontsize=8)
        if k % cols == 0:
            ax.set_ylabel("operating + friction cost (log)", fontsize=8)
    for k in range(n, nr * cols):
        axes[k // cols][k % cols].set_visible(False)
    fig.suptitle("Frontier policies (blue) per scenario; grey points are dominated on the three objectives",
                 fontsize=9, x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(figdir / "pareto.png")
    plt.close(fig)
    md += ["![Pareto frontiers](figures/pareto.png)", "",
           "The plot folds operating and friction cost onto one axis for readability; frontier membership is computed "
           "on all three objectives, so a blue point can sit above a grey one.", ""]
    # weight map: which frontier policy is cheapest as the weights on the three objectives move
    wrows, wmaps = [], {}
    for var in scen_order:
        g = means[means["variant"] == var]
        if g.empty:
            continue
        wm = analysis.weight_map(g)
        wmaps[var] = wm
        share = wm["winner"].value_counts(normalize=True)
        wrows.append({"scenario": var, **{SHORT[p]: share.get(p, 0.0) for p in _policy_order(means)}})
    wtab = pd.DataFrame(wrows)
    keep = ["scenario"] + [c for c in wtab.columns[1:] if wtab[c].max() > 0]
    md += ["### Weight map", "",
           "Share of weightings (a 5% grid over w_operating + w_fraud + w_friction = 1; equal weights reproduce total "
           "cost) under which each policy is the cheapest. A policy that wins only a sliver of the simplex is the "
           "right choice only for a team with unusual priorities.", "", md_table(wtab[keep], 2), ""]
    if wmaps:
        var0 = "baseline" if "baseline" in wmaps else (scen_order[0] if scen_order[0] in wmaps else next(iter(wmaps)))
        md += [f"![weight map]({ternary(wmaps[var0], var0, figdir / 'weight_map.png')})", ""]
    return md, {"pareto": pareto.to_dict("records"), "weight_shares": wrows}


def ternary(wm: pd.DataFrame, var: str, path: Path) -> str:
    plt = _plt()
    a, b, c = (wm[f"w_{o}"].to_numpy() for o in analysis.OBJECTIVES)
    x = b + c / 2
    y = c * np.sqrt(3) / 2
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    winners = [p for p in POLICIES if p in set(wm["winner"])]
    for p in winners:
        m = wm["winner"].to_numpy() == p
        ax.scatter(x[m], y[m], s=26, color=_color(p), edgecolor="white", linewidth=0.8, label=SHORT[p], zorder=3)
    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=TEXT2, lw=0.8)
    ax.text(-0.02, -0.05, "all weight on\noperating cost", ha="center", va="top", fontsize=7, color=TEXT2)
    ax.text(1.02, -0.05, "all weight on\nfraud loss", ha="center", va="top", fontsize=7, color=TEXT2)
    ax.text(0.5, np.sqrt(3) / 2 + 0.03, "all weight on friction", ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.scatter([1 / 2], [np.sqrt(3) / 6], marker="x", s=40, color=TEXT, zorder=4)
    ax.annotate("equal weights", (0.5, np.sqrt(3) / 6), xytext=(6, -10), textcoords="offset points", fontsize=7)
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0.72, 1.0))
    ax.set_title(f"Cheapest policy by weighting, scenario {var}", fontsize=9, color=TEXT, loc="left")
    fig.savefig(path)
    plt.close(fig)
    return f"figures/{path.name}"


# --------------------------------------------------------------------------- sensitivity
def sensitivity_section(runs: pd.DataFrame, exp: dict, run_dir: Path, figdir: Path) -> tuple[str, dict]:
    sens = exp["sensitivity"]
    centre_cfg = to_dict(make_config(exp["base"], exp["scenarios"][sens["center"]]))
    centre = runs[runs["variant"] == "center"]
    order = _policy_order(runs)
    rows, curves, wide = [], [], []
    centre_regime = labels_mod.resolve(make_config(exp["base"], exp["scenarios"][sens["center"]]).labels)
    for factor, levels in sens["factors"].items():
        c_val = get_dotted(centre_cfg, factor)
        c_show, c_sort = _level_str(c_val), c_val
        if c_val is None and factor.startswith("labels."):  # a field the regime preset fills
            c_sort = getattr(centre_regime, factor.split(".", 1)[1])
            c_show = f"{_level_str(c_sort)} (preset)"
        lv = [c_val] + [x for x in levels if x != c_val]
        lv = sorted(lv, key=lambda x: _sort_key(c_sort if x == c_val else x))
        for level in lv:
            if level == c_val:
                g = centre
            else:
                g = runs[runs["variant"] == f"{factor}={_level_str(level)}"]
            if g.empty:
                continue
            pv = analysis.paired_vs_best(g.assign(variant="x"))
            pv = pv.sort_values("mean")
            best = pv.iloc[0]
            near = pv[pv["mean"] <= best["mean"] * (1 + TIE_PRACTICAL)]["policy"]
            static = pv[pv["policy"] == "static_threshold"]["mean"]
            amt = (analysis.paired_vs_best(g.assign(variant="x"), "cost_total_amt").sort_values("mean")
                   if "cost_total_amt" in g else pd.DataFrame())
            rows.append({"factor": factor, "level": c_show if level == c_val else _level_str(level),
                         "centre": level == c_val, "cheapest": best["policy"], "cost": best["mean"],
                         "recommended": recommended(pv.set_index("policy")["mean"]),
                         "tied (paired CI)": ", ".join(SHORT[p] for p in pv.loc[pv["tied"], "policy"]),
                         "within 5%": ", ".join(SHORT[p] for p in near),
                         "static / cheapest": float(static.iloc[0] / best["mean"]) if len(static) else None,
                         "cheapest (amount-weighted)": amt.iloc[0]["policy"] if len(amt) else None})
            # a policy "tied" by the t interval although it costs at least twice the cheapest: too few seeds for
            # a policy whose cost swings that much from seed to seed
            per_seed = g.pivot_table(index="seed", columns="policy", values="cost_total")
            for q in pv.loc[pv["tied"] & (pv["mean"] >= 2 * best["mean"]), "policy"]:
                wide.append({"level": f"{factor}={c_show if level == c_val else _level_str(level)}", "policy": q,
                             "lo": per_seed[q].min(), "hi": per_seed[q].max(),
                             "every_seed": bool((per_seed[q] > per_seed[best["policy"]]).all())})
            for _, r in pv.iterrows():
                curves.append({"factor": factor, "level": c_show if level == c_val else _level_str(level),
                               "policy": r["policy"], "cost": r["mean"], "rel": r["mean"] / best["mean"]})
    tab = pd.DataFrame(rows)
    cur = pd.DataFrame(curves)
    tab.to_csv(run_dir / "sensitivity.csv", index=False)
    cur.to_csv(run_dir / "sensitivity_curves.csv", index=False)
    n_seeds = int(runs["seed"].nunique())
    md = ["## Sensitivity: one factor at a time", "",
          f"Each factor moves alone around the `{sens['center']}` scenario ({n_seeds} seeds per level; the centre "
          "level is the same run for every factor). 'Tied' uses the paired 95% interval over seeds; 'within 5%' is "
          "the practical tie. A factor matters for the decision when the recommended policy changes along it.", ""]
    changes = []
    for factor, g in tab.groupby("factor", sort=False):
        winners = g["recommended"].tolist()
        if len(set(winners)) > 1:
            changes.append(f"- `{factor}`: " + " → ".join(f"{lv}: {SHORT[w]}" for lv, w in
                                                         zip(g["level"], winners, strict=True)))
    md += ["'Recommended' is the simplest policy within 5% of the cheapest (simplest first: "
           + ", ".join(SHORT[q] for q in SIMPLICITY) + "); the cheapest alone flips between policies that cost the "
           "same.", ""]
    md += (["Factors along which the recommended policy changes:", ""] + changes + [""] if changes else
           ["The recommended policy is the same at every level of every factor.", ""])
    md += [md_table(tab, 2), ""]
    if wide:
        W = pd.DataFrame(wide)
        md += ["At some levels the paired interval also reaches zero for a policy that costs at least twice the "
               "cheapest: " + "; ".join(f"{SHORT[q]} at {', '.join(f'`{lv}`' for lv in w['level'])} (cost "
                                         f"{w['lo'].min():,.0f} to {w['hi'].max():,.0f} across seeds)"
                                         for q, w in W.groupby("policy")) + ". "
               + ("It costs more than the cheapest policy in every seed at each of these levels; "
                  if W["every_seed"].all() else "")
               + f"with {n_seeds} seeds a t interval cannot separate a policy whose cost swings that much. "
               "The 'within 5%' column does not have this problem.", ""]
    centres = dict(zip(tab.loc[tab["centre"], "factor"], tab.loc[tab["centre"], "level"], strict=True))
    md += ["The figure shows the four policies that are cheapest on average plus the static threshold, as cost "
           "relative to the cheapest policy at each level; the shaded column is the centre level, and a value above "
           "the top of the scale is drawn at the top with its number.", ""]
    md += [f"![sensitivity]({sensitivity_figure(cur, order, figdir / 'sensitivity.png', centres)})", ""]
    return "\n".join(md), {"table": rows, "curves": curves, "changes": changes, "wide_ties": wide}


def _level_str(v) -> str:
    return json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else str(v)


def _sort_key(v):
    return (0, float(v), "") if isinstance(v, int | float) and not isinstance(v, bool) else (1, 0.0, _level_str(v))


def sensitivity_figure(cur: pd.DataFrame, order, path: Path, centres: dict | None = None) -> str:
    plt = _plt()
    factors = list(dict.fromkeys(cur["factor"]))
    rank = cur.groupby("policy")["rel"].mean().sort_values()
    shown = ["static_threshold"] + [p for p in rank.index if p != "static_threshold"][:4]
    shown = [p for p in order if p in shown]
    cols = 3
    nr = int(np.ceil(len(factors) / cols))
    top = float(min(2.0, cur[cur["policy"].isin(shown)]["rel"].max()) * 1.05)  # one scale for every panel
    fig, axes = plt.subplots(nr, cols, figsize=(3.6 * cols, 2.6 * nr), squeeze=False)
    for k, f in enumerate(factors):
        ax = axes[k // cols][k % cols]
        g = cur[cur["factor"] == f]
        levels = list(dict.fromkeys(g["level"]))
        if centres and centres.get(f) in levels:
            c = levels.index(centres[f])
            ax.axvspan(c - 0.12, c + 0.12, color="#e8e8e8", zorder=0, lw=0)
        for p in shown:
            gp = g[g["policy"] == p].set_index("level").reindex(levels)
            ax.plot(range(len(levels)), gp["rel"].clip(upper=top), _style(p), color=_color(p), lw=1.5, marker="o",
                    ms=3.5, label=SHORT[p])
            for i, v in enumerate(gp["rel"]):
                if v > top:  # clipped: say how far off the scale it is
                    ax.annotate(f"{v:.2f}", (i, top), xytext=(4, -9), textcoords="offset points", fontsize=7,
                                color=TEXT)
        ax.set_xticks(range(len(levels)), [lv if len(lv) < 12 else lv[:11] + "…" for lv in levels], fontsize=7)
        ax.set_title(f, fontsize=8.5, color=TEXT, loc="left")
        ax.set_ylim(0.97, top)
        if k % cols == 0:
            ax.set_ylabel("cost / cheapest", fontsize=8)
    for k in range(len(factors), nr * cols):
        axes[k // cols][k % cols].set_visible(False)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(shown), bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return f"figures/{path.name}"


# --------------------------------------------------------------------------- factorial / decision map
def factorial_section(runs: pd.DataFrame, exp: dict, run_dir: Path, figdir: Path,
                      metric: str = "cost_total") -> tuple[str, dict]:
    fac = exp["factorial"]
    names = list(fac["factors"])
    amount = metric == "cost_total_amt"
    suffix = "_amount" if amount else ""
    cells = []
    for _, g in runs.groupby("variant"):
        means = g.groupby("policy")[metric].mean().sort_values()
        best = means.index[0]
        pv = analysis.paired_vs_best(g, metric)
        frontier = analysis.pareto_table(_seed_means(g, ["variant", "policy"], list(analysis.OBJECTIVES)))
        factors = g["factors"].iloc[0]
        cells.append({**{n: factors[n] for n in names}, "cheapest": best, "cost": float(means.iloc[0]),
                      "recommended": recommended(means),
                      "runner_up": means.index[1] if len(means) > 1 else None,
                      "margin": float(means.iloc[1] / means.iloc[0] - 1) if len(means) > 1 else None,
                      "within_5pct": [p for p in means.index if means[p] <= means.iloc[0] * (1 + TIE_PRACTICAL)],
                      "tied": pv.loc[pv["tied"], "policy"].tolist(),
                      "frontier": frontier.loc[frontier["pareto"], "policy"].tolist(),
                      "static_ratio": float(means.get("static_threshold", np.nan) / means.iloc[0])})
    C = pd.DataFrame(cells)
    numeric = [n for n in names if pd.api.types.is_numeric_dtype(C[n])]
    rules = analysis.decision_rules(C.rename(columns={"recommended": "best"}), numeric, max_depth=3) if numeric else ""
    C.assign(within_5pct=C["within_5pct"].map(", ".join), tied=C["tied"].map(", ".join),
             frontier=C["frontier"].map(", ".join)).to_csv(run_dir / f"decision_map{suffix}.csv", index=False)
    win_share = C["recommended"].value_counts(normalize=True)
    cheapest_share = C["cheapest"].value_counts(normalize=True)
    n_seeds = int(runs["seed"].nunique())
    md = (["## Decision map", "",
           f"A full factorial over {', '.join(f'`{n}`' for n in names)} around the `{fac['center']}` scenario, "
           f"{len(C)} cells × {n_seeds} seeds. Each cell names the recommended policy: the simplest one whose mean "
           "total cost is within 5% of the cheapest (simplest first: " + ", ".join(SHORT[q] for q in SIMPLICITY)
           + "). With one seed per cell the paired interval is too wide to separate close policies, so the practical "
           "tie is the honest reading, and the cheapest alone would flip between policies that cost the same.", ""]
          if not amount else
          ["### Decision map with amount-weighted fraud cost", "",
           "The same cells, with each missed fraud priced by its size (see the comparison section). Where this map "
           "and the one above disagree, the choice depends on whether losses scale with the amount stolen.", ""])
    md += ["Share of cells where each policy is recommended: "
           + ", ".join(f"{SHORT[p]} {s:.0%}" for p, s in win_share.items()) + "; where it is the cheapest: "
           + ", ".join(f"{SHORT[p]} {s:.0%}" for p, s in cheapest_share.items()) + ".", ""]
    md += [f"![decision map]({decision_map_figure(C, names, figdir / f'decision_map{suffix}.png', amount)})", ""]
    if rules:
        md += ["A depth-3 decision tree fitted to the cells (a summary of the map, not a model of the world):", "",
               "```", rules.strip(), "```", ""]
    show = C.copy()
    show["within 5%"] = show["within_5pct"].map(lambda xs: ", ".join(SHORT[p] for p in xs))
    show["frontier"] = show["frontier"].map(lambda xs: ", ".join(SHORT[p] for p in xs))
    show = show[names + ["recommended", "cheapest", "cost", "margin", "within 5%", "static_ratio"]].rename(
        columns={n: n.split(".")[-1] for n in names}
        | {"margin": "runner-up margin", "static_ratio": "static / cheapest"})
    md += ["<details><summary>Every cell</summary>", "", md_table(show, 2), "", "</details>", ""]
    return "\n".join(md), {"cells": C.to_dict("records"), "rules": rules, "win_share": win_share.to_dict(),
                           "cheapest_share": cheapest_share.to_dict()}


def decision_map_figure(C: pd.DataFrame, names: list[str], path: Path, amount: bool = False) -> str:
    """Heatmap grid: the first two factors are the axes of each panel; the others index the panels."""
    plt = _plt()
    f1, f2 = names[0], names[1]
    rest = names[2:]
    panel_keys = [()] if not rest else sorted(dict.fromkeys(tuple(r[n] for n in rest) for _, r in C.iterrows()),
                                                key=lambda k: tuple(_sort_key(v) for v in k))
    v1 = sorted(C[f1].unique(), key=_sort_key)
    v2 = sorted(C[f2].unique(), key=_sort_key)
    if len(rest) == 2:  # rows: levels of the third factor, columns: levels of the fourth
        cols = C[rest[1]].nunique()
    else:
        cols = min(len(panel_keys), 3 if len(panel_keys) % 3 == 0 or len(panel_keys) > 4 else 2) if rest else 1
    nr = int(np.ceil(len(panel_keys) / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(0.95 * len(v2) * cols + 1.2, 0.62 * len(v1) * nr + 1.0),
                             squeeze=False)
    winners = [p for p in POLICIES if p in set(C["recommended"])]
    for k, key in enumerate(panel_keys):
        ax = axes[k // cols][k % cols]
        sub = C if not rest else C[np.all([C[n] == v for n, v in zip(rest, key, strict=True)], axis=0)]
        ax.set_xlim(-0.5, len(v2) - 0.5)
        ax.set_ylim(len(v1) - 0.5, -0.5)
        ax.grid(False)
        for _, r in sub.iterrows():
            i, j = v1.index(r[f1]), v2.index(r[f2])
            col = _color(r["recommended"])
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor=col, lw=0,
                                       hatch=_hatch(r["recommended"]), edgecolor="white"))
            extra = len(r["within_5pct"]) - 1
            ax.text(j, i, SHORT[r["recommended"]] + (f"\n+{extra}" if extra else ""), ha="center", va="center",
                    fontsize=6.5, color=_ink(col),
                    bbox={"facecolor": col, "edgecolor": "none", "pad": 0.5} if _hatch(r["recommended"]) else None)
        ax.set_xticks(range(len(v2)), [_level_str(v) for v in v2], fontsize=7)
        ax.set_yticks(range(len(v1)), [_level_str(v) for v in v1], fontsize=7)
        ax.set_xlabel(f2.split(".")[-1], fontsize=8)
        ax.set_ylabel(f1.split(".")[-1], fontsize=8)
        if rest:
            ax.set_title(", ".join(f"{n.split('.')[-1]}={_level_str(v)}" for n, v in zip(rest, key, strict=True)),
                         fontsize=8, color=TEXT, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    for k in range(len(panel_keys), nr * cols):
        axes[k // cols][k % cols].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=_color(p), hatch=_hatch(p), edgecolor="white", lw=0)
               for p in winners]
    fig.legend(handles, [SHORT[p] for p in winners], loc="upper center", ncol=len(winners),
               bbox_to_anchor=(0.5, 1.04), fontsize=8)
    fig.suptitle("Recommended policy per cell: the simplest within 5% of the cheapest ('+n' = n others within 5%)"
                 + ("\nMissed fraud priced by its size (amount-weighted)" if amount else ""),
                 fontsize=9, y=1.08, x=0.01,
                 ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return f"figures/{path.name}"


# --------------------------------------------------------------------------- scenario table and entry point
def scenario_table(exp: dict, names: list[str]) -> str:
    """What each scenario changes relative to `[base]`, as dotted overrides."""
    def flat(d, prefix=""):
        out = []
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict) and k != "strategies":
                out += flat(v, key + ".")
            else:
                out.append(f"`{key} = {_level_str(v)}`")
        return out

    rows = [{"scenario": n, "overrides on [base]": "; ".join(flat(exp["scenarios"].get(n, {}))) or "(none)"}
            for n in names]
    base = "; ".join(flat(exp["base"])) or "(defaults)"
    return f"Base settings for every scenario: {base}.\n\n" + md_table(pd.DataFrame(rows)) + "\n"



def _place_labels(ax, x, y, labels, colors, fontsize=6.5):
    """Direct labels that do not sit on each other: each label starts just right of its point and moves up, in
    steps of one line, until it clears every label already placed (points taken from the bottom up). A label that
    had to move gets a thin leader line to its point."""
    ax.figure.canvas.draw()  # fixes the limits, so data -> axes-fraction coordinates are final
    to_axes = ax.transData + ax.transAxes.inverted()
    pts = to_axes.transform(np.column_stack([x, y]))
    w_char, h = 0.0155 * fontsize / 6.5, 0.075 * fontsize / 6.5
    placed = []
    for i in np.argsort(pts[:, 1]):
        px, py = pts[i]
        w = w_char * len(labels[i])
        lx, ly = px + 0.015, py + 0.01
        if lx + w > 1.0:
            lx = px - 0.015 - w
        while any(abs(ly - qy) < h and lx < qx + qw and qx < lx + w for qx, qy, qw in placed):
            ly += h
        placed.append((lx, ly, w))
        moved = ly - (py + 0.01) > h / 2
        ax.annotate(labels[i], (x[i], y[i]), xytext=(lx, ly), textcoords="axes fraction", fontsize=fontsize,
                    color=colors[i], va="bottom",
                    arrowprops={"arrowstyle": "-", "color": "#b0b0b0", "lw": 0.5} if moved else None)


def with_amount_weighted(runs: pd.DataFrame) -> pd.DataFrame:
    """Add `cost_fraud_amt` and `cost_total_amt`: the same total, with each missed fraud priced by its size instead
    of a flat c_fn. A missed fraud costs c_fn x (its amount / the run's mean attempted fraud amount), so the average
    fraud keeps its price and only the weighting by size changes. c_fn is the run's own (cost_fraud / missed)."""
    r = runs.copy()
    if not {"fraud_loss_amount", "fraud_attempt_amount", "fraud_missed", "frauds"} <= set(r.columns):
        return r
    missed = r["fraud_missed"].astype(float)
    c_fn = np.where(missed > 0, r["cost_fraud"] / missed.clip(lower=1), 0.0)
    share_lost = np.where(r["fraud_attempt_amount"] > 0, r["fraud_loss_amount"] / r["fraud_attempt_amount"], 0.0)
    r["cost_fraud_amt"] = c_fn * r["frauds"] * share_lost
    r["cost_total_amt"] = r["cost_total"] - r["cost_fraud"] + r["cost_fraud_amt"]
    return r


def write_report(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    figdir = run_dir / "figures"
    figdir.mkdir(exist_ok=True)
    meta = _load_meta(run_dir)
    exp = meta["exp"]
    runs = with_amount_weighted(load_runs(run_dir))
    u = meta["units"]
    name = exp["run"].get("name", run_dir.name)
    md = [f"# Operations simulation: run `{name}`", "",
          "Generated by `python -m fraud_detection.opsim.cli report` from `results.sqlite`. Every number below is a "
          "simulated outcome under the assumptions in `docs/operations_simulation.md`; none is an empirical "
          "measurement of a real fraud operation.", "",
          f"- config: `{meta['config_path']}`; code hash(es): {', '.join(sorted(set(u['code_hash'])))}",
          f"- units stored: {len(u)} ({', '.join(f'{k} {v}' for k, v in u['experiment'].value_counts().items())}); "
          f"compute {u['seconds'].sum() / 3600:.2f} worker-hours", ""]
    summary: dict = {"run": name, "config_path": meta["config_path"], "units": int(len(u)),
                     "worker_hours": float(u["seconds"].sum() / 3600), "code_hashes": sorted(set(u["code_hash"]))}
    if "comparison" in exp:
        scen = [s for s in exp["comparison"]["scenarios"]]
        md += ["## Scenarios", "", scenario_table(exp, scen), ""]
    val = runs[runs["experiment"] == "validation"]
    if len(val):
        s, o = validation_section(val, exp)
        md.append(s)
        summary["validation"] = o
    cmp_ = runs[runs["experiment"] == "comparison"]
    if len(cmp_):
        scen = [s for s in exp["comparison"]["scenarios"] if s in set(cmp_["variant"])]
        s, o = comparison_section(cmp_, run_dir, figdir, scen)
        md.append(s)
        summary["comparison"] = o
    sens = runs[runs["experiment"] == "sensitivity"]
    if len(sens):
        s, o = sensitivity_section(sens, exp, run_dir, figdir)
        md.append(s)
        summary["sensitivity"] = o
    fac = runs[runs["experiment"] == "factorial"]
    if len(fac):
        s, o = factorial_section(fac, exp, run_dir, figdir)
        md.append(s)
        summary["factorial"] = o
        if "cost_total_amt" in fac:
            s, o = factorial_section(fac, exp, run_dir, figdir, metric="cost_total_amt")
            md.append(s)
            summary["factorial_amount"] = o
    (run_dir / "report.md").write_text("\n".join(md))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    return run_dir / "report.md"


def _json_default(o):
    if isinstance(o, np.integer | np.floating | np.bool_):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and np.isnan(o):
        return None
    return str(o)
