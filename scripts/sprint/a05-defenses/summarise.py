"""Markdown tables for docs/defense_effectiveness_audit.md, built only from the result files ablation.py,
signals_given_score.py and pipeline_bootstrap.py wrote (so no number in the document is typed by hand).

    $PY scripts/sprint/a05-defenses/summarise.py > experiments/results/a05-defenses/tables.md
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "experiments" / "results" / "a05-defenses"
CACHE = RES / "cache"
B = "B: tuned threshold (D1)"


def verdict(row) -> str:
    """Strength of a pooled cost difference: convincing needs Holm p < 0.05, a CI excluding 0 and every seed agreeing
    in sign; suggestive needs only the seeds to agree; otherwise uncertain."""
    pts = row.seed_points if isinstance(row.seed_points, list) else ast.literal_eval(str(row.seed_points))
    signs = {np.sign(round(v, 9)) for v in pts}
    agree = len(signs) == 1 and 0 not in signs
    excl = row.ci_lo > 0 or row.ci_hi < 0
    p = row.p_holm if not np.isnan(row.p_holm) else row.p
    if row.delta == 0 and row.ci_lo == 0 and row.ci_hi == 0:
        return "identical decisions"
    if len(pts) < 2:
        return "one seed only: " + ("costs more" if row.delta > 0 else "saves") + (" (CI excludes 0)" if excl else "")
    if agree and excl and p < 0.05:
        return "convincing: " + ("costs more" if row.delta > 0 else "saves")
    if agree:
        return "suggestive: " + ("costs more" if row.delta > 0 else "saves")
    return "uncertain (seeds disagree)"


def md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency (not installed in the shared venv)."""
    idx_names = [n or "" for n in (df.index.names if df.index.nlevels > 1 else [df.index.name])]
    head = idx_names + [str(c) for c in df.columns]
    rows = []
    for k, r in df.iterrows():
        keys = list(k) if isinstance(k, tuple) else [k]
        rows.append([str(v) for v in keys] + [str(v) for v in r.tolist()])
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def fmt(x, d=1):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def outcome_table(out: pd.DataFrame, deltas: pd.DataFrame, cond: str, systems: list[str] | None = None) -> str:
    o = out[out.condition == cond]
    if o.empty:
        return f"_no results for {cond}_\n"
    g = o.groupby("system").agg(n_seeds=("seed", "nunique"), B1=("B1", "mean"), R1=("R1", "mean"), A1=("A1", "mean"),
                                B0=("B0", "mean"), R0=("R0", "mean"), cost=("cost", "mean"),
                                cost0=("cost_no_review_charge", "mean"))
    d = deltas[(deltas.condition == cond) & (deltas.scope == "pooled") & (deltas.metric == "cost")
               & (deltas.reference == B)].set_index("system")
    order = systems or [s for s in g.index]
    lines = ["| System | seeds | frauds blocked / reviewed / allowed | legit blocked / reviewed | cost (c_r 0.25) "
             "| cost (c_r 0) | delta cost vs B [95% CI] | Holm p | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for s in order:
        if s not in g.index:
            continue
        r = g.loc[s]
        if s in d.index:
            x = d.loc[s]
            x = x.iloc[0] if isinstance(x, pd.DataFrame) else x
            dd = f"{x.delta:+.1f} [{x.ci_lo:+.1f}, {x.ci_hi:+.1f}]"
            ph = fmt(x.p_holm, 3)
            v = verdict(x)
        else:
            dd, ph, v = ("reference", "", "") if s == B else ("", "", "")
        lines.append(f"| {s} | {int(r.n_seeds)} | {r.B1:.1f} / {r.R1:.1f} / {r.A1:.1f} | {r.B0:.1f} / {r.R0:.1f} | "
                     f"{r.cost:.1f} | {r.cost0:.1f} | {dd} | {ph} | {v} |")
    return "\n".join(lines) + "\n"


def comparison_table(deltas: pd.DataFrame, cond: str, family: str) -> str:
    d = deltas[(deltas.condition == cond) & (deltas.family == family) & (deltas.scope == "pooled")]
    if d.empty:
        return f"_no {family} comparisons for {cond}_\n"
    lines = ["| System | Reference | delta cost [95% CI] | per seed | delta missed | delta legit blocked | "
             "delta reviews | Holm p | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for (s, ref), g in d.groupby(["system", "reference"], sort=False):
        g = g.set_index("metric")
        c = g.loc["cost"]
        pts = c.seed_points if isinstance(c.seed_points, list) else ast.literal_eval(str(c.seed_points))
        lines.append(f"| {s} | {ref} | {c.delta:+.1f} [{c.ci_lo:+.1f}, {c.ci_hi:+.1f}] | "
                     f"{', '.join(f'{v:+.0f}' for v in pts)} | {g.loc['fraud_missed', 'delta']:+.2f} | "
                     f"{g.loc['legit_blocked', 'delta']:+.2f} | {g.loc['review_volume', 'delta']:+.0f} | "
                     f"{fmt(c.p_holm, 3)} | {verdict(c)} |")
    return "\n".join(lines) + "\n"


def sensitivity_table(sens: pd.DataFrame, cond: str, systems: list[str], ref: str = B) -> str:
    s = sens[(sens.condition == cond) & (sens.reference == ref) & (sens.system.isin(systems))]
    if s.empty:
        return "_no sensitivity rows_\n"
    grid = s[s.c_r != "break_even"].copy()
    grid["c_r"] = grid.c_r.astype(float)
    lines = ["| System (vs " + ref + ") | a | c_r = 0 | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 | break-even c_r [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|"]
    be = s[s.c_r == "break_even"].set_index("system")
    for sys_name in systems:
        for a in sorted(grid.a.unique()):
            g = grid[(grid.system == sys_name) & (grid.a == a)].set_index("c_r")
            if g.empty:
                continue
            cells = []
            for cr in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
                r = g.loc[cr]
                star = "*" if (r.ci_lo > 0 or r.ci_hi < 0) else ""
                cells.append(f"{r.delta_cost:+.0f}{star}")
            b = ""
            if a == 0.95 and sys_name in be.index:
                x = be.loc[sys_name]
                x = x.iloc[0] if isinstance(x, pd.DataFrame) else x
                b = f"{x.delta_cost:.3f} [{fmt(x.ci_lo, 3)}, {fmt(x.ci_hi, 3)}]"
            lines.append(f"| {sys_name} | {a} | " + " | ".join(cells) + f" | {b} |")
    return "\n".join(lines) + "\n\n`*`: 95% CI of the seed-averaged paired difference excludes 0.\n"


def loao_table(out: pd.DataFrame, deltas: pd.DataFrame) -> str:
    """Leave-one-attack-out: share of the 58 test frauds auto-blocked at each model's own validation threshold
    (two-way rule), per attack condition; the paired difference vs the undefended model in frauds blocked."""
    systems = [B, "B+D7: hardened model", "B+D7 without small attacks", "B+D7 without family attacks"]
    lines = ["| condition | undefended B | hardened on all 5 | without small_amounts | without combined family | "
             "delta frauds blocked vs B [95% CI]: all / no small / no family |", "|---|---|---|---|---|---|"]
    for cond in ("clean", "small_amounts", "combined", "partial_drain", "consistent_dest"):
        o = out[(out.condition == cond) & out.system.isin(systems)]
        if o.empty:
            continue
        cells = []
        for s in systems:
            g = o[o.system == s].sort_values("seed")
            n = (g.B1 + g.R1 + g.A1).iloc[0] if len(g) else 1
            cells.append(f"{(g.B1 / n).mean():.3f} (" + ", ".join(f"s{s_}: {v / n:.2f}" for s_, v in zip(g.seed, g.B1,
                                                                                                       strict=True))
                         + ")" if len(g) else "-")
        dd = []
        for s in systems[1:]:
            d = deltas[(deltas.condition == cond) & (deltas.system == s) & (deltas.reference == B)
                       & (deltas.scope == "pooled") & (deltas.metric == "frauds_blocked")]
            dd.append(f"{d.delta.iloc[0]:+.1f} [{d.ci_lo.iloc[0]:+.1f}, {d.ci_hi.iloc[0]:+.1f}]" if len(d) else "-")
        lines.append(f"| {cond} | " + " | ".join(cells) + " | " + " / ".join(dd) + " |")
    return "\n".join(lines) + "\n\nCells: mean recall of the auto-block rule (per seed in brackets).\n"


def analyst_break_even(out: pd.DataFrame, cond: str, systems: list[str], ref: str = B) -> str:
    """Analyst accuracy a* at which a system costs the same as the reference (cost is linear in a):
    cost(a) = K + (1 - a) V with K = C_FN A1 + C_FP B0 + c_r (R0 + R1) and V = C_FN R1 + C_FP R0."""
    o = out[out.condition == cond].set_index(["seed", "system"])
    lines = ["| System | c_r | analyst accuracy needed to beat B, per seed |", "|---|---|---|"]
    for s in systems:
        for cr in (0.0, 0.25):
            cells = []
            for seed in sorted(o.index.get_level_values(0).unique()):
                if (seed, s) not in o.index or (seed, ref) not in o.index:
                    continue
                r, b = o.loc[(seed, s)], o.loc[(seed, ref)]
                if b.R1 + b.R0:  # the reference must not review, so that its cost does not depend on a
                    continue
                cost_ref = 10 * b.A1 + b.B0
                K = 10 * r.A1 + r.B0 + cr * (r.R0 + r.R1)
                V = 10 * r.R1 + r.R0
                a_star = 1 - (cost_ref - K) / V if V else float("nan")
                cells.append(f"{seed}: " + ("never" if a_star > 1 else f"{max(a_star, 0):.3f}"))
            lines.append(f"| {s} | {cr} | {'; '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main():
    import sys

    global RES
    if len(sys.argv) > 1:  # optional: a results directory other than experiments/results/a05-defenses
        RES = Path(sys.argv[1])
    out = pd.read_csv(RES / "outcomes.csv")
    deltas = pd.read_csv(RES / "deltas.csv")
    deltas["seed_points"] = deltas.seed_points.apply(lambda v: ast.literal_eval(v) if isinstance(v, str) else v)
    sens = pd.read_csv(RES / "sensitivity.csv")
    print("# Generated tables (scripts/sprint/a05-defenses/summarise.py)\n")
    singles = ["S0: threshold 0.5", B, "B+D2: calibrated Bayes threshold", "B+D2+D3: review band",
               "B+D3 on raw score (no D2)", "B+D4: conformal router", "B+D5: ensemble router", "B+D6: OOD router",
               "B+D7: hardened model", "B+D7 without small attacks", "B+D7 without family attacks",
               "B+D8: sanitised training (no poison)", "B+D9: segment caps", "DEPLOYED: D2+D3+D6",
               "DEPLOYED, OOD escalates allows only", "DEPLOYED+D7 (hardened, own calibration)",
               "DEPLOYED+D7 without small attacks", "DEPLOYED+D7 without family attacks", "DEPLOYED+D8 (no poison)",
               "DEPLOYED via gate (D10)", "FULL", "PROPOSAL: band chosen for total cost"]
    for cond in ("clean", "small_amounts", "combined", "partial_drain", "consistent_dest", "temporal",
                 "temporal_small_amounts", "temporal_combined"):
        print(f"## Outcomes: {cond}\n")
        print(outcome_table(out, deltas, cond, singles))
    for fam in ("placebo", "increment", "deployed", "full-minus-one", "proposal"):
        for cond in ("clean", "small_amounts", "combined", "temporal"):
            print(f"## {fam}: {cond}\n")
            print(comparison_table(deltas, cond, fam))
    print("## poisoned training\n")
    print(outcome_table(out, deltas, "poisoned", ["clean-trained B (reference)", B, "B+D8: sanitised training",
                                                  "clean-trained DEPLOYED (reference)", "DEPLOYED: D2+D3+D6",
                                                  "DEPLOYED+D8"]))
    print(comparison_table(deltas, "poisoned", "poison"))
    print("## Adversarial training, leave one attack (family) out\n")
    print(loao_table(out, deltas))
    for cond in ("clean", "combined"):
        print(f"## Analyst accuracy needed for a review system to beat B: {cond}\n")
        print(analyst_break_even(out, cond, ["B+D2+D3: review band", "DEPLOYED: D2+D3+D6",
                                             "PROPOSAL: band chosen for total cost", "FULL"]))
    for cond in ("clean", "combined", "small_amounts", "temporal"):
        print(f"## Sensitivity to review cost and analyst accuracy: {cond}\n")
        print(sensitivity_table(sens, cond, ["B+D2+D3: review band", "B+D5: ensemble router", "B+D6: OOD router",
                                             "DEPLOYED: D2+D3+D6", "FULL"]))
    tr = RES / "transitions.csv"
    if tr.exists():
        t = pd.read_csv(tr)
        keep = ["B+D2+D3: review band", "B+D4: conformal router", "B+D5: ensemble router", "B+D6: OOD router",
                "B+D7: hardened model", "B+D9: segment caps", "DEPLOYED: D2+D3+D6", "FULL",
                "PROPOSAL: band chosen for total cost"]
        for cond in ("clean", "combined"):
            g = t[(t.condition == cond) & t.system.isin(keep)].copy()
            n_seeds = g.groupby("system").seed.nunique()
            g["move"] = g.label + ": " + g.B_outcome + " -> " + g.system_outcome
            piv = g.pivot_table(index="system", columns="move", values="n", aggfunc="sum", fill_value=0)
            piv = piv.div(n_seeds.reindex(piv.index), axis=0).round(1)
            print(f"## Where each defense moves transactions relative to B ({cond}; mean per seed)\n")
            print(md(piv))
            print()
    tp = RES / "target_pattern.csv"
    if tp.exists():
        t = pd.read_csv(tp)
        refs = [B, "B+D8: sanitised training (no poison)", "DEPLOYED: D2+D3+D6", "DEPLOYED+D8 (no poison)"]
        t = t[(t.condition == "poisoned") | ((t.condition == "clean") & t.system.isin(refs))]
        g = t.groupby(["condition", "system"])[["target_frauds", "blocked", "reviewed", "allowed"]].mean().round(1)
        print("## CASH_OUT test frauds (the poisoned pattern)\n")
        print(md(g))
        print()
    gate_rows = []
    for f in sorted(CACHE.glob("s*_gate.json")):
        g = json.loads(f.read_text())
        for where, v in g["gate"].items():
            checks = {c["check"]: c for c in v["checks"]}
            failed = [c["check"] + (" (within noise)" if c.get("within_noise") else "")
                      for c in v["checks"] if not c["passed"]]
            gate_rows.append(f"| {g['seed']} | {where} | {v['verdict']} | "
                             + " | ".join(f"{float(checks[k]['champion']):.3f} -> {float(checks[k]['challenger']):.3f}"
                                          for k in ("test PR-AUC", "recall at own threshold",
                                                    "recall under combined attack", "worst FPR disparity"))
                             + f" | {'; '.join(failed)} |")
    if gate_rows:
        print("## Release gate (D10): champion = base, challenger = hardened, per seed\n")
        print("| seed | split | verdict | PR-AUC | recall | combined-attack recall | worst FPR disparity | failed |")
        print("|---|---|---|---|---|---|---|---|")
        print("\n".join(gate_rows) + "\n")
    sg = RES / "signals_given_score.json"
    if sg.exists():
        rows = json.loads(sg.read_text())
        print("## Router signals given the score\n")
        print("| seed | signal | test log-loss delta [95% CI] | AUC score-only -> +signal | matched AUC: clean frauds "
              "| combined | small_amounts | flagged clean -> combined (McNemar p) | legit flag rate |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            f = r["flags_combined"]
            print(f"| {r['seed']} | {r['signal']} | {r['d_logloss']:+.5f} [{r['d_logloss_ci'][0]:+.5f}, "
                  f"{r['d_logloss_ci'][1]:+.5f}] | {r['auc_score_only']:.4f} -> {r['auc_with_signal']:.4f} | "
                  f"{r['matched_auc_clean_fraud']:.2f} [{r['matched_auc_clean_fraud_ci'][0]:.2f}, "
                  f"{r['matched_auc_clean_fraud_ci'][1]:.2f}] | {r['matched_auc_combined']:.2f} "
                  f"[{r['matched_auc_combined_ci'][0]:.2f}, {r['matched_auc_combined_ci'][1]:.2f}] | "
                  f"{r['matched_auc_small_amounts']:.2f} [{r['matched_auc_small_amounts_ci'][0]:.2f}, "
                  f"{r['matched_auc_small_amounts_ci'][1]:.2f}] | {f['flagged_clean']} -> {f['flagged_attacked']} "
                  f"({f['p_exact']:.3f}) | {r['legit_flag_rate']:.4f} |")
        print()
    pb = RES / "pipeline_bootstrap.csv"
    if pb.exists():
        p = pd.read_csv(pb)
        print("## Validation-resampling (pipeline) bootstrap, a = 0.95\n")
        print("| condition | system | c_r | mean delta vs B [95% CI] | share of replicates cheaper than B | per seed |")
        print("|---|---|---|---|---|---|")
        for r in p.sort_values(["condition", "system", "c_r"]).itertuples():
            print(f"| {r.condition} | {r.system} | {r.c_r} | {r.mean_delta:+.1f} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}] | "
                  f"{r.share_negative:.2f} | {r.per_seed_mean} |")
        ops = RES / "pipeline_bootstrap_operating_points.csv"
        if ops.exists():
            o = pd.read_csv(ops)
            o["band"] = list(zip(o.band_lo.round(4), o.band_hi.round(4), strict=True))
            print("\nBands chosen across validation resamples (share of replicates), per seed:\n")
            for s, g in o.groupby("seed"):
                vc = g.band.value_counts(normalize=True).head(5)
                print(f"- seed {s}: " + "; ".join(f"[{lo}, {hi}) {v:.0%}" for (lo, hi), v in vc.items())
                      + f"; alpha chosen: {g.alpha.value_counts(normalize=True).round(2).to_dict()}")
        print()


if __name__ == "__main__":
    main()
