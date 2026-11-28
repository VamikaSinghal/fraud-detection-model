"""Record A05's headline experiments in the provenance registry (experiments/registry/a05-defenses/).

Run after ablation.py, signals_given_score.py and pipeline_bootstrap.py --summarise, with the code that produced the
results committed (the record stores the commit). Every metric below is read from a result file, not retyped.

    $PY scripts/sprint/a05-defenses/record.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from fraud_detection import config, tracking

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "experiments" / "results" / "a05-defenses"
STUDY = "a05-defenses"
DATA = [config.PROCESSED_DIR / f"{n}.parquet" for n in ("train", "val", "test")]
B = "B: tuned threshold (D1)"
COSTS = {"c_fn": config.COST_FALSE_NEGATIVE, "c_fp": config.COST_FALSE_POSITIVE, "analyst_accuracy": 0.95,
         "review_cost": 0.25, "bootstrap": "paired Poisson over test rows, 2000 replicates, seed-averaged"}


def pooled(deltas, cond, system, ref=B, metric="cost"):
    d = deltas[(deltas.condition == cond) & (deltas.system == system) & (deltas.reference == ref)
               & (deltas.scope == "pooled") & (deltas.metric == metric)]
    if d.empty:
        return None
    r = d.iloc[0]
    pts = r.seed_points if isinstance(r.seed_points, list) else ast.literal_eval(str(r.seed_points))
    return {"delta": float(r.delta), "ci": [float(r.ci_lo), float(r.ci_hi)], "p_holm": float(r.p_holm),
            "seed_points": pts, "n_seeds": int(r.n_seeds)}


def main():
    deltas = pd.read_csv(RES / "deltas.csv")
    outcomes = pd.read_csv(RES / "outcomes.csv")
    seeds = sorted(int(s) for s in outcomes.seed.unique())
    written = []

    for cond in ("clean", "combined", "small_amounts", "temporal"):
        rows = {}
        pairs = [("D1: tuned threshold vs 0.5", B, "S0: threshold 0.5")] + [
            (s, s, B) for s in ("B+D2: calibrated Bayes threshold", "B+D2+D3: review band", "B+D4: conformal router",
                                "B+D5: ensemble router", "B+D6: OOD router", "B+D7: hardened model",
                                "B+D9: segment caps", "DEPLOYED: D2+D3+D6", "FULL",
                                "PROPOSAL: band chosen for total cost")]
        for label, system, ref in pairs:
            r = pooled(deltas, cond, system, ref)
            if r:
                rows[label] = r
        if not rows:
            continue
        o = outcomes[outcomes.condition == cond]
        metrics = {f"delta_cost_vs_B.{k}": v["delta"] for k, v in rows.items()}
        metrics.update({f"cost.{s}": float(g.cost.mean()) for s, g in o.groupby("system")
                        if s in (B, "DEPLOYED: D2+D3+D6", "FULL")})
        ci = {f"delta_cost_vs_B.{k}": v["ci"] for k, v in rows.items()}
        written.append(tracking.record(
            f"deployed_decision_ablation_{cond}", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="temporal (drift.temporal_split)" if cond.startswith("temporal") else "random 70/15/15",
            seeds=sorted(int(s) for s in o.seed.unique()), config={**COSTS, "condition": cond},
            model="hist_gradient_boosting", attack=None if cond in ("clean", "temporal") else cond,
            defense="D1-D10 ablation", metrics=metrics, ci=ci,
            notes="Delta = system minus baseline B (raw HGB + validation cost threshold), seed-averaged; "
                  "per-seed points and Holm p in experiments/results/a05-defenses/deltas.csv."))

    sg = RES / "signals_given_score.json"
    if sg.exists():
        rows = json.loads(sg.read_text())
        m, c = {}, {}
        for r in rows:
            k = f"s{r['seed']}.{r['signal']}"
            m[f"{k}.d_logloss"] = r["d_logloss"]
            c[f"{k}.d_logloss"] = r["d_logloss_ci"]
            for a in ("clean_fraud", "combined", "small_amounts"):
                m[f"{k}.matched_auc_{a}"] = r[f"matched_auc_{a}"]
                c[f"{k}.matched_auc_{a}"] = r[f"matched_auc_{a}_ci"]
        written.append(tracking.record(
            "router_signal_given_score", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15", seeds=sorted({r["seed"] for r in rows}), config={"strata": 5, "boot": 1000},
            model="hist_gradient_boosting", attack="combined, small_amounts", defense="D5 ensemble std, D6 OOD score",
            metrics=m, ci=c, notes="AUD-11 control: information in the router signal beyond the classifier score."))

    pb = RES / "pipeline_bootstrap.csv"
    if pb.exists():
        p = pd.read_csv(pb)
        p = p[(p.c_r == 0.25)]
        m = {f"{r.condition}.{r.system}": r.mean_delta for r in p.itertuples()}
        c = {f"{r.condition}.{r.system}": [r.ci_lo, r.ci_hi] for r in p.itertuples()}
        meta = json.loads((RES / "pipeline_bootstrap_meta.json").read_text())
        written.append(tracking.record(
            "validation_resampling_bootstrap", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15", seeds=meta["seeds"], config={**COSTS, "reps_per_seed": meta["reps_per_seed"]},
            model="hist_gradient_boosting", defense="D1-D7, D9", metrics=m, ci=c,
            notes="Validation rows resampled and every operating point re-chosen per replicate; delta vs B."))

    lr = RES / "loao_ranking.json"
    if lr.exists():
        rows = [r for r in json.loads(lr.read_text()) if r["model"] != "base"]
        m = {f"s{r['seed']}.{r['model']}.{r['attack']}.d_ap": r["d_ap_vs_base"] for r in rows}
        c = {f"s{r['seed']}.{r['model']}.{r['attack']}.d_ap": r["d_ap_ci"] for r in rows}
        written.append(tracking.record(
            "adversarial_training_leave_family_out", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15", seeds=sorted({r["seed"] for r in rows}),
            config={"models": ["hardened (all 5)", "without small_amounts", "without combined family"],
                    "metric": "average precision, attacked test frauds vs legitimate test rows", "boot": 500},
            model="hist_gradient_boosting", attack="all five", defense="D7 adversarial training", metrics=m, ci=c,
            notes="Threshold-free leave-one-attack(-family)-out; delta = hardened minus undefended."))
    p8 = {k: pooled(deltas, cond, s, ref) for k, (cond, s, ref) in {
        "poisoning_damage_B": ("poisoned", B, "clean-trained B (reference)"),
        "sanitiser_under_poison_B": ("poisoned", "B+D8: sanitised training", B),
        "sanitiser_under_poison_deployed": ("poisoned", "DEPLOYED+D8", "DEPLOYED: D2+D3+D6"),
        "sanitiser_without_poison_B": ("clean", "B+D8: sanitised training (no poison)", B),
        "sanitiser_without_poison_deployed": ("clean", "DEPLOYED+D8 (no poison)", "DEPLOYED: D2+D3+D6")}.items()}
    p8 = {k: v for k, v in p8.items() if v}
    if p8:
        written.append(tracking.record(
            "poisoning_sanitiser_decision", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15",
            seeds=sorted(int(s) for s in outcomes[outcomes.condition == "poisoned"].seed.unique()),
            config={**COSTS, "dose": 0.01, "poison": "poison.craft_poison (feature space, AUD-34)"},
            model="hist_gradient_boosting", attack="label-flip poisoning", defense="D8 poison.sanitise",
            metrics={k: v["delta"] for k, v in p8.items()}, ci={k: v["ci"] for k, v in p8.items()},
            notes="Seed-averaged deltas over the seeds with poisoned/sanitised models; per seed in deltas.csv."))
    gates = {}
    for s in seeds:
        f = RES / "cache" / f"s{s}_gate.json"
        if f.exists():
            g = json.loads(f.read_text())["gate"]
            gates[f"s{s}.test"] = g["test"]["verdict"]
            gates[f"s{s}.val"] = g["val"]["verdict"]
    if gates:
        written.append(tracking.record(
            "release_gate_hardened_verdicts", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15", seeds=seeds, config={"champion": "base", "challenger": "hardened (all attacks)"},
            model="hist_gradient_boosting", defense="D10 release gate", metrics={"verdicts": gates},
            notes="release.measure/checks/decide on test (as coded) and on validation (AUD-33 proposal)."))
    for w in written:
        print("recorded", w)


if __name__ == "__main__":
    main()
