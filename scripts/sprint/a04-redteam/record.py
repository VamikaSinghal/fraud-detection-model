"""Record the a04-redteam headline experiments in the provenance registry (`fraud_detection.tracking.record`).

Reads the result files written by the experiment scripts (they must have been run from a committed tree) and
writes one registry record per headline experiment under experiments/registry/a04-redteam/.

    PY=.../py; $PY scripts/sprint/a04-redteam/record.py [--only e1 e2 e3 e4 e5 e6 e7]
"""

import argparse
import json

from fraud_detection import config, tracking

STUDY = "a04-redteam"
R = config.ROOT / "experiments" / "results" / STUDY
DATA = [config.PROCESSED_DIR / f"{s}.parquet" for s in ("train", "val", "test")]
SPLIT = "random 70/15/15 (published); attacks on the 58 test frauds"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="*", default=["e1", "e2", "e3", "e4", "e5", "e6", "e7"])
    only = set(p.parse_args().only)
    written = []
    e1 = load("e1_realism.json") if "e1" in only else None
    if e1:
        m, ci = {}, {}
        for att in ("partial_drain", "consistent_dest", "small_amounts", "split_transaction", "combined"):
            pub = e1["runs"][att]["published_seed42"]
            m[f"{att}.invalid_share_published"] = pub["invalid_share"]
            m[f"{att}.model_caught_published_seed42"] = pub["as_published"]["model"]["caught"]
            m[f"{att}.model_caught_realistic_mean5"] = e1["seed_summary"][att]["repaired/model"]["caught_mean"]
            m[f"{att}.deployed_allowed_realistic_mean5"] = 1 - e1["seed_summary"][att]["repaired/deployed"][
                "caught_mean"]
            m[f"{att}.hardened_model_caught_realistic_mean5"] = e1["seed_summary"][att][
                "repaired/hardened_model"]["caught_mean"]
            ci[f"{att}.model_caught_realistic_range5"] = e1["seed_summary"][att]["repaired/model"]["caught_range"]
        written.append(tracking.record(
            "legacy_attack_realism", study=STUDY, dataset="synthetic_paysim", data_paths=DATA, split=SPLIT,
            seeds=[42, 0, 1, 2, 3, 4], model="hist_gradient_boosting", attack="adversarial.ATTACKS (published, fixed,"
            " repaired)", defense="model / deployed / hardened", metrics=m, ci=ci,
            config={"script": "scripts/sprint/a04-redteam/e1_realism.py", "capability": "realistic"},
            runtime_s=e1["meta"].get("seconds"), artifacts=[R / "e1_realism.json"],
            notes="caught = share of attacked frauds not auto-allowed; published = attack code at the audit commit"))
    e2 = load("e2_counterfactual.json") if "e2" in only else None
    if e2:
        m, ci = {}, {}
        for k in ("published/model", "realistic/model", "published/full_stack", "realistic/full_stack"):
            s = e2[k]
            m[f"{k}.flip_rate"], m[f"{k}.fragile_share"] = s["flip_rate"], s["fragile_share"]
            m[f"{k}.median_distance"] = s["median_distance"]
            m[f"{k}.flips_invalid_share"] = s["flips_invalid_share"]
            m[f"{k}.fragile_and_valid_share"] = s["fragile_and_valid_share"]
            ci[f"{k}.fragile_share"] = s["fragile_ci"]
            ci[f"{k}.fragile_and_valid_share"] = s["fragile_and_valid_ci"]
        written.append(tracking.record(
            "counterfactual_realism", study=STUDY, dataset="synthetic_paysim", data_paths=DATA, split=SPLIT,
            seeds=[config.SEED], model="hist_gradient_boosting", attack="counterfactual.search",
            defense="model / full stack", metrics=m, ci=ci,
            config={"script": "scripts/sprint/a04-redteam/e1_realism.py", "max_steps": 3, "grid": 24,
                    "n_detected": e2["n_detected"]}, runtime_s=e2.get("seconds"),
            artifacts=[R / "e2_counterfactual.json"]))
    e3 = load("e3_adaptive.json") if "e3" in only else None
    if e3:
        cells = e3["cells"]
        for target in ("model", "deployed", "hard_deployed", "hard_deployed_cb", "hard_model"):
            m, ci = {}, {}
            for level, c in cells.items():
                lv, tg = level.split("|")
                if tg != target:
                    continue
                for k in ("success", "success_ge50", "success_full", "loss_share", "evade_block",
                          "median_queries_to_first_success"):
                    if c.get(k) is not None:
                        m[f"{lv}.{k}"] = c[k]
                for k in ("success_full", "loss_share"):
                    ci[f"{lv}.{k}"] = c[f"{k}_ci"]
            written.append(tracking.record(
                f"adaptive_threat_levels_{target}", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
                split=SPLIT, seeds=e3["meta"]["surrogate_seeds"] + [0, 1, 2, 3, 4], model="hist_gradient_boosting",
                attack="adaptive_attack threat levels L0-L4 (realistic capability)", defense=target, metrics=m, ci=ci,
                config={"script": "scripts/sprint/a04-redteam/e3_adaptive.py", "grid": e3["meta"]["grid"],
                        "max_span_hours": e3["meta"]["max_span_hours"], "bands": e3["meta"]["bands"]},
                runtime_s=e3["meta"].get("seconds"), artifacts=[R / "e3_adaptive.json", R / "e3_per_fraud.csv"]))
    e4 = [load(f"e4_hardening_seed{s}.json") for s in range(3)] if "e4" in only else []
    e4 = [x for x in e4 if x]
    if e4:
        m = {}
        for run in e4:
            s = run["seed"]
            for v, r in run["variants"].items():
                m[f"seed{s}.{v}.clean_recall"] = r["clean_recall"]
                m[f"seed{s}.{v}.white_box_deployed_loss_share"] = r["white_box"]["deployed"]["loss_share"]
                m[f"seed{s}.{v}.white_box_deployed_cb_loss_share"] = r["white_box"]["deployed_cb"]["loss_share"]
                m[f"seed{s}.{v}.white_box_model_loss_share"] = r["white_box"]["model"]["loss_share"]
                if v.startswith("holdout:"):
                    held = v.split(":", 1)[1]
                    m[f"seed{s}.{v}.recall_on_held_out_realistic"] = r["recall_under_attack"][held]["realistic"]
        written.append(tracking.record(
            "hardening_leave_one_attack_out", study=STUDY, dataset="synthetic_paysim", data_paths=DATA, split=SPLIT,
            seeds=[r["seed"] for r in e4], model="hist_gradient_boosting (adversarially trained)",
            attack="legacy attacks held out one at a time; adaptive white-box", defense="adversarial training",
            metrics=m, config={"script": "scripts/sprint/a04-redteam/e4_hardening.py"},
            runtime_s=sum(r.get("seconds", 0) for r in e4),
            artifacts=[R / f"e4_hardening_seed{r['seed']}.json" for r in e4]))
    e5 = load("e5_flood_monitor.json") if "e5" in only else None
    if e5:
        m = {"baseline_review_share_test": e5["baseline_review_load"]["test"]["review_share"],
             "baseline_review_share_val": e5["baseline_review_load"]["val"]["review_share"],
             "days_over_capacity_test": e5["baseline_review_load"]["test"]["days_over_capacity"],
             "reviews_per_flood_account_day": e5["flood"]["legit_like"]["reviews_per_account_day_mean"]}
        for k, v in e5["monitor_windows_1000"].items():
            m[f"monitor.{k}.warn_or_alert"] = v["warn"] + v["alert"]
        written.append(tracking.record(
            "review_flooding_and_monitor", study=STUDY, dataset="synthetic_paysim", data_paths=DATA, split=SPLIT,
            seeds=[0], model="hist_gradient_boosting", attack="review flooding; evasion injection",
            defense="review capacity 1%; label-free monitor", metrics=m,
            config={"script": "scripts/sprint/a04-redteam/e5_flood_monitor.py", "capacity": e5["capacity_share"]},
            runtime_s=e5.get("seconds"), artifacts=[R / "e5_flood_monitor.json"]))
    e6 = load("e6_mechanisms.json") if "e6" in only else None
    if e6:
        m, ci = {}, {}
        for target, rows in e6["capability_ablation"].items():
            for lever, r in rows.items():
                key = f"{target}.{lever.split(' (')[0].replace(' ', '_').replace(',', '')}"
                m[f"{key}.loss_share"], m[f"{key}.success_full"] = r["loss_share"], r["success_full"]
                if "paired_loss_vs_all" in r:
                    ci[f"{key}.paired_loss_vs_all"] = r["paired_loss_vs_all"]["ci"]
        m["ood_unaware_successes_stopped_by_ood"] = e6["ood_catches"]["of_which_stopped_by_ood"]
        m["ood_stopped_pieces_flagged_by_envelope"] = e6["ood_catches"]["component_rates_over_pieces"][
            "by_range_envelope"]
        written.append(tracking.record(
            "attacker_lever_ablation", study=STUDY, dataset="synthetic_paysim", data_paths=DATA, split=SPLIT,
            seeds=[], model="hist_gradient_boosting", attack="white-box on the E3 grid with one lever removed",
            defense="model / deployed / hardened", metrics=m, ci=ci,
            config={"script": "scripts/sprint/a04-redteam/e6_mechanisms.py"}, runtime_s=e6.get("seconds"),
            artifacts=[R / "e6_mechanisms.json"]))
    e7 = load("e7_tiers.json") if "e7" in only else None
    if e7:
        m, ci = {}, {}
        for tier, rows in e7["tiers"].items():
            for target in ("model", "deployed", "hard_deployed_cb"):
                m[f"{tier}.{target}.loss_share"] = rows[target]["loss_share"]
                m[f"{tier}.{target}.success_full"] = rows[target]["success_full"]
                ci[f"{tier}.{target}.loss_share"] = rows[target]["loss_share_ci"]
        for lo, r in e7["hardened_band_lower_edge"].items():
            m[f"hardened_band_lo_{lo}.white_box_loss_share"] = r["loss_share"]
        for name, r in e7["validation_cost"].items():
            m[f"{name}.val_review_share"] = r["val_review_share"]
        written.append(tracking.record(
            "capability_tiers_and_operating_cost", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split=SPLIT, seeds=[1001, 1002, 1003], model="hist_gradient_boosting",
            attack="white-box realistic / unrestricted (attacker-set books) / extended (colluding merchant)",
            defense="model / deployed / hardened (champion band)", metrics=m, ci=ci,
            config={"script": "scripts/sprint/a04-redteam/e7_tiers.py", "levels": e7["levels"]},
            runtime_s=e7.get("seconds"), artifacts=[R / "e7_tiers.json"]))
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
