"""Write one provenance record per headline experiment of the a08-privacy study (fraud_detection.tracking).

    $PY scripts/sprint/a08-privacy/record_registry.py

Run after the code and the result files are committed: each record carries the git commit, the environment, the
SHA-256 of the result file it summarises and the command that produced it. Records are never overwritten.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

from fraud_detection import tracking  # noqa: E402

R = L.RESULTS
S = "scripts/sprint/a08-privacy"
SPLIT = "random 70/15/15 per world (data seed = split seed = training seed)"


def load(name):
    path = R / name
    return json.loads(path.read_text()) if path.exists() else None


def attack_metrics(block, attacks=("loss_global", "lira_offline")):
    m, c = {}, {}
    for a in attacks:
        e = block["attacks"][a]
        for k in ("auc", "tpr@0.001", "tpr@0.01", "tpr@0.05"):
            m[f"{a}.{k}"] = e["point"][k]
            if e.get("ci95", {}).get(k):
                c[f"{a}.{k}"] = e["ci95"][k]
    return m, c


def worlds(suite, command, notes):
    d = load(f"worlds_{suite}.json")
    if not d:
        return
    metrics, ci = {}, {}
    for v, block in d["variants"].items():
        for cname in ("fraud", "legit"):
            attacks = [a for a in ("loss_global", "lira_offline", "shadow_classifier") if a in block[cname]["attacks"]]
            m, c = attack_metrics(block[cname], attacks)
            metrics |= {f"{v}.{cname}.{k}": x for k, x in m.items()}
            ci |= {f"{v}.{cname}.{k}": x for k, x in c.items()}
        ship = block["fraud"].get("shipped_world_42")
        if ship:
            for a in ("loss_global", "lira_offline"):
                e = ship[a]["train_vs_val_and_test"]
                metrics[f"{v}.shipped_model.{a}.auc"] = e["point"]["auc"]
                ci[f"{v}.shipped_model.{a}.auc"] = e["ci95"]["auc"]
    for v, p in d.get("paired_vs_baseline", {}).items():
        e = p["attack_delta_fraud"]["lira_offline"]["auc"]
        metrics[f"{v}.delta_vs_{p['baseline']}.lira_offline.auc"] = e["point"]
        ci[f"{v}.delta_vs_{p['baseline']}.lira_offline.auc"] = e["ci95"]
        metrics[f"{v}.delta_vs_{p['baseline']}.pr_auc"] = p["pr_auc_delta"]["mean"]
        ci[f"{v}.delta_vs_{p['baseline']}.pr_auc"] = p["pr_auc_delta"]["ci95"]
    path = tracking.record(
        f"mi_worlds_{suite}", study=L.SLUG, dataset="synthetic_paysim", split=SPLIT, seeds=d["worlds"],
        config={"rows_per_world": L.ROWS, "fraud_rate": L.FRAUD_RATE, "variants": sorted(d["variants"]),
                "bootstrap": d["n_boot"], "command": command},
        model=",".join(sorted(d["variants"])), attack="loss threshold; offline LiRA with fresh-draw shadow models",
        metrics=metrics, ci=ci, runtime_s=d.get("runtime_s"), artifacts=[R / f"worlds_{suite}.json"], notes=notes)
    print("recorded", path.name)


def main():
    note = ("Score matrices were produced during the sprint session by run_worlds.py (the per-chunk commands are in "
            "docs/privacy_deep_audit.md) and are not committed (runs/ is gitignored); this record summarises the "
            "analysis output. Synthetic PaySim-shaped data.")
    d = load("shipped_audit.json")
    if d:
        m = {"published.auc_fraud." + k: v["auc_fraud"] for k, v in d["reproduce"].items()}
        c = {}
        for k, v in d["full"].items():
            e = v["train_vs_val_and_test"]
            m[f"all_members.auc_fraud.{k}"] = e["point"]["auc"]
            c[f"all_members.auc_fraud.{k}"] = e["ci95"]["auc"]
            m[f"subsample_sd.{k}"] = d["subsample"][k]["sd"]
        m["advantage_null.mean"] = d["advantage_null"]["mean"]
        m["advantage_null.p95"] = d["advantage_null"]["p95"]
        es = d["es_holdout"]
        for k in ("fit_vs_nonmembers", "held_vs_nonmembers"):
            m[f"booster_es.{k}.auc"] = es[k]["point"]["auc"]
            c[f"booster_es.{k}.auc"] = es[k]["ci95"]["auc"]
        e = d["artifacts"]["ensemble_members"]["pooled_in_vs_oob"]
        m["ensemble_members.in_vs_oob.auc"] = e["point"]["auc"]
        c["ensemble_members.in_vs_oob.auc"] = e["ci95"]["auc"]
        path = tracking.record(
            "shipped_artifact_audit", study=L.SLUG, dataset="synthetic_paysim",
            data_paths=["data/processed/train.parquet", "data/processed/test.parquet"], split="random 70/15/15",
            seeds=[42], config={"command": f"$PY {S}/shipped_audit.py"}, model="lr,rf,hgb,hardened,ensemble",
            attack="loss threshold", metrics=m, ci=c, runtime_s=d.get("runtime_s"),
            artifacts=[R / "shipped_audit.json"], notes="Synthetic PaySim-shaped data; shipped models/*.joblib.")
        print("recorded", path.name)
    worlds("main", f"$PY {S}/run_worlds.py targets; train --suite main (3 chunks); $PY {S}/analyze_worlds.py "
           "--suite main", note)
    for suite in ("size", "mitig", "weights", "hard", "api"):
        worlds(suite, f"$PY {S}/run_worlds.py train --suite {suite} ...; $PY {S}/analyze_worlds.py --suite {suite}",
               note)
    d = load("lira_online.json")
    if d:
        m, c = {}, {}
        for kind, block in d["kinds"].items():
            for cname in ("fraud", "legit"):
                for a, e in block[cname]["attacks"].items():
                    for k in ("auc", "tpr@0.001", "tpr@0.01"):
                        m[f"{kind}.{cname}.{a}.{k}"] = e["point"][k]
                        c[f"{kind}.{cname}.{a}.{k}"] = e["ci95_cluster_row"][k]
        path = tracking.record(
            "mi_lira_online", study=L.SLUG, dataset="synthetic_paysim", split="random halves of one 300,000-row draw",
            seeds=d["pools"], config={"models_per_pool": 32, "train_rows": 150_000,
                                      "command": f"$PY {S}/lira_online.py --pool <seed>; --combine 2001 2002"},
            model="lr,rf,hgb", attack="online LiRA, leave-one-model-out", metrics=m, ci=c,
            runtime_s=d.get("runtime_s"),
            artifacts=[R / "lira_online.json", *[R / f"lira_online_{p}.npz" for p in d["pools"]]],
            notes="Intervals: bootstrap over rows (all instances of a row stay together). Synthetic data.")
        print("recorded", path.name)
    d = load("extra_checks.json")
    if d:
        m, c = {}, {}
        for view, e in d["calibration_train_vs_test_only"].items():
            for a in ("loss_global", "lira_offline"):
                m[f"hgb.{view}.{a}.auc"] = e[a]["point"]["auc"]
                c[f"hgb.{view}.{a}.auc"] = e[a]["ci95"]["auc"]
            m[f"hgb.{view}.lira_offline.tpr@0.01"] = e["lira_offline"]["point"]["tpr@0.01"]
            c[f"hgb.{view}.lira_offline.tpr@0.01"] = e["lira_offline"]["ci95"]["tpr@0.01"]
        h = d["hardened_vs_400_trees"]
        for v, e in h["mean"].items():
            m |= {f"{v}.per_world_mean.{k}": x for k, x in e.items()}
        m["hardened_minus_400_trees.lira_auc"] = h["hardened_minus_400_trees_lira_auc"]["mean"]
        c["hardened_minus_400_trees.lira_auc"] = h["hardened_minus_400_trees_lira_auc"]["ci95_bootstrap_over_worlds"]
        path = tracking.record(
            "mi_extra_checks", study=L.SLUG, dataset="synthetic_paysim", split=SPLIT,
            seeds=list(L.ATTACKER_SEEDS), config={"command": f"$PY {S}/extra_checks.py"}, model="hgb,hgb_hardened",
            attack="loss threshold; offline LiRA", metrics=m, ci=c, artifacts=[R / "extra_checks.json"],
            notes="Calibrated against raw score on the same rows (train vs test, 40 worlds); hardened booster "
                  "against 400 trees without early stopping (10 worlds). " + note)
        print("recorded", path.name)
    d = load("verify_headlines.json")
    if d:
        m = {f"{suite}.{v}.{k}": x for suite in ("main", "hard", "lira_online") for v, e in d.get(suite, {}).items()
             for k, x in e["recomputed"].items()}
        m["n_disagreements_with_stored_results"] = len(d["disagreements"])
        path = tracking.record(
            "mi_headline_recomputation", study=L.SLUG, dataset="synthetic_paysim", split=SPLIT,
            seeds=list(L.ATTACKER_SEEDS),
            config={"command": f"$PY {S}/verify_headlines.py", "tolerance": d["tolerance"]},
            model="lr,rf,hgb,hgb_hardened,hgb_bootstrap", attack="loss threshold; offline and online LiRA",
            metrics=m, artifacts=[R / "verify_headlines.json"],
            notes="Recomputed with scikit-learn's ROC functions, not mi_lib; includes membership shuffled within "
                  "each world as a null. " + note)
        print("recorded", path.name)
    d = load("api_log_review.json")
    if d:
        m = {"rows_scored": d["rows_scored"], "bytes_per_row": d["bytes_per_row"],
             "readable_by_group_or_others": int(d["readable_by_group_or_others"]),
             "rows_whose_request_id_is_an_account_id": d["rows_whose_request_id_is_an_account_id"],
             "accounts_recovered_via_step_and_amount": d["accounts_recovered_from_log_via_step_and_amount"]}
        m |= {f"linkage.{k}": v["logged_rows_matching_exactly_one_ledger_row"] for k, v in d["linkage"].items()}
        path = tracking.record(
            "api_request_log_review", study=L.SLUG, dataset="synthetic_paysim",
            data_paths=["data/processed/test.parquet", "data/raw/synthetic.csv"], split="shipped test split",
            seeds=[0], config={"command": f"$PY {S}/api_log_review.py"}, model="best.joblib via FastAPI TestClient",
            metrics=m, artifacts=[R / "api_log_review.json"], notes="Synthetic PaySim-shaped data.")
        print("recorded", path.name)


if __name__ == "__main__":
    main()
