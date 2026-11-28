"""Record the headline a02 results in the provenance registry (experiments/registry/a02-data-realism/).

    $PY scripts/sprint/a02-data-realism/record_results.py

Run after summarize.py, on a clean tree at the commit whose code produced the results. Synthetic PaySim-shaped data
unless the record says otherwise. Each generated dataset is identified by (realism variant, seed, rows, fraud rate)
and, for seed 42, by the sha256 of its CSV bytes.
"""

import hashlib
import json

import common as C

from fraud_detection import tracking

STUDY = "a02-data-realism"


def csv_sha(variant: str, seed: int = 42) -> str:
    return hashlib.sha256(C.synth.generate(C.ROWS, C.FRAUD_RATE, seed, realism=variant).to_csv(index=False)
                          .encode()).hexdigest()


def main():
    S = json.loads((C.RESULTS / "summary.json").read_text())
    shas = {v: csv_sha(v) for v in C.VARIANTS}
    base_cfg = {"rows": C.ROWS, "fraud_rate": C.FRAUD_RATE, "model": "HistGradientBoosting, models/tuned_params.json",
                "threshold": "cost 10*FN + FP, tuned on validation", "csv_sha256_seed42": shas,
                "realism": {v: str(C.synth.resolve(v)) for v in C.VARIANTS}}
    paths = []
    v = S["variants"]
    paths.append(tracking.record(
        "pr_auc_by_generator_variant", study=STUDY, dataset="synthetic_paysim (synth.generate realism variants)",
        dataset_fingerprint=shas["default"], split="random stratified 70/15/15 (data.split), seeded like the generator",
        seeds=list(C.SEEDS), config=base_cfg, model="hist_gradient_boosting",
        metrics={k: {"pr_auc_mean": v[k]["pr_auc"]["mean"], "pr_auc_sd": v[k]["pr_auc"]["sd"],
                     "pr_auc_by_seed": v[k]["pr_auc"]["values"], "recall_mean": v[k]["recall"]["mean"]}
                 for k in v},
        ci={k: v[k]["pr_auc_ci95_by_seed"] for k in v},
        notes="Frozen pipeline; only the generator changes. Paired deltas between variants in summary.json "
              "(paired_variant_deltas)."))
    paths.append(tracking.record(
        "simulator_detector_and_decision_time_models", study=STUDY, dataset="synthetic_paysim",
        dataset_fingerprint=shas["default"], split="random stratified 70/15/15", seeds=list(C.SEEDS),
        config={**base_cfg, "S1": C.S1, "S2": C.S2, "post_transaction": C.POST_TRANSACTION,
                "all_balance": C.ALL_BALANCE}, model="hist_gradient_boosting",
        metrics={k: {"simulator_detectors_pr_auc": v[k]["simulator_detectors"],
                     "restricted_pr_auc": v[k]["restricted_pr_auc"]} for k in v},
        notes="S1: six exact bookkeeping identities; S2: nine identities; '+ type' adds the type dummies."))
    e1 = S.get("e1_signatures_default_42")
    if e1:
        paths.append(tracking.record(
            "hand_rule_vs_hgb", study=STUDY, dataset="synthetic_paysim", data_paths=["data/raw/synthetic.csv"],
            split="random stratified 70/15/15 (shipped split)", seeds=[42], config={"rule": "H1, written from "
            "synth.py's constants: TRANSFER/CASH_OUT, oldbalanceOrg > 0, amount >= 0.5 oldbalanceOrg, exact origin "
            "debit, destination balance unchanged"}, model="hist_gradient_boosting",
            metrics={"hand_rule_vs_hgb": e1["hand_rule_vs_hgb"], "recall_under_attack": e1["recall_under_attack"],
                     "trees": [{k: t[k] for k in ("depth", "test_pr_auc", "share_of_hgb_pr_auc")} for t in e1["trees"]],
                     "trees_with_identity_bits": [{k: t[k] for k in ("depth", "test_pr_auc", "share_of_hgb_pr_auc")}
                                                  for t in e1["trees_with_identity_bits"]]}))
    e4 = S.get("e4_time_entities")
    if e4:
        paths.append(tracking.record(
            "generator_profile_time_entities", study=STUDY, dataset="synthetic_paysim",
            data_paths=["data/raw/synthetic.csv"], split="none (full file)", seeds=[42],
            config={"variants_profiled": list(e4["bookkeeping"])},
            metrics={"time": e4["time"], "entities": e4["entities"],
                     "funded_unchanged_destination": {k: e4["bookkeeping"][k]["funded_unchanged_destination_counts"]
                                                      for k in e4["bookkeeping"]},
                     "zero_amount_rows": {k: e4["bookkeeping"][k]["zero_amount_rows"] for k in e4["bookkeeping"]}}))
    if S.get("ablation"):
        paths.append(tracking.record(
            "ablation_by_generator_variant", study=STUDY, dataset="synthetic_paysim",
            dataset_fingerprint=shas["default"], split="random stratified 70/15/15", seeds=list(C.SEEDS),
            config=base_cfg, model="hist_gradient_boosting", metrics=S["ablation"]))
    if S.get("trust"):
        paths.append(tracking.record(
            "trust_findings_by_generator_variant", study=STUDY, dataset="synthetic_paysim",
            dataset_fingerprint=shas["default"], split="random stratified 70/15/15 and drift.temporal_split",
            seeds=list(C.SEEDS), config=base_cfg, model="hist_gradient_boosting",
            attack="adversarial.ATTACKS (five evasion attacks)", defense="ood.attach (isolation forest + envelope)",
            metrics=S["trust"]))
    if S.get("knobs_seed42"):
        paths.append(tracking.record(
            "one_knob_attribution", study=STUDY, dataset="synthetic_paysim", dataset_fingerprint=shas["default"],
            split="random stratified 70/15/15", seeds=[42], config=base_cfg, model="hist_gradient_boosting",
            metrics=S["knobs_seed42"]))
    e2 = S.get("e2_adversarial_validation")
    if e2:
        paths.append(tracking.record(
            "adversarial_validation", study=STUDY, dataset="synthetic_paysim + ulb_creditcard (real anonymized)",
            dataset_fingerprint=shas["default"], split="random and temporal", seeds=[42],
            config={"method": e2["method"]}, model="hist_gradient_boosting (domain classifier)", metrics=e2))
    e5 = S.get("e5_real_reference")
    if e5:
        paths.append(tracking.record(
            "ulb_shallow_tree_reference", study=STUDY, dataset="ulb_creditcard (real anonymized)",
            data_paths=["data/benchmarks/ulb_creditcard/dataset_1597.pq"], split="random stratified 70/15/15",
            seeds=list(C.SEEDS), config={"features": "V1-V28 + Amount"}, model="hist_gradient_boosting",
            metrics={k: e5[k] for k in e5 if k != "seeds"} | {"by_seed": e5["seeds"]}))
    e9 = S.get("e9_model_classes")
    if e9:
        paths.append(tracking.record(
            "untuned_model_classes_by_variant", study=STUDY, dataset="synthetic_paysim",
            dataset_fingerprint=shas["default"], split="random stratified 70/15/15", seeds=[42],
            config={**base_cfg, "models": "train.build_models defaults, no tuned params; random forest n_jobs=2"},
            model="logistic_regression, random_forest, hist_gradient_boosting", metrics=e9))
    e8 = S.get("e8_pure_regions")
    if e8:
        paths.append(tracking.record(
            "zero_false_positive_regions", study=STUDY, dataset="synthetic_paysim + ulb_creditcard (real anonymized)",
            dataset_fingerprint=shas["default"], split="none (whole data set, descriptive)", seeds=[42],
            config={"measure": "largest fraud share isolated by one one-sided threshold with no legit row"},
            metrics=e8))
    e7 = S.get("e7_temporal_row_order")
    if e7:
        paths.append(tracking.record(
            "temporal_split_row_order", study=STUDY, dataset="synthetic_paysim", data_paths=["data/raw/synthetic.csv"],
            split="drift.temporal_split", seeds=[42], config={"orders": "drift.py concat order, generator order, "
                                                               "5 random permutations"},
            model="hist_gradient_boosting", metrics=e7))
    for p in paths:
        print(p.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
