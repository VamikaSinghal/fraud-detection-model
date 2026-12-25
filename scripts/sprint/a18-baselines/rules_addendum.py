"""Post-hoc addendum: the shipped model against the STRONGEST published hand rules for this generator.

The registered heuristics (`heuristic_2rule`, `heuristic_3rule`, written from PaySim folklore) do not use the
data-realism audit's zero-false-positive identity R_dest (a funded destination whose balance did not move, DR-01).
So that "does the HGB beat a 2-3 rule heuristic?" is not answered against a straw man, this script scores
`baselines.POSTHOC` (R_dest alone, the audit's hand rule H1 alone, and a 2-rule count of the two behind a
TRANSFER/CASH_OUT gate) on every stored cell and compares each with `hgb_tuned`:

- operating points on validation (cost threshold; FPR targets), test scored once;
- paired row bootstrap with the SAME seed and resampled rows as run_cell.py (checked: the reference's draws must equal
  the stored ones), pooled over cells, and a t-interval over the four datasets;
- an alert-matched comparison: the HGB's threshold chosen on VALIDATION to raise as many validation alerts as the
  rule does there, then both scored on test, with an exact McNemar test on the test frauds;
- the five `adversarial.py` attacks, per-fraud, pooled over cells, McNemar against the HGB.

Added after the twelve cells were computed and after their results were seen: labelled post hoc everywhere.
SYNTHETIC PaySim-shaped data only.

    $PY scripts/sprint/a18-baselines/rules_addendum.py      # -> experiments/results/a18-baselines/rules_addendum.json
"""

from __future__ import annotations

import json

import numpy as np
from common import FRESH, OUT, SCRATCH, SHIPPED, SPLITS, cell_name, cell_seeds, load_cell, write_json
from run_cell import SPLIT_INDEX, matrices
from sklearn.metrics import average_precision_score

from fraud_detection import baselines, config
from fraud_detection.stats import holm, mcnemar_exact

REF = baselines.REFERENCE
RULES = tuple(baselines.POSTHOC)
COMPARE = (*RULES, "heuristic_3rule", "rule_scorecard")  # the last two from the registered study, for context
METRICS = ("pr_auc", "recall_cost", "cost_cost", "recall_fpr0.001", "recall_fpr0.01")


def alert_matched_threshold(s_val_ref: np.ndarray, n_alerts: int) -> float:
    """Threshold on the reference's VALIDATION scores that flags (about) `n_alerts` validation rows."""
    if n_alerts <= 0:
        return float("inf")
    return float(np.sort(s_val_ref)[::-1][min(n_alerts, len(s_val_ref)) - 1])


def one_cell(dataset: int, split: str) -> dict:
    name = cell_name(dataset, split)
    arr = dict(np.load(SCRATCH / f"{name}.npz"))
    thr_all = json.loads((SCRATCH / f"{name}.thresholds.json").read_text())
    thr_all = {m: {k: float(v) for k, v in d.items()} for m, d in thr_all.items()}  # "inf" -> inf
    train, val, test = load_cell(dataset, split)
    ((X_tr, y_tr), (X_va, y_va), (X_te, y_te)), cols = matrices(train, val, test)
    assert np.array_equal(y_te, arr["y_test"]) and np.array_equal(y_va, arr["y_val"]), "cell data changed"

    scores_te = {REF: arr[f"test|{REF}"]}
    thresholds = {REF: thr_all[REF]}
    out = {"models": {}, "alert_matched": {}}
    est = {}
    for m in RULES:
        e = baselines.build(m).fit(X_tr, y_tr)
        est[m] = e
        s_va, s_te = e.predict_proba(X_va)[:, 1], e.predict_proba(X_te)[:, 1]
        ops = baselines.operating_points(y_va, s_va, y_te, s_te)
        scores_te[m], thresholds[m] = s_te, ops["thresholds"]
        out["models"][m] = {"test_pr_auc": float(average_precision_score(y_te, s_te)),
                            "val_flagged_top": int((s_va >= s_va.max()).sum()) if s_va.max() > 0 else 0,
                            "test_frauds_top": int(((s_te >= 1.0) & (y_te == 1)).sum()), **ops}
        # alert-matched: the binary flag of the rule (top level) against the HGB at the same VALIDATION alert count
        flag_va, flag_te = s_va >= 1.0, s_te >= 1.0
        t_ref = alert_matched_threshold(arr[f"val|{REF}"], int(flag_va.sum()))
        ref_te = arr[f"test|{REF}"] >= t_ref
        pos = y_te == 1
        out["alert_matched"][m] = {
            "val_alerts": int(flag_va.sum()), "ref_threshold": t_ref,
            "rule": {"test_alerts": int(flag_te.sum()), "tp": int((flag_te & pos).sum())},
            "reference": {"test_alerts": int(ref_te.sum()), "tp": int((ref_te & pos).sum())},
            "only_rule": int((flag_te & ~ref_te & pos).sum()), "only_reference": int((ref_te & ~flag_te & pos).sum()),
            "caught_rule": flag_te[pos].tolist(), "caught_reference": ref_te[pos].tolist()}
    for m in ("heuristic_3rule", "rule_scorecard"):
        scores_te[m], thresholds[m] = arr[f"test|{m}"], thr_all[m]
    boot = baselines.paired_bootstrap(y_te, scores_te, thresholds, n_boot=1000,
                                      seed=1000 * dataset + SPLIT_INDEX[split])
    # same seed and row count as run_cell.py, so the same resampled rows: a stored model's draws must reproduce
    out["bootstrap_rows_match_run_cell"] = bool(np.allclose(boot["delta"]["heuristic_3rule"]["pr_auc"]["draws"],
                                                            arr["draw|heuristic_3rule|pr_auc"]))
    out["delta"] = {m: boot["delta"][m] for m in COMPARE}
    out["observed_reference"] = boot["observed"][REF]

    # attacks: same frames and random stream as run_cell.py; the reference's outcomes come from the npz
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    attack_seed = config.SEED if dataset == SHIPPED else cell_seeds(dataset, split)["model_seed"]
    frames = baselines.attacked_frames(frauds, seed=attack_seed)
    out["attacks"] = {}
    for m in RULES:
        c = baselines.caught({"name": m, "model": est[m], "columns": cols}, frames, thresholds[m]["cost"])
        out["attacks"][m] = {att: v.tolist() for att, v in c.items()}
    out["attacks"][REF] = {att: arr[f"caught|{REF}|{att}"].tolist() for att in frames}
    assert np.array_equal(np.asarray(out["attacks"][REF]["clean"]),
                          arr[f"test|{REF}"][y_te == 1] >= thresholds[REF]["cost"]), "reference outcomes differ"
    out["n_test_frauds"] = int(y_te.sum())
    return out


def pool(cells: dict) -> dict:
    res = {"comparisons": {}, "alert_matched": {}, "evasion": {}}
    for m in COMPARE:
        res["comparisons"][m] = {}
        for metric in METRICS:
            obs = {n: c["delta"][m][metric]["observed"] for n, c in cells.items()}
            draws = [c["delta"][m][metric]["draws"] for c in cells.values()]
            by_ds = {}
            for n, v in obs.items():
                by_ds.setdefault(n.split("_")[0], []).append(v)
            res["comparisons"][m][metric] = {
                "per_cell": obs, "pooled": baselines.pooled_draws(draws),
                "t_by_dataset": baselines.t_interval([np.mean(v) for v in by_ds.values()]),
                "sign": {"model_minus_ref_positive": int(sum(v > 0 for v in obs.values())),
                         "negative": int(sum(v < 0 for v in obs.values()))}}
    # Holm within this post-hoc family, per metric, over the three post-hoc rules
    for metric in METRICS:
        ps = [res["comparisons"][m][metric]["pooled"]["p_two_sided"] for m in RULES]
        for m, pa in zip(RULES, holm(ps), strict=True):
            res["comparisons"][m][metric]["pooled"]["p_holm_posthoc_family"] = float(pa)
    for m in RULES:
        a = np.concatenate([np.asarray(c["alert_matched"][m]["caught_reference"], bool) for c in cells.values()])
        b = np.concatenate([np.asarray(c["alert_matched"][m]["caught_rule"], bool) for c in cells.values()])
        ra = sum(c["alert_matched"][m]["rule"]["test_alerts"] for c in cells.values())
        rr = sum(c["alert_matched"][m]["reference"]["test_alerts"] for c in cells.values())
        only_rule, only_ref = int((b & ~a).sum()), int((a & ~b).sum())
        res["alert_matched"][m] = {"frauds": int(len(a)), "rule_caught": int(b.sum()), "reference_caught": int(a.sum()),
                                   "rule_test_alerts": int(ra), "reference_test_alerts": int(rr),
                                   "only_rule": only_rule, "only_reference": only_ref,
                                   "p_exact_mcnemar": mcnemar_exact(only_rule, only_ref)}
    attacks = list(next(iter(cells.values()))["attacks"][REF])
    for m in RULES:
        res["evasion"][m] = {}
        for att in attacks:
            a = np.concatenate([np.asarray(c["attacks"][REF][att], bool) for c in cells.values()])
            b = np.concatenate([np.asarray(c["attacks"][m][att], bool) for c in cells.values()])
            res["evasion"][m][att] = {"n": int(len(a)), "rule_recall": float(b.mean()),
                                      "reference_recall": float(a.mean()), "only_rule": int((b & ~a).sum()),
                                      "only_reference": int((a & ~b).sum()),
                                      "p_exact_mcnemar": mcnemar_exact(int((b & ~a).sum()), int((a & ~b).sum()))}
    return res


def main():
    cells = {}
    for d in (SHIPPED, *FRESH):
        for s in SPLITS:
            n = cell_name(d, s)
            if not (SCRATCH / f"{n}.npz").exists():
                print(f"{n}: no score arrays, skipped", flush=True)
                continue
            cells[n] = one_cell(d, s)
            m = cells[n]["models"]
            print(n, {k: (round(v["test_pr_auc"], 3), v["cost"]["cost"], round(v["cost"]["recall"], 3))
                      for k, v in m.items()}, "rows match:", cells[n]["bootstrap_rows_match_run_cell"], flush=True)
    pooled = pool(cells)
    slim = {n: {k: v for k, v in c.items() if k not in ("attacks",)} for n, c in cells.items()}
    for c in slim.values():
        c["delta"] = {m: {k: {kk: vv for kk, vv in d.items() if kk != "draws"} for k, d in md.items()}
                      for m, md in c["delta"].items()}
        for am in c["alert_matched"].values():
            am.pop("caught_rule"), am.pop("caught_reference")
    payload = {"data": "synthetic PaySim-shaped (fraud_detection.synth); POST HOC rules added after the cells",
               "rules": {m: baselines.POSTHOC[m].description for m in RULES}, "reference": REF,
               "cells": slim, "pooled": pooled}
    path = write_json(OUT / "rules_addendum.json", payload)
    print(f"wrote {config.shown(path)}")


if __name__ == "__main__":
    main()
