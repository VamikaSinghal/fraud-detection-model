"""A17 (research novelty) experiment N1: is benchmark conclusion C3 a finding or a consequence of the training choice?

C3 in reports/benchmark_datasets.md says "isotonic calibration on a held-out split improves Brier" and holds on all
four datasets; the README calls it "robust everywhere, including on real data". The benchmark trains every model
with class_weight="balanced". A model fitted with class weights w1 / w0 = n0 / n1 estimates the reweighted posterior
    q(x) = r p(x) / (r p(x) + 1 - p(x)),  r = n0 / n1,
not p(x), so its raw score is miscalibrated by construction and the textbook prior-shift correction
    p(x) = q / (q + r (1 - q))
(Elkan 2001; Saerens, Latinne & Decaestecker 2002; Dal Pozzolo et al. 2015 for undersampling) is expected to undo
much of it without any calibration labels. (Measured: about half of the isotonic Brier gain on ULB and
synthetic_paysim and nearly all of it on BAF and handbook_sim, with isotonic still significantly better in every
run; docs/research_novelty_audit.md section 5.1.) This script measures, on the benchmark's own frozen temporal test
partitions:

  A  the benchmark model (class_weight="balanced"):  raw q, isotonic on the calibration partition (= C3), and the
     label-free prior correction above (uses only the training class counts);
  B  the same configuration with class_weight=None:  raw p and isotonic on the calibration partition. With the
     benchmark's early stopping this model can stop after a handful of rounds (11 on ULB in a trial run), so
  B2 is the same unweighted model with early stopping off and the config's max_iter rounds; B2 is the comparator
     for "does isotonic help a model that was not reweighted?".
  B3 is a diagnostic: the unweighted model with the benchmark's early stopping and l2_regularization=1.0 instead of
     0. At 0.1-0.2% prevalence the unweighted Newton steps of gradient boosting have tiny hessians; if B and B2 fail
     because of that rather than because weighting is needed, a little L2 regularization should recover them. It is
     one untuned setting (1.0, XGBoost's default lambda), not a search, and it was added after B and B2 were seen to
     fail on test; validation PR-AUC and Brier are recorded for every variant so it can be judged without test.

Every difference is a paired bootstrap over test rows (the same resamples for every contrast). It also checks
whether C6 ("abstaining on the 5% least certain lowers the error rate") can be predicted from the calibrated
probabilities alone, with no test labels: if it can, C6 restates calibration rather than adding evidence. For C5
("a cost-tuned threshold beats 0.5") it adds two label-free thresholds: the Bayes threshold on the reweighted raw
scale, r t / (r t + 1 - t) with t = c_fp / (c_fn + c_fp), and the Bayes threshold t applied to the calibrated
probability (the rule the main pipeline deploys).

Run one dataset per process (memory), from the worktree root:
    $PY scripts/sprint/a17-novelty/calibration_by_construction.py --dataset ulb_creditcard --seeds 0 1 2 --record
Writes experiments/results/a17-novelty/calibration_by_construction_v2/<dataset>.seeds<k-...>.json. Nothing in models/,
reports/ or benchmarks/ is written: the frozen test partition is checked read-only against
benchmarks/frozen_splits.json.
"""

import argparse
import copy
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.benchmark import features, loaders, metrics, registry, runner, schema, splits
from fraud_detection.evaluate import tune_threshold

# v2 adds the B3 diagnostic and the calibrated-probability Bayes threshold; the quantities v1 (commit 0f47709) also
# computed are deterministic and identical between the two
OUT_DIR = config.ROOT / "experiments" / "results" / "a17-novelty" / "calibration_by_construction_v2"
CONFIG = config.ROOT / "benchmarks" / "configs" / "benchmark.toml"
EPS = 1e-7  # the benchmark's log-loss clip (metrics.evaluate)


def prior_correct(q: np.ndarray, ratio: float) -> np.ndarray:
    """Undo class weighting w1/w0 = ratio: p = q / (q + ratio * (1 - q)). Monotone, so ranking is unchanged."""
    q = np.asarray(q, dtype=float)
    return q / (q + ratio * (1.0 - q))


def row_losses(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    pc = np.clip(p, EPS, 1 - EPS)
    return {"brier": (p - y) ** 2, "logloss": -(y * np.log(pc) + (1 - y) * np.log(1 - pc))}


def expected_selective_risk(p_cal: np.ndarray, threshold: float, coverages=(1.0, 0.95)) -> dict:
    """Label-free prediction of metrics.selective's risk: if p_cal is calibrated, a row decided as fraud
    (p >= t) is an error with probability 1 - p, a row decided as legit with probability p. Same ordering and
    coverage rule as metrics.selective."""
    p = np.asarray(p_cal, dtype=float)
    e = np.where(p >= threshold, 1.0 - p, p)
    order = np.argsort(-np.abs(p - threshold), kind="stable")
    cum = np.cumsum(e[order]) / np.arange(1, len(e) + 1)
    return {f"risk_at_{c:.2f}": float(cum[max(int(np.ceil(c * len(e))) - 1, 0)]) for c in coverages}


def paired_bootstrap(per_row: dict, contrasts: dict, n_boot: int, seed: int) -> dict:
    """Mean difference and 95% percentile interval for each contrast (a, b) = mean(a) - mean(b), all contrasts on
    the same row resamples."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(per_row.values())))
    point = {k: float(per_row[a].mean() - per_row[b].mean()) for k, (a, b) in contrasts.items()}
    draws = {k: np.empty(n_boot) for k in contrasts}
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        means = {}
        for k, (a, b) in contrasts.items():
            for name in (a, b):
                if name not in means:
                    means[name] = per_row[name][idx].mean()
            draws[k][i] = means[a] - means[b]
    return {k: {"delta": point[k], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "excludes_zero": bool(np.percentile(v, 2.5) > 0 or np.percentile(v, 97.5) < 0)}
            for k, v in draws.items()}


def verify_frozen(key: str, split_name: str, fingerprint: str, desc: dict) -> dict:
    frozen = json.loads(splits.FROZEN_PATH.read_text())
    entry = frozen.get(f"{key}/{split_name}")
    if entry is None:
        raise SystemExit(f"{key}/{split_name} has no frozen record; refusing to run on an unfrozen test set")
    ok = entry["test"]["row_hash"] == desc["test"]["row_hash"] and entry["data_fingerprint"] == fingerprint
    if not ok:
        raise SystemExit(f"{key}/{split_name}: test partition or data differs from benchmarks/frozen_splits.json")
    return {"test_row_hash": desc["test"]["row_hash"], "data_fingerprint": fingerprint, "matches_frozen": True}


def benchmark_reference(key: str, split_name: str) -> dict:
    """The benchmark's own recorded Brier values, to confirm this script reproduces its pipeline."""
    import pandas as pd

    w = pd.read_json(config.ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json")
    w = w[(w.dataset == key) & (w.split == split_name) & (w.featureset == "native")]
    return {int(r.seed): {"brier_raw": float(r.brier_raw), "brier_cal": float(r.brier_cal), "pr_auc": float(r.pr_auc)}
            for r in w.itertuples()}


def run(key: str, seeds, n_boot: int, split_name: str = "temporal") -> dict:
    t0 = time.time()
    cfg = runner.load_config(CONFIG)
    dcfg = cfg["datasets"][key]
    spec = registry.get(key)
    df = loaders.load(key, **dcfg.get("params", {}))
    fingerprint = schema.content_fingerprint(df)
    sspec = runner.split_spec(split_name, dcfg)
    parts = splits.make_split(df, sspec)
    splits.assert_disjoint(parts)
    desc = splits.describe(df, parts)
    frozen = verify_frozen(key, split_name, fingerprint, desc)
    X, fschema = features.native(df, spec)
    M = schema.align(X, fschema)
    y = df["label"].to_numpy().astype(int)
    del X, df
    P = {p: (M[idx], y[idx]) for p, idx in parts.items()}
    del M
    n0, n1 = int((P["train"][1] == 0).sum()), int((P["train"][1] == 1).sum())
    ratio = n0 / n1
    t_cal = cfg["cost"]["fp"] / (cfg["cost"]["fn"] + cfg["cost"]["fp"])
    cfg_b = copy.deepcopy(cfg)
    cfg_b["model"]["class_weight"] = None
    cfg_b2 = copy.deepcopy(cfg_b)
    cfg_b2["model"]["early_stopping"] = False
    cfg_b3 = copy.deepcopy(cfg_b)
    cfg_b3["model"]["l2_regularization"] = 1.0
    y_te = P["test"][1]
    out = {"dataset": key, "nature": spec.nature, "split": split_name, "featureset": "native",
           "schema": fschema.name, "n_features": len(fschema.columns), "frozen": frozen,
           "test_prevalence": float(y_te.mean()),
           "partitions": {p: {"rows": int(len(v[1])), "frauds": int(v[1].sum())} for p, v in P.items()},
           "train_class_ratio_n0_over_n1": ratio, "decision_threshold_calibrated": t_cal,
           "benchmark_reference": benchmark_reference(key, split_name), "seeds": {}}
    c_fn, c_fp = cfg["cost"]["fn"], cfg["cost"]["fp"]
    bayes_raw = ratio * t_cal / (ratio * t_cal + 1 - t_cal)  # p >= t_cal on the reweighted scale, no labels needed
    out["bayes_threshold_on_raw_scale"] = bayes_raw
    for seed in seeds:
        variants, pr, thresholds = {}, {}, {}
        for tag, c in (("A", cfg), ("B", cfg_b), ("B2", cfg_b2), ("B3", cfg_b3)):
            model = runner.make_model(c, seed)
            model.fit(*P["train"])
            p_cal_part = model.predict_proba(P["cal"][0])[:, 1]
            p_te = model.predict_proba(P["test"][0])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal_part, P["cal"][1])
            variants[f"{tag}_raw"] = p_te
            variants[f"{tag}_iso"] = iso.predict(p_te)
            pr[tag] = float(average_precision_score(y_te, p_te))
            pr[f"{tag}_n_iter"] = int(model.n_iter_)
            p_val = model.predict_proba(P["val"][0])[:, 1]
            # validation numbers, so a variant's merit can be judged without the test split
            pr[f"{tag}_val_pr_auc"] = float(average_precision_score(P["val"][1], p_val))
            pr[f"{tag}_val_brier_raw"] = float(np.mean((p_val - P["val"][1]) ** 2))
            if tag == "A":  # C5: the benchmark tunes the raw-score threshold on validation and compares it with 0.5
                thresholds["tuned"], _ = tune_threshold(P["val"][1], p_val, c_fn, c_fp)
        variants["A_corr"] = prior_correct(variants["A_raw"], ratio)
        per_row = {}
        for name, p in variants.items():
            for loss, v in row_losses(y_te, p).items():
                per_row[f"{loss}:{name}"] = v
        thresholds.update({"0.5": 0.5, "bayes": bayes_raw})
        for name, thr in thresholds.items():
            flag = variants["A_raw"] >= thr
            per_row[f"cost:{name}"] = c_fn * ((~flag) & (y_te == 1)) + c_fp * (flag & (y_te == 0))
        flag = variants["A_iso"] >= t_cal  # calibrated probability against the Bayes threshold, as predict.decide
        per_row["cost:calibrated_bayes"] = c_fn * ((~flag) & (y_te == 1)) + c_fp * (flag & (y_te == 0))
        thresholds["calibrated_bayes"] = t_cal
        summary = {name: {"brier": float(per_row[f"brier:{name}"].mean()),
                          "logloss": float(per_row[f"logloss:{name}"].mean()),
                          "mean_prob": float(np.mean(p))} for name, p in variants.items()}
        contrasts = {}
        for loss in ("brier", "logloss"):
            contrasts[f"{loss}: A_iso - A_raw (benchmark C3)"] = (f"{loss}:A_iso", f"{loss}:A_raw")
            contrasts[f"{loss}: A_corr - A_raw (label-free correction)"] = (f"{loss}:A_corr", f"{loss}:A_raw")
            contrasts[f"{loss}: A_iso - A_corr (what isotonic adds beyond it)"] = (f"{loss}:A_iso", f"{loss}:A_corr")
            contrasts[f"{loss}: B_iso - B_raw (isotonic on an unweighted, early-stopped model)"] = (
                f"{loss}:B_iso", f"{loss}:B_raw")
            contrasts[f"{loss}: B2_iso - B2_raw (isotonic on an unweighted model)"] = (f"{loss}:B2_iso",
                                                                                     f"{loss}:B2_raw")
            contrasts[f"{loss}: B2_raw - A_iso (unweighted raw vs benchmark calibrated)"] = (f"{loss}:B2_raw",
                                                                                           f"{loss}:A_iso")
        contrasts["cost: tuned - 0.5 (benchmark C5, per row)"] = ("cost:tuned", "cost:0.5")
        contrasts["cost: bayes - tuned (label-free threshold vs validation-tuned, per row)"] = ("cost:bayes",
                                                                                              "cost:tuned")
        contrasts["cost: bayes - 0.5 (per row)"] = ("cost:bayes", "cost:0.5")
        contrasts["cost: calibrated_bayes - tuned (calibrated p >= t vs validation-tuned raw threshold, per row)"] = (
            "cost:calibrated_bayes", "cost:tuned")
        for loss in ("brier", "logloss"):
            contrasts[f"{loss}: B3_iso - B3_raw (isotonic on an L2-regularized unweighted model)"] = (
                f"{loss}:B3_iso", f"{loss}:B3_raw")
            contrasts[f"{loss}: B3_raw - A_iso (regularized unweighted raw vs benchmark calibrated)"] = (
                f"{loss}:B3_raw", f"{loss}:A_iso")
        boot = paired_bootstrap(per_row, contrasts, n_boot, seed=1000 + seed)
        share = {}
        for loss in ("brier", "logloss"):
            gain_iso = summary["A_raw"][loss] - summary["A_iso"][loss]
            gain_corr = summary["A_raw"][loss] - summary["A_corr"][loss]
            share[loss] = gain_corr / gain_iso if gain_iso else None
        observed = metrics.selective(y_te, variants["A_iso"], t_cal, (1.0, 0.95))
        predicted = expected_selective_risk(variants["A_iso"], t_cal)
        n_te = len(y_te)
        out["seeds"][seed] = {
            "summary": summary, "pr_auc": pr, "paired_bootstrap": boot,
            "c5_thresholds": {"thresholds": thresholds,
                              "total_cost": {k: float(per_row[f"cost:{k}"].sum()) for k in thresholds},
                              "total_cost_delta_ci95": {k: [n_te * v for v in b["ci95"]] for k, b in boot.items()
                                                        if k.startswith("cost:")}},
            "share_of_isotonic_gain_from_label_free_correction": share,
            "c6_selective_risk": {"observed": observed, "predicted_from_calibrated_probabilities": predicted,
                                  "observed_delta": observed["risk_at_0.95"] - observed["risk_at_1.00"],
                                  "predicted_delta": predicted["risk_at_0.95"] - predicted["risk_at_1.00"]},
        }
        ref = out["benchmark_reference"].get(seed)
        if ref:
            out["seeds"][seed]["reproduces_benchmark"] = {
                "brier_raw_abs_diff": abs(ref["brier_raw"] - summary["A_raw"]["brier"]),
                "brier_cal_abs_diff": abs(ref["brier_cal"] - summary["A_iso"]["brier"]),
                "pr_auc_abs_diff": abs(ref["pr_auc"] - pr["A"])}
        print(f"{key} seed {seed}: Brier A raw {summary['A_raw']['brier']:.5f} iso {summary['A_iso']['brier']:.5f} "
              f"corr {summary['A_corr']['brier']:.5f} | B2 raw {summary['B2_raw']['brier']:.5f} "
              f"iso {summary['B2_iso']['brier']:.5f} | B3 raw {summary['B3_raw']['brier']:.5f} "
              f"iso {summary['B3_iso']['brier']:.5f} | PR-AUC A {pr['A']:.3f} B {pr['B']:.3f} B2 {pr['B2']:.3f} "
              f"B3 {pr['B3']:.3f} (rounds {pr['A_n_iter']}/{pr['B_n_iter']}/{pr['B2_n_iter']}/{pr['B3_n_iter']})",
              flush=True)
    out["n_boot"] = n_boot
    out["runtime_s"] = round(time.time() - t0, 1)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20), 1)  # bytes on macOS
    return out


def headline(res: dict) -> tuple[dict, dict]:
    """Scalar metrics (means over seeds) and seed-0 intervals for the provenance registry."""
    s = res["seeds"]
    keys = sorted(s)
    m = {}
    for v in ("A_raw", "A_iso", "A_corr", "B_raw", "B_iso", "B2_raw", "B2_iso", "B3_raw", "B3_iso"):
        for loss in ("brier", "logloss"):
            m[f"{loss}_{v}"] = float(np.mean([s[k]["summary"][v][loss] for k in keys]))
    for tag in ("A", "B", "B2", "B3"):
        m[f"pr_auc_{tag}"] = float(np.mean([s[k]["pr_auc"][tag] for k in keys]))
        m[f"val_pr_auc_{tag}"] = float(np.mean([s[k]["pr_auc"][f"{tag}_val_pr_auc"] for k in keys]))
        m[f"rounds_{tag}"] = float(np.mean([s[k]["pr_auc"][f"{tag}_n_iter"] for k in keys]))
    for loss in ("brier", "logloss"):
        m[f"share_{loss}_gain_label_free"] = float(np.mean(
            [s[k]["share_of_isotonic_gain_from_label_free_correction"][loss] for k in keys]))
    m["c6_observed_delta"] = float(np.mean([s[k]["c6_selective_risk"]["observed_delta"] for k in keys]))
    m["c6_predicted_delta"] = float(np.mean([s[k]["c6_selective_risk"]["predicted_delta"] for k in keys]))
    for thr in ("0.5", "tuned", "bayes", "calibrated_bayes"):
        m[f"c5_cost_{thr}"] = float(np.mean([s[k]["c5_thresholds"]["total_cost"][thr] for k in keys]))
    m["bayes_threshold_raw_scale"] = res["bayes_threshold_on_raw_scale"]
    m["test_frauds"] = res["partitions"]["test"]["frauds"]
    k0 = keys[0]
    ci = {}
    n_te = res["partitions"]["test"]["rows"]
    for name, b in s[k0]["paired_bootstrap"].items():
        loss, rest = name.split(": ", 1)
        scale = n_te if loss == "cost" else 1  # cost contrasts as total test cost, like the benchmark's C5
        ci[f"{loss}:{rest.split(' (')[0].replace(' ', '')}:seed{k0}"] = [scale * v for v in b["ci95"]]
    return m, ci


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=["synthetic_paysim", "handbook_sim", "ulb_creditcard",
                                                         "baf_base"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--record", action="store_true", help="also write a provenance record (fraud_detection.tracking)")
    a = ap.parse_args(argv)
    res = run(a.dataset, a.seeds, a.boot)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.dataset}.seeds{'-'.join(map(str, a.seeds))}.json"
    path.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"wrote {path} ({res['runtime_s']} s, peak RSS {res['peak_rss_mb']} MB)")
    if a.record:
        from fraud_detection import tracking

        m, ci = headline(res)
        variants = ("A balanced (benchmark), A_corr label-free prior correction, B unweighted (benchmark early "
                    "stopping), B2 unweighted without early stopping, B3 unweighted with l2_regularization=1.0")
        rec = tracking.record(
            f"calibration_by_construction_{a.dataset}", study="a17-novelty", dataset=a.dataset,
            dataset_fingerprint=res["frozen"]["data_fingerprint"], split="benchmark temporal split, frozen test",
            seeds=a.seeds, config={"benchmark_config": "benchmarks/configs/benchmark.toml", "n_boot": a.boot,
                                   "variants": variants},
            model="hist_gradient_boosting", metrics=m, ci=ci, runtime_s=res["runtime_s"], artifacts=[path],
            notes=f"{res['nature']} data; C3 re-analysis; frozen test hash {res['frozen']['test_row_hash']}")
        print(f"recorded {rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
