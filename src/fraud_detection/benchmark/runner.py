"""Run the benchmark described by a TOML config and write results plus a reproducibility manifest.

Within each dataset: for every split (temporal, temporal_grouped, random) and feature set (native, common) and seed,
train on train, choose the cost-optimal threshold on validation, fit an isotonic calibrator on the separate
calibration partition, and evaluate once on the frozen test partition.

Across datasets (pairs from the config, on the temporal split, on the common features both datasets really have):
  1. A -> A and 2. B -> B: within-dataset baselines on the shared features.
  3. A -> B, target-adapted: A's model, threshold and calibrator re-fitted on B's validation and calibration labels.
  4. A + B: one model on both training sets, adapted to each target.
  5. A -> B, zero-shot: A's model, A's threshold, A's calibrator; nothing from B.
  6. Fine-tuning: A's model continued (more boosting rounds) on a small labelled sample of B, against a model trained
     on that sample alone.
A pair with no shared feature is not run; the compatibility guard's refusal is recorded instead.
"""

import json
import platform
import subprocess
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from fraud_detection import config
from fraud_detection.benchmark import features, loaders, metrics, registry, schema, splits
from fraud_detection.evaluate import tune_threshold

RESULTS_DIR = config.ROOT / "benchmarks" / "results"
DAY, MONTH = 86400.0, 30 * 86400.0
MIN_FRAUDS = {"train": 30, "val": 10, "cal": 10, "test": 30}  # below this a split is reported as underpowered


def load_config(path) -> dict:
    path = Path(path)
    cfg = tomllib.loads(path.read_text())
    cfg["_path"] = str(path.relative_to(config.ROOT)) if path.is_relative_to(config.ROOT) else str(path)
    cfg["_text"] = path.read_text()
    return cfg


def git_state() -> dict:
    def run(*args):
        try:
            out = subprocess.check_output(["git", *args], cwd=config.ROOT, text=True, stderr=subprocess.DEVNULL)
            return out.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unknown"
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src"))}


# ------------------------------------------------------------------------------------------------ models
def make_model(cfg: dict, seed: int, warm: bool = False) -> HistGradientBoostingClassifier:
    m = cfg["model"]
    return HistGradientBoostingClassifier(
        learning_rate=m.get("learning_rate", 0.1), max_leaf_nodes=m.get("max_leaf_nodes", 31),
        max_iter=m.get("max_iter", 200), min_samples_leaf=m.get("min_samples_leaf", 20),
        l2_regularization=m.get("l2_regularization", 0.0), class_weight=m.get("class_weight", "balanced"),
        early_stopping=False if warm else m.get("early_stopping", True), random_state=seed, warm_start=warm)


def fit_and_score(model, X_tr, y_tr, X_val, y_val, X_cal, y_cal, X_te, y_te, cost) -> dict:
    model.fit(X_tr, y_tr)
    return adapt_and_score(model, X_val, y_val, X_cal, y_cal, X_te, y_te, cost)


def adapt_and_score(model, X_val, y_val, X_cal, y_cal, X_te, y_te, cost, threshold=None, calibrator=None) -> dict:
    """Threshold from validation and calibrator from the calibration partition, unless given (zero-shot)."""
    if threshold is None:
        threshold, _ = tune_threshold(y_val, model.predict_proba(X_val)[:, 1], cost["fn"], cost["fp"])
    if calibrator is None:
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        calibrator.fit(model.predict_proba(X_cal)[:, 1], y_cal)
    p = model.predict_proba(X_te)[:, 1]
    out = metrics.evaluate(y_te, p, calibrator.predict(p), threshold, cost["fn"], cost["fp"])
    pred05 = p >= 0.5
    out["cost_at_0.5"] = float(cost["fn"] * ((~pred05) & (y_te == 1)).sum() + cost["fp"] * (pred05 & (y_te == 0)).sum())
    out["_p"], out["_threshold"], out["_calibrator"] = p, threshold, calibrator
    return out


def paired_cis(y, p, p_cal, threshold, t, cost, n_boot: int, seed: int = 0) -> dict:
    """95% bootstrap intervals for the paired differences the trust conclusions are about, on one test set:
    Brier calibrated - raw, cost at the tuned threshold - cost at 0.5, selective risk at 95% - at 100% coverage, and
    PR-AUC late half - early half of the test window (each half resampled within itself)."""
    rng = np.random.default_rng(seed)
    y, p, p_cal, t = map(np.asarray, (y, p, p_cal, t))
    t_cal = cost["fp"] / (cost["fn"] + cost["fp"])
    early, late = np.flatnonzero(t <= np.median(t)), np.flatnonzero(t > np.median(t))
    out = {"brier_delta": [], "cost_delta": [], "risk_delta": [], "late_minus_early": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yb, pb, cb = y[i], p[i], p_cal[i]
        out["brier_delta"].append(np.mean((cb - yb) ** 2) - np.mean((pb - yb) ** 2))
        def c(thr, yb=yb, pb=pb):
            return cost["fn"] * ((pb < thr) & (yb == 1)).sum() + cost["fp"] * ((pb >= thr) & (yb == 0)).sum()
        out["cost_delta"].append(c(threshold) - c(0.5))
        s = metrics.selective(yb, cb, t_cal, (1.0, 0.95))
        out["risk_delta"].append(s["risk_at_0.95"] - s["risk_at_1.00"])
        ie, il = rng.choice(early, len(early)), rng.choice(late, len(late))
        if 0 < y[ie].sum() < len(ie) and 0 < y[il].sum() < len(il):
            out["late_minus_early"].append(metrics.average_precision_score(y[il], p[il])
                                           - metrics.average_precision_score(y[ie], p[ie]))
    return {f"{k}_ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
            for k, v in out.items()}


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ------------------------------------------------------------------------------------------------ within-dataset
def split_spec(name: str, dcfg: dict) -> splits.SplitSpec:
    if name == "random":
        return splits.SplitSpec("random", "random", seed=0)
    common = {"gap": float(dcfg.get("gap_days", 0)) * DAY}
    if "time_boundaries_months" in dcfg:
        common["time_boundaries"] = tuple(float(m) * MONTH for m in dcfg["time_boundaries_months"])
    if name == "temporal":
        return splits.SplitSpec("temporal", "temporal", **common)
    if name == "temporal_grouped":
        return splits.SplitSpec("temporal_grouped", "temporal_grouped", group=dcfg.get("group", "dst_id"), **common)
    raise ValueError(name)


def prepare(key: str, dcfg: dict, frozen_path, refreeze: bool) -> dict:
    spec = registry.get(key)
    df = loaders.load(key, **dcfg.get("params", {}))
    checks = schema.validate_or_raise(df, key)
    fp = schema.content_fingerprint(df)
    Xn, native_schema = features.native(df, spec)
    prepared = {"spec": spec, "df": df, "fingerprint": fp, "checks": checks, "native": (Xn, native_schema),
                "splits": {}}
    for name in dcfg.get("splits", spec.default_splits):
        sspec = split_spec(name, dcfg)
        try:
            parts = splits.make_split(df, sspec)
        except ValueError as e:
            prepared["splits"][name] = {"skipped": str(e)}
            continue
        splits.assert_disjoint(parts)
        desc = splits.describe(df, parts)
        short = [p for p, k in MIN_FRAUDS.items() if desc[p]["frauds"] < k]
        if short:
            prepared["splits"][name] = {"skipped": f"too few frauds in {short}", "describe": desc}
            continue
        frozen = splits.check_frozen(key, fp, sspec, desc, refreeze=refreeze, path=frozen_path)
        ref = df["amount"].to_numpy()[parts["train"]]
        Xc = features.common(df, spec, ref)
        prepared["splits"][name] = {"spec": sspec, "parts": parts, "describe": desc, "frozen": frozen["status"],
                                    "common": Xc}
    return prepared


def run_dataset(prep: dict, cfg: dict, log) -> list[dict]:
    spec, df = prep["spec"], prep["df"]
    y = df["label"].to_numpy()
    t = df["event_time"].to_numpy()
    rows = []
    for split_name, s in prep["splits"].items():
        if "skipped" in s:
            rows.append({"dataset": spec.key, "nature": spec.nature, "split": split_name, "skipped": s["skipped"]})
            continue
        P = s["parts"]
        avail = features.available_common(s["common"])
        sets = [("native", prep["native"][0], prep["native"][1])]
        if avail:
            cs = features.common_schema(avail, (spec.key,))
            sets.append(("common", s["common"], cs))
        for fs_name, X, fschema in sets:
            M = schema.align(X, fschema)
            for seed in cfg["seeds"]:
                t0 = time.time()
                r = fit_and_score(make_model(cfg, seed), M[P["train"]], y[P["train"]], M[P["val"]], y[P["val"]],
                                  M[P["cal"]], y[P["cal"]], M[P["test"]], y[P["test"]], cfg["cost"])
                te = P["test"]
                half = np.median(t[te])
                early, late = te[t[te] <= half], te[t[te] > half]
                for nm, idx in (("early", early), ("late", late)):
                    m = np.isin(te, idx)
                    r[f"pr_auc_test_{nm}"] = (float(metrics.average_precision_score(y[idx], r["_p"][m]))
                                              if 0 < y[idx].sum() < len(idx) else float("nan"))
                if seed == cfg["seeds"][0]:
                    r["pr_auc_ci95"] = metrics.bootstrap_ci(y[te], r["_p"], metrics.average_precision_score,
                                                            cfg.get("bootstrap", 200))
                    r.update(paired_cis(y[te], r["_p"], r["_calibrator"].predict(r["_p"]), r["_threshold"], t[te],
                                        cfg["cost"], cfg.get("bootstrap", 200)))
                row = {"dataset": spec.key, "nature": spec.nature, "split": split_name, "featureset": fs_name,
                       "schema": fschema.name, "schema_fingerprint": fschema.fingerprint, "seed": seed,
                       "seconds": round(time.time() - t0, 1), **_strip(r)}
                rows.append(row)
                log(f"  {spec.key:18s} {split_name:17s} {fs_name:7s} seed {seed}: PR-AUC {row['pr_auc']:.4f} "
                    f"recall {row['recall']:.3f} precision {row['precision']:.3f} ({row['seconds']}s)")
    return rows


# ------------------------------------------------------------------------------------------------ cross-dataset
def _sub(prep: dict, split_name: str, cols) -> dict | None:
    s = prep["splits"].get(split_name)
    if not s or "skipped" in s:
        return None
    Xc = s["common"].loc[:, list(cols)].to_numpy(dtype=float)
    y = prep["df"]["label"].to_numpy()
    return {p: (Xc[idx], y[idx]) for p, idx in s["parts"].items()}


def run_transfer(pa: dict, pb: dict, cfg: dict, log) -> list[dict]:
    tcfg = cfg.get("transfer", {})
    split_name = tcfg.get("split", "temporal")
    a, b = pa["spec"].key, pb["spec"].key
    rows, base = [], {"source": a, "target": b, "source_nature": pa["spec"].nature, "target_nature": pb["spec"].nature}
    sa, sb = pa["splits"].get(split_name, {}), pb["splits"].get(split_name, {})
    if "common" not in sa or "common" not in sb:
        return [{**base, "experiment": "not run", "reason": f"split {split_name} unavailable"}]
    av_a, av_b = features.available_common(sa["common"]), features.available_common(sb["common"])
    shared = [c for c in av_a if c in av_b]
    schema_a, schema_b = features.common_schema(av_a, (a,)), features.common_schema(av_b, (b,))
    if not shared:
        try:
            schema.check_compatible(schema_a, schema_b)
            msg = "unexpectedly compatible"
        except schema.IncompatibleFeatureSchema as e:
            msg = str(e)
        return [{**base, "experiment": "not run", "reason": "no shared feature", "guard": msg,
                 "source_features": list(av_a), "target_features": list(av_b)}]
    fs = features.common_schema(shared, (a, b))
    base.update({"schema": fs.name, "schema_fingerprint": fs.fingerprint, "shared_features": shared,
                 "dropped_from_source": [c for c in av_a if c not in shared],
                 "dropped_from_target": [c for c in av_b if c not in shared]})
    A, B = _sub(pa, split_name, shared), _sub(pb, split_name, shared)
    cost = cfg["cost"]
    for seed in cfg["seeds"]:
        def rec(exp, direction, r, seed=seed, **extra):
            rows.append({**base, "experiment": exp, "direction": direction, "seed": seed, **extra, **_strip(r)})
            log(f"  {a} <-> {b} {exp:24s} {direction:7s} seed {seed}: PR-AUC {r['pr_auc']:.4f} "
                f"(target prevalence {r['prevalence']:.4f})")
        for src, tgt, s_key, t_key in ((A, B, a, b), (B, A, b, a)):
            d = f"{s_key}->{t_key}"
            m_src = make_model(cfg, seed)
            own = fit_and_score(m_src, *src["train"], *src["val"], *src["cal"], *src["test"], cost)
            rec("1-2 within", f"{s_key}->{s_key}", own)
            rec("3 transfer, target-adapted", d, adapt_and_score(m_src, *tgt["val"], *tgt["cal"], *tgt["test"], cost))
            rec("5 transfer, zero-shot", d, adapt_and_score(m_src, *tgt["val"], *tgt["cal"], *tgt["test"], cost,
                                                             threshold=own["_threshold"],
                                                             calibrator=own["_calibrator"]))
            for frac in tcfg.get("finetune_fractions", []):
                rng = np.random.default_rng(seed)
                Xt, yt = tgt["train"]
                k = max(int(frac * len(yt)), 50)
                idx = np.sort(rng.choice(len(yt), size=min(k, len(yt)), replace=False))
                if yt[idx].sum() < 2 or np.isnan(Xt[idx]).all(axis=0).any():
                    rows.append({**base, "experiment": "6 skipped", "direction": d, "seed": seed,
                                 "finetune_fraction": frac, "reason": "sample has < 2 frauds or an all-missing column"})
                    continue
                small = make_model(cfg, seed)
                rec("6 target-only small", d, fit_and_score(small, Xt[idx], yt[idx], *tgt["val"], *tgt["cal"],
                                                            *tgt["test"], cost), finetune_fraction=frac,
                    finetune_rows=int(len(idx)), finetune_frauds=int(yt[idx].sum()))
                warm = make_model(cfg, seed, warm=True)
                warm.fit(*src["train"])
                warm.set_params(max_iter=warm.max_iter + tcfg.get("finetune_rounds", 100))
                warm.fit(Xt[idx], yt[idx])
                rec("6 source + fine-tune", d, adapt_and_score(warm, *tgt["val"], *tgt["cal"], *tgt["test"], cost),
                    finetune_fraction=frac, finetune_rows=int(len(idx)), finetune_frauds=int(yt[idx].sum()))
                # stacking: the source model's score as one more input to a model trained on the target sample
                def with_score(X, m=m_src):
                    return np.column_stack([X, m.predict_proba(X)[:, 1]])
                stacked = make_model(cfg, seed)
                rec("6 target + source score", d,
                    fit_and_score(stacked, with_score(Xt[idx]), yt[idx], with_score(tgt["val"][0]), tgt["val"][1],
                                  with_score(tgt["cal"][0]), tgt["cal"][1], with_score(tgt["test"][0]),
                                  tgt["test"][1], cost),
                    finetune_fraction=frac, finetune_rows=int(len(idx)), finetune_frauds=int(yt[idx].sum()))
        both = make_model(cfg, seed)
        both.fit(np.vstack([A["train"][0], B["train"][0]]), np.concatenate([A["train"][1], B["train"][1]]))
        rec("4 pooled A+B", f"->{b}", adapt_and_score(both, *B["val"], *B["cal"], *B["test"], cost))
        rec("4 pooled A+B", f"->{a}", adapt_and_score(both, *A["val"], *A["cal"], *A["test"], cost))
    return rows


# ------------------------------------------------------------------------------------------------ entry point
def run(config_path, refreeze: bool = False, only: list[str] | None = None, log=print) -> Path:
    cfg = load_config(config_path)
    out_dir = Path(cfg.get("results_dir", RESULTS_DIR / cfg["name"]))
    if not out_dir.is_absolute():
        out_dir = config.ROOT / out_dir
    frozen_path = Path(cfg.get("frozen_path", splits.FROZEN_PATH))
    if not frozen_path.is_absolute():
        frozen_path = config.ROOT / frozen_path
    started = datetime.now(UTC).isoformat(timespec="seconds")
    manifest = {"config_path": cfg["_path"], "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                "config_text": cfg["_text"], "code": git_state(), "started": started,
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "pandas": pd.__version__, "sklearn": sklearn.__version__},
                "seeds": cfg["seeds"], "training": cfg["model"],
                "evaluation": {"cost": cfg["cost"], "bootstrap": cfg.get("bootstrap", 200),
                               "fixed_precision": metrics.FIXED_PRECISION, "fixed_recall": metrics.FIXED_RECALL,
                               "coverages": metrics.COVERAGES, "threshold": "cost-optimal on validation",
                               "calibration": "isotonic on the calibration partition"},
                "datasets": {}, "feature_schemas": {}, "splits": {}}
    prepared, rows = {}, []
    for key, dcfg in cfg["datasets"].items():
        if only and key not in only:
            continue
        spec = registry.get(key)
        entry = {"nature": spec.nature, "access": spec.access, "license": spec.license, "source": spec.source_url}
        if not spec.available():
            entry["status"] = f"unavailable ({spec.access}); no results produced"
            manifest["datasets"][key] = entry
            log(f"{key}: unavailable ({spec.access}), skipped")
            continue
        log(f"{key}: loading")
        prep = prepare(key, dcfg, frozen_path, refreeze)
        prepared[key] = prep
        lock = loaders._lock().get(key)
        entry.update({"status": "run", "content_fingerprint": prep["fingerprint"], "rows": int(len(prep["df"])),
                      "frauds": int(prep["df"]["label"].sum()), "params": dcfg.get("params", {}),
                      "download": lock, "warnings": prep["checks"]["warnings"]})
        manifest["datasets"][key] = entry
        manifest["feature_schemas"][prep["native"][1].name] = prep["native"][1].to_dict()
        for name, s in prep["splits"].items():
            sd = {"skipped": s["skipped"]} if "skipped" in s else {
                "spec": s["spec"].to_dict(), "describe": s["describe"], "frozen": s["frozen"],
                "common_available": list(features.available_common(s["common"]))}
            manifest["splits"][f"{key}/{name}"] = sd
            if "common" in s and features.available_common(s["common"]):
                cs = features.common_schema(features.available_common(s["common"]), (key,))
                manifest["feature_schemas"][cs.name] = cs.to_dict()
        rows += run_dataset(prep, cfg, log)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(out_dir / "within.json", orient="records", indent=1)  # saved before transfer starts
    transfer = []
    for a, b in cfg.get("transfer", {}).get("pairs", []):
        if a in prepared and b in prepared:
            log(f"transfer {a} <-> {b}")
            try:
                transfer += run_transfer(prepared[a], prepared[b], cfg, log)
            except Exception as e:  # noqa: BLE001 - record the failure, keep the other pairs
                transfer.append({"source": a, "target": b, "experiment": "not run",
                                 "reason": f"error: {type(e).__name__}: {e}"})
                log(f"transfer {a} <-> {b} failed: {e}")
        else:
            missing = [k for k in (a, b) if k not in prepared]
            transfer.append({"source": a, "target": b, "experiment": "not run",
                             "reason": f"dataset unavailable: {missing}"})
    manifest["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(out_dir / "within.json", orient="records", indent=1)
    pd.DataFrame(transfer).to_json(out_dir / "transfer.json", orient="records", indent=1)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    log(f"wrote {out_dir}")
    return out_dir
