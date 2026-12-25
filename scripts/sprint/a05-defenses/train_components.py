"""Train (or load) every model the defense ablation needs for one training seed, and cache its scores.

The ablation (`ablation.py`) never trains anything: it composes decisions from cached scores. This script is the only
place a model is fitted. One `--part` per process keeps each run short and resumable; `run_all.py` runs the parts in
order and skips any whose output already exists.

    PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
    $PY scripts/sprint/a05-defenses/train_components.py --seed 42 --part base

Parts (each writes experiments/results/a05-defenses/cache/s<seed>_<part>.npz):

- base             the classifier (HGB, tuned params) with random_state=seed. Seed 42 is models/best.joblib itself
                   (verified identical to a refit: max |dp| = 0 on test; sanitiser_counts.py --refit-check records it).
- ensemble         5-member bootstrap ensemble (uncertainty.train_ensemble, seed=seed). Seed 42 is
                   models/ensemble.joblib, which the pipeline trained with the same call.
- ood              isolation forest + range envelope (ood.attach, random_state=seed). Cheap.
- hardened         adversarial.harden on all five attacks (seed 42 is models/hardened.joblib).
- loao_small       adversarial training on every attack except small_amounts.
- loao_family      adversarial training without combined and its two components (partial_drain, consistent_dest):
                   the only honest hold-out for `combined`, because combined = partial_drain + consistent_dest.
- temporal_base, temporal_hardened, temporal_ood
                   the same on the forward-in-time split of drift.temporal_split (train early, test late).
- poison           base model trained on the training split plus 1% label-flipped CASH_OUT copies (poison.craft_poison).
- sanitised_poison poison.sanitise applied to that poisoned training set, then refit.
- sanitised_clean  poison.sanitise applied to the clean training set, then refit (what the defence costs when there
                   is no attack).
- gate             release.measure / checks / decide for champion = base vs challenger = hardened, on the test split
                   (as the code does) and on the validation split (AUD-33 proposal). Needs base and hardened.

Every score array is the raw P(fraud) of a model on: the validation rows, the test rows, and each attacked copy of
the test frauds (adversarial.ATTACKS applied with np.random.default_rng(seed) in ATTACKS order, as
adversarial.recall_under_attack does, so seed 42 reproduces models/robustness.json).
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from fraud_detection import adversarial, config, drift, ood, poison, release, uncertainty
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, matrix, to_matrix
from fraud_detection.train import fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "experiments" / "results" / "a05-defenses" / "cache"
CANONICAL_SEED = config.SEED  # 42: the deployed artifacts were trained with it
POISON_DOSE = 0.01
LOAO = {"loao_small": ("small_amounts",),
        "loao_family": ("partial_drain", "consistent_dest", "combined")}


# ----------------------------------------------------------------------------------------------- data
def frames(split_kind: str = "random") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Raw (train, val, test) frames. `temporal` reproduces drift.main's split exactly."""
    parts = [pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test")]
    if split_kind == "random":
        return tuple(p.reset_index(drop=True) for p in parts)
    full = pd.concat(parts, ignore_index=True)
    return tuple(p.reset_index(drop=True) for p in drift.temporal_split(full))


def xy(df: pd.DataFrame, cols: list[str]):
    X, y = to_matrix(engineer(df))
    return X.reindex(columns=cols, fill_value=0), y


def attacked_sets(test: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """Each attack applied to the test frauds in order, one generator, as adversarial.recall_under_attack does."""
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    return {name: fn(frauds, rng) for name, fn in adversarial.ATTACKS.items()}


@lru_cache(maxsize=1)
def canonical() -> dict:
    return joblib.load(config.MODELS_DIR / "best.joblib")


def base_template(seed: int):
    m = clone(canonical()["model"])
    m.set_params(random_state=seed)
    return m


# ----------------------------------------------------------------------------------------------- scoring
def score_model(model, cols, X_val, X_te, attacked) -> dict[str, np.ndarray]:
    out = {"val": model.predict_proba(X_val)[:, 1], "test": model.predict_proba(X_te)[:, 1]}
    for name, df in attacked.items():
        out[f"att_{name}"] = model.predict_proba(matrix({"columns": cols}, df))[:, 1]
        if "attack_group" in df:
            out[f"grp_{name}"] = df["attack_group"].to_numpy()
    return out


def score_members(members, cols, X_val, X_te, attacked) -> dict[str, np.ndarray]:
    def P(X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in members])
    out = {"val": P(X_val), "test": P(X_te)}
    for name, df in attacked.items():
        out[f"att_{name}"] = P(matrix({"columns": cols}, df))
    return out


def score_ood(bundle_ood: dict, cols, X_val, X_te, attacked) -> dict[str, np.ndarray]:
    def both(X):
        X = X.astype(float)
        env = ood.range_violations(bundle_ood["bounds"], X).any(axis=1).to_numpy()
        return ood.ood_score(bundle_ood["detector"], X), env
    out = {"cutoff": np.array([bundle_ood["cutoff"]])}
    for key, X in (("val", X_val), ("test", X_te)):
        out[f"{key}_score"], out[f"{key}_env"] = both(X)
    for name, df in attacked.items():
        out[f"att_{name}_score"], out[f"att_{name}_env"] = both(matrix({"columns": cols}, df))
    return out


def harden_subset(bundle: dict, train: pd.DataFrame, val: pd.DataFrame, attacks, seed: int) -> dict:
    """adversarial.harden restricted to `attacks` (names in ATTACKS order). With every attack it is the same code
    path and the same random draws as adversarial.harden, so it reproduces models/hardened.joblib for seed 42."""
    rng = np.random.default_rng(seed)
    frauds = train[train[config.TARGET] == 1]
    augmented = [train] + [fn(frauds, rng).drop(columns=["attack_group"], errors="ignore")
                           for name, fn in adversarial.ATTACKS.items() if name in attacks]
    train_aug = pd.concat(augmented, ignore_index=True).sample(frac=1, random_state=seed)
    X_tr, y_tr = to_matrix(engineer(train_aug))
    X_val, y_val = to_matrix(engineer(val))
    X_tr = X_tr.reindex(columns=bundle["columns"], fill_value=0)
    X_val = X_val.reindex(columns=bundle["columns"], fill_value=0)
    model = clone(bundle["model"])
    fit(model, bundle["name"], X_tr, y_tr, X_val, y_val)
    thr, _ = tune_threshold(y_val, model.predict_proba(X_val)[:, 1])
    return {"name": bundle["name"], "model": model, "columns": bundle["columns"], "threshold": thr,
            "n_train": len(train_aug), "attacks": list(attacks)}


def save(name: str, arrays: dict, meta: dict):
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{name}.npz", **arrays)
    (CACHE / f"{name}.json").write_text(json.dumps(meta, indent=2, default=float))


def model_path(seed: int, part: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / f"s{seed}_{part}.joblib"


# ----------------------------------------------------------------------------------------------- parts
def run(seed: int, part: str):
    t0 = time.time()
    cols = canonical()["columns"]
    name = canonical()["name"]
    split_kind = "temporal" if part.startswith("temporal") else "random"
    train, val, test = frames(split_kind)
    X_tr, y_tr = xy(train, cols)
    X_val, y_val = xy(val, cols)
    X_te, _ = xy(test, cols)
    attacked = attacked_sets(test, seed)
    meta = {"seed": seed, "part": part, "split": split_kind, "n_train": len(train), "n_val": len(val),
            "n_test": len(test)}

    if part in ("base", "temporal_base"):
        if part == "base" and seed == CANONICAL_SEED:
            model = canonical()["model"]
            meta["source"] = "models/best.joblib"
        elif part == "temporal_base" and seed == CANONICAL_SEED and (config.MODELS_DIR / "temporal.joblib").exists():
            model = joblib.load(config.MODELS_DIR / "temporal.joblib")["model"]  # drift.main: same clone, same split
            meta["source"] = "models/temporal.joblib"
        else:
            model = base_template(seed)
            fit(model, name, X_tr, y_tr, X_val, y_val)
            meta["source"] = "fitted"
        meta["n_iter"] = int(model.n_iter_)
        bundle = {"name": name, "model": model, "columns": cols,
                  "threshold": tune_threshold(y_val.to_numpy(), model.predict_proba(X_val)[:, 1])[0]}
        joblib.dump(bundle, model_path(seed, part))
        arrays = score_model(model, cols, X_val, X_te, attacked)

    elif part == "ensemble":
        if seed == CANONICAL_SEED:
            members = joblib.load(config.MODELS_DIR / "ensemble.joblib")["members"]
            meta["source"] = "models/ensemble.joblib"
        else:
            members = uncertainty.train_ensemble({"name": name, "model": base_template(seed)}, X_tr, y_tr, X_val,
                                                 y_val, k=5, seed=seed)
            meta["source"] = "fitted"
        arrays = score_members(members, cols, X_val, X_te, attacked)

    elif part in ("ood", "temporal_ood"):
        if part == "ood" and seed == CANONICAL_SEED:
            o = canonical()["ood"]
            meta["source"] = "models/best.joblib['ood']"
        else:
            o = ood.attach({"columns": cols}, X_tr.astype(float), X_val.astype(float), seed=seed)["ood"]
            meta["source"] = "fitted"
        meta["cutoff"] = float(o["cutoff"])
        arrays = score_ood(o, cols, X_val, X_te, attacked)

    elif part in ("hardened", "temporal_hardened", *LOAO):
        base_part = "temporal_base" if part.startswith("temporal") else "base"
        bundle = joblib.load(model_path(seed, base_part))
        if part == "hardened" and seed == CANONICAL_SEED:
            hard = joblib.load(config.MODELS_DIR / "hardened.joblib")
            meta["source"] = "models/hardened.joblib"
        else:
            keep = [a for a in adversarial.ATTACKS if a not in LOAO.get(part, ())]
            hard = harden_subset(bundle, train, val, keep, seed)
            meta["source"] = "fitted"
        meta["attacks_trained_on"] = [a for a in adversarial.ATTACKS if a not in LOAO.get(part, ())]
        meta["n_iter"] = int(hard["model"].n_iter_)
        joblib.dump({k: hard[k] for k in ("name", "model", "columns", "threshold")}, model_path(seed, part))
        arrays = score_model(hard["model"], cols, X_val, X_te, attacked)

    elif part in ("poison", "sanitised_poison", "sanitised_clean"):
        rng = np.random.default_rng(seed)
        n = int(round(POISON_DOSE * len(X_tr)))
        X_tr0, y_tr0 = X_tr.reset_index(drop=True), y_tr.reset_index(drop=True)
        if part == "sanitised_clean":
            X, y = X_tr0, y_tr0
            is_poison = np.zeros(len(X), bool)
        else:
            px, py = poison.craft_poison(X_tr0, y_tr0, n, rng)
            X, y = pd.concat([X_tr0, px]), pd.concat([y_tr0, py])
            is_poison = np.r_[np.zeros(len(X_tr0), bool), np.ones(n, bool)]
        keep = np.ones(len(X), bool)
        if part.startswith("sanitised"):
            keep = poison.sanitise(base_template(seed), name, X, y, X_val, y_val, seed=seed)
        model = base_template(seed)
        fit(model, name, X[keep], y[keep], X_val, y_val)
        yv = y.to_numpy()
        meta.update({"poison_rows": int(is_poison.sum()), "dose": POISON_DOSE if part != "sanitised_clean" else 0.0,
                     "removed_poison": int((~keep & is_poison).sum()),
                     "removed_genuine": int((~keep & ~is_poison).sum()),
                     "removed_genuine_frauds": int((~keep & ~is_poison & (yv == 1)).sum()),
                     "genuine_frauds": int(((yv == 1) & ~is_poison).sum()), "n_iter": int(model.n_iter_)})
        joblib.dump({"name": name, "model": model, "columns": cols,
                     "threshold": tune_threshold(y_val.to_numpy(), model.predict_proba(X_val)[:, 1])[0]},
                    model_path(seed, part))
        arrays = score_model(model, cols, X_val, X_te, attacked)

    elif part == "gate":
        champ = joblib.load(model_path(seed, "base"))
        chall = joblib.load(model_path(seed, "hardened"))
        out = {}
        for where, df in (("test", test), ("val", val)):
            c, n_ = release.measure(champ, df), release.measure(chall, df)
            table = release.checks(c, n_, noise_std=release.noise(c, n_, df[config.TARGET].to_numpy()))
            verdict, reasons = release.decide(table)
            out[where] = {"verdict": verdict, "reasons": reasons,
                          "checks": table.to_dict(orient="records")}
        meta["gate"] = out
        arrays = {"dummy": np.zeros(1)}
    else:
        raise SystemExit(f"unknown part {part}")

    meta["seconds"] = round(time.time() - t0, 1)
    save(f"s{seed}_{part}", arrays, meta)
    print(f"seed {seed} part {part}: done in {meta['seconds']} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--part", required=True)
    a = p.parse_args()
    run(a.seed, a.part)


if __name__ == "__main__":
    main()
