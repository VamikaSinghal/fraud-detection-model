"""Train models in many independent worlds and score every world's target rows with every world's models.

Each world is a fresh generator draw with its own seed (data, split and training seed). A world's model is the
TARGET for its own rows (members = its training split, non-members = its validation and test splits) and an OUT
shadow model for every other world's rows: it was trained on a disjoint draw with a new seed and never saw them.

    $PY scripts/sprint/a08-privacy/run_worlds.py targets
    $PY scripts/sprint/a08-privacy/run_worlds.py train --suite main --seeds 42,1001-1009
    ... (chunks; each prints its own runtime) ...
    $PY scripts/sprint/a08-privacy/analyze_worlds.py --suite main

Score matrices go to runs/a08-privacy/ (gitignored, about 60 MB in total); the analysis writes the small
machine-readable results under experiments/results/a08-privacy/. Synthetic PaySim-shaped data.

Suites
  main   lr, rf, hgb (as shipped) on world 42 (the shipped data) and 40 attacker worlds
  size   the same three models on 10% and 50% of the training split (10 worlds)
  mitig  regularised variants of the forest and the booster (10 worlds)
  weights  the forest and the booster without class weights (10 worlds)
  hard   the served booster after the repository's adversarial training, and one bootstrap-ensemble member
         (10 worlds)
  api    the served booster scored as /predict scores a lone transaction, without account history (21 worlds)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

CACHE = L.ROOT / "runs" / "a08-privacy"
N_LEGIT = {"train": 1000, "val": 500, "test": 500}
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}

# name -> (kind, model params, share of the training split used)
SUITES = {
    "main": {"lr": ("lr", {}, 1.0), "rf": ("rf", {}, 1.0), "hgb": ("hgb", {}, 1.0)},
    "size": {f"{k}@{int(f * 100)}": (k, {}, f) for f in (0.1, 0.5) for k in ("lr", "rf", "hgb")},
    "mitig": {
        "rf_leaf1": ("rf", {"min_samples_leaf": 1}, 1.0),
        "rf_leaf20": ("rf", {"min_samples_leaf": 20}, 1.0),
        "rf_leaf100": ("rf", {"min_samples_leaf": 100}, 1.0),
        "rf_depth6": ("rf", {"max_depth": 6}, 1.0),
        "rf_depth10": ("rf", {"max_depth": 10}, 1.0),
        "rf_depthNone": ("rf", {"max_depth": None}, 1.0),
        "rf_maxsamples10": ("rf", {"max_samples": 0.1}, 1.0),
        "hgb_l2_10": ("hgb", {"l2_regularization": 10.0}, 1.0),
        "hgb_l2_100": ("hgb", {"l2_regularization": 100.0}, 1.0),
        "hgb_leaf200": ("hgb", {"min_samples_leaf": 200}, 1.0),
        "hgb_nodes4": ("hgb", {"max_leaf_nodes": 4}, 1.0),
        "hgb_patience5": ("hgb", {"n_iter_no_change": 5}, 1.0),
        "hgb_iter30": ("hgb", {"early_stopping": False, "max_iter": 30}, 1.0),
        "hgb_noES_iter400": ("hgb", {"early_stopping": False, "max_iter": 400}, 1.0),
        "hgb_untuned": ("hgb_untuned", {}, 1.0),
        "lr_C0.001": ("lr", {"C": 0.001}, 1.0),
    },
    # frauds are 0.13% of rows and both recipes weight the classes equally, so one fraud row counts as much as
    # about 770 legitimate rows; these variants drop the class weights
    "weights": {"rf_noweight": ("rf", {"class_weight": None}, 1.0),
                "hgb_noweight": ("hgb", {"class_weight": None}, 1.0)},
    "hard": {"hgb_hardened": ("hgb_hardened", {}, 1.0), "hgb_bootstrap": ("hgb_bootstrap", {}, 1.0)},
    # the served booster queried the way /predict scores a lone transaction: no account history in the request, so
    # the six history features are 0 and destIsNew is 1 (features.matrix on a one-row batch)
    "api": {"hgb_lone": ("hgb", {}, 1.0)},
}
HISTORY = [c for c in L.COLUMNS if "_prior_" in c]
SUITE_SEEDS = {"main": (L.SHIPPED_SEED, *L.ATTACKER_SEEDS), "size": L.ATTACKER_SEEDS[:10],
               "mitig": L.ATTACKER_SEEDS[:10], "hard": L.ATTACKER_SEEDS[:10],
               "weights": L.ATTACKER_SEEDS[:10],
               "api": (L.SHIPPED_SEED, *L.ATTACKER_SEEDS[:20])}


def world_data(seed: int, raw: bool = False) -> dict:
    """World 42 is the shipped split read from data/processed (so its models equal the shipped artifacts)."""
    if seed != L.SHIPPED_SEED:
        return L.make_world(seed, raw=raw)
    from fraud_detection.train import load_split

    out = {}
    for name in ("train", "val", "test"):
        X, y = load_split(name)
        out[name] = (X.reindex(columns=L.COLUMNS, fill_value=0).astype(float).reset_index(drop=True),
                     y.to_numpy().astype(int))
    return out


def target_rows(w: dict, seed: int) -> dict:
    """Every fraud row of the world plus a fixed random sample of legitimate rows from each split."""
    rng = np.random.default_rng([seed, 7])
    X, y, split, row = [], [], [], []
    for name in ("train", "val", "test"):
        Xs, ys = w[name]
        legit = np.flatnonzero(ys == 0)
        idx = np.sort(np.r_[np.flatnonzero(ys == 1), rng.choice(legit, N_LEGIT[name], replace=False)])
        X.append(Xs.to_numpy()[idx]); y.append(ys[idx])
        split.append(np.full(len(idx), SPLIT_CODE[name])); row.append(idx)
    return {"X": np.concatenate(X), "y": np.concatenate(y), "split": np.concatenate(split),
            "row": np.concatenate(row), "world": np.full(sum(map(len, y)), seed)}


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def cmd_targets(_):
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = []
    for seed in SUITE_SEEDS["main"]:
        parts.append(target_rows(world_data(seed), seed))
        print(f"targets world {seed}: {len(parts[-1]['y'])} rows, {int(parts[-1]['y'].sum())} frauds "
              f"({time.time() - t0:.0f}s)", flush=True)
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(CACHE / "targets.npz", **merged)
    print("wrote", CACHE / "targets.npz", merged["X"].shape)


def cmd_train(a):
    import pandas as pd

    variants = SUITES[a.suite]
    seeds = parse_seeds(a.seeds)
    assert set(seeds) <= set(SUITE_SEEDS[a.suite]), "seed outside the suite"
    T = np.load(CACHE / "targets.npz")
    keep = np.isin(T["world"], SUITE_SEEDS[a.suite])
    TX = pd.DataFrame(T["X"][keep], columns=L.COLUMNS)
    Ty, Tworld, Tsplit, Trow = T["y"][keep], T["world"][keep], T["split"][keep], T["row"][keep]
    scores = {v: np.zeros((len(seeds), len(Ty)), np.float32) for v in variants}
    if a.suite == "main":
        scores["hgb_iso"] = np.zeros((len(seeds), len(Ty)), np.float32)
    role = {v: np.full((len(seeds), len(Ty)), -1, np.int8) for v in variants}
    metrics = []
    t0 = time.time()
    for si, seed in enumerate(seeds):
        w = world_data(seed, raw=any(v[0] == "hgb_hardened" for v in variants.values()))
        (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = w["train"], w["val"], w["test"]
        own = Tworld == seed
        for name, (kind, params, frac) in variants.items():
            t1 = time.time()
            if frac < 1.0:
                used, _ = train_test_split(np.arange(len(y_tr)), train_size=frac, stratify=y_tr, random_state=seed)
                used = np.sort(used)
            else:
                used = np.arange(len(y_tr))
            Xf, yf = X_tr.iloc[used], y_tr[used]
            if kind == "hgb_hardened":
                # the repository's adversarial training: attacked copies of the training frauds are appended and the
                # served booster's recipe is refitted (adversarial.harden); members are the original training rows
                from fraud_detection import adversarial

                base = {"name": "hist_gradient_boosting", "model": L.build("hgb", seed), "columns": L.COLUMNS}
                hard = adversarial.harden(base, w["raw"]["train"], w["raw"]["val"], seed)
                m, n_aug = hard["model"], hard["n_train"]
            elif kind == "hgb_bootstrap":
                # one member of the repository's bootstrap ensemble (uncertainty.train_ensemble): the served recipe
                # on a resample with replacement; members are the rows drawn at least once, the rest of the training
                # split is out-of-bag
                idx = np.random.default_rng(seed).integers(0, len(y_tr), len(y_tr))
                m = L.build("hgb", seed).fit(X_tr.iloc[idx], y_tr[idx])
                es = L.es_holdout_mask(m, y_tr[idx])
                dup_share = float(np.isin(idx[es], idx[~es]).mean())
                used = np.unique(idx)
                Xf, yf = X_tr.iloc[used], y_tr[used]
            else:
                m = L.build(kind, seed, **params).fit(Xf, yf)
            fit_s = time.time() - t1
            if name.endswith("_lone"):
                lone = TX.copy()
                lone[HISTORY] = 0.0
                lone["destIsNew"] = 1.0
                scores[name][si] = L.phi(m, lone, Ty)
            else:
                scores[name][si] = L.phi(m, TX, Ty)
            # role of this world's own target rows under this model: 0 non-member, 1 member, 2 member that the
            # booster held out for early stopping (in the training split, never in a tree)
            in_fit = np.zeros(len(y_tr), np.int8)
            in_fit[used] = 1
            # after adversarial training the fit data is the shuffled augmented set: the hold-out is not row-aligned
            held = None if kind in ("hgb_hardened", "hgb_bootstrap") else L.es_holdout_mask(m, yf)
            if held is not None:
                in_fit[used[held]] = 2
            r = np.zeros(int(own.sum()), np.int8)
            is_train = Tsplit[own] == 0
            r[is_train] = in_fit[Trow[own][is_train]]
            role[name][si, own] = r
            f_tr = L.phi(m, Xf, yf)
            X_non, y_non = pd.concat([X_va, X_te]), np.r_[y_va, y_te]
            f_non = L.phi(m, X_non, y_non)
            p_non = L.prob_from_phi(f_non, y_non)
            row = {"world": seed, "variant": name, "kind": kind, "params": params, "frac": frac,
                   "n_fit": int(len(yf)), "n_fit_frauds": int(yf.sum()), "fit_seconds": round(fit_s, 1),
                   "n_iter": int(getattr(m, "n_iter_", 0) or 0),
                   "loss_member_fraud": float(L.loss_from_phi(f_tr[yf == 1]).mean()),
                   "loss_member_legit": float(L.loss_from_phi(f_tr[yf == 0]).mean()),
                   "loss_non_fraud": float(L.loss_from_phi(f_non[y_non == 1]).mean()),
                   "loss_non_legit": float(L.loss_from_phi(f_non[y_non == 0]).mean()),
                   "loss_member_all": float(L.loss_from_phi(f_tr).mean()),
                   "loss_non_all": float(L.loss_from_phi(f_non).mean()),
                   "pr_auc": float(average_precision_score(y_non, p_non)),
                   "recall@0.5": float((p_non[y_non == 1] >= 0.5).mean()),
                   "fpr@0.5": float((p_non[y_non == 0] >= 0.5).mean())}
            if kind == "hgb_hardened":
                row["n_fit_augmented"] = int(n_aug)
            if kind == "hgb_bootstrap":
                row["es_holdout_share_also_fitted"] = dup_share
            if held is not None:
                hf = f_tr[held & (yf == 1)]
                row["loss_held_fraud"] = float(L.loss_from_phi(hf).mean()) if len(hf) else None
                row["loss_fitted_fraud"] = float(L.loss_from_phi(f_tr[~held & (yf == 1)]).mean())
            if a.suite == "main":
                for d in (3, 2, 1):
                    row[f"pr_auc_round{d}"] = float(average_precision_score(y_non, np.round(p_non, d)))
                if name == "hgb":
                    # the served path: isotonic calibration fitted on the validation split, scored on test only
                    p_va = L.prob_from_phi(L.phi(m, X_va, y_va), y_va)
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_va, y_va)
                    cal = iso.predict(L.prob_from_phi(scores[name][si].astype(float), Ty))
                    scores["hgb_iso"][si] = cal  # calibrated fraud probability (not phi)
                    p_te = iso.predict(L.prob_from_phi(L.phi(m, X_te, y_te), y_te))
                    row["pr_auc_test_raw"] = float(average_precision_score(
                        y_te, L.prob_from_phi(L.phi(m, X_te, y_te), y_te)))
                    row["pr_auc_test_iso"] = float(average_precision_score(y_te, p_te))
                    row["iso_distinct_values"] = int(len(np.unique(iso.y_thresholds_)))
            metrics.append(row)
        print(f"world {seed} done ({si + 1}/{len(seeds)}, {time.time() - t0:.0f}s) "
              + " ".join(f"{r['variant']}:{r['pr_auc']:.3f}" for r in metrics[-len(variants):]), flush=True)
        del w
    tag = f"{a.suite}_{seeds[0]}_{seeds[-1]}"
    np.savez_compressed(CACHE / f"{tag}.npz", seeds=np.array(seeds),
                        **{f"s__{k}": v for k, v in scores.items()}, **{f"r__{k}": v for k, v in role.items()})
    (CACHE / f"{tag}.json").write_text(json.dumps({"runtime_s": round(time.time() - t0, 1), "metrics": metrics}))
    print(f"wrote {CACHE / tag}.npz in {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets").set_defaults(fn=cmd_targets)
    t = sub.add_parser("train")
    t.add_argument("--suite", required=True, choices=sorted(SUITES))
    t.add_argument("--seeds", required=True)
    t.set_defaults(fn=cmd_train)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
