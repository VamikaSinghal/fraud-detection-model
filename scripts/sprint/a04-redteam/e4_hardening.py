"""E4: adversarial training against held-out and adaptive attacks (audit AUD-14), several seeds.

For one hardening seed: retrain the published hardening (`adversarial.harden`: the champion's model class and
hyperparameters on training rows plus attacked copies of the training frauds) with all five legacy attacks and with
each one held out, the attack randomness and the model's random_state both set by the seed. Each variant gets its own
threshold, and a calibrator and review band refit on validation (as the release process prescribes after a
promotion) with the champion's OOD detector. Each is then scored on the 58 test frauds:

- recall at its own threshold under each legacy attack (3 attack seeds), as written and repaired to be realistic;
- clean test PR-AUC and recall;
- the adaptive white-box attacker on the realistic plan grid, against the model alone and the deployed variant
  (with its refit band and with the champion's band).

The `realistic` variant hardens on realistic scripted plans instead (fresh mule, same-hour and slow splits, type
switch, partial drains, small amounts), realized on the training frauds with ledger history; it tests whether
training on the levers an adaptive attacker uses helps against that attacker.

    PY=.../py; for s in 0 1 2; do $PY scripts/sprint/a04-redteam/e4_hardening.py --seed $s; done

Writes experiments/results/a04-redteam/e4_hardening_seed<S>.json. Synthetic data only.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from fraud_detection import adaptive_attack as aa
from fraud_detection import config
from fraud_detection.adversarial import ATTACKS
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, matrix, to_matrix
from fraud_detection.train import fit

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"
REALISTIC_TRAIN_SCRIPTS = ("partial_drain", "small_amounts", "split", "fresh_mule", "burst_split", "small_burst",
                           "slow_split", "type_switch", "partial_fresh")


def train_hardened(best, train, val, extra: list[pd.DataFrame], seed: int) -> dict:
    aug = pd.concat([train] + extra, ignore_index=True).sample(frac=1, random_state=seed)
    X_tr, y_tr = to_matrix(engineer(aug))
    X_val, y_val = to_matrix(engineer(val))
    X_tr = X_tr.reindex(columns=best["columns"], fill_value=0)
    X_val = X_val.reindex(columns=best["columns"], fill_value=0)
    m = clone(best["model"]).set_params(random_state=seed)
    fit(m, best["name"], X_tr, y_tr, X_val, y_val)
    thr, _ = tune_threshold(y_val.to_numpy(), m.predict_proba(X_val)[:, 1])
    return {"name": best["name"], "model": m, "columns": best["columns"], "threshold": thr, "n_train": len(aug)}


def legacy_extra(train, names, seed):
    rng = np.random.default_rng(seed)
    fr = train[train[config.TARGET] == 1]
    return [ATTACKS[n](fr, rng).drop(columns=["attack_group"], errors="ignore") for n in names]


def realistic_extra(train, ledger, seed, per_fraud=3):
    """Realistic scripted plans on the training frauds, realized with ledger history, labelled fraud."""
    rng = np.random.default_rng(seed)
    fr = train[train[config.TARGET] == 1].reset_index(drop=True)
    pl = {i: [aa.scripted_plan(str(rng.choice(REALISTIC_TRAIN_SCRIPTS)), fr.iloc[i], rng).canonical()
              for _ in range(per_fraud)] for i in range(len(fr))}
    t = aa.candidates(fr, pl, ledger, tag=f"H{seed}")
    t[config.TARGET] = 1
    return [t[aa.RAW + aa.HISTORY + [config.TARGET]]]


def evaluate(h, best, val, test, frauds, ledger, grid_X, grid_txns, grid_reasons, cache):
    hd = aa.refit_decision({**h, "ood": best["ood"]}, val)
    hcb = aa.refit_decision({**h, "ood": best["ood"]}, val, band=tuple(best["review_band"]))
    y = test[config.TARGET].to_numpy()
    p = h["model"].predict_proba(matrix(h, test))[:, 1]
    out = {"threshold": float(h["threshold"]), "band": hd["review_band"], "n_train": h.get("n_train"),
           "clean_pr_auc": float(average_precision_score(y, p)), "clean_recall": float((p[y == 1] >= h["threshold"])
                                                                                      .mean())}
    st = {"m": aa.stack_from_bundle(h, "m", deployed=False)}
    rec = {}
    for name, fn in ATTACKS.items():
        pub, rep = [], []
        for s in range(3):
            att = fn(frauds, np.random.default_rng(s))
            for txns, sink in ((aa.legacy_txns(frauds, att), pub), (aa.repair_legacy(frauds, att, ledger), rep)):
                tab = aa.plan_table(txns, frauds, st, ledger)
                sink.append(float((tab["m:level"] != aa.ALLOW).mean()))
        rec[name] = {"as_written": float(np.mean(pub)), "as_written_range": [min(pub), max(pub)],
                     "realistic": float(np.mean(rep)), "realistic_range": [min(rep), max(rep)]}
    out["recall_under_attack"] = rec
    stacks = {"model": st["m"], "deployed": aa.stack_from_bundle(hd, "d"),
              "deployed_cb": aa.stack_from_bundle(hcb, "dcb")}
    # share only the OOD flags across variants: they depend on the detector (alive all run), not on the model,
    # and a freed model's id() can be reused by the next variant's model
    local = {k: v for k, v in cache.items() if k[0] == "ood"}
    tab = aa.plan_table(grid_txns, frauds, stacks, ledger, X=grid_X, reasons=grid_reasons, cache=local)
    cache.update({k: v for k, v in local.items() if k[0] == "ood"})
    out["white_box"] = {}
    for k in stacks:
        s = aa.summarise([aa.white_box(tab, k)])
        out["white_box"][k] = {m: s[m] for m in ("success", "success_ge50", "success_full", "success_full_ci",
                                                 "loss_share", "loss_share_ci", "evade_block")}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variants", nargs="*", default=None, help="subset of: all, holdout:<attack>, realistic")
    a = p.parse_args()
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    ledger, _ = aa.ledger_from_splits()
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    plans = aa.grid_plans()
    grid_txns = aa.candidates(frauds, plans, ledger)
    grid_X = matrix(best, grid_txns[aa.RAW + aa.HISTORY])
    grid_reasons = aa.check(grid_txns, frauds, ledger)  # validity does not depend on the model
    cache: dict = {}  # the OOD detector is shared by every variant; its flags are computed once
    print(f"grid candidates {len(grid_txns):,} in {time.time() - t0:.0f}s", flush=True)
    variants = a.variants or (["all"] + [f"holdout:{n}" for n in ATTACKS] + ["realistic"])
    out = {"seed": a.seed, "variants": {}}
    for v in variants:
        t1 = time.time()
        if v == "all":
            extra = legacy_extra(train, list(ATTACKS), a.seed)
        elif v.startswith("holdout:"):
            extra = legacy_extra(train, [n for n in ATTACKS if n != v.split(":", 1)[1]], a.seed)
        elif v == "realistic":
            extra = realistic_extra(train, ledger, a.seed)
        else:
            raise ValueError(v)
        h = train_hardened(best, train, val, extra, a.seed)
        out["variants"][v] = evaluate(h, best, val, test, frauds, ledger, grid_X, grid_txns, grid_reasons, cache)
        out["variants"][v]["seconds"] = round(time.time() - t1, 1)
        r = out["variants"][v]
        print(v, f"clean recall {r['clean_recall']:.3f} pr_auc {r['clean_pr_auc']:.3f} band {r['band']}",
              {k: round(x["realistic"], 3) for k, x in r["recall_under_attack"].items()},
              {k: round(x["loss_share"], 3) for k, x in r["white_box"].items()}, f"{time.time() - t1:.0f}s",
              flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / f"e4_hardening_seed{a.seed}.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote e4_hardening_seed{a.seed}.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
