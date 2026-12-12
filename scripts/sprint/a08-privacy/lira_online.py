"""Online LiRA (Carlini et al. 2022) as a worst-case audit: the attacker holds the whole candidate pool.

One generator draw of 300,000 rows is the candidate pool. N models of each kind are trained on random halves of it
(every row is in exactly N/2 training sets). Each model in turn is the target; the other N-1 are the attacker's
shadow models, split per example into those that trained on it (IN) and those that did not (OUT). This attacker is
stronger than the fresh-draw attacker of run_worlds.py: it knows every candidate record and only lacks the
membership bits. Training sets are 150,000 rows (the shipped model trains on 210,000).

    $PY scripts/sprint/a08-privacy/lira_online.py --pool 2001
    $PY scripts/sprint/a08-privacy/lira_online.py --pool 2002
    $PY scripts/sprint/a08-privacy/lira_online.py --combine 2001 2002

Writes experiments/results/a08-privacy/lira_online_<pool>.npz (phi matrices, float32) and lira_online.json.
Synthetic PaySim-shaped data.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

KINDS = ("lr", "rf", "hgb")
N_LEGIT = 3000


def run_pool(pool: int, n_models: int):
    t0 = time.time()
    w = L.make_world(pool)
    X = pd.concat([w[k][0] for k in ("train", "val", "test")], ignore_index=True)
    y = np.concatenate([w[k][1] for k in ("train", "val", "test")])
    del w
    rng = np.random.default_rng([pool, 1])
    # balanced design: each row is a member of exactly n_models / 2 training sets
    order = rng.random((len(y), n_models)).argsort(1)
    member = order < n_models // 2  # (rows, models)
    targets = np.sort(np.r_[np.flatnonzero(y == 1), rng.choice(np.flatnonzero(y == 0), N_LEGIT, replace=False)])
    TX, Ty = X.iloc[targets], y[targets]
    phi = {k: np.zeros((n_models, len(targets)), np.float32) for k in KINDS}
    held = np.zeros((n_models, len(targets)), bool)  # booster: member row held out for early stopping
    for j in range(n_models):
        rows = np.flatnonzero(member[:, j])
        for k in KINDS:
            m = L.build(k, pool * 100 + j).fit(X.iloc[rows], y[rows])
            phi[k][j] = L.phi(m, TX, Ty)
            if k == "hgb":
                h = np.zeros(len(y), bool)
                h[rows[L.es_holdout_mask(m, y[rows])]] = True
                held[j] = h[targets]
        print(f"pool {pool}: model {j + 1}/{n_models} ({time.time() - t0:.0f}s)", flush=True)
    L.RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(L.RESULTS / f"lira_online_{pool}.npz", y=Ty.astype(np.int8), member=member[targets].T,
                        hgb_held=held, **{f"phi_{k}": v for k, v in phi.items()})
    print(f"wrote lira_online_{pool}.npz in {time.time() - t0:.0f}s")


def instance_scores(phi: np.ndarray, member: np.ndarray) -> dict:
    """Leave-one-model-out scores for every (target model, row) instance. phi, member: (models, rows)."""
    n = phi.shape[0]
    out = {k: np.zeros(phi.shape) for k in ("loss_global", "lira_offline", "lira_online", "lira_online_gsd")}
    from scipy.stats import norm

    for t in range(n):
        others = np.arange(n) != t
        P, M = phi[others].astype(float), member[others]
        ins, outs = np.where(M, P, np.nan), np.where(~M, P, np.nan)
        own = phi[t].astype(float)
        out["loss_global"][t] = own
        out["lira_offline"][t] = L.lira_offline(own, outs)
        out["lira_online"][t] = L.lira_online(own, ins, outs)
        si = np.sqrt(np.nanmean(np.nanvar(ins, axis=0, ddof=1)))
        so = np.sqrt(np.nanmean(np.nanvar(outs, axis=0, ddof=1)))
        out["lira_online_gsd"][t] = (norm.logpdf(own, np.nanmean(ins, axis=0), max(si, 1e-3))
                                     - norm.logpdf(own, np.nanmean(outs, axis=0), max(so, 1e-3)))
    return out


def combine(pools: list[int]):
    t0 = time.time()
    res = {"data": "synthetic PaySim-shaped", "pools": pools, "design": "N models per pool on random halves "
           "(150,000 rows each); leave-one-model-out; instances = (target model, row)", "kinds": {}}
    for kind in KINDS:
        sc, mem, cl_model, cl_row, cls, pool_of, held = {}, [], [], [], [], [], []
        for pi, pool in enumerate(pools):
            z = np.load(L.RESULTS / f"lira_online_{pool}.npz")
            phi, member, y = z[f"phi_{kind}"], z["member"], z["y"]
            n, r = phi.shape
            for k, v in instance_scores(phi, member).items():
                sc.setdefault(k, []).append(v.ravel())
            mem.append(member.ravel())
            cl_model.append(np.repeat(np.arange(n) + 1000 * pi, r))
            cl_row.append(np.tile(np.arange(r) + 100_000 * pi, n))
            cls.append(np.tile(y, n)); pool_of.append(np.full(n * r, pool))
            held.append(z["hgb_held"].ravel() if kind == "hgb" else np.zeros(n * r, bool))
        sc = {k: np.concatenate(v) for k, v in sc.items()}
        mem, cl_model, cl_row, cls, pool_of, held = map(np.concatenate, (mem, cl_model, cl_row, cls, pool_of, held))
        res["kinds"][kind] = {"n_models_total": int(len(np.unique(cl_model)))}
        for cname, cval in (("fraud", 1), ("legit", 0)):
            c = cls == cval
            block = {"n_member": int(mem[c].sum()), "n_non": int((~mem[c]).sum()), "attacks": {}}
            for k, v in sc.items():
                by_model = L.cluster_bootstrap(v[c], mem[c], cl_model[c], n_boot=300, seed=1)
                by_row = L.cluster_bootstrap(v[c], mem[c], cl_row[c], n_boot=300, seed=2, within=False)
                block["attacks"][k] = {"point": by_model["point"], "ci95_cluster_model": by_model["ci95"],
                                       "ci95_cluster_row": by_row["ci95"],
                                       "per_pool_auc": {str(p): L.auc(v[c & (pool_of == p) & mem],
                                                                      v[c & (pool_of == p) & ~mem]) for p in pools}}
            if kind == "hgb":
                block["early_stopping_holdout_lira_online_auc"] = {
                    "fitted_vs_non": L.auc(sc["lira_online"][c & mem & ~held], sc["lira_online"][c & ~mem]),
                    "held_vs_non": L.auc(sc["lira_online"][c & mem & held], sc["lira_online"][c & ~mem]),
                    "n_held": int((c & mem & held).sum())}
            res["kinds"][kind][cname] = block
        fr = res["kinds"][kind]["fraud"]["attacks"]
        print(kind, {k: tuple(round(v["point"][s], 3) for s in ("auc", "tpr@0.01", "tpr@0.001"))
                     for k, v in fr.items()}, f"{time.time() - t0:.0f}s", flush=True)
    res["runtime_s"] = round(time.time() - t0, 1)
    print("wrote", L.write_json("lira_online.json", res))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=int)
    p.add_argument("--n-models", type=int, default=32)
    p.add_argument("--combine", type=int, nargs="+")
    a = p.parse_args()
    if a.combine:
        combine(a.combine)
    else:
        run_pool(a.pool, a.n_models)


if __name__ == "__main__":
    main()
