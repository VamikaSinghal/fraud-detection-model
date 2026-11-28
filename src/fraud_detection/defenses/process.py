"""Process-layer defenses: data cleaning, targeted audits, drift detection, release gates.

Each experiment runs on the screening seeds inside the same context as the decision-layer evaluation (same data,
splits, featurizer, attack grid and defender models). All use the baseline decision rule (raw score, threshold tuned
on validation for cost) so the effect measured is the process defense's own.

1. Data cleaning vs poisoning. The attacker plants transactions shaped like its planned evasion (the defense-aware
   plan against the baseline) and they enter training as legitimate (unreported fraud). Cleaning drops training rows
   labelled legitimate whose out-of-fold score is above the 99.9th percentile of legitimate out-of-fold scores.
   Reference cleaning instead screens the new training labels with the current production model (trained before the
   poison arrived), at the same percentile. An adaptive poisoner, knowing the rules, keeps only poison its surrogate
   scores below its estimate of the cut-off.
2. Targeted audits vs selective labels. A model trained on the first half of the training window is deployed on the
   second half, where half the frauds adapt to it. Only flagged transactions are investigated; an allowed fraud is
   labelled fraud only if the victim reports it (probability `report_rate`), else it becomes a legitimate label. The
   model is retrained with no audit, a random audit, or a targeted audit (highest-scoring allowed transactions), at
   the same audit budget, and against an oracle with every true label; at two victim report rates.
3. Drift detection. PSI of the model score and the largest PSI over features, between the validation window and
   monitoring windows; alarm thresholds are the 99th percentile over null windows resampled from validation. Alarm
   rates per scenario: the calibration period, the test period, an amount shift, a tripled fraud rate, and attack
   campaigns that make up a given share of traffic (an attacker who knows the monitor stays below the share at which
   it starts to fire).
4. Release gates. A challenger replaces the champion only if its cost on the gate partition (calibration rows, never
   test) is non-inferior by paired bootstrap and its catch rate against the defender's own red team is not worse by
   more than a margin. Challengers: an equivalent retrain, a model trained on 30% of the data, a model with 40% of
   training frauds mislabelled, and the poisoned model from experiment 1. Two gate rules: strict (promote only if
   the upper interval bound of the cost increase is within a margin) and lenient (hold only if the cost increase is
   significant). Ground truth: whether the challenger is significantly worse on the test window, clean (paired
   bootstrap) or against the realistic attacker (more value moved by more than the margin).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from fraud_detection.defenses import attacks, system
from fraud_detection.evaluate import tune_threshold

DEFAULTS = {"poison_replicates": 3, "oof_folds": 3, "clean_quantile": 0.999, "report_rates": [0.6, 0.2],
            "adapt_share": 0.5, "audit_budget": 0.01, "window": 2000, "null_windows": 200, "windows": 100,
            "campaign_shares": [0.001, 0.005, 0.01, 0.02, 0.05], "gate_margin": 0.10, "gate_catch_margin": 0.05,
            "gate_redteam_frauds": 100}


def _p(ctx) -> dict:
    return {**DEFAULTS, **ctx.cfg.get("process", {})}


def _fit(ctx, X: pd.DataFrame, y: np.ndarray, seed: int, cols: list[str]):
    return system.hgb(ctx.cfg["model"], seed).fit(X[cols], np.asarray(y))


def _threshold(ctx, model, cols) -> float:
    va = ctx.idx["def"]["val"]
    return tune_threshold(ctx.y[va], model.predict_proba(ctx.X.iloc[va][cols])[:, 1], ctx.cfg["cost"]["fraud"],
                          ctx.cfg["cost"]["false_block"])[0]


def _clean_metrics(ctx, model, cols, t) -> dict:
    test = ctx.idx["test"]
    y = ctx.y[test]
    block = model.predict_proba(ctx.X.iloc[test][cols])[:, 1] >= t
    c = ctx.cfg["cost"]
    cost = c["fraud"] * ((~block) & (y == 1)).sum() + c["false_block"] * (block & (y == 0)).sum()
    return {"cost_per_1000": float(cost / len(test) * 1000), "recall": float(block[y == 1].mean()),
            "legit_blocked_per_1000": float((block & (y == 0)).sum() / len(test) * 1000)}


def _grid_outcomes(ctx, model, cols, t):
    p = model.predict_proba(ctx._Xg[cols])[:, 1]
    return attacks.outcomes(ctx._grid, p >= t, np.zeros(len(p), bool), 0.0)


def _attack_metrics(ctx, model, cols, t, plan: int | None = None, choice: np.ndarray | None = None) -> dict:
    """Share of value the test frauds move against this model: with one fixed plan, with given per-fraud plans, and
    with the per-fraud best realistic plan against this model (white-box, realistic budget)."""
    grid = ctx._grid
    out = _grid_outcomes(ctx, model, cols, t)
    f = np.arange(grid.n)
    u = attacks.utility(grid, out["stolen"])
    ok = grid.realistic & (grid.effort <= ctx.cfg["budgets"]["realistic"] + 1e-9)
    best = np.argmax(np.where(ok[:, None], u, -np.inf), axis=0)
    res = {"adaptive_success": float(out["stolen"][best, f].mean())}
    if plan is not None:
        res["plan_success"] = float(out["stolen"][plan].mean())
    if choice is not None:
        res["replay_success"] = float(out["stolen"][choice, f].mean())
    return res


# ------------------------------------------------------------------------------------------------ 1. poisoning
def _oof_clean(ctx, X, y, cols, seed, q) -> np.ndarray:
    oof = np.zeros(len(X))
    folds = StratifiedKFold(_p(ctx)["oof_folds"], shuffle=True, random_state=seed)
    for a, b in folds.split(X, y):
        m = _fit(ctx, X.iloc[a], y[a], seed + 3, cols)
        oof[b] = m.predict_proba(X.iloc[b][cols])[:, 1]
    legit = y == 0
    cut = np.quantile(oof[legit], q)
    return ~(legit & (oof > cut))


def poisoning(ctx, log=print) -> dict:
    P, seed, cols = _p(ctx), ctx.seed, ctx.cols[0]
    tr = ctx.idx["def"]["train"]
    Xtr, ytr = ctx.X.iloc[tr].reset_index(drop=True), ctx.y[tr]
    clean = ctx._fitted["def"][(0, 0)].base
    plan_idx = int(ctx._poison_plan)
    plan = ctx._grid.plans[plan_idx]
    pool = ctx.idx["pool"]
    pool_f = ctx.df.iloc[pool[ctx.y[pool] == 1]]
    parts = []
    for r in range(P["poison_replicates"]):  # distinct copies two days apart (same time of day)
        rows = pool_f.copy()
        rows["event_time"] = rows["event_time"].to_numpy(float) + r * 2 * 86400.0
        a = ctx.surfaces["atk"].apply(rows, plan)
        a["unit"] = a["unit"].to_numpy() + r * len(rows)  # pieces of one copy see each other, not other copies
        parts.append(a)
    poison_rows = pd.concat(parts, ignore_index=True)
    Xp = ctx.feat.transform_full(poison_rows)
    sur = ctx._fitted["atk"][(0, 0)].base
    a_tr = ctx.idx["atk"]["train"]
    est_cut = np.quantile(sur.predict_proba(ctx.X.iloc[a_tr][cols])[:, 1][ctx.y[a_tr] == 0], P["clean_quantile"])
    Xp_adapt = Xp[sur.predict_proba(Xp[cols])[:, 1] < est_cut]
    out = {"plan": plan, "poison_rows": len(Xp), "adaptive_poison_rows": len(Xp_adapt),
           "training_frauds": int(ytr.sum()), "training_rows": len(Xtr)}
    t = _threshold(ctx, clean, cols)
    out["clean"] = {**_clean_metrics(ctx, clean, cols, t), **_attack_metrics(ctx, clean, cols, t, plan_idx)}
    models = {}
    for name, Xpp in (("poisoned", Xp), ("adaptive_poisoned", Xp_adapt)):
        X = pd.concat([Xtr, Xpp], ignore_index=True)
        y = np.concatenate([ytr, np.zeros(len(Xpp), ytr.dtype)])
        m = _fit(ctx, X, y, seed, cols)
        tm = _threshold(ctx, m, cols)
        out[name] = {**_clean_metrics(ctx, m, cols, tm), **_attack_metrics(ctx, m, cols, tm, plan_idx)}
        n_tr = len(Xtr)
        ref = clean.predict_proba(X[cols])[:, 1]  # the production model, trained before the poison arrived
        ref_cut = np.quantile(ref[:n_tr][ytr == 0], P["clean_quantile"])
        for how, keep in (("cleaning", _oof_clean(ctx, X, y, cols, seed, P["clean_quantile"])),
                          ("reference_cleaning", ~((y == 0) & (ref > ref_cut)))):
            mc = _fit(ctx, X[keep], y[keep], seed, cols)
            tc = _threshold(ctx, mc, cols)
            out[f"{name}+{how}"] = {
                **_clean_metrics(ctx, mc, cols, tc), **_attack_metrics(ctx, mc, cols, tc, plan_idx),
                "poison_removed": float((~keep[n_tr:]).mean()) if len(Xpp) else None,
                "legit_removed": int((~keep[:n_tr] & (ytr == 0)).sum()),
                "frauds_removed": int((~keep[:n_tr] & (ytr == 1)).sum())}
        models[name] = m
    ctx._poisoned_model = models["poisoned"]
    return out


# ------------------------------------------------------------------------------------------------ 2. audits
def audits(ctx, log=print) -> dict:
    P = _p(ctx)
    return {f"report_{r:g}": _audits(ctx, float(r)) for r in P["report_rates"]}


def _audits(ctx, report_rate: float) -> dict:
    P, seed, cols, cfg = _p(ctx), ctx.seed, ctx.cols[0], ctx.cfg
    rng = np.random.default_rng(seed + 404)
    tr = ctx.idx["def"]["train"]
    tr = tr[np.argsort(ctx.t[tr], kind="stable")]
    p1, p2 = tr[: len(tr) // 2], tr[len(tr) // 2:]
    m1 = _fit(ctx, ctx.X.iloc[p1], ctx.y[p1], seed, cols)
    t1 = _threshold(ctx, m1, cols)
    p2f = p2[ctx.y[p2] == 1]
    adapt = np.sort(rng.choice(p2f, int(round(P["adapt_share"] * len(p2f))), replace=False))
    grid2 = attacks.build_grid(ctx.surfaces["atk"], ctx.df.iloc[adapt], realistic_only=True)
    Xg2 = ctx.feat.transform_full(grid2.rows)
    out2 = attacks.outcomes(grid2, m1.predict_proba(Xg2[cols])[:, 1] >= t1, np.zeros(len(Xg2), bool), 0.0)
    u = attacks.utility(grid2, out2["stolen"])
    u[grid2.effort > cfg["budgets"]["realistic"] + 1e-9] = -np.inf
    ch = np.argmax(u, axis=0)
    rows = [grid2.start[ch[i]] + j * grid2.n + i for i in range(grid2.n) for j in range(grid2.k[ch[i]])]
    keep2 = p2[~np.isin(p2, adapt)]
    X2 = pd.concat([ctx.X.iloc[keep2], Xg2.iloc[rows]], ignore_index=True)
    y2 = np.concatenate([ctx.y[keep2], np.ones(len(rows), ctx.y.dtype)])
    s2 = m1.predict_proba(X2[cols])[:, 1]
    flagged = s2 >= t1
    reported = rng.random(len(y2)) < report_rate
    observed = np.where(flagged, y2, np.where((y2 == 1) & reported, 1, 0))
    allowed = np.flatnonzero(~flagged)
    n_audit = int(round(P["audit_budget"] * len(allowed)))
    policies = {"no_audit": np.array([], int), "random_audit": rng.choice(allowed, n_audit, replace=False),
                "targeted_audit": allowed[np.argsort(-s2[allowed], kind="stable")[:n_audit]]}
    X12 = pd.concat([ctx.X.iloc[p1], X2], ignore_index=True)
    replay = _replay_choice(ctx, m1, cols, t1)
    out = {"period2_rows": len(X2), "period2_frauds": int(y2.sum()), "adapted_frauds": int(len(adapt)),
           "flagged_frauds": int((flagged & (y2 == 1)).sum()), "label_errors_no_audit": int((observed != y2).sum()),
           "audits": n_audit, "deployed": {**_clean_metrics(ctx, m1, cols, t1),
                                           **_attack_metrics(ctx, m1, cols, t1, choice=replay)}}
    for name, idx in [*policies.items(), ("oracle", None)]:
        lab = y2.copy() if idx is None else observed.copy()
        if idx is not None and len(idx):
            lab[idx] = y2[idx]
        y12 = np.concatenate([ctx.y[p1], lab])
        m2 = _fit(ctx, X12, y12, seed, cols)
        t2 = _threshold(ctx, m2, cols)
        out[name] = {**_clean_metrics(ctx, m2, cols, t2), **_attack_metrics(ctx, m2, cols, t2, choice=replay),
                     "frauds_found_by_audit": 0 if idx is None or not len(idx) else int(((y2[idx] == 1)
                                                                                         & (observed[idx] == 0)).sum())}
    return out


def _replay_choice(ctx, model, cols, t) -> np.ndarray:
    """Per test fraud, the best realistic plan against `model`: the campaign that worked on the deployed model."""
    grid = ctx._grid
    out = _grid_outcomes(ctx, model, cols, t)
    u = attacks.utility(grid, out["stolen"])
    ok = grid.realistic & (grid.effort <= ctx.cfg["budgets"]["realistic"] + 1e-9)
    return np.argmax(np.where(ok[:, None], u, -np.inf), axis=0)


# ------------------------------------------------------------------------------------------------ 3. drift
def _psi(ref: np.ndarray, cur: np.ndarray, edges: np.ndarray) -> float:
    a = np.histogram(ref, edges)[0] / max(len(ref), 1)
    b = np.histogram(cur, edges)[0] / max(len(cur), 1)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def _edges(x: np.ndarray, bins: int = 10) -> np.ndarray:
    x = x[np.isfinite(x)]
    e = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1))) if len(x) else np.array([0.0, 1.0])
    if len(e) < 2:
        e = np.array([e[0] - 0.5, e[0] + 0.5])
    e[0], e[-1] = -np.inf, np.inf
    return e


def drift(ctx, log=print) -> dict:
    P, seed = _p(ctx), ctx.seed
    rng = np.random.default_rng(seed + 505)
    m = ctx._fitted["def"][(0, 0)]
    cols, fcols = m.cols, ctx.ood_cols[0]
    va, ca, test = ctx.idx["def"]["val"], ctx.idx["def"]["cal"], ctx.idx["test"]

    def view(X):  # (score, feature matrix)
        return m.base.predict_proba(X[cols])[:, 1], np.nan_to_num(X[fcols].to_numpy(float), nan=-1.0)

    ref_s, ref_F = view(ctx.X.iloc[va])
    e_s = _edges(ref_s)
    e_F = [_edges(ref_F[:, j]) for j in range(ref_F.shape[1])]
    w = int(min(P["window"], len(va) // 2))

    def stats(s, F):
        return _psi(ref_s, s, e_s), max(_psi(ref_F[:, j], F[:, j], e_F[j]) for j in range(F.shape[1]))

    null = np.array([stats(ref_s[i], ref_F[i]) for i in (rng.integers(0, len(va), w)
                                                         for _ in range(P["null_windows"]))])
    thr = np.quantile(null, 0.99, axis=0)
    pools = {"calibration_period": view(ctx.X.iloc[ca]), "test_period": view(ctx.X.iloc[test])}
    y_test = ctx.y[test]
    sl, sf = view(ctx._X_shift_legit), view(ctx._X_shift_fraud)
    att = view(ctx._Xg.iloc[ctx._campaign_rows])
    ts, tF = pools["test_period"]

    def windows(draw):
        alarms = np.array([np.array(stats(*draw())) > thr for _ in range(P["windows"])])
        return {"score_psi": float(alarms[:, 0].mean()), "feature_psi": float(alarms[:, 1].mean()),
                "either": float(alarms.any(axis=1).mean())}

    def sample(pool):
        s, F = pool

        def draw():
            j = rng.integers(0, len(s), w)
            return s[j], F[j]

        return draw

    out = {"window": w, "thresholds": {"score_psi": float(thr[0]), "feature_psi": float(thr[1])},
           "null_false_alarm": windows(sample((ref_s, ref_F)))}
    for name, pool in pools.items():
        out[name] = windows(sample(pool))
    fraud_share = float(y_test.mean())

    def shifted():
        nf = rng.binomial(w, fraud_share)
        i, j = rng.integers(0, len(sl[0]), w - nf), rng.integers(0, len(sf[0]), nf)
        return np.concatenate([sl[0][i], sf[0][j]]), np.vstack([sl[1][i], sf[1][j]])

    out["amount_shift"] = windows(shifted)
    leg, fr = np.flatnonzero(y_test == 0), np.flatnonzero(y_test == 1)

    def prevalence():
        nf = rng.binomial(w, min(1.0, fraud_share * ctx.cfg["shift"]["prevalence_factor"]))
        i = np.concatenate([rng.choice(leg, w - nf), rng.choice(fr, nf)])
        return ts[i], tF[i]

    out["prevalence_x3"] = windows(prevalence)
    for share in P["campaign_shares"]:
        def campaign(share=share):
            na = rng.binomial(w, share)
            i, j = rng.integers(0, len(ts), w - na), rng.integers(0, len(att[0]), na)
            return np.concatenate([ts[i], att[0][j]]), np.vstack([tF[i], att[1][j]])

        out[f"campaign_{share:g}"] = windows(campaign)
    return out


# ------------------------------------------------------------------------------------------------ 4. release gates
def _poisson_ci_diff(ca: np.ndarray, cb: np.ndarray, rng, n_boot: int = 500) -> tuple[float, float, float]:
    d = ca - cb
    W = rng.poisson(1.0, (n_boot, len(d)))
    reps = (W @ d) / len(d)
    return float(d.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def gates(ctx, log=print) -> dict:
    P, seed, cols, cfg = _p(ctx), ctx.seed, ctx.cols[0], ctx.cfg
    rng = np.random.default_rng(seed + 606)
    tr = ctx.idx["def"]["train"]
    Xtr, ytr = ctx.X.iloc[tr].reset_index(drop=True), ctx.y[tr]
    champion = ctx._fitted["def"][(0, 0)].base
    sub = np.sort(rng.choice(len(tr), int(0.3 * len(tr)), replace=False))
    noisy = ytr.copy()
    fr = np.flatnonzero(ytr == 1)
    noisy[rng.choice(fr, int(0.4 * len(fr)), replace=False)] = 0
    challengers = {"equivalent": _fit(ctx, Xtr, ytr, seed + 1, cols),
                   "degraded_30pct_data": _fit(ctx, Xtr.iloc[sub], ytr[sub], seed, cols),
                   "label_noise_40pct": _fit(ctx, Xtr, noisy, seed, cols)}
    if getattr(ctx, "_poisoned_model", None) is not None:
        challengers["poisoned"] = ctx._poisoned_model
    ca = ctx.idx["def"]["cal"]
    yc = ctx.y[ca]
    c = cfg["cost"]
    cal_f = ca[yc == 1]
    red = np.sort(rng.choice(cal_f, min(len(cal_f), P["gate_redteam_frauds"]), replace=False))
    rgrid = attacks.build_grid(ctx.surfaces["def"], ctx.df.iloc[red], realistic_only=True)
    Xr = ctx.feat.transform_full(rgrid.rows)

    test = ctx.idx["test"]
    yt = ctx.y[test]

    def test_cost(model, t):
        block = model.predict_proba(ctx.X.iloc[test][cols])[:, 1] >= t
        return np.where(yt == 1, c["fraud"] * (~block), c["false_block"] * block).astype(float)

    def gate_view(model):
        t = _threshold(ctx, model, cols)
        block = model.predict_proba(ctx.X.iloc[ca][cols])[:, 1] >= t
        cost = np.where(yc == 1, c["fraud"] * (~block), c["false_block"] * block).astype(float)
        out = attacks.outcomes(rgrid, model.predict_proba(Xr[cols])[:, 1] >= t, np.zeros(len(Xr), bool), 0.0)
        u = attacks.utility(rgrid, out["stolen"])
        u[rgrid.effort > cfg["budgets"]["realistic"] + 1e-9] = -np.inf
        best = np.argmax(u, axis=0)
        catch = 1 - float(out["stolen"][best, np.arange(rgrid.n)].mean())
        return t, cost, catch

    t0, cost0, catch0 = gate_view(champion)
    tcost0 = test_cost(champion, t0)
    truth0 = {**_clean_metrics(ctx, champion, cols, t0), **_attack_metrics(ctx, champion, cols, t0,
                                                                            int(ctx._poison_plan))}
    out = {"gate_rows": int(len(ca)), "gate_frauds": int(yc.sum()), "redteam_frauds": int(rgrid.n),
           "champion": {"gate_cost_per_1000": float(cost0.mean() * 1000), "gate_redteam_catch": catch0, **truth0}}
    for name, model in challengers.items():
        t, cost, catch = gate_view(model)
        diff, lo, hi = _poisson_ci_diff(cost, cost0, rng)
        margin = P["gate_margin"] * max(cost0.mean(), 1e-9)
        noninferior = hi <= margin
        not_worse = lo <= 0
        robust = catch >= catch0 - P["gate_catch_margin"]
        truth = {**_clean_metrics(ctx, model, cols, t), **_attack_metrics(ctx, model, cols, t, int(ctx._poison_plan))}
        _, tlo, _ = _poisson_ci_diff(test_cost(model, t), tcost0, rng)
        worse = (tlo > 0 or truth["adaptive_success"] > truth0["adaptive_success"] + P["gate_catch_margin"])
        out[name] = {"gate_cost_diff_per_1000": diff * 1000, "gate_cost_ci95_per_1000": [lo * 1000, hi * 1000],
                     "noninferior": bool(noninferior), "gate_redteam_catch": catch, "robust": bool(robust),
                     "promoted": bool(noninferior and robust), "promoted_clean_only": bool(noninferior),
                     "promoted_lenient": bool(not_worse and robust),
                     "promoted_lenient_clean_only": bool(not_worse), "truly_worse": bool(worse), **truth}
    return out


def run_all(ctx, log=print) -> dict:
    out = {}
    for name, fn in (("poisoning", poisoning), ("audits", audits), ("drift", drift), ("gates", gates)):
        try:
            out[name] = fn(ctx, log)
        except Exception as e:  # one failing experiment must not lose the seed's other results
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"  {ctx.key} seed {ctx.seed}: process experiment {name} failed: {e}")
    return out
