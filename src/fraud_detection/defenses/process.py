"""Process-layer defenses: data cleaning, targeted audits, drift detection, release gates.

Each experiment runs on the screening seeds inside the same context as the decision-layer evaluation (same data,
splits, featurizer, attack grid and defender models). All use the baseline decision rule (raw score, threshold tuned
on validation for cost) so the effect measured is the process defense's own.

1. Data cleaning vs poisoning. The attacker plants transactions shaped like its planned evasion (the defense-aware
   plan against the baseline) and they enter training as legitimate (unreported fraud). Cleaning drops training rows
   labelled legitimate whose out-of-fold score is above the 99.9th percentile of the same fold model's scores on
   validation legitimate rows (clean, out of sample). Reference cleaning instead screens the training labels with the
   current production model (trained before the poison arrived), cut at the 99.9th percentile of its validation
   legitimate scores. A cut-off taken from the training labels themselves would include the poison and could never
   remove more than 0.1% of rows. An adaptive poisoner, knowing the rules, keeps only poison its surrogate
   scores below its estimate of the cut-off.
2. Targeted audits vs selective labels. A model trained on the first half of the training window is deployed on the
   second half, where half the frauds adapt to it. Only flagged transactions are investigated; an allowed fraud is
   labelled fraud only if the victim reports it (probability `report_rate`), else it becomes a legitimate label. The
   model is retrained with no audit, a random audit, or a targeted audit (highest-scoring allowed transactions), at
   the same audit budget, and against an oracle with every true label; at two victim report rates.
3. Drift detection. PSI of the model score and the largest PSI over features, between recent clean traffic (the
   first half of the test window) and monitoring windows from the second half; alarm thresholds are the 99th
   percentile over null windows resampled from the reference. Alarm rates per scenario, next to the clean second
   half's: an amount shift, a tripled fraud rate, and attack campaigns that make up a given share of traffic (an
   attacker who knows the monitor stays below the share at which it starts to fire).
4. Release gates. A challenger replaces the champion only if its cost on the gate partition (calibration rows, never
   test) is non-inferior by paired bootstrap and its catch rate against the defender's own red team is not worse by
   more than a margin, measured with the scripted playbook (the non-adaptive attacker's plans; the adaptive red team
   saturates near zero catch on most datasets, which would make the check vacuous). Challengers: an equivalent
   retrain, a model trained on 30% of the data, a model with 40% of training frauds mislabelled, and the model
   poisoned with unreported frauds from experiment 1. Two gate rules: strict (promote only if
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
def _val_legit(ctx) -> pd.DataFrame:
    va = ctx.idx["def"]["val"]
    return ctx.X.iloc[va[ctx.y[va] == 0]]


def _oof_clean(ctx, X, y, cols, seed, q) -> np.ndarray:
    """Keep mask: drop rows labelled legitimate whose out-of-fold score exceeds the fold model's q-quantile on clean
    validation legitimate rows."""
    keep = np.ones(len(X), bool)
    vl = _val_legit(ctx)
    folds = StratifiedKFold(_p(ctx)["oof_folds"], shuffle=True, random_state=seed)
    for a, b in folds.split(X, y):
        m = _fit(ctx, X.iloc[a], y[a], seed + 3, cols)
        cut = np.quantile(m.predict_proba(vl[cols])[:, 1], q)
        keep[b] = ~((y[b] == 0) & (m.predict_proba(X.iloc[b][cols])[:, 1] > cut))
    return keep


def _poison(ctx, plan: dict, replicates: int) -> pd.DataFrame:
    """Attacker-pool frauds edited by `plan`, in `replicates` copies two days apart, as new transactions."""
    pool = ctx.idx["pool"]
    pool_f = ctx.df.iloc[pool[ctx.y[pool] == 1]]
    parts = []
    for r in range(replicates):
        rows = pool_f.copy()
        rows["event_time"] = rows["event_time"].to_numpy(float) + r * 2 * 86400.0
        a = ctx.surfaces["atk"].apply(rows, plan)
        a["unit"] = a["unit"].to_numpy() + r * len(rows)  # pieces of one copy see each other, not other copies
        parts.append(a)
    return ctx.feat.transform_full(pd.concat(parts, ignore_index=True))


def poisoning(ctx, log=print) -> dict:
    """Two poisons. `unreported`: the attacker's past frauds as they were, labelled legitimate (the positive control:
    a pattern the clean model catches, so poisoning can hurt and cleaning can help). `evasion`: shaped like the
    attacker's planned evasion (the defense-aware plan against the baseline), which a clean model often scores low
    already. Each with an adaptive variant that keeps only poison its surrogate scores below its estimate of the
    cleaning cut-off."""
    P, seed, cols = _p(ctx), ctx.seed, ctx.cols[0]
    tr = ctx.idx["def"]["train"]
    Xtr, ytr = ctx.X.iloc[tr].reset_index(drop=True), ctx.y[tr]
    n_tr = len(Xtr)
    clean = ctx._fitted["def"][(0, 0)].base
    sur = ctx._fitted["atk"][(0, 0)].base
    a_tr = ctx.idx["atk"]["train"]
    est_cut = np.quantile(sur.predict_proba(ctx.X.iloc[a_tr][cols])[:, 1][ctx.y[a_tr] == 0], P["clean_quantile"])
    ref_cut = np.quantile(clean.predict_proba(_val_legit(ctx)[cols])[:, 1], P["clean_quantile"])
    t = _threshold(ctx, clean, cols)
    out = {"training_frauds": int(ytr.sum()), "training_rows": n_tr}
    plans = {"unreported": 0, "evasion": int(ctx._poison_plan)}
    for kind, plan_idx in plans.items():
        plan = ctx._grid.plans[plan_idx]
        Xp = _poison(ctx, plan, P["poison_replicates"])
        rec = {"plan": plan, "poison_rows": len(Xp),
               "clean": {**_clean_metrics(ctx, clean, cols, t), **_attack_metrics(ctx, clean, cols, t, plan_idx)},
               "poison_scored_above_reference_cut": float((clean.predict_proba(Xp[cols])[:, 1] > ref_cut).mean())}
        variants = [("poisoned", Xp), ("adaptive_poisoned", Xp[sur.predict_proba(Xp[cols])[:, 1] < est_cut])]
        rec["adaptive_poison_rows"] = len(variants[1][1])
        for name, Xpp in variants:
            X = pd.concat([Xtr, Xpp], ignore_index=True)
            y = np.concatenate([ytr, np.zeros(len(Xpp), ytr.dtype)])
            m = _fit(ctx, X, y, seed, cols)
            tm = _threshold(ctx, m, cols)
            rec[name] = {**_clean_metrics(ctx, m, cols, tm), **_attack_metrics(ctx, m, cols, tm, plan_idx)}
            ref = clean.predict_proba(X[cols])[:, 1]  # the production model, trained before the poison arrived
            for how, keep in (("cleaning", _oof_clean(ctx, X, y, cols, seed, P["clean_quantile"])),
                              ("reference_cleaning", ~((y == 0) & (ref > ref_cut)))):
                mc = _fit(ctx, X[keep], y[keep], seed, cols)
                tc = _threshold(ctx, mc, cols)
                rec[f"{name}+{how}"] = {
                    **_clean_metrics(ctx, mc, cols, tc), **_attack_metrics(ctx, mc, cols, tc, plan_idx),
                    "poison_removed": float((~keep[n_tr:]).mean()) if len(Xpp) else None,
                    "legit_removed": int((~keep[:n_tr] & (ytr == 0)).sum()),
                    "frauds_removed": int((~keep[:n_tr] & (ytr == 1)).sum())}
            if kind == "unreported" and name == "poisoned":
                ctx._poisoned_model = m  # the release gates' poisoned challenger
        out[kind] = rec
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
    """Reference-quantile bin edges, open at both ends. The quantiles stay as inner edges, so a binary or few-valued
    feature keeps one bin per value (overwriting the outer quantiles with infinities left such features one bin
    and a PSI of zero whatever happened)."""
    x = x[np.isfinite(x)]
    q = np.quantile(x, np.linspace(0, 1, bins + 1)) if len(x) else np.array([0.0])
    above = np.nextafter(q[-1], np.inf)  # values beyond the reference maximum get a bin of their own
    return np.unique(np.concatenate([[-np.inf], q, [above, np.inf]]))


def drift(ctx, log=print) -> dict:
    """Monitor against recent clean traffic: the reference is the first half of the test window (unlabelled traffic,
    which a monitor has), null windows are resampled from it, and every scenario is applied to the second half. The
    clean second half gives the false-alarm rate under natural drift; each scenario's alarms are reported next to it
    (an alarm rate that merely matches the clean background detects nothing)."""
    P, seed = _p(ctx), ctx.seed
    rng = np.random.default_rng(seed + 505)
    m = ctx._fitted["def"][(0, 0)]
    cols, fcols = m.cols, ctx.ood_cols[0]
    test = ctx.idx["test"]
    cut = float(np.median(ctx.t[test]))
    first, second = test[ctx.t[test] <= cut], test[ctx.t[test] > cut]

    def view(X):  # (score, feature matrix)
        return m.base.predict_proba(X[cols])[:, 1], np.nan_to_num(X[fcols].to_numpy(float), nan=-1.0)

    ref_s, ref_F = view(ctx.X.iloc[first])
    e_s = _edges(ref_s)
    e_F = [_edges(ref_F[:, j]) for j in range(ref_F.shape[1])]
    w = int(min(P["window"], len(first) // 2, len(second) // 2))

    def stats(s, F):
        return _psi(ref_s, s, e_s), max(_psi(ref_F[:, j], F[:, j], e_F[j]) for j in range(F.shape[1]))

    null = np.array([stats(ref_s[i], ref_F[i]) for i in (rng.integers(0, len(first), w)
                                                         for _ in range(P["null_windows"]))])
    thr = np.quantile(null, 0.99, axis=0)

    def windows(draw):
        alarms = np.array([np.array(stats(*draw())) > thr for _ in range(P["windows"])])
        return {"score_psi": float(alarms[:, 0].mean()), "feature_psi": float(alarms[:, 1].mean()),
                "either": float(alarms.any(axis=1).mean()), "n": int(len(alarms))}

    def sample(pool):
        s, F = pool

        def draw():
            j = rng.integers(0, len(s), w)
            return s[j], F[j]

        return draw

    later = view(ctx.X.iloc[second])
    out = {"window": w, "reference": "first half of the test window",
           "thresholds": {"score_psi": float(thr[0]), "feature_psi": float(thr[1])},
           "null_false_alarm": windows(sample((ref_s, ref_F))), "clean_later": windows(sample(later))}
    y2 = ctx.y[second]
    legit_late = ctx.t[ctx._test_l] > cut
    fraud_late = ctx.t[ctx._att] > cut
    sl, sf = view(ctx._X_shift_legit[legit_late]), view(ctx._X_shift_fraud[fraud_late])
    fraud_share = float(y2.mean())

    def shifted():
        nf = rng.binomial(w, fraud_share) if len(sf[0]) else 0
        i, j = rng.integers(0, len(sl[0]), w - nf), rng.integers(0, max(len(sf[0]), 1), nf)
        return np.concatenate([sl[0][i], sf[0][j]]), np.vstack([sl[1][i], sf[1][j]])

    out["amount_shift"] = windows(shifted)
    ls, lF = later
    leg, fr = np.flatnonzero(y2 == 0), np.flatnonzero(y2 == 1)

    def prevalence():
        nf = rng.binomial(w, min(1.0, fraud_share * ctx.cfg["shift"]["prevalence_factor"]))
        i = np.concatenate([rng.choice(leg, w - nf), rng.choice(fr, nf)])
        return ls[i], lF[i]

    out["prevalence_x3"] = windows(prevalence)
    att = view(ctx._Xg.iloc[ctx._campaign_rows])
    for share in P["campaign_shares"]:
        def campaign(share=share):
            na = rng.binomial(w, share)
            i, j = rng.integers(0, len(ls), w - na), rng.integers(0, len(att[0]), na)
            return np.concatenate([ls[i], att[0][j]]), np.vstack([lF[i], att[1][j]])

        out[f"campaign_{share:g}"] = windows(campaign)
    base = out["clean_later"]["either"]
    for v in out.values():
        if isinstance(v, dict) and "either" in v:
            v["excess_over_clean_later"] = v["either"] - base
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
        scripted = np.array(sorted(rgrid.scripted.values()))
        catch = 1 - float(out["stolen"][scripted].mean())  # the scripted playbook: does not saturate
        u = attacks.utility(rgrid, out["stolen"])
        u[rgrid.effort > cfg["budgets"]["realistic"] + 1e-9] = -np.inf
        best = np.argmax(u, axis=0)
        gate_view.adaptive_catch = 1 - float(out["stolen"][best, np.arange(rgrid.n)].mean())
        return t, cost, catch

    t0, cost0, catch0 = gate_view(champion)
    tcost0 = test_cost(champion, t0)
    truth0 = {**_clean_metrics(ctx, champion, cols, t0), **_attack_metrics(ctx, champion, cols, t0,
                                                                            int(ctx._poison_plan))}
    out = {"gate_rows": int(len(ca)), "gate_frauds": int(yc.sum()), "redteam_frauds": int(rgrid.n),
           "champion": {"gate_cost_per_1000": float(cost0.mean() * 1000), "gate_redteam_catch": catch0,
                        "gate_adaptive_catch": gate_view.adaptive_catch, **truth0}}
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
                     "gate_adaptive_catch": gate_view.adaptive_catch,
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
