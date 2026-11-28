"""Process-layer defenses: data cleaning, targeted audits, drift detection, release gates.

Each experiment runs on every seed, screening and confirmation alike (there is no selection step here, so every seed
is a replication), inside the context of the decision-layer evaluation: the same data, splits, featurizer, attack grid
and production model. Every model uses the baseline decision rule (raw score, cost-tuned threshold), so the effect
measured is the process defense's own.

Paired, deterministic refits. Every model an experiment trains is fitted with the production model's number of
boosting iterations and no early stopping, which makes a fit a deterministic function of its training data. (The
random early-stopping split redraws whenever a few rows or labels change and moved test cost by as much as the effects
compared here.) Each variant is compared with a reference refitted the same way, never with the early-stopped
production model, on the same test rows, with one set of Poisson(1) bootstrap weights per seed shared by every variant
(test transactions and attacked frauds as units, as in stats.py). A seed's result is a paired difference with its
bootstrap standard error; refit variance shows only across seeds, so the report puts its intervals across seeds.

The label world, stated:
- Routine labels come from the institution's own process and inherit its blind spots. Under the unreported-fraud
  threat the validation window carries poison at the same rate as the training window; under selective labels the
  validation window's labels come from the same investigation process as the retraining data. Thresholds are tuned
  on those observed validation labels, as a deployed pipeline would (re-tuning on clean validation labels undid the
  harm of a poison as large as the training frauds: measured in development).
- The calibration window stands in for a small audited sample with true labels. Cleaning cut-offs and the release
  gate use it, and only it.
- The test window is always scored with true labels, clean and under the attack grid.

1. Data cleaning vs poisoning. Copies of the attacker's past frauds enter the training and validation windows
   labelled legitimate. Two poisons: *unreported*, the frauds as they were (the positive control: a pattern the clean
   model catches, so poisoning can hurt and cleaning can help), and *evasion*, the frauds shaped like the attacker's
   planned evasion (the defense-aware plan against the baseline). Out-of-fold cleaning drops rows labelled legitimate
   whose out-of-fold score exceeds the fold model's 99.9th percentile on the audited sample's legitimate rows
   (validation rows: when most fold models flag them). Reference cleaning screens the same rows with the production
   model, trained before the poison arrived, cut at its 99.9th percentile on the audited legitimate rows. The adaptive
   poisoner knows both rules: it keeps only poison that a surrogate which never trained on the poison's originals
   scores below that surrogate's 99.9th percentile on held-out legitimate rows. Controls: each cleaning rule applied
   to clean data (its side effect), and clean data minus as many random legitimate rows as the larger of the two
   removes (how much a refit moves when rows are dropped at random: the noise floor of every row-dropping comparison).
2. Targeted audits vs selective labels. A model trained on the first half of the training window is deployed on the
   second half, where half the frauds adapt to it. Only flagged transactions are investigated; an allowed fraud is
   labelled fraud only if the victim reports it (`report_rate`), else legitimate; the validation window is labelled
   the same way. The model is retrained with no audit, a random audit, a targeted audit (the highest-scoring allowed
   transactions) at the same budget in both windows, or every true label (oracle). Two attackers: the adaptive one
   (each fraud's best realistic plan against the deployed model) and an audit-aware one, which knows targeted audits
   take the top-scoring allowed transactions and so takes the best plan whose every piece scores below the audit
   cut-off (falling back to its best plan when none does). The test campaign of the same attacker against the
   deployed model is replayed against each retrained model.
3. Drift detection. PSI of the model score and the largest PSI over features, against recent clean traffic: the
   reference histogram is the first two thirds of the first half of the test window, null windows are drawn from the
   disjoint last third (so the null includes the reference's own sampling error and a little natural drift), and
   the alarm threshold is the 99th percentile over the null windows. Alarm rates per scenario, per seed, beside the
   clean second half's: an amount shift, a tripled fraud rate, and attack campaigns at given shares of traffic (an
   attacker who knows the monitor stays below the share at which it starts to fire). An alarm triggers nothing, so
   drift detection has no effect on false positives, recall or cost here.
4. Release gates. A challenger replaces the champion only if it passes on the gate partition (the audited
   calibration window, never test): its cost is non-inferior by paired bootstrap, and its scripted-playbook value
   moved on a red-team grid of gate frauds is not worse by more than a margin, also by paired bootstrap. Strict:
   promote only if both upper bounds are within their margins. Lenient: hold only if a lower bound exceeds its
   margin. The champion is the clean data refitted like every challenger (the early-stopped production model is only
   reported beside it). Ground truth on the test window: truly worse when the paired lower bound of the test cost
   increase exceeds the cost margin, or that of the value-moved increase exceeds the attack margin, either on the
   playbook the gate checks or against the strongest realistic attacker (white-box within the realistic budget),
   which the gate cannot see. Challengers: an equivalent retrain (90% of the same training rows), a model trained on
   30% of the data, a model with 40% of training frauds mislabelled, the models poisoned in experiment 1 (unreported
   fraud, and the evasion-shaped poison, which keeps clean metrics intact), a gate-aware poisoner (it knows the gate
   checks the scripted playbook, so it shapes its poison like its best evasion outside the playbook), and the
   poisoned models after reference cleaning (cleaning, then the gate).

Questions the experiments leave unmeasured are listed in UNMEASURED.
"""

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from fraud_detection.defenses import attacks, system

DEFAULTS = {"poison_replicates": 3, "oof_folds": 3, "clean_quantile": 0.999, "report_rates": [0.6, 0.2],
            "adapt_share": 0.5, "audit_budget": 0.01, "window": 2000, "null_windows": 1000, "windows": 100,
            "campaign_shares": [0.001, 0.005, 0.01, 0.02, 0.05], "gate_margin": 0.10, "gate_catch_margin": 0.05,
            "gate_redteam_frauds": 100, "boot": 200}
METRICS = ("cost_per_1000", "recall", "legit_blocked_per_1000", "whitebox_success", "scripted_success")
UNMEASURED = {
    "data_cleaning": ["behaviour under distribution shift (cleaning is not re-run under the amount shift)"],
    "targeted_audits": ["behaviour under distribution shift"],
    "drift_detection": ["effect on false positives, recall and cost: an alarm triggers no action",
                        "per-transaction latency: monitoring runs over windows"],
    "release_gates": ["behaviour under distribution shift", "an attacker who poisons the audited gate partition"],
}


def _p(ctx) -> dict:
    return {**DEFAULTS, **ctx.cfg.get("process", {})}


# ------------------------------------------------------------------------------------------------ shared machinery
def _n_iter(ctx) -> int:
    """Boosting iterations of every process refit: the production model's early-stopped count."""
    base = ctx._fitted["def"][(0, 0)].base
    return int(getattr(base, "n_iter_", 0) or ctx.cfg["model"].get("max_iter", 200))


def _fit(ctx, X: pd.DataFrame, y, cols, seed: int | None = None, n_iter: int | None = None):
    """Deterministic refit (no early-stopping split): the same rows always give the same model. (model, seconds)"""
    t0 = time.perf_counter()
    m = system.hgb(ctx.cfg["model"], ctx.seed if seed is None else seed, max_iter=n_iter or _n_iter(ctx))
    m.fit(X[cols], np.asarray(y))
    return m, time.perf_counter() - t0


def _tune(ctx, model, cols, X: pd.DataFrame, y) -> float:
    """Cost-tuned threshold on the labels the pipeline observes (false positives counted directly)."""
    c = ctx.cfg["cost"]
    return system.cost_threshold(np.asarray(y), model.predict_proba(X[cols])[:, 1], c["fraud"], c["false_block"])


def _test_X(ctx) -> pd.DataFrame:
    X = getattr(ctx, "_process_test_X", None)
    if X is None:
        X = ctx.X.iloc[ctx.idx["test"]]
        ctx._process_test_X = X
    return X


def _realistic_ok(ctx, grid) -> np.ndarray:
    return grid.realistic & (grid.effort <= ctx.cfg["budgets"]["realistic"] + 1e-9)


def _best_plans(ctx, grid, block: np.ndarray) -> np.ndarray:
    """Per fraud, the realistic plan within the realistic budget that moves most value against `block`."""
    u = attacks.utility(grid, attacks.outcomes(grid, block, np.zeros(len(block), bool), 0.0)["stolen"])
    return np.argmax(np.where(_realistic_ok(ctx, grid)[:, None], u, -np.inf), axis=0)


def _max_piece(grid, s: np.ndarray) -> np.ndarray:
    """(plans, frauds): the highest score among a plan's pieces."""
    out = np.zeros((len(grid.plans), grid.n))
    for k in np.unique(grid.k):
        ps = np.flatnonzero(grid.k == k)
        out[ps] = s[grid.index(ps, int(k))].max(axis=1)
    return out


def _hidden_plans(ctx, grid, s: np.ndarray, t: float, audit_cut: float) -> np.ndarray:
    """The audit-aware attacker: per fraud, the best realistic plan within budget whose every piece scores below the
    targeted audit's cut-off (so it is neither flagged nor audited); its best plan when no plan hides."""
    u = attacks.utility(grid, attacks.outcomes(grid, s >= t, np.zeros(len(s), bool), 0.0)["stolen"])
    ok = _realistic_ok(ctx, grid)[:, None]
    hide = ok & (_max_piece(grid, s) < min(audit_cut, t))
    best = np.argmax(np.where(ok, u, -np.inf), axis=0)
    hidden = np.argmax(np.where(hide, u, -np.inf), axis=0)
    return np.where(hide.any(axis=0), hidden, best)


class _Eval:
    """One model at one threshold: per-row outcomes on the clean test window and per-fraud outcomes on the attack
    grid, kept for paired comparisons. `summary()` is what is stored."""

    def __init__(self, ctx, model, cols, t: float, fit_seconds: float = 0.0, **info):
        grid, test = ctx._grid, ctx.idx["test"]
        y, c = ctx.y[test], ctx.cfg["cost"]
        block = model.predict_proba(_test_X(ctx)[cols])[:, 1] >= t
        self.rows = {"cost_per_1000": np.where(y == 1, c["fraud"] * ~block, c["false_block"] * block).astype(float),
                     "legit_blocked_per_1000": (block & (y == 0)).astype(float)}
        self.frauds = {"recall": block[y == 1].astype(float)}
        pg = model.predict_proba(ctx._Xg[cols])[:, 1]
        self.stolen = attacks.outcomes(grid, pg >= t, np.zeros(len(pg), bool), 0.0)["stolen"]
        f = np.arange(grid.n)
        u = attacks.utility(grid, self.stolen)
        best = np.argmax(np.where(_realistic_ok(ctx, grid)[:, None], u, -np.inf), axis=0)
        scripted = np.array(sorted(grid.scripted.values()), dtype=int)
        self.attacked = {"whitebox_success": self.stolen[best, f],
                         "scripted_success": self.stolen[scripted].mean(axis=0) if len(scripted) else np.zeros(grid.n)}
        self.t, self.fit_seconds, self.info = t, fit_seconds, dict(info)

    def plan(self, name: str, idx: int) -> "_Eval":
        self.attacked[name] = self.stolen[int(idx)]
        return self

    def replay(self, name: str, choice: np.ndarray) -> "_Eval":
        self.attacked[name] = self.stolen[np.asarray(choice), np.arange(len(choice))]
        return self

    def summary(self) -> dict:
        n = len(self.rows["cost_per_1000"])
        out = {m: float(v.sum() / max(n, 1) * 1000) for m, v in self.rows.items()}
        out.update({m: float(v.mean()) if len(v) else None for m, v in {**self.frauds, **self.attacked}.items()})
        return {**out, "threshold": float(self.t) if np.isfinite(self.t) else None,
                "fit_seconds": float(self.fit_seconds), **self.info}


class _Boot:
    """Poisson(1) weights over the test window, one draw per seed shared by every variant (paired differences)."""

    def __init__(self, ctx, n_boot: int):
        test = ctx.idx["test"]
        rng = np.random.default_rng([int(ctx.seed), 6061])
        self.W = rng.poisson(1.0, (int(n_boot), len(test))).astype(np.float32)
        pos = {r: i for i, r in enumerate(test)}
        self.cols = {"frauds": np.flatnonzero(ctx.y[test] == 1),
                     "attacked": np.array([pos[r] for r in ctx._att], dtype=int)}
        self.n = len(test)

    def _reps(self, kind: str, v: np.ndarray) -> np.ndarray:
        v = v.astype(np.float32)
        if kind == "rows":
            return (self.W @ v) / max(self.n, 1) * 1000.0
        Wk = self.W[:, self.cols[kind]]
        return (Wk @ v) / np.maximum(Wk.sum(axis=1), 1e-9)

    def diff(self, a: _Eval, b: _Eval, metrics=None) -> dict:
        """a minus b for every metric both have: point estimate, bootstrap standard error, 95% percentile interval."""
        out = {}
        for kind, da, db in (("rows", a.rows, b.rows), ("frauds", a.frauds, b.frauds),
                             ("attacked", a.attacked, b.attacked)):
            for m, va in da.items():
                if m not in db or (metrics is not None and m not in metrics):
                    continue
                d = va - db[m]
                point = float(d.sum() / max(self.n, 1) * 1000) if kind == "rows" else float(d.mean()) if len(d) else 0.0
                if not np.any(d):
                    out[m] = {"point": point, "se": 0.0, "ci95": [point, point]}
                    continue
                reps = self._reps(kind, d)
                lo, hi = np.percentile(reps, [2.5, 97.5])
                out[m] = {"point": point, "se": float(np.std(reps, ddof=1)), "ci95": [float(lo), float(hi)]}
        return out


def _boot(ctx) -> _Boot:
    b = getattr(ctx, "_process_boot", None)
    if b is None:
        b = _Boot(ctx, _p(ctx)["boot"])
        ctx._process_boot = b
    return b


def _variant(ctx, cols, Xtr, ytr, Xva, yva, keep_tr=None, keep_va=None, **info):
    """Fit on the (kept) training rows, tune on the (kept) observed validation rows, score: (_Eval, model)."""
    if keep_tr is not None:
        Xtr, ytr = Xtr[keep_tr], np.asarray(ytr)[keep_tr]
    if keep_va is not None:
        Xva, yva = Xva[keep_va], np.asarray(yva)[keep_va]
    m, secs = _fit(ctx, Xtr, ytr, cols)
    t = _tune(ctx, m, cols, Xva, yva)
    return _Eval(ctx, m, cols, t, secs, train_rows=int(len(Xtr)), validation_rows=int(len(Xva)), **info), m


# ------------------------------------------------------------------------------------------------ 1. poisoning
def _folds(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    fold = np.zeros(len(y), int)
    for i, (_, b) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        fold[b] = i
    return fold


def _orig_folds(orig: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold per poison row by its original fraud: copies of one fraud never straddle folds."""
    u = np.unique(orig)
    f = np.random.default_rng(seed + 77).integers(0, k, len(u))
    return f[np.searchsorted(u, orig)]


def _pool_frauds(ctx) -> np.ndarray:
    pool = ctx.idx["pool"]
    return pool[ctx.y[pool] == 1]


def _poison(ctx, plan: dict, copies: int, window: tuple | None = None, units: int | None = None,
            rng=None, keep: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Attacker-pool frauds edited by `plan`, as new transactions: (features, original df position of every row).
    `keep` < 1 drops each (copy, fraud) unit with probability 1 - keep: training poison is labelled legitimate, so
    the pipeline's negative downsampling of legitimate training rows applies to it too."""
    rows, orig = _poison_rows(ctx, plan, copies, window, units, rng)
    if keep < 1.0 and len(rows):
        u = rows["unit"].to_numpy()
        uniq = np.unique(u)
        kept = uniq[np.random.default_rng([int(ctx.seed), 41, len(uniq)]).random(len(uniq)) < keep]
        sel = np.isin(u, kept)
        rows, orig = rows[sel].reset_index(drop=True), orig[sel]
    if not len(rows):
        return ctx.X.iloc[:0], orig
    return ctx.feat.transform_full(rows).reset_index(drop=True), orig


def _poison_rows(ctx, plan: dict, copies: int, window: tuple | None = None, units: int | None = None,
                 rng=None) -> tuple[pd.DataFrame, np.ndarray]:
    """The raw poison transactions and each one's original. Training copies sit two days apart from the originals;
    validation copies (`window`) are spread over the window's time range; `units` keeps that many (copy, fraud)
    units at random."""
    orig = _pool_frauds(ctx)
    if copies <= 0 or len(orig) == 0 or units == 0:
        return ctx.df.iloc[:0], np.array([], dtype=int)
    base = ctx.df.iloc[orig].reset_index(drop=True)
    pos_of = dict(zip(base["row_id"].to_numpy(), orig, strict=True))
    t = base["event_time"].to_numpy(float)
    frac = (t - t.min()) / max(t.max() - t.min(), 1.0)
    parts = []
    for r in range(copies):
        rows = base.copy()
        if window is None:
            rows["event_time"] = t + r * 2 * 86400.0
        else:
            lo, hi = window
            rows["event_time"] = lo + ((frac + r / copies) % 1.0) * (hi - lo)
        a = ctx.surfaces["atk"].apply(rows, plan)
        a["unit"] = a["unit"].to_numpy() + r * len(rows)  # pieces of one copy see each other, not other copies
        parts.append(a)
    rows = pd.concat(parts, ignore_index=True)
    if units is not None and units < copies * len(base):
        keep = rng.choice(copies * len(base), int(units), replace=False)
        rows = rows[np.isin(rows["unit"].to_numpy(), keep)].reset_index(drop=True)
    return rows, np.array([pos_of[a] for a in rows["attack_id"]], dtype=int)


def _attacker_filter(ctx, cols, k: int, q: float):
    """The adaptive poisoner's filter. Each poison row is scored by a surrogate that never trained on its original
    (cross-fitted over the attacker's training rows; originals outside them meet the attacker's own surrogate), and
    kept if the score is below that surrogate's q-quantile on the attacker's held-out legitimate rows (its estimate of
    the cleaning cut-off)."""
    a_tr, a_va = ctx.idx["atk"]["train"], ctx.idx["atk"]["val"]
    sur = ctx._fitted["atk"][(0, 0)].base
    n_it = int(getattr(sur, "n_iter_", 0) or _n_iter(ctx))
    held_l = ctx.X.iloc[a_va[ctx.y[a_va] == 0]][cols]
    models = [(sur, float(np.quantile(sur.predict_proba(held_l)[:, 1], q)))]
    owner = {}
    split = StratifiedKFold(k, shuffle=True, random_state=ctx.seed + 7919).split(np.zeros(len(a_tr)), ctx.y[a_tr])
    for i, (fit_idx, held) in enumerate(split):
        m, _ = _fit(ctx, ctx.X.iloc[a_tr[fit_idx]], ctx.y[a_tr[fit_idx]], cols, seed=ctx.seed + 7919 + i, n_iter=n_it)
        models.append((m, float(np.quantile(m.predict_proba(held_l)[:, 1], q))))
        owner.update(dict.fromkeys(a_tr[held].tolist(), i + 1))

    def keep(Xp: pd.DataFrame, orig: np.ndarray) -> np.ndarray:
        out = np.zeros(len(Xp), bool)
        who = np.array([owner.get(int(o), 0) for o in orig], dtype=int)
        for i, (m, cut) in enumerate(models):
            sel = np.flatnonzero(who == i)
            if len(sel):
                out[sel] = m.predict_proba(Xp.iloc[sel][cols])[:, 1] < cut
        return out

    return keep


def _oof_keep(ctx, X, y, fold, Xv, yv, cols, q, trusted):
    """Out-of-fold cleaning: a row labelled legitimate is dropped when the fold model that did not train on it scores
    it above that model's q-quantile on the audited legitimate rows; a validation row when most fold models do.
    (keep_train, keep_validation, seconds)"""
    y, yv = np.asarray(y), np.asarray(yv)
    k = int(fold.max()) + 1
    keep, votes, secs = np.ones(len(X), bool), np.zeros(len(Xv)), 0.0
    for i in range(k):
        m, s = _fit(ctx, X[fold != i], y[fold != i], cols)
        secs += s
        cut = np.quantile(m.predict_proba(trusted[cols])[:, 1], q)
        b = fold == i
        keep[b] = ~((y[b] == 0) & (m.predict_proba(X[b][cols])[:, 1] > cut))
        if len(Xv):
            votes += m.predict_proba(Xv[cols])[:, 1] > cut
    return keep, ~((yv == 0) & (votes > k / 2)), secs


def _random_drop(rng, y, n: int) -> np.ndarray:
    keep = np.ones(len(y), bool)
    legit = np.flatnonzero(np.asarray(y) == 0)
    keep[rng.choice(legit, min(int(n), len(legit)), replace=False)] = False
    return keep


def poisoning(ctx, log=print) -> dict:
    P, cols, seed = _p(ctx), ctx.cols[0], ctx.seed
    q, k, copies = float(P["clean_quantile"]), int(P["oof_folds"]), int(P["poison_replicates"])
    boot = _boot(ctx)
    rng = np.random.default_rng(seed + 303)
    tr, va, ca = (ctx.idx["def"][s] for s in ("train", "val", "cal"))
    Xtr, ytr = ctx.X.iloc[tr].reset_index(drop=True), ctx.y[tr]
    Xva, yva = ctx.X.iloc[va].reset_index(drop=True), ctx.y[va]
    trusted = ctx.X.iloc[ca[ctx.y[ca] == 0]]  # the audited sample's legitimate rows
    prod = ctx._fitted["def"][(0, 0)].base  # trained before the poison arrived
    ref_cut = float(np.quantile(prod.predict_proba(trusted[cols])[:, 1], q))

    def ref_keep(X, y):
        return ~((np.asarray(y) == 0) & (prod.predict_proba(X[cols])[:, 1] > ref_cut))

    fold_tr = _folds(ytr, k, seed)
    E, comps = {}, {}
    E["clean"], _ = _variant(ctx, cols, Xtr, ytr, Xva, yva)
    kt, kv = ref_keep(Xtr, ytr), ref_keep(Xva, yva)
    E["clean+reference_cleaning"], _ = _variant(ctx, cols, Xtr, ytr, Xva, yva, kt, kv,
                                                legit_removed=int((~kt).sum() + (~kv).sum()))
    ot, ov, secs = _oof_keep(ctx, Xtr, ytr, fold_tr, Xva, yva, cols, q, trusted)
    E["clean+cleaning"], _ = _variant(ctx, cols, Xtr, ytr, Xva, yva, ot, ov, cleaning_seconds=secs,
                                      legit_removed=int((~ot).sum() + (~ov).sum()))
    # the noise floor of every row-dropping comparison: as many random legitimate rows as the larger cleaning removes
    rt = _random_drop(rng, ytr, max((~kt).sum(), (~ot).sum()))
    rv = _random_drop(rng, yva, max((~kv).sum(), (~ov).sum()))
    E["clean_minus_random"], _ = _variant(ctx, cols, Xtr, ytr, Xva, yva, rt, rv,
                                          legit_removed=int((~rt).sum() + (~rv).sum()))
    shared = {"(clean + reference cleaning) minus clean refit": ("clean+reference_cleaning", "clean"),
              "(clean + out-of-fold cleaning) minus clean refit": ("clean+cleaning", "clean"),
              "clean minus random legitimate rows (as many as the larger cleaning removes) minus clean refit":
                  ("clean_minus_random", "clean")}
    comps = {name: boot.diff(E[a], E[b]) for name, (a, b) in shared.items()}
    out = {"training_rows": int(len(Xtr)), "training_frauds": int(ytr.sum()), "validation_rows": int(len(Xva)),
           "validation_frauds": int(yva.sum()), "reference_cut": ref_cut, "n_iter": _n_iter(ctx),
           "clean": {name: E[name].summary() for name in E}, "clean_comparisons": comps}

    # poison rate per transaction, matched in the validation window (training legitimate rows may be downsampled)
    keep_frac = float(ctx.dcfg.get("legit_train_fraction", 1.0))
    n_train_full = float((ytr == 1).sum() + (ytr == 0).sum() / keep_frac)
    n_orig = len(_pool_frauds(ctx))
    units_va = int(round(copies * n_orig * len(va) / max(n_train_full, 1.0)))
    copies_va = int(np.ceil(units_va / max(n_orig, 1)))
    window = (float(ctx.t[va].min()), float(ctx.t[va].max()))
    keep_fn = _attacker_filter(ctx, cols, k, q)
    models = {}
    gate_plan = getattr(ctx, "_gate_aware_plan", None)
    kinds = [("unreported", 0, True), ("evasion", int(ctx._poison_plan), True)]
    if gate_plan is not None and gate_plan not in (0, int(ctx._poison_plan)):
        kinds.append(("gate_aware", int(gate_plan), False))  # only what the release gates need: no adaptive/OOF
        ctx._gate_aware_name = "gate_aware_poisoned"
    else:  # the evasion poison is already shaped outside the gate's playbook: it is the gate-aware poisoner
        ctx._gate_aware_name = "evasion_poisoned" if gate_plan == int(ctx._poison_plan) else None
    out["gate_aware_poison"] = {"plan_index": gate_plan, "challenger": ctx._gate_aware_name}
    for kind, plan_idx, full in kinds:
        plan = ctx._grid.plans[plan_idx]
        Xp, op = _poison(ctx, plan, copies, keep=keep_frac)
        Xq, oq = _poison(ctx, plan, copies_va, window=window, units=units_va, rng=rng)
        fp = _orig_folds(op, k, seed)
        kp, kq = (keep_fn(Xp, op), keep_fn(Xq, oq)) if full else (None, None)
        rec = {"plan": plan, "plan_index": int(plan_idx), "poison_rows_train": int(len(Xp)),
               "poison_rows_validation": int(len(Xq)),
               "adaptive_poison_rows_train": int(kp.sum()) if full else None,
               "adaptive_poison_rows_validation": int(kq.sum()) if full else None,
               "poison_share_of_training_rows": float(len(Xp) / max(len(Xp) + len(Xtr), 1)),
               "poison_share_of_validation_rows": float(len(Xq) / max(len(Xq) + len(Xva), 1)),
               "poison_scored_above_reference_cut": float((prod.predict_proba(Xp[cols])[:, 1] > ref_cut).mean())
               if len(Xp) else None}
        K = {name: E[name] for name in ("clean",)}
        poisons = [("poisoned", (Xp, Xq, fp))]
        if full:
            poisons.append(("adaptive_poisoned", (Xp[kp], Xq[kq], fp[kp])))
        for name, (Pt, Pv, fpt) in poisons:
            X = pd.concat([Xtr, Pt], ignore_index=True)
            y = np.concatenate([ytr, np.zeros(len(Pt), ytr.dtype)])
            XV = pd.concat([Xva, Pv], ignore_index=True)
            yV = np.concatenate([yva, np.zeros(len(Pv), yva.dtype)])
            K[name], m = _variant(ctx, cols, X, y, XV, yV)
            models[(kind, name)] = (m, K[name].t)
            n_tr, n_va = len(Xtr), len(Xva)
            cleanings = [("reference_cleaning", lambda X=X, y=y, XV=XV, yV=yV: (ref_keep(X, y), ref_keep(XV, yV), 0.0))]
            if full:
                cleanings.append(("cleaning", lambda X=X, y=y, XV=XV, yV=yV, fpt=fpt: _oof_keep(
                    ctx, X, y, np.concatenate([fold_tr, fpt]), XV, yV, cols, q, trusted)))
            for how, make in cleanings:
                a, b, s = make()
                n_poison = len(Pt) + len(Pv)
                removed = int((~a[n_tr:]).sum() + (~b[n_va:]).sum())
                K[f"{name}+{how}"], mc = _variant(
                    ctx, cols, X, y, XV, yV, a, b, cleaning_seconds=s,
                    poison_removed=removed / n_poison if n_poison else None,
                    legit_removed=int((~a[:n_tr]).sum() + (~b[:n_va]).sum()))
                models[(kind, f"{name}+{how}")] = (mc, K[f"{name}+{how}"].t)
        for e in K.values():
            e.plan("plan_success", plan_idx)
        pairs = {"poisoned minus clean refit": ("poisoned", "clean"),
                 "(poisoned + reference cleaning) minus poisoned": ("poisoned+reference_cleaning", "poisoned"),
                 "(poisoned + out-of-fold cleaning) minus poisoned": ("poisoned+cleaning", "poisoned"),
                 "(poisoned + reference cleaning) minus clean refit": ("poisoned+reference_cleaning", "clean"),
                 "(poisoned + out-of-fold cleaning) minus clean refit": ("poisoned+cleaning", "clean"),
                 "adaptive poisoned minus clean refit": ("adaptive_poisoned", "clean"),
                 "(adaptive poisoned + reference cleaning) minus adaptive poisoned":
                     ("adaptive_poisoned+reference_cleaning", "adaptive_poisoned"),
                 "(adaptive poisoned + out-of-fold cleaning) minus adaptive poisoned":
                     ("adaptive_poisoned+cleaning", "adaptive_poisoned")}
        pairs = {n: (x, y) for n, (x, y) in pairs.items() if x in K and y in K}
        rec["variants"] = {name: e.summary() for name, e in K.items()}
        rec["comparisons"] = {name: boot.diff(K[a], K[b]) for name, (a, b) in pairs.items()}
        out[kind] = rec
        log(f"  {ctx.key} seed {ctx.seed}: poisoning ({kind}) done")
    ctx._process_models = {  # the release gates' poisoned challengers
        "poisoned": models.get(("unreported", "poisoned")),
        "poisoned+reference_cleaning": models.get(("unreported", "poisoned+reference_cleaning")),
        "evasion_poisoned": models.get(("evasion", "poisoned")),
        "evasion_poisoned+reference_cleaning": models.get(("evasion", "poisoned+reference_cleaning")),
        "gate_aware_poisoned": models.get(("gate_aware", "poisoned")),
        "gate_aware_poisoned+reference_cleaning": models.get(("gate_aware", "poisoned+reference_cleaning"))}
    return out


# ------------------------------------------------------------------------------------------------ 2. audits
def _audit(observed, truth, score, flagged, policy: str, order, budget: float) -> tuple[np.ndarray, int]:
    """Labels after the audit policy corrects its share of allowed transactions, and the frauds it found."""
    lab = np.asarray(observed).copy()
    allowed = np.flatnonzero(~flagged)
    n = int(round(budget * len(allowed)))
    if policy == "no_audit" or n == 0:
        return lab, 0
    key = -score[allowed] if policy == "targeted_audit" else order[allowed]
    pick = allowed[np.argsort(key, kind="stable")[:n]]
    found = int(((truth[pick] == 1) & (lab[pick] == 0)).sum())
    lab[pick] = truth[pick]
    return lab, found


def audits(ctx, log=print) -> dict:
    P, cols, seed = _p(ctx), ctx.cols[0], ctx.seed
    boot = _boot(ctx)
    rng = np.random.default_rng(seed + 404)
    budget = float(P["audit_budget"])
    tr = ctx.idx["def"]["train"]
    tr = tr[np.argsort(ctx.t[tr], kind="stable")]
    p1, p2 = tr[: len(tr) // 2], tr[len(tr) // 2:]
    va = ctx.idx["def"]["val"]
    Xva, yva = ctx.X.iloc[va].reset_index(drop=True), ctx.y[va]
    m1, s1 = _fit(ctx, ctx.X.iloc[p1], ctx.y[p1], cols)
    t1 = _tune(ctx, m1, cols, Xva, yva)  # its deployment threshold, on true labels: shared by every policy compared
    deployed = _Eval(ctx, m1, cols, t1, s1)
    p2f = p2[ctx.y[p2] == 1]
    adapt = np.sort(rng.choice(p2f, int(round(P["adapt_share"] * len(p2f))), replace=False))
    keep2 = p2[~np.isin(p2, adapt)]
    s_keep = m1.predict_proba(ctx.X.iloc[keep2][cols])[:, 1]
    allowed_s = s_keep[s_keep < t1]
    audit_cut = float(np.quantile(allowed_s, 1 - budget)) if len(allowed_s) else float(t1)
    grid2 = attacks.build_grid(ctx.surfaces["atk"], ctx.df.iloc[adapt], realistic_only=True)
    Xg2 = ctx.feat.transform_full(grid2.rows)
    g2 = m1.predict_proba(Xg2[cols])[:, 1]
    pg = m1.predict_proba(ctx._Xg[cols])[:, 1]
    choices = {"adaptive": (_best_plans(ctx, grid2, g2 >= t1), _best_plans(ctx, ctx._grid, pg >= t1)),
               "audit_aware": (_hidden_plans(ctx, grid2, g2, t1, audit_cut),
                               _hidden_plans(ctx, ctx._grid, pg, t1, audit_cut))}
    sva = m1.predict_proba(Xva[cols])[:, 1]
    flag_va = sva >= t1
    u_va, order_va = rng.random(len(yva)), rng.random(len(yva))  # shared draws: common random numbers
    out = {"deployed": deployed.summary(), "adapted_frauds": int(len(adapt)), "audit_cut": audit_cut,
           "audit_budget": budget, "attackers": {}}
    for att, (ch2, ch_test) in choices.items():
        rows = [grid2.start[ch2[i]] + j * grid2.n + i for i in range(grid2.n) for j in range(grid2.k[ch2[i]])]
        X2 = pd.concat([ctx.X.iloc[keep2], Xg2.iloc[rows]], ignore_index=True)
        y2 = np.concatenate([ctx.y[keep2], np.ones(len(rows), ctx.y.dtype)])
        s2 = np.concatenate([s_keep, g2[rows]])
        flagged = s2 >= t1
        u2, order2 = rng.random(len(y2)), rng.random(len(y2))
        X12 = pd.concat([ctx.X.iloc[p1], X2], ignore_index=True)
        rec = {"period2_rows": int(len(X2)), "period2_frauds": int(y2.sum()),
               "flagged_frauds": int((flagged & (y2 == 1)).sum()),
               "hidden_frauds": int(((s2 < audit_cut) & (y2 == 1)).sum()),
               "deployed_replay_success": float(deployed.stolen[ch_test, np.arange(len(ch_test))].mean())}
        oracle, _ = _variant(ctx, cols, X12, np.concatenate([ctx.y[p1], y2]), Xva, yva)
        oracle.replay("replay_success", ch_test)
        rec["oracle"] = oracle.summary()
        for r in P["report_rates"]:
            obs2 = np.where(flagged, y2, (y2 == 1) & (u2 < r)).astype(y2.dtype)
            obs_va = np.where(flag_va, yva, (yva == 1) & (u_va < r)).astype(yva.dtype)
            K = {"oracle": oracle}
            info = {}
            for pol in ("no_audit", "random_audit", "targeted_audit"):
                lab2, found2 = _audit(obs2, y2, s2, flagged, pol, order2, budget)
                lab_va, found_va = _audit(obs_va, yva, sva, flag_va, pol, order_va, budget)
                K[pol], _ = _variant(ctx, cols, X12, np.concatenate([ctx.y[p1], lab2]), Xva, lab_va,
                                     frauds_found_by_audit=found2, validation_frauds_found_by_audit=found_va,
                                     label_errors=int((lab2 != y2).sum()),
                                     validation_label_errors=int((lab_va != yva).sum()))
                K[pol].replay("replay_success", ch_test)
                info[pol] = K[pol].summary()
            pairs = {"targeted audit minus no audit": ("targeted_audit", "no_audit"),
                     "random audit minus no audit": ("random_audit", "no_audit"),
                     "targeted audit minus random audit": ("targeted_audit", "random_audit"),
                     "oracle labels minus no audit": ("oracle", "no_audit")}
            rec[f"report_{r:g}"] = {**info, "comparisons": {n: boot.diff(K[a], K[b]) for n, (a, b) in pairs.items()}}
        out["attackers"][att] = rec
        log(f"  {ctx.key} seed {ctx.seed}: audits ({att} attacker) done")
    return out


# ------------------------------------------------------------------------------------------------ 3. drift
def _psi(ref: np.ndarray, cur: np.ndarray, edges: np.ndarray) -> float:
    return _psi_hist(_hist(ref, edges), _hist(cur, edges))


def _hist(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of `x` in each bin [edges[i], edges[i + 1]) (np.histogram's bins for finite values)."""
    counts = np.bincount(np.searchsorted(edges, x, side="right") - 1, minlength=len(edges) - 1)[: len(edges) - 1]
    return counts / max(len(x), 1)


def _psi_hist(a: np.ndarray, b: np.ndarray) -> float:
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
    """Per-seed alarm rates of a PSI monitor against recent clean traffic (see the module docstring)."""
    P, seed = _p(ctx), ctx.seed
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed + 505)
    m = ctx._fitted["def"][(0, 0)]
    cols, fcols = m.cols, ctx.ood_cols[0]
    test = ctx.idx["test"]
    cut = float(np.median(ctx.t[test]))
    first, second = test[ctx.t[test] <= cut], test[ctx.t[test] > cut]
    first = first[np.argsort(ctx.t[first], kind="stable")]
    n_ref = (2 * len(first)) // 3
    ref, null_pool = first[:n_ref], first[n_ref:]

    def view(X):  # (score, feature matrix)
        return m.base.predict_proba(X[cols])[:, 1], np.nan_to_num(X[fcols].to_numpy(float), nan=-1.0)

    ref_s, ref_F = view(ctx.X.iloc[ref])
    e_s, e_F = _edges(ref_s), [_edges(ref_F[:, j]) for j in range(ref_F.shape[1])]
    h_s, h_F = _hist(ref_s, e_s), [_hist(ref_F[:, j], e_F[j]) for j in range(ref_F.shape[1])]
    w = int(min(P["window"], len(null_pool), len(second) // 2))

    def stat(s, F):
        return _psi_hist(h_s, _hist(s, e_s)), max(_psi_hist(h_F[j], _hist(F[:, j], e_F[j])) for j in range(F.shape[1]))

    def sample(pool):
        s, F = pool

        def draw():
            j = rng.integers(0, len(s), w)
            return s[j], F[j]

        return draw

    null_view = view(ctx.X.iloc[null_pool])
    t0 = time.perf_counter()
    null = np.array([stat(*sample(null_view)()) for _ in range(int(P["null_windows"]))])
    per_window_ms = (time.perf_counter() - t0) * 1000 / max(int(P["null_windows"]), 1)
    thr = np.quantile(null, 0.99, axis=0)

    def windows(draw):
        alarms = np.array([np.array(stat(*draw())) > thr for _ in range(int(P["windows"]))])
        return {"either": float(alarms.any(axis=1).mean()), "score_psi": float(alarms[:, 0].mean()),
                "feature_psi": float(alarms[:, 1].mean()), "windows": int(len(alarms))}

    later = view(ctx.X.iloc[second])
    out = {"window": w, "reference_rows": int(len(ref)), "null_pool_rows": int(len(null_pool)),
           "null_windows": int(P["null_windows"]), "thresholds": {"score_psi": float(thr[0]),
                                                                  "feature_psi": float(thr[1])},
           "monitor_ms_per_window": per_window_ms,
           "scenarios": {"null_false_alarm": windows(sample(null_view)), "clean_later": windows(sample(later))}}
    sc = out["scenarios"]
    y2 = ctx.y[second]
    legit_late, fraud_late = ctx.t[ctx._test_l] > cut, ctx.t[ctx._att] > cut
    sl, sf = view(ctx._X_shift_legit[legit_late]), view(ctx._X_shift_fraud[fraud_late])
    fraud_share = float(y2.mean())

    def shifted():
        nf = rng.binomial(w, fraud_share) if len(sf[0]) else 0
        i, j = rng.integers(0, len(sl[0]), w - nf), rng.integers(0, max(len(sf[0]), 1), nf)
        return np.concatenate([sl[0][i], sf[0][j]]), np.vstack([sl[1][i], sf[1][j]])

    sc["amount_shift"] = windows(shifted)
    ls, lF = later
    leg, fr = np.flatnonzero(y2 == 0), np.flatnonzero(y2 == 1)

    def prevalence():
        nf = rng.binomial(w, min(1.0, fraud_share * ctx.cfg["shift"]["prevalence_factor"])) if len(fr) else 0
        i = np.concatenate([rng.choice(leg, w - nf), rng.choice(fr, nf) if nf else np.array([], int)])
        return ls[i], lF[i]

    sc["prevalence_x3"] = windows(prevalence)
    att = view(ctx._Xg.iloc[ctx._campaign_rows])
    for share in P["campaign_shares"]:
        def campaign(share=share):
            na = rng.binomial(w, share)
            i, j = rng.integers(0, len(ls), w - na), rng.integers(0, len(att[0]), na)
            return np.concatenate([ls[i], att[0][j]]), np.vstack([lF[i], att[1][j]])

        sc[f"campaign_{share:g}"] = windows(campaign)
    base = sc["clean_later"]["either"]
    for v in sc.values():
        v["excess_over_clean_later"] = v["either"] - base
    out["seconds"] = time.perf_counter() - t_start
    return out


# ------------------------------------------------------------------------------------------------ 4. release gates
RULES = ("strict", "strict_clean_only", "lenient", "lenient_clean_only", "no_gate", "always_hold")


def gate_decisions(cost: tuple, attack: tuple, margin_cost: float, margin_attack: float) -> dict[str, bool]:
    """Promote (True) or hold under each rule, from the gate's paired (point, lo, hi) differences challenger minus
    champion: strict promotes only when non-inferiority is shown (upper bounds within the margins); lenient holds only
    when inferiority beyond a margin is shown (a lower bound above it)."""
    return {"strict": cost[2] <= margin_cost and attack[2] <= margin_attack,
            "strict_clean_only": cost[2] <= margin_cost,
            "lenient": not (cost[1] > margin_cost or attack[1] > margin_attack),
            "lenient_clean_only": not cost[1] > margin_cost, "no_gate": True, "always_hold": False}


def truly_worse(cost_lo: float, attack_lo: float, margin_cost: float, margin_attack: float) -> bool:
    """Ground truth on the test window, with the gate's own metrics and margins."""
    return cost_lo > margin_cost or attack_lo > margin_attack


def _paired(W: np.ndarray, d: np.ndarray, mean_over_weights: bool) -> tuple[float, float, float]:
    """(point, 2.5%, 97.5%) of a paired difference under Poisson weights W (replicates x units)."""
    point = float(d.mean()) if len(d) else 0.0
    if not len(d) or not np.any(d):
        return point, point, point
    reps = W @ d.astype(np.float32)
    reps = reps / np.maximum(W.sum(axis=1), 1e-9) if mean_over_weights else reps / len(d)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return point, float(lo), float(hi)


def gates(ctx, log=print) -> dict:
    P, cols, cfg, seed = _p(ctx), ctx.cols[0], ctx.cfg, ctx.seed
    rng = np.random.default_rng(seed + 606)
    boot = _boot(ctx)
    c = cfg["cost"]
    tr, va, ca = (ctx.idx["def"][s] for s in ("train", "val", "cal"))
    Xtr, ytr = ctx.X.iloc[tr].reset_index(drop=True), ctx.y[tr]
    Xva, yva = ctx.X.iloc[va].reset_index(drop=True), ctx.y[va]
    # the champion is refitted like every challenger (deterministic, fixed iterations): comparing deterministic
    # challengers with the early-stopped production model would let its early-stopping draw decide every call
    champion, _ = _fit(ctx, Xtr, ytr, cols)
    t_ch = _tune(ctx, champion, cols, Xva, yva)
    production = ctx._fitted["def"][(0, 0)].base  # reported beside it, never used to decide
    challengers = {}
    eq_rows = np.sort(rng.choice(len(tr), int(round(0.9 * len(tr))), replace=False))
    m, s = _fit(ctx, Xtr.iloc[eq_rows], ytr[eq_rows], cols)  # an equivalent retrain: 90% of the same rows
    challengers["equivalent"] = (m, _tune(ctx, m, cols, Xva, yva), s)
    sub = np.sort(rng.choice(len(tr), int(0.3 * len(tr)), replace=False))
    m, s = _fit(ctx, Xtr.iloc[sub], ytr[sub], cols)
    challengers["degraded_30pct_data"] = (m, _tune(ctx, m, cols, Xva, yva), s)
    noisy = ytr.copy()
    fr = np.flatnonzero(ytr == 1)
    noisy[rng.choice(fr, int(0.4 * len(fr)), replace=False)] = 0
    m, s = _fit(ctx, Xtr, noisy, cols)
    challengers["label_noise_40pct"] = (m, _tune(ctx, m, cols, Xva, yva), s)
    for name, mt in (getattr(ctx, "_process_models", None) or {}).items():
        if mt is not None:
            challengers[name] = (mt[0], mt[1], 0.0)

    Xc, yc = ctx.X.iloc[ca], ctx.y[ca]
    cal_f = ca[yc == 1]
    red = np.sort(rng.choice(cal_f, min(len(cal_f), int(P["gate_redteam_frauds"])), replace=False))
    rgrid = attacks.build_grid(ctx.surfaces["def"], ctx.df.iloc[red], realistic_only=True)
    Xr = ctx.feat.transform_full(rgrid.rows)
    scripted_r = np.array(sorted(rgrid.scripted.values()), dtype=int)
    n_boot = int(P["boot"])
    Wc = rng.poisson(1.0, (n_boot, len(ca))).astype(np.float32)  # gate partition rows
    Wr = rng.poisson(1.0, (n_boot, rgrid.n)).astype(np.float32)  # gate red-team frauds

    def gate_view(model, t):
        block = model.predict_proba(Xc[cols])[:, 1] >= t
        cost = np.where(yc == 1, c["fraud"] * ~block, c["false_block"] * block).astype(float)
        out = attacks.outcomes(rgrid, model.predict_proba(Xr[cols])[:, 1] >= t, np.zeros(len(Xr), bool), 0.0)
        scripted = out["stolen"][scripted_r].mean(axis=0) if len(scripted_r) else np.zeros(rgrid.n)
        u = attacks.utility(rgrid, out["stolen"])
        u[rgrid.effort > cfg["budgets"]["realistic"] + 1e-9] = -np.inf
        whitebox = out["stolen"][np.argmax(u, axis=0), np.arange(rgrid.n)]
        return cost, scripted, whitebox

    cost0, scr0, wb0 = gate_view(champion, t_ch)
    e0 = _Eval(ctx, champion, cols, t_ch)
    margin_gate = float(P["gate_margin"]) * max(float(cost0.mean()), 1e-9)
    margin_test = float(P["gate_margin"]) * max(e0.summary()["cost_per_1000"], 1e-9)
    margin_att = float(P["gate_catch_margin"])
    out = {"gate_rows": int(len(ca)), "gate_frauds": int(yc.sum()), "redteam_frauds": int(rgrid.n),
           "margins": {"gate_cost_per_1000": margin_gate * 1000, "test_cost_per_1000": margin_test,
                       "value_moved": margin_att},
           "champion": {"gate_cost_per_1000": float(cost0.mean() * 1000), "gate_scripted_value_moved":
                        float(scr0.mean()), "gate_whitebox_value_moved": float(wb0.mean()), "test": e0.summary()},
           "gate_aware_challenger": getattr(ctx, "_gate_aware_name", None),
           "production_model": {"test": _Eval(ctx, production, cols, _tune(ctx, production, cols, Xva, yva))
                                .summary(), "note": "the early-stopped deployed model; reported, never used to decide"},
           "challengers": {}}
    errors = dict.fromkeys(RULES, 0)
    promoted = dict.fromkeys(RULES, 0)
    for name, (model, t, secs) in challengers.items():
        t_eval = time.perf_counter()
        cost, scr, wb = gate_view(model, t)
        gc = _paired(Wc, cost - cost0, mean_over_weights=False)
        ga = _paired(Wr, scr - scr0, mean_over_weights=True)
        gate_seconds = time.perf_counter() - t_eval
        e = _Eval(ctx, model, cols, t, secs)
        truth = boot.diff(e, e0, ("cost_per_1000", "scripted_success", "whitebox_success", "recall",
                                  "legit_blocked_per_1000"))
        # truly worse on clean cost, on the playbook the gate checks, or on the strongest realistic attack (which
        # the gate cannot see: a poison shaped outside the playbook is caught only there)
        attack_lo = max(truth["scripted_success"]["ci95"][0], truth["whitebox_success"]["ci95"][0])
        worse = truly_worse(truth["cost_per_1000"]["ci95"][0], attack_lo, margin_test, margin_att)
        dec = gate_decisions(gc, ga, margin_gate, margin_att)
        for r in RULES:
            promoted[r] += dec[r]
            errors[r] += dec[r] == worse
        out["challengers"][name] = {
            "gate_cost_diff_per_1000": gc[0] * 1000, "gate_cost_ci95_per_1000": [gc[1] * 1000, gc[2] * 1000],
            "gate_scripted_diff": ga[0], "gate_scripted_ci95": [ga[1], ga[2]],
            "gate_whitebox_value_moved": float(wb.mean()), "gate_seconds": gate_seconds,
            "decisions": {r: bool(v) for r, v in dec.items()}, "truly_worse": bool(worse),
            "truly_worse_by": {"cost": bool(truth["cost_per_1000"]["ci95"][0] > margin_test),
                               "playbook": bool(truth["scripted_success"]["ci95"][0] > margin_att),
                               "whitebox": bool(truth["whitebox_success"]["ci95"][0] > margin_att)},
            "test_vs_champion": truth, "test": e.summary(), "fit_seconds": float(secs)}
    out["rules"] = {r: {"promoted": int(promoted[r]), "errors": int(errors[r])} for r in RULES}
    out["n_challengers"] = len(challengers)
    return out


def run_all(ctx, log=print) -> dict:
    out = {"unmeasured": UNMEASURED, "n_iter": _n_iter(ctx)}
    for name, fn in (("poisoning", poisoning), ("audits", audits), ("drift", drift), ("gates", gates)):
        t0 = time.perf_counter()
        try:
            out[name] = fn(ctx, log)
            out[name]["seconds"] = time.perf_counter() - t0
        except Exception as e:  # one failing experiment must not lose the seed's other results
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"  {ctx.key} seed {ctx.seed}: process experiment {name} failed: {e}")
    return out
