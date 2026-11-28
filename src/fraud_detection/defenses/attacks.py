"""Threat models, the attack grid, and attack outcomes.

Every threat attacks the same frauds (the test frauds) through the same surface: a finite grid of plans per dataset
(`surfaces.Surface.plans`). For every (plan, fraud) pair the grid holds the transactions the plan produces, so any
defended system can be scored on the whole grid at once, and each threat is just a rule for picking a plan per fraud:

- none: the identity plan (the clean fraud).
- non_adaptive: a random plan from the dataset's scripted playbook, chosen without looking at any model.
- defense_aware: one plan for every fraud, the one that does best on average against the attacker's surrogate of
  the defended system (it knows which defenses run and how they are configured, so it rebuilds them on its own data).
- unaware: the realistic adaptive attacker without knowledge of the defenses: every candidate plan it probes comes
  from a surrogate of the undefended model (its top few, its population pick and its small-budget pick, the same
  structure as the realistic attacker's), and it probes the live system like the realistic attacker. Comparing it
  with the realistic attacker isolates what knowing the defenses is worth: on the undefended baseline the two make
  identical choices.
- limited_budget: per fraud, realistic capabilities only, the best plan against the surrogate with effort at most the
  small budget, committed without probing (a pure transfer attack).
- realistic: per fraud, realistic capabilities and effort only; it probes the live system with its top few surrogate
  plans (card testing with other compromised accounts) and commits the best observed one.
- adaptive: per fraud, every capability and unlimited effort, more probes.
- whitebox (a bound, not a threat model): per fraud, the best plan of the grid against the true system (unlimited
  probes). It bounds only the grid: edits between grid points (other amount fractions or delays) are not searched,
  so attack success reported anywhere here is a lower bound on what a continuous search could reach.

Stronger attackers can do whatever weaker ones do, so their probe sets contain the weaker attackers' choices: the
realistic attacker also tries the defense-aware and limited-budget plans, and the adaptive attacker also tries the
realistic and unaware attackers' candidates. That makes success ordered by construction (whitebox >= adaptive >=
realistic >= defense-aware and limited budget; adaptive >= unaware) instead of hostage to surrogate errors: an
attacker with more
capability but no feedback can do worse than a weaker one because it over-fits its surrogate (observed in
development), which is a real effect but not what "stronger threat model" means. Probes are generous to the attacker:
they replay the exact plan on the exact fraud and are never noticed.

One more generosity, stated: the surrogate scores candidate plans with the true values of history features (the
victim's and the destination's past activity, a terminal's delayed fraud rate), as if the attacker had observed
them. A real attacker would have to estimate those, so gray-box results are, if anything, too strong.

Knowledge, as specified: the attacker knows the model family, the feature transformations, the threshold rules,
the defense mechanisms and the monitoring logic. It does not know the defender's training data (its surrogate is
trained on a disjoint attacker pool), the defender's random seeds, or individual review outcomes (it optimises
expected success given the known review accuracy). The defense-aware and limited-budget threats are one-shot
transfer attacks that never query the true system; the unaware, realistic and adaptive threats are transfer attacks
with a few exact, unnoticed probes of the live system before committing. The white-box bound is the limit of
unlimited probes over the grid.

Outcome of one plan for one fraud: pieces are attempted in order an hour apart. A blocked piece stops the attack (the
account is frozen), a deferred piece is stopped with the resolution's stop probability, an allowed piece goes
through. The attacker's utility is the expected share of the fraud's value it moves, minus a small effort penalty
that breaks ties toward simpler plans.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_detection.defenses.surfaces import Surface

EFFORT_PENALTY = 0.01  # utility lost per unit of effort; small, so it only breaks ties


@dataclass(frozen=True)
class Threat:
    key: str
    title: str
    choice: str  # none | random_scripted | population | per_fraud
    model: str  # surrogate (of the defended system) | baseline (surrogate of the undefended model) | true
    capability: str  # realistic | all
    budget: str  # none | small | realistic (values come from the run configuration)
    knows_defenses: bool
    bound: bool = False  # True: an upper bound reported separately, not one of the threat models
    summary: str = ""
    includes: tuple[str, ...] = ()  # weaker threats whose candidates this one also probes


THREATS: dict[str, Threat] = {t.key: t for t in (
    Threat("none", "No attack", "none", "surrogate", "realistic", "none", False,
           summary="Clean test frauds."),
    Threat("non_adaptive", "Non-adaptive", "random_scripted", "surrogate", "realistic", "none", False,
           summary="Each fraud uses a random playbook evasion; the attacker looks at no model."),
    Threat("defense_aware", "Defense-aware", "population", "surrogate", "realistic", "realistic", True,
           summary="One evasion for all frauds, chosen against a surrogate of the defended system."),
    Threat("unaware", "Adaptive, unaware of the defenses", "per_fraud", "baseline", "realistic", "realistic", False,
           summary="The realistic attacker's search and probes, with candidates from a surrogate of the undefended "
                   "model.", includes=("defense_aware", "limited_budget")),
    Threat("limited_budget", "Adaptive, limited budget", "per_fraud", "surrogate", "realistic", "small", True,
           summary="Per-fraud search against the surrogate, realistic capabilities, small effort budget, no probing."),
    Threat("realistic", "Adaptive, realistic constraints", "per_fraud", "surrogate", "realistic", "realistic", True,
           summary="Per-fraud search, realistic capabilities and effort; probes its top plans and keeps the best.",
           includes=("defense_aware", "limited_budget")),
    Threat("adaptive", "Adaptive", "per_fraud", "surrogate", "all", "none", True,
           summary="Per-fraud search, every capability (bank-side levers too), unlimited effort, more probes.",
           includes=("realistic", "unaware")),
    Threat("whitebox", "White-box bound", "per_fraud", "true", "all", "none", True, bound=True,
           summary="Per-fraud search of the grid against the true system: what unlimited probing of the grid "
                   "reaches."),
)}
MAIN_THREATS = tuple(k for k, t in THREATS.items() if not t.bound)


@dataclass
class Grid:
    """All plans applied to all target frauds. Rows of plan p occupy [start[p], start[p] + k[p] * n), piece-major."""

    plans: list[dict]
    effort: np.ndarray
    realistic: np.ndarray
    k: np.ndarray
    n: int
    rows: pd.DataFrame
    start: np.ndarray
    scripted: dict[str, int]

    def index(self, plans: np.ndarray, k: int) -> np.ndarray:
        """Row positions (len(plans), k, n) for plans that all have k pieces."""
        return (self.start[plans][:, None, None] + np.arange(k)[None, :, None] * self.n
                + np.arange(self.n)[None, None, :])


def build_grid(surface: Surface, frauds: pd.DataFrame, realistic_only: bool = False,
               exclude: tuple[str, ...] = ()) -> Grid:
    frauds = frauds.reset_index(drop=True)
    plans = surface.plans(realistic_only, exclude)
    parts, start, pos = [], [], 0
    for i, plan in enumerate(plans):
        r = surface.apply(frauds, plan)
        r["plan"] = i
        start.append(pos)
        pos += len(r)
        parts.append(r)
    rows = pd.concat(parts, ignore_index=True)
    rows["unit"] = rows["plan"].to_numpy() * len(frauds) + rows["unit"].to_numpy()  # one fraud under one plan
    scripted = {}
    for name, plan in surface.scripted.items():
        full = {**surface.identity(), **plan}
        if full in plans:
            scripted[name] = plans.index(full)
    return Grid(plans=plans, effort=np.array([surface.effort(p) for p in plans]),
                realistic=np.array([surface.is_realistic(p) for p in plans]),
                k=np.array([surface.pieces(p) for p in plans]), n=len(frauds), rows=rows, start=np.array(start),
                scripted=scripted)


def outcomes(grid: Grid, block: np.ndarray, defer: np.ndarray, stop_deferred: float) -> dict[str, np.ndarray]:
    """Per (plan, fraud): expected share of value moved (`stolen`), probability the attack is stopped at some piece
    (`catch`), and expected numbers of deferred and of blocked attempts. Arrays of shape (n_plans, n_frauds)."""
    P, n = len(grid.plans), grid.n
    passp = np.where(block, 0.0, np.where(defer, 1.0 - stop_deferred, 1.0))
    value = grid.rows["value_share"].to_numpy(float)
    out = {key: np.zeros((P, n)) for key in ("stolen", "catch", "deferred", "blocked")}
    for k in np.unique(grid.k):
        ps = np.flatnonzero(grid.k == k)
        idx = grid.index(ps, int(k))
        pp, v = passp[idx], value[idx]
        reach = np.cumprod(np.concatenate([np.ones((len(ps), 1, n)), pp[:, :-1, :]], axis=1), axis=1)
        out["stolen"][ps] = (reach * pp * v).sum(axis=1)
        out["catch"][ps] = 1.0 - np.prod(pp, axis=1)
        out["deferred"][ps] = (reach * defer[idx]).sum(axis=1)
        out["blocked"][ps] = (reach * block[idx]).sum(axis=1)
    return out


def utility(grid: Grid, stolen: np.ndarray) -> np.ndarray:
    return stolen - EFFORT_PENALTY * grid.effort[:, None]


def allowed(grid: Grid, threat: Threat, budgets: dict[str, float]) -> np.ndarray:
    ok = np.ones(len(grid.plans), bool) if threat.capability == "all" else grid.realistic.copy()
    if threat.budget != "none":
        ok &= grid.effort <= budgets[threat.budget] + 1e-9
    return ok


def _top(u: np.ndarray, q: int) -> np.ndarray:
    """Boolean (plans, frauds): each fraud's q highest-utility plans (ties to the lower index)."""
    mask = np.zeros(u.shape, bool)
    q = max(1, min(int(q), u.shape[0]))
    order = np.argsort(-u, axis=0, kind="stable")[:q]
    np.put_along_axis(mask, order, True, axis=0)
    return mask & np.isfinite(u)


def choose_all(grid: Grid, u_surrogate: np.ndarray, u_true: np.ndarray, budgets: dict[str, float],
               probes: dict[str, int], scripted_draw: np.ndarray,
               u_baseline: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Plan index per fraud for every threat. `scripted_draw` is the non-adaptive attacker's per-fraud playbook pick
    (fixed per seed, independent of the defended system); `probes[t]` is how many plans threat t may try on the live
    system before committing (1: commit the surrogate's favourite); `u_baseline` is the utility under a surrogate of
    the undefended model (the unaware attacker's view). Every candidate a threat probes comes from its own view: the
    unaware attacker's population and small-budget candidates are computed on the undefended surrogate, so it and the
    realistic attacker differ only in what they know."""
    f = np.arange(grid.n)
    views = {"surrogate": u_surrogate, "baseline": u_surrogate if u_baseline is None else u_baseline}
    cand: dict = {}

    def mask(key: str, view: str) -> np.ndarray:
        """Plans threat `key` would probe if it saw the system through `view`: its own picks plus those of the
        threats it includes, from the same view (an included unaware attacker keeps its own, undefended view)."""
        if (key, view) not in cand:
            t = THREATS[key]
            u = np.where(allowed(grid, t, budgets)[:, None], views[view], -np.inf)
            if t.choice == "population":
                m = np.zeros(u.shape, bool)
                m[int(np.argmax(u.mean(axis=1)))] = True
            else:
                m = _top(u, probes.get(key, 1))
                for w in t.includes:
                    m = m | mask(w, "baseline" if THREATS[w].model == "baseline" else view)
            cand[(key, view)] = m
        return cand[(key, view)]

    out = {}
    for key, t in THREATS.items():
        if t.choice == "none":
            out[key] = np.zeros(grid.n, dtype=np.int64)
        elif t.choice == "random_scripted":
            out[key] = scripted_draw.astype(np.int64)
        elif t.model == "true":
            ok = allowed(grid, t, budgets)[:, None]
            out[key] = np.argmax(np.where(ok, u_true, -np.inf), axis=0).astype(np.int64)
        else:
            m = mask(key, t.model)
            if t.choice == "population" or (m.sum(axis=0).max() <= 1 and not t.includes):
                u = np.where(m, views[t.model], -np.inf)  # one candidate: committed without probing
                out[key] = np.argmax(u, axis=0).astype(np.int64)
            else:
                out[key] = np.argmax(np.where(m, u_true, -np.inf), axis=0).astype(np.int64)
            assert np.all(m[out[key], f]), key
    return out


def realised(out: dict[str, np.ndarray], choice: np.ndarray) -> dict[str, np.ndarray]:
    f = np.arange(len(choice))
    return {key: v[choice, f] for key, v in out.items()}
