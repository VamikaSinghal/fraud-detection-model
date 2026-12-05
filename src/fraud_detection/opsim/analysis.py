"""Statistics on stored runs: seed confidence intervals, paired comparisons, Pareto frontiers, the decision map.

- Seed CIs: mean over seeds +- t(0.975, n-1) x sd / sqrt(n). Seeds are independent worlds (traffic, fraud draws,
  reviewer coins), so this is the uncertainty of the simulation outcome given the assumptions; it says nothing about
  whether the assumptions are right.
- Paired differences: every policy in a (variant, seed) faced the same customers and the same fraud draws, so the
  comparison with the best policy uses per-seed differences. "Tied with the best" means the 95% CI of the mean
  paired difference contains zero. A day-block bootstrap (resampling (seed, week) blocks of daily cost, paired across
  policies) is the second opinion used in the report for the main comparison.
- Pareto: minimise (operating cost, fraud cost, friction cost) on seed means; a policy is on the frontier when no
  other policy is at least as good on all three and better on one.
- Weight map: which frontier policy minimises w_op x operating + w_fraud x fraud + w_fric x friction, over a grid of
  weights. Equal weights reproduce total cost; the map shows how far a team's priorities must move before another
  policy becomes the right choice.
- Decision map: per factorial cell (and per sensitivity level), the cheapest policy, the policies tied with it, and
  the Pareto-dominated ones; a shallow decision tree turns the cells into readable rules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

OBJECTIVES = ("cost_operating", "cost_fraud", "cost_friction")


def ci_halfwidth(x: np.ndarray, level: float = 0.95) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarize_metrics(runs: pd.DataFrame, metrics: list[str], by=("variant", "policy")) -> pd.DataFrame:
    g = runs.groupby(list(by))
    out = {}
    for m in metrics:
        out[m] = g[m].mean()
        out[f"{m}_ci"] = g[m].apply(lambda s: ci_halfwidth(s.to_numpy()))
    out["seeds"] = g["seed"].nunique()
    return pd.DataFrame(out).reset_index()


def paired_vs_best(runs: pd.DataFrame, metric: str = "cost_total", by: str = "variant") -> pd.DataFrame:
    """For each variant: the best policy by mean `metric`, and each policy's paired difference from it."""
    rows = []
    for var, g in runs.groupby(by):
        piv = g.pivot_table(index="seed", columns="policy", values=metric)
        means = piv.mean()
        best = means.idxmin()
        for p in piv.columns:
            diff = (piv[p] - piv[best]).dropna()
            hw = ci_halfwidth(diff.to_numpy())
            rows.append({by: var, "policy": p, "mean": means[p], "best": best, "diff": diff.mean(), "diff_ci": hw,
                         "rel_diff": diff.mean() / means[best] if means[best] else np.nan,
                         "tied": bool(p == best or (not np.isnan(hw) and diff.mean() - hw <= 0)),
                         "rank": int(means.rank()[p])})
    return pd.DataFrame(rows)


def pareto_mask(points: np.ndarray) -> np.ndarray:
    """True for points not dominated by any other (all objectives minimised)."""
    n = len(points)
    keep = np.ones(n, bool)
    for i in range(n):
        others = np.delete(points, i, axis=0)
        dom = (others <= points[i]).all(1) & (others < points[i]).any(1)
        keep[i] = not dom.any()
    return keep


def pareto_table(means: pd.DataFrame, by: str = "variant", objectives=OBJECTIVES) -> pd.DataFrame:
    """`means` has one row per (by, policy) with the objective columns; adds `pareto` and `dominated_by`."""
    out = []
    for _, g in means.groupby(by):
        P = g[list(objectives)].to_numpy(float)
        mask = pareto_mask(P)
        g = g.assign(pareto=mask)
        dominated_by = []
        for i in range(len(g)):
            dom = [g["policy"].iloc[j] for j in range(len(g))
                   if j != i and (P[j] <= P[i]).all() and (P[j] < P[i]).any()]
            dominated_by.append(", ".join(dom))
        out.append(g.assign(dominated_by=dominated_by))
    return pd.concat(out, ignore_index=True)


def simplex_grid(step: float = 0.05) -> np.ndarray:
    k = int(round(1 / step))
    pts = [(i / k, j / k, (k - i - j) / k) for i in range(k + 1) for j in range(k + 1 - i)]
    return np.array(pts)


def weight_map(means: pd.DataFrame, objectives=OBJECTIVES, step: float = 0.05) -> pd.DataFrame:
    """Winner for each weight vector on the simplex (weights scaled so equal weights = total cost)."""
    W = simplex_grid(step) * len(objectives)
    P = means[list(objectives)].to_numpy(float)
    scores = W @ P.T
    win = means["policy"].to_numpy()[scores.argmin(1)]
    return pd.DataFrame({**{f"w_{o}": W[:, i] / len(objectives) for i, o in enumerate(objectives)}, "winner": win})


def block_bootstrap_diff(daily: pd.DataFrame, a: str, b: str, metric: str = "cost_total", block_days: int = 7,
                         n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap of total(a) - total(b) over (seed, week) blocks of daily cost."""
    d = daily[daily["policy"].isin([a, b])].copy()
    d["block"] = d["seed"].astype(str) + ":" + (d["day"] // block_days).astype(str)
    piv = d.pivot_table(index="block", columns="policy", values=metric, aggfunc="sum")
    if a not in piv or b not in piv:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan}
    diff = (piv[a] - piv[b]).to_numpy()
    rng = np.random.default_rng(seed)
    n_seeds = d["seed"].nunique()
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(n_boot)]) / n_seeds
    return {"diff": float(diff.sum() / n_seeds), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975))}


def decision_rules(cells: pd.DataFrame, factor_cols: list[str], target: str = "best", max_depth: int = 3) -> str:
    """A shallow decision tree from factor levels to the best policy, printed as rules."""
    from sklearn.tree import DecisionTreeClassifier

    X = cells[factor_cols].astype(float).to_numpy()
    y = cells[target].to_numpy()
    if len(set(y)) < 2:
        return f"every cell: {y[0]}"
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=2, random_state=0).fit(X, y)
    acc = tree.score(X, y)
    names = [c.split(".")[-1] for c in factor_cols]
    return _tree_text(tree, names) + f"\n(training accuracy {acc:.0%} over {len(y)} cells)"


def _tree_text(tree, names: list[str]) -> str:
    """Like sklearn's export_text, but a split whose every leaf names the same policy is printed as that one leaf,
    with the number of cells it covers."""
    t = tree.tree_
    classes = tree.classes_

    def leaves(i):
        if t.children_left[i] < 0:
            return {classes[int(np.argmax(t.value[i][0]))]}
        return leaves(t.children_left[i]) | leaves(t.children_right[i])

    lines = []

    def walk(i, depth):
        pad = "|   " * depth
        same = leaves(i)
        if t.children_left[i] < 0 or len(same) == 1:
            lines.append(f"{pad}|--- {next(iter(same))} ({int(t.n_node_samples[i])} cells)")
            return
        name, thr = names[t.feature[i]], t.threshold[i]
        lines.append(f"{pad}|--- {name} <= {thr:g}")
        walk(t.children_left[i], depth + 1)
        lines.append(f"{pad}|--- {name} >  {thr:g}")
        walk(t.children_right[i], depth + 1)

    walk(0, 0)
    return "\n".join(lines) + "\n"
