"""Counterfactual explanations: the smallest change that flips the decision.

Two audiences want the same computation:

1. Recourse. A legitimate customer whose transaction was flagged (a false positive) is owed an answer to
   "what about this transaction would have had to be different?". A SHAP attribution says which features
   pushed the score; a counterfactual says what concrete change would have passed.
2. Fragility. For a correctly flagged fraud, the same search gives the smallest edit a fraudster could make to
   the fields under their control to drop below the threshold. `adversarial.py` tries five hand-written
   evasion strategies; this is the per-transaction minimum over a search space, so it is a tighter lower
   bound on the effort an evader needs, and it shows which field each decision hinges on.

Search space: the actions a sender can actually take, each applied with consistent books so the search cannot
"evade" by producing a transaction the payment system would never record:

- amount: send a different amount; the sender's new balance follows (old - amount, floored at zero; old + amount
  for CASH_IN) and a customer destination's new balance follows (old + amount);
- newbalanceDest: book the destination's balance differently (the destination-side inconsistency that legitimate
  PaySim traffic shows), amount fixed;
- step: move the transaction up to a day earlier or later.

Type, the prior balances, the identities and the account history are fixed. The search is greedy coordinate
descent with all candidates scored in one batch per step: take the cheapest single action that flips the
decision if one exists, otherwise the action that lowers the score most, and repeat. Distance is the sum over
actions of |new - old| / (|old| + 1), with a day counting as 1.0 for step. Run against the hardened model as
well, the report shows whether adversarial training moved the boundary further from the frauds.

Two targets are searched. The raw target is the model alone: get the score under the tuned threshold. The
full-stack target is what a fraudster actually faces in production: the calibrated probability must fall into the
auto-allow band and the out-of-distribution detector must not fire, since either the review band or the OOD flag
sends the transaction to a human. The gap between the two is the protection the rest of the stack adds.

`search(..., realistic=True)` restricts the sender to what a fraudster can actually do (see
`adaptive_attack.py`): only amount and step are actions; the amount stays within the available balance (no
overdraft, so newbalanceOrig = oldbalanceOrg - amount exactly); the destination keeps the bank's booking rule of
the original transaction (a destination whose balance did not move still does not move; one booked consistently
follows the new amount), because the sender does not write the recipient's books (audit AUD-15); and the
transaction can only be delayed, by up to a day. The default (`realistic=False`) is the published search, in which
an amount edit also re-books a frozen customer destination as old + amount and amounts up to twice the original are
allowed, i.e. it grants both of those capabilities implicitly. In both modes the amount grid starts above zero: it
used to start at zero, and a quarter of the published flips of detected frauds were transfers of nothing.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.features import proba as _proba

COUNTERFACTUAL_PATH = config.ROOT / "reports" / "counterfactual.md"
MUTABLE = ["amount", "newbalanceDest", "step"]
REALISTIC_MUTABLE = ["amount", "step"]  # what the sender controls; the destination's books are the bank's
OUTGOING = {"TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"}
FOLLOWS = {"amount": ["newbalanceOrig", "newbalanceDest"]}  # fields rewritten by an action
FRAGILE = 0.10  # a flip within this total relative change counts as fragile


def _grid(rows: pd.DataFrame, field: str, n: int, realistic: bool = False) -> np.ndarray:
    """(len(rows), n) feasible candidate values for one action's primary field. Realistic: an outgoing amount lies
    in (0, available balance] and the step can only move later, by up to a day."""
    if field == "amount" and realistic:
        bal = rows["oldbalanceOrg"].to_numpy(float)
        out = rows["type"].isin(OUTGOING).to_numpy()
        hi = np.where(out, bal, np.maximum(2 * rows["amount"].to_numpy(), 100.0))
        lo = hi / n
    elif field == "amount":  # starts above zero: "send nothing" is not a transaction, let alone a counterfactual
        hi = np.maximum(2 * rows["amount"].to_numpy(), 100.0)
        lo = hi / n
    elif field == "newbalanceDest":
        lo, hi = np.zeros(len(rows)), rows["oldbalanceDest"].to_numpy() + 2 * rows["amount"].to_numpy()
    elif field == "step":
        s = rows["step"].to_numpy()
        lo, hi = (s, s + 24) if realistic else (np.maximum(s - 24, 0), s + 24)
    else:
        raise ValueError(field)
    t = np.linspace(0, 1, n)
    vals = lo[:, None] + (hi - lo)[:, None] * t[None, :]
    return np.round(vals) if field == "step" else vals


def apply(c: pd.DataFrame, field: str, values: np.ndarray, realistic: bool = False) -> pd.DataFrame:
    """Apply one action with consistent books. `c` is modified and returned. Realistic: the destination keeps the
    bank's booking rule of the row (frozen stays frozen, consistent follows the amount) instead of being re-booked as
    old + amount."""
    if realistic and field == "amount":
        from fraud_detection.adaptive_attack import booking_mode

        consistent = booking_mode(c) == "consistent"  # the rule, read before the amount changes
    c[field] = values
    if field == "amount":
        out = c["type"].isin(OUTGOING).to_numpy()
        old, amt = c["oldbalanceOrg"].to_numpy(float), c["amount"].to_numpy(float)
        c["newbalanceOrig"] = np.where(out, np.maximum(old - amt, 0.0), old + amt)
        if realistic:
            c["newbalanceDest"] = np.where(consistent, c["oldbalanceDest"].to_numpy(float) + amt,
                                           c["newbalanceDest"].to_numpy(float))
        else:
            customer = ~c["nameDest"].astype(str).str.startswith("M").to_numpy()
            c["newbalanceDest"] = np.where(customer, c["oldbalanceDest"].to_numpy(float) + amt,
                                           c["newbalanceDest"].to_numpy(float))
    return c


def _distance(cur: pd.DataFrame, orig: pd.DataFrame) -> np.ndarray:
    d = np.zeros(len(cur))
    for f in MUTABLE:
        delta = np.abs(cur[f].to_numpy(float) - orig[f].to_numpy(float))
        d += delta / 24.0 if f == "step" else delta / (np.abs(orig[f].to_numpy(float)) + 1.0)
    return d


def raw_objective(bundle: dict, df: pd.DataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(badness to minimise, passes) for the model alone."""
    p = _proba(bundle, df)
    return p, p < threshold


def full_stack_objective(bundle: dict, df: pd.DataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(badness, passes) for the deployed stack: pass only if the decision is auto-allow (`legit`), which needs the
    calibrated probability under the review band and no out-of-distribution flag. OOD rows get badness 1."""
    from fraud_detection.predict import score

    s = score(df.drop(columns=[config.TARGET], errors="ignore"), bundle)
    bad = s["calibrated_probability"].to_numpy() if "calibrated_probability" in s else s["fraud_probability"].to_numpy()
    if "is_ood" in s:
        bad = np.where(s["is_ood"].to_numpy(), 1.0, bad)
    passes = (s["decision"] == "legit").to_numpy() if "decision" in s else s["fraud_probability"].to_numpy() < threshold
    return bad, passes


def search(bundle: dict, rows: pd.DataFrame, threshold: float, max_steps: int = 3, grid: int = 24,
           full_stack: bool = False, realistic: bool = False) -> pd.DataFrame:
    """Greedy coordinate descent per row; all rows and candidates are scored together at each step. `realistic`
    restricts the actions to what a sender controls (module docstring)."""
    objective = full_stack_objective if full_stack else raw_objective
    actions = REALISTIC_MUTABLE if realistic else MUTABLE
    orig = rows.reset_index(drop=True).copy()
    cols = list(dict.fromkeys(MUTABLE + [c for fs in FOLLOWS.values() for c in fs]))
    orig[cols] = orig[cols].astype(float)
    cur = orig.copy()
    p, flipped = objective(bundle, cur, threshold)
    p, flipped = np.array(p, dtype=float), np.array(flipped, dtype=bool)  # own, writable copies
    p0 = p.copy()
    edits: list[list[dict]] = [[] for _ in range(len(orig))]
    for _step in range(max_steps):
        active = np.where(~flipped)[0]
        if len(active) == 0:
            break
        base = cur.iloc[active].reset_index(drop=True)
        cands, meta = [], []
        for f in actions:
            vals = _grid(orig.iloc[active].reset_index(drop=True) if realistic else base, f, grid, realistic)
            for j in range(grid):
                cands.append(apply(base.copy(), f, vals[:, j], realistic))
                meta.append(np.full(len(base), f, dtype=object))
        cand = pd.concat(cands, ignore_index=True)
        field = np.concatenate(meta)
        row_of = np.tile(np.arange(len(base)), len(actions) * grid)
        pc, passes_c = objective(bundle, cand, threshold)
        orig_rep = orig.iloc[active].reset_index(drop=True).iloc[row_of].reset_index(drop=True)
        dist = _distance(cand, orig_rep)
        for k, i in enumerate(active):
            m = row_of == k
            pk, dk, flips = pc[m], dist[m], passes_c[m]
            best = np.where(flips, dk, np.inf).argmin() if flips.any() else pk.argmin()
            if not flips.any() and pk[best] >= p[i] - 1e-6:
                continue  # nothing lowers the score; stop editing this row
            idx = np.where(m)[0][best]
            f = field[idx]
            edits[i].append({"field": f, "from": float(cur.at[i, f]), "to": float(cand.at[idx, f])})
            for col in [f] + FOLLOWS.get(f, []):
                cur.at[i, col] = cand.at[idx, col]
            p[i] = pk[best]
            flipped[i] = bool(flips[best])
    out = pd.DataFrame({"p0": p0, "p_final": p, "flipped": flipped, "distance": _distance(cur, orig),
                        "n_edits": [len(e) for e in edits],
                        "fields": [",".join(sorted({e["field"] for e in es})) or "-" for es in edits]})
    out["edits"] = edits
    out.loc[~out.flipped, "distance"] = np.nan
    return out


REALISTIC_KEY = "detected frauds/baseline (realistic)"  # the same search with sender-only actions


def summarise(res: pd.DataFrame) -> dict:
    ok = res[res.flipped]
    fields = ok["fields"].value_counts()
    return {"n": int(len(res)), "flip_rate": float(res.flipped.mean()),
            "median_distance": float(ok.distance.median()) if len(ok) else None,
            "fragile_share": float((res.distance <= FRAGILE).mean()),
            "single_edit_share": float(((res.n_edits == 1) & res.flipped).mean()),
            "fields": {k: int(v) for k, v in fields.items()}}


def _example(res: pd.DataFrame, rows: pd.DataFrame) -> str | None:
    ok = res[res.flipped].sort_values("distance")
    if ok.empty:
        return None
    i = ok.index[len(ok) // 2]
    r = rows.reset_index(drop=True).iloc[i]
    steps = "; ".join(f"{e['field']} {e['from']:,.2f} -> {e['to']:,.2f}" for e in res.at[i, "edits"])
    return (f"{r['type']} of {r['amount']:,.2f} from a balance of {r['oldbalanceOrg']:,.2f} "
            f"(score {res.at[i, 'p0']:.3f}): {steps} (score {res.at[i, 'p_final']:.3f}, distance "
            f"{res.at[i, 'distance']:.3f})")


def plot(results: dict[str, pd.DataFrame], path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.linspace(0, 2, 41)
    for name, res in results.items():
        d = res.distance.dropna().clip(upper=2)
        if len(d):
            ax.hist(d, bins=bins, alpha=0.5, label=f"{name} (n={len(res)}, flipped {res.flipped.mean():.0%})")
    ax.axvline(FRAGILE, color="k", ls="--", lw=1, label=f"fragile line ({FRAGILE:.0%})")
    ax.set(title="Distance to the decision boundary", xlabel="sum of relative changes over edited fields",
           ylabel="transactions")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(summary: dict, examples: dict, threshold: float, path=None):
    path = path or COUNTERFACTUAL_PATH
    L = ["# Counterfactual explanations: recourse and fragility", "", f"_Data: {config.data_source()}._", "",
         f"Greedy search over the actions {', '.join(MUTABLE)} (books kept consistent: the sender's and a customer "
         "destination's new balance follow the amount) for the smallest edit that takes the raw score below the tuned "
         f"threshold ({threshold:.4f}). Distance = sum over actions of |new - old| / (|old| + 1), a day = 1.0 for "
         f"step; a flip within {FRAGILE:.0%} is called fragile.", "",
         "| Set | Model | n | Flipped | Median distance | Fragile (<= 10%) | One edit enough | Fields edited |",
         "|---|---|---|---|---|---|---|---|"]
    for key, s in summary.items():
        set_, model = key.split("/")
        fields = ", ".join(f"{k} ({v})" for k, v in list(s["fields"].items())[:3]) or "-"
        md = f"{s['median_distance']:.3f}" if s["median_distance"] is not None else "-"
        L.append(f"| {set_} | {model} | {s['n']} | {s['flip_rate']:.0%} | {md} | {s['fragile_share']:.0%} | "
                 f"{s['single_edit_share']:.0%} | {fields} |")
    tp = summary.get("detected frauds/baseline"); hard = summary.get("detected frauds/hardened")
    fp = summary.get("false positives/baseline"); fs = summary.get("detected frauds/full stack")
    L += ["", "## Fragility of true positives", ""]
    real = summary.get(REALISTIC_KEY)
    if tp and real:
        L += [f"**Read this first.** The unrestricted search below may rewrite how the destination's bank books the "
              f"transfer, which a sender cannot do. Restricted to what a sender controls (an amount within the "
              f"available balance with the bank's booking kept, and a delay of up to a day), "
              f"{real['fragile_share']:.0%} of the caught frauds can be hidden within {FRAGILE:.0%} relative change "
              f"and {real['flip_rate']:.0%} at any distance. The unrestricted figure, {tp['fragile_share']:.0%}, is "
              "an upper bound on a capability no real attacker has; quote the realistic one.", ""]
    if tp:
        L.append(f"{tp['fragile_share']:.0%} of the frauds the baseline model catches can be hidden by edits totalling "
                 f"no more than {FRAGILE:.0%} relative change, and {tp['single_edit_share']:.0%} by editing a single "
                 f"field. The field that most often does it is `{next(iter(tp['fields']), '-')}`. This is the "
                 "per-transaction floor under the fixed attacks in `reports/robustness.md`.")
        if hard:
            moved = (hard["median_distance"] or 0) > (tp["median_distance"] or 0)
            direction = "further from" if moved else "no further from"
            L.append("")
            L.append(f"Adversarial training moves the boundary {direction} the frauds: fragile share "
                     f"{tp['fragile_share']:.0%} -> {hard['fragile_share']:.0%}, median distance "
                     f"{tp['median_distance'] or float('nan'):.3f} -> {hard['median_distance'] or float('nan'):.3f}.")
    if examples.get("detected frauds/baseline"):
        L += ["", f"Median-cost example: {examples['detected frauds/baseline']}"]
    if tp and fs:
        L += ["", "## The whole stack, not just the model", "",
              "Against the deployed decision (calibrated probability in the auto-allow band and no out-of-distribution "
              f"flag), {fs['flip_rate']:.0%} of the same frauds can still be edited into an automatic allow, "
              f"{fs['fragile_share']:.0%} within {FRAGILE:.0%} relative change, median distance "
              f"{fs['median_distance'] if fs['median_distance'] is not None else float('nan'):.3f} "
              f"(model alone: {tp['flip_rate']:.0%}, {tp['fragile_share']:.0%}, "
              f"{tp['median_distance'] if tp['median_distance'] is not None else float('nan'):.3f}). "
              + ("The review band and OOD detector add real protection: an evader must move further, and the rest land "
                 "in front of a human." if fs["fragile_share"] < tp["fragile_share"] - 0.1 else
                 "The band and the detector add little here: an edit that fools the model also clears the band, so "
                 "the review budget is not where this model's robustness comes from.")]
        if examples.get("detected frauds/full stack"):
            L += ["", f"Median-cost example against the full stack: {examples['detected frauds/full stack']}"]
    L += ["", "## Recourse for false positives", ""]
    if fp:
        L.append(f"{fp['flip_rate']:.0%} of wrongly flagged legitimate transactions have a counterfactual within the "
                 f"search budget; the typical one changes `{next(iter(fp['fields']), '-')}` with median distance "
                 f"{fp['median_distance'] if fp['median_distance'] is not None else float('nan'):.3f}. "
                 "Where the only recourse is an edit the customer cannot reasonably make (booking the recipient's "
                 "balance differently, say), the flag is not something the customer can act on and the review band "
                 "is the right place for it.")
        if examples.get("false positives/baseline"):
            L += ["", f"Median-cost example: {examples['false positives/baseline']}"]
    else:
        L.append("No false positives in the test set at this threshold.")
    L += ["", "Scores in the first table are the raw model probability; the full-stack section uses the deployed "
          "decision, including the calibrated review band and the OOD detector.", "",
          "Figure: `reports/figures/counterfactual.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--max-rows", type=int, default=300, help="per set (detected frauds, false positives)")
    p.add_argument("--max-steps", type=int, default=3)
    p.add_argument("--grid", type=int, default=24)
    p.add_argument("--no-hardened", action="store_true")
    a = p.parse_args()
    bundle = joblib.load(a.model)
    thr = bundle.get("threshold", 0.5)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    proba = _proba(bundle, test)
    pred = proba >= thr
    y = test[config.TARGET].to_numpy()
    sets = {"detected frauds": test[pred & (y == 1)], "false positives": test[pred & (y == 0)]}
    models = {"baseline": bundle}
    hard = config.MODELS_DIR / "hardened.joblib"
    if hard.exists() and not a.no_hardened:
        models["hardened"] = joblib.load(hard)

    summary, examples, results = {}, {}, {}
    for set_name, rows in sets.items():
        rows = rows.sample(n=min(a.max_rows, len(rows)), random_state=config.SEED) if len(rows) else rows
        for model_name, b in models.items():
            if set_name == "false positives" and model_name == "hardened":
                continue
            if rows.empty:
                continue
            t = b.get("threshold", thr)
            if model_name == "hardened":  # only rows the hardened model also catches
                keep = _proba(b, rows) >= t
                rows_m = rows[keep]
            else:
                rows_m = rows
            if rows_m.empty:
                continue
            print(f"{set_name} / {model_name}: searching {len(rows_m)} rows")
            res = search(b, rows_m, t, a.max_steps, a.grid)
            key = f"{set_name}/{model_name}"
            summary[key] = summarise(res); examples[key] = _example(res, rows_m); results[key] = res
            print(f"  flipped {res.flipped.mean():.0%}, fragile {summary[key]['fragile_share']:.0%}, "
                  f"fields {summary[key]['fields']}")
            if set_name == "detected frauds" and model_name == "baseline":
                print(f"{set_name} / realistic: searching {len(rows_m)} rows with sender-only actions")
                res_r = search(b, rows_m, t, a.max_steps, a.grid, realistic=True)
                summary[REALISTIC_KEY] = summarise(res_r); examples[REALISTIC_KEY] = _example(res_r, rows_m)
                results[REALISTIC_KEY] = res_r
                print(f"  flipped {res_r.flipped.mean():.0%}, fragile {summary[REALISTIC_KEY]['fragile_share']:.0%}")
            if set_name == "detected frauds" and model_name == "baseline" and ("calibrator" in b or "ood" in b):
                print(f"{set_name} / full stack: searching {len(rows_m)} rows against the review band and OOD flag")
                res_fs = search(b, rows_m, t, a.max_steps, a.grid, full_stack=True)
                key = f"{set_name}/full stack"
                summary[key] = summarise(res_fs); examples[key] = _example(res_fs, rows_m); results[key] = res_fs
                print(f"  auto-allowed {res_fs.flipped.mean():.0%}, fragile {summary[key]['fragile_share']:.0%}")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(results, config.FIGURES_DIR / "counterfactual.png")
    write_report(summary, examples, thr)
    (config.MODELS_DIR / "counterfactual.json").write_text(json.dumps(
        {"threshold": thr, "fragile_line": FRAGILE, "summary": summary, "examples": examples}, indent=2))
    print(f"wrote {COUNTERFACTUAL_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
