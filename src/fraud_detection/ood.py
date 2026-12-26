"""Out-of-distribution detection: knowing when the classifier's answer should not be trusted at all.

A classifier only has a defensible opinion on inputs that resemble its training data. Calibration, conformal
sets and ensemble spread all measure uncertainty *within* the distribution the model saw. This module adds the
other half, with two complementary detectors attached to the saved best model:

- an Isolation Forest fitted on the training feature matrix, which scores unusual *combinations* of feature
  values; its cutoff is chosen so that a fixed share of validation traffic (1% by default) is flagged;
- a per-feature envelope, the training range of every feature widened by a margin, which catches a value the
  model has simply never seen (an amount a hundred times the largest ever). Features that grow with time (the time
  index and cumulative account counts) are exempt, so a later date is not novel by itself (audit AUD-04).
  Isolation forests are weak at exactly this case: a shift confined to one of thirty features rarely gets
  isolated by random axis-aligned splits.

A transaction is out-of-distribution if either fires. `predict` and the API then escalate it to human review,
whatever the fraud score says.

We then measure, rather than assume, what the detector catches: scaled currencies, dates beyond the training
window, transaction-type/destination combinations that never occur, random corruption of the balance fields,
and the combined evasion attack. The report also compares OOD score with ensemble disagreement as an attack
signal, and prices the "review everything out-of-distribution" policy on the same cost axis as the other
abstention methods.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection import config
from fraud_detection.adversarial import ATTACKS
from fraud_detection.features import matrix
from fraud_detection.train import load_split

OOD_PATH = config.ROOT / "reports" / "ood.md"
FLAG_RATE = 0.01  # share of validation traffic the isolation forest may call out-of-distribution
RANGE_MARGIN = 0.05  # envelope = training range widened by this fraction of its span on each side
MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
# What the independent audit concluded about ensemble disagreement as an attack signal (docs/audit_findings.json
# AUD-11, evidence E10 of scripts/audit_reproduce.py, on the comparison the report makes: combined-attack frauds
# against legitimate traffic, where the mean score alone gave AUC 0.994 and the spread 0.990, and within score-matched
# strata the spread's AUC was 0.25 to 0.76). uncertainty.SPREAD_VERDICT gives the same verdict for the disagreement
# ratio. The AUCs show which signal separates the two groups better, nothing more, so the report draws no conclusion.
SPREAD_NOTE = ("The independent audit found that ensemble disagreement mostly reflects the score and adds little "
               "beyond the score itself, so spread is not established as an attack signal (audit AUD-11, on the "
               "project's synthetic data).")


# --------------------------------------------------------------------------- detector
def fit_detector(X: pd.DataFrame, seed: int = config.SEED, n_estimators: int = 200) -> IsolationForest:
    det = IsolationForest(n_estimators=n_estimators, max_samples=min(4096, len(X)), random_state=seed, n_jobs=-1)
    det.fit(X.to_numpy(dtype=float))
    return det


def ood_score(detector: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    """Higher means less like the training data. (Negated sklearn score so that anomalies are large.)"""
    return -detector.score_samples(X.to_numpy(dtype=float))


def choose_cutoff(scores_val: np.ndarray, flag_rate: float = FLAG_RATE) -> float:
    return float(np.quantile(scores_val, 1 - flag_rate))


def fit_envelope(X: pd.DataFrame, margin: float = RANGE_MARGIN) -> dict[str, tuple[float, float]]:
    """Training range per feature. Features that grow with time by construction (the absolute time index and the
    cumulative per-account counts) get an unbounded envelope: every transaction after the training window would
    otherwise be out of range, and the detector would send all production traffic to review (audit AUD-04)."""
    from fraud_detection.drift import EXPECTED_SHIFT

    lo, hi = X.min(), X.max()
    pad = (hi - lo) * margin
    unbounded = (float("-inf"), float("inf"))
    return {c: unbounded if c in EXPECTED_SHIFT else (float(lo[c] - pad[c]), float(hi[c] + pad[c])) for c in X.columns}


def range_violations(bounds: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Boolean frame: feature value outside its training envelope."""
    lo = np.array([bounds[c][0] for c in X.columns]); hi = np.array([bounds[c][1] for c in X.columns])
    v = X.to_numpy(dtype=float)
    return pd.DataFrame((v < lo) | (v > hi), columns=X.columns, index=X.index)


def attach(bundle: dict, X_train: pd.DataFrame, X_val: pd.DataFrame, flag_rate: float = FLAG_RATE,
           n_estimators: int = 200, seed: int = config.SEED) -> dict:
    det = fit_detector(X_train, seed, n_estimators)
    bundle["ood"] = {"detector": det, "cutoff": choose_cutoff(ood_score(det, X_val), flag_rate),
                     "flag_rate": flag_rate, "bounds": fit_envelope(X_train)}
    return bundle


def flag(bundle: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(score, is_ood) for a feature matrix already aligned to bundle['columns']; either detector may fire."""
    o = bundle["ood"]
    s = ood_score(o["detector"], X)
    out_of_range = range_violations(o["bounds"], X).any(axis=1).to_numpy()
    return s, (s >= o["cutoff"]) | out_of_range


def flag_components(bundle: dict, X: pd.DataFrame) -> dict[str, float]:
    o = bundle["ood"]
    iso = ood_score(o["detector"], X) >= o["cutoff"]
    rng_ = range_violations(o["bounds"], X).any(axis=1).to_numpy()
    return {"flag_rate": float((iso | rng_).mean()), "by_isolation_forest": float(iso.mean()),
            "by_range_envelope": float(rng_.mean())}


# --------------------------------------------------------------------------- shifted inputs
def shifts(legit: pd.DataFrame, frauds: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Inputs the model was never trained on. Each keeps the raw schema valid."""
    out = {}
    x = legit.copy(); x[MONEY] = x[MONEY] * 100.0
    out["currency_x100"] = x
    x = legit.copy(); x["step"] = x["step"] + 10_000
    out["far_future"] = x
    x = legit.copy(); x["type"] = "PAYMENT"
    x["nameDest"] = "C" + x["nameDest"].astype(str).str.lstrip("CM")
    out["payment_to_customer"] = x
    x = legit.copy()
    noise = rng.lognormal(0.0, 0.5, size=(len(x), len(MONEY)))
    x[MONEY] = x[MONEY].to_numpy() * noise
    out["corrupted_balances"] = x
    if len(frauds):
        out["combined_attack"] = ATTACKS["combined"](frauds, rng)
    return out


FRAUD_DERIVED = ("combined_attack",)  # shifted copies of the test frauds; their control is the unshifted frauds


def shift_verdicts(rates: dict[str, dict], factor: float = 5.0) -> tuple[list[str], list[str]]:
    """(caught, missed) shifts. A shift of legitimate traffic is caught when it is flagged at least `factor` times as
    often as legitimate traffic. A shift built from the test frauds (an evasion attack) must also be flagged more often
    than the same frauds were before the attack: unattacked frauds are already flagged far above the legitimate rate,
    so comparing attacked frauds with legitimate traffic measures fraud, not the attack.

    Both comparisons are point comparisons of two flag rates without an interval. For an evasion attack the rates come
    from the same ~58 test frauds, so one extra flagged fraud is enough to turn "missed" into "caught"; a "caught"
    verdict on that few frauds is not evidence that the detector separates the attack from clean frauds."""
    legit = max(rates["test legit"]["flag_rate"], 1e-4)
    caught, missed = [], []
    for g, r in rates.items():
        if g in ("test legit", "test fraud"):
            continue
        ok = r["flag_rate"] >= factor * legit
        if g in FRAUD_DERIVED and "test fraud" in rates:
            ok = ok and r["flag_rate"] > rates["test fraud"]["flag_rate"]
        (caught if ok else missed).append(g)
    return caught, missed


def describe_shifts(rates: dict[str, dict]) -> tuple[list[str], list[str], list[str]]:
    """(caught, missed, evasion notes): the one rule every generated document uses to say what the detector catches.

    `rates` maps group -> {"flag_rate": ...} as stored in models/ood.json. Evasion attacks built from the test frauds
    are never listed as caught unless they are flagged more often than the same frauds before the attack; they get a
    note instead, so a document cannot credit the detector with catching an attack that lowers its flag count."""
    caught, missed = shift_verdicts(rates)
    evasions = [g for g in missed if g in FRAUD_DERIVED and "test fraud" in rates]
    notes = [f"attacked frauds ({g}) are flagged {rates[g]['flag_rate']:.1%} of the time against "
             f"{rates['test fraud']['flag_rate']:.1%} for the same frauds unattacked, so it does not catch that evasion"
             for g in evasions]
    return caught, [g for g in missed if g not in evasions], notes


def flag_rates(bundle: dict, groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in groups.items():
        X = matrix(bundle, df)
        viol = range_violations(bundle["ood"]["bounds"], X)
        top = viol.mean().sort_values(ascending=False)
        rows.append({"group": name, "n": len(df), **flag_components(bundle, X),
                     "mean_score": float(ood_score(bundle["ood"]["detector"], X).mean()),
                     "top_out_of_range": [c for c in top.index[:3] if top[c] > 0]})
    return pd.DataFrame(rows)


def attack_detection_auc(bundle: dict, legit: pd.DataFrame, attacked: pd.DataFrame, ensemble: dict | None) -> dict:
    """How well does each signal separate combined-attack frauds from legitimate traffic?"""
    Xl, Xa = matrix(bundle, legit), matrix(bundle, attacked)
    y = np.r_[np.zeros(len(Xl)), np.ones(len(Xa))]
    out = {"ood_score": float(roc_auc_score(y, np.r_[ood_score(bundle["ood"]["detector"], Xl),
                                                       ood_score(bundle["ood"]["detector"], Xa)]))}
    if ensemble is not None:
        def std(X):
            P = np.column_stack([m.predict_proba(X.reindex(columns=ensemble["columns"], fill_value=0))[:, 1]
                                 for m in ensemble["members"]])
            return P.std(1)
        out["ensemble_std"] = float(roc_auc_score(y, np.r_[std(Xl), std(Xa)]))
    return out


def abstain_policy(p: np.ndarray, is_ood: np.ndarray, y: np.ndarray, threshold: float,
                   c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE) -> pd.DataFrame:
    """Cost of auto-decisions with and without routing out-of-distribution rows to review."""
    pred = p >= threshold
    rows = []
    for name, review in (("no abstention", np.zeros(len(y), bool)), ("review if out-of-distribution", is_ood)):
        fn = int((~review & ~pred & (y == 1)).sum()); fp = int((~review & pred & (y == 0)).sum())
        rows.append({"policy": name, "review_rate": float(review.mean()),
                     "frauds_in_review": int((review & (y == 1)).sum()), "auto_fn": fn, "auto_fp": fp,
                     "auto_cost": c_fn * fn + c_fp * fp})
    return pd.DataFrame(rows)


def subset_quality(p: np.ndarray, is_ood: np.ndarray, y: np.ndarray, threshold: float) -> pd.DataFrame:
    rows = []
    for name, m in (("in-distribution", ~is_ood), ("out-of-distribution", is_ood)):
        n_fraud = int(y[m].sum())
        rows.append({"subset": name, "n": int(m.sum()), "frauds": n_fraud,
                     "fraud_rate": float(y[m].mean()) if m.any() else float("nan"),
                     "pr_auc": float(average_precision_score(y[m], p[m])) if 0 < n_fraud < m.sum() else float("nan"),
                     "recall": float((p[m] >= threshold)[y[m] == 1].mean()) if n_fraud else float("nan")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- report
def plot(rates: pd.DataFrame, scores: dict[str, np.ndarray], cutoff: float, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = ["steelblue" if g == "test legit" else "gray" if g == "test fraud" else "salmon" for g in rates.group]
    axes[0].bar(rates.group, rates.flag_rate * 100, color=colors)
    axes[0].set(title="Share flagged out-of-distribution", ylabel="% flagged")
    axes[0].tick_params(axis="x", rotation=30)
    for name, s in scores.items():
        axes[1].hist(s, bins=60, density=True, alpha=0.5, label=name)
    axes[1].axvline(cutoff, color="k", ls="--", label="cutoff")
    axes[1].set(title="OOD score distributions", xlabel="isolation-forest anomaly score")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(summary: dict, rates: pd.DataFrame, auc: dict, policy: pd.DataFrame, quality: pd.DataFrame,
                 path=None):
    path = path or OOD_PATH
    L = ["# Out-of-distribution detection", "", f"_Data: {config.data_source()}._", "",
         f"Two detectors on the feature matrix of `{summary['model']}`: an Isolation Forest "
         f"({summary['n_estimators']} trees) with its cutoff set so that {summary['flag_rate']:.1%} of validation "
         f"traffic is flagged (score >= {summary['cutoff']:.4f}), and a per-feature envelope (training range widened "
         f"by {RANGE_MARGIN:.0%} of its span). A transaction is out-of-distribution if either fires; it is then "
         "routed to review regardless of fraud score.",
         "", "## What gets flagged", "",
         "| Group | n | Flagged | by forest | by envelope | Mean score | Features most often out of range |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {r.group} | {r.n:,} | {r.flag_rate:.1%} | {r.by_isolation_forest:.1%} | {r.by_range_envelope:.1%} | "
          f"{r.mean_score:.4f} | {', '.join(r.top_out_of_range) or '-'} |" for r in rates.itertuples()]
    by_group = {r["group"]: r for r in rates.to_dict(orient="records")}
    caught, missed = shift_verdicts(by_group)
    evasions = [g for g in missed if g in FRAUD_DERIVED and "test fraud" in by_group]
    missed = [g for g in missed if g not in evasions]
    L += ["", ("Shifts the detector catches (flag rate at least 5x the legitimate baseline, and for an evasion attack "
               "above the same frauds' own rate before the attack): " + ", ".join(caught) + "."
               if caught else "No shift is flagged much above its baseline."),
          ("Shifts it mostly misses: " + ", ".join(missed) + ". Those inputs stay inside the training envelope "
           "feature-by-feature and form no unusual combination; the detector is a guard against novelty, not against "
           "every wrong input." if missed else "")]
    for g in evasions:
        L.append(f"Attacked frauds ({g}) are flagged {by_group[g]['flag_rate']:.1%} of the time against "
                 f"{by_group['test fraud']['flag_rate']:.1%} for the same frauds unattacked: the detector flags "
                 "fraud-like rows, not the evasion, so it is not counted as catching the attack.")
    L += ["", "## OOD score vs ensemble disagreement as an attack signal", "",
          "ROC-AUC for separating combined-attack frauds from legitimate test traffic:", ""]
    L += [f"- {k.replace('_', ' ')}: {v:.3f}" for k, v in auc.items()]
    if "ensemble_std" in auc:
        better, other = (("ensemble disagreement", "the OOD score") if auc["ensemble_std"] > auc["ood_score"]
                         else ("the OOD score", "ensemble disagreement"))
        L += ["", f"{better[0].upper() + better[1:]} separates the two groups better than {other} here. "
              f"{SPREAD_NOTE} By design the two signals ask different things: the ensemble whether the training data "
              "pins down the answer, the detector whether the input is the kind of thing the training data contains "
              "at all."]
    L += ["", "## Reviewing out-of-distribution traffic", "",
          "| Policy | Review rate | Frauds in review | Auto FN | Auto FP | Auto cost |", "|---|---|---|---|---|---|"]
    L += [f"| {r.policy} | {r.review_rate:.2%} | {r.frauds_in_review} | {r.auto_fn} | {r.auto_fp} | {r.auto_cost:.0f} |"
          for r in policy.itertuples()]
    L += ["", "## How the model does inside and outside the training envelope", "",
          "| Subset | n | Frauds | Fraud rate | PR-AUC | Recall |", "|---|---|---|---|---|---|"]
    L += [f"| {r.subset} | {r.n:,} | {r.frauds} | {r.fraud_rate:.3%} | {r.pr_auc:.3f} | {r.recall:.3f} |"
          for r in quality.itertuples()]
    q = quality.set_index("subset")
    if q.loc["out-of-distribution", "frauds"] > 0:
        lift = q.loc["out-of-distribution", "fraud_rate"] / max(q.loc["in-distribution", "fraud_rate"], 1e-9)
        L += ["", f"Out-of-distribution rows are {lift:.0f}x as likely to be fraud as in-distribution rows: novelty "
              "is itself a risk signal, which is one more reason to put a human on it rather than trust either "
              "auto-decision."]
    L += ["", "Figure: `reports/figures/ood.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--flag-rate", type=float, default=FLAG_RATE)
    p.add_argument("--trees", type=int, default=200)
    a = p.parse_args()
    rng = np.random.default_rng(config.SEED)
    bundle = joblib.load(a.model)
    cols = bundle["columns"]
    X_tr, _ = load_split("train"); X_val, _ = load_split("val"); X_te, y_te = load_split("test")
    X_tr, X_val, X_te = (x.reindex(columns=cols, fill_value=0).astype(float) for x in (X_tr, X_val, X_te))
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)

    print(f"fitting isolation forest and range envelope on {len(X_tr):,} training rows")
    attach(bundle, X_tr, X_val, a.flag_rate, a.trees)
    det, cutoff = bundle["ood"]["detector"], bundle["ood"]["cutoff"]

    legit = test[test[config.TARGET] == 0]
    legit_s = legit.sample(n=min(20_000, len(legit)), random_state=config.SEED)
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    groups = {"test legit": legit_s, "test fraud": frauds, **shifts(legit_s, frauds, rng)}
    rates = flag_rates(bundle, groups)
    print(rates.round(4).to_string(index=False))

    ens_path = config.MODELS_DIR / "ensemble.joblib"
    ensemble = joblib.load(ens_path) if ens_path.exists() else None
    auc = attack_detection_auc(bundle, legit_s, groups.get("combined_attack", frauds), ensemble)
    print("attack-detection AUC:", {k: round(v, 3) for k, v in auc.items()})

    y = y_te.to_numpy()
    proba = bundle["model"].predict_proba(X_te)[:, 1]
    s_te, is_ood = flag(bundle, X_te)
    thr = bundle.get("threshold", 0.5)
    policy = abstain_policy(proba, is_ood, y, thr)
    quality = subset_quality(proba, is_ood, y, thr)
    print(policy.to_string(index=False)); print(quality.round(4).to_string(index=False))

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(rates, {"test legit": ood_score(det, matrix(bundle, legit_s)),
                 "combined attack": ood_score(det, matrix(bundle, groups.get("combined_attack", frauds)))},
         cutoff, config.FIGURES_DIR / "ood.png")
    summary = {"model": bundle["name"], "n_estimators": a.trees, "flag_rate": a.flag_rate, "cutoff": cutoff,
               "test_flag_rate": float(is_ood.mean())}
    write_report(summary, rates, auc, policy, quality)
    joblib.dump(bundle, a.model)
    (config.MODELS_DIR / "ood.json").write_text(json.dumps(
        {**summary, "rates": rates.to_dict(orient="records"), "attack_auc": auc,
         "policy": policy.to_dict(orient="records"), "quality": quality.to_dict(orient="records")}, indent=2))
    print(f"attached detector to {a.model}; wrote {OOD_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
