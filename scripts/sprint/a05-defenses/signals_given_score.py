"""Do the review routers see anything the score does not? (AUD-11 for ensemble disagreement, and the same control
for the OOD detector.)

A router only earns its review budget if it carries information the classifier's own score lacks. Three tests, per
training seed, all fitted on validation and scored on test (synthetic PaySim-shaped data):

1. Stacking on clean data. Logistic regression of the label on the score's logit (and its square), fitted on
   validation, with and without the router's signal (log ensemble std; OOD isolation-forest score). The paired
   bootstrap of the test log-loss and ROC-AUC difference says whether the signal adds information about fraud.
2. Score-matched separation under attack. Attacked frauds and legitimate test rows are put in strata of the score
   (quintiles of the attacked frauds' scores); within each stratum the ROC-AUC of the signal for attacked-fraud vs
   legitimate is computed, and the fraud-weighted average is reported with a bootstrap interval. 0.5 means no
   information beyond the score. The same number for unattacked frauds is the control: a signal that separates
   attacked frauds no better than clean ones detects fraud, not the attack.
3. The flag itself: share of the same 58 test frauds flagged before and after each attack (exact McNemar test on the
   paired flags). OOD's report calls combined_attack "caught" because 28% of attacked frauds are flagged against
   0.9% of legitimate traffic; the control is the 33% of unattacked frauds it already flags.

    $PY scripts/sprint/a05-defenses/signals_given_score.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from fraud_detection import config

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "experiments" / "results" / "a05-defenses" / "cache"
OUT = HERE.parents[2] / "experiments" / "results" / "a05-defenses"
SEEDS = (42, 0, 1, 2, 3)
ATTACKS = ("combined", "small_amounts", "partial_drain", "consistent_dest")
N_BOOT = 1000


def load(seed, part):
    p = CACHE / f"s{seed}_{part}.npz"
    return dict(np.load(p)) if p.exists() else None


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def design(p, extra=None):
    z = logit(p)
    cols = [z, z ** 2]
    if extra is not None:
        cols.append(extra)
    return np.column_stack(cols)


def stacking(p_val, s_val, y_val, p_te, s_te, y_te, seed):
    """Test log-loss and AUC of score-only vs score + signal, fitted on validation; paired Poisson bootstrap."""
    mu, sd = s_val.mean(), s_val.std() + 1e-12
    a = LogisticRegression(C=1e4, max_iter=5000).fit(design(p_val), y_val)
    b = LogisticRegression(C=1e4, max_iter=5000).fit(design(p_val, (s_val - mu) / sd), y_val)
    qa = a.predict_proba(design(p_te))[:, 1]
    qb = b.predict_proba(design(p_te, (s_te - mu) / sd))[:, 1]
    eps = 1e-12
    la = -(y_te * np.log(qa + eps) + (1 - y_te) * np.log(1 - qa + eps))
    lb = -(y_te * np.log(qb + eps) + (1 - y_te) * np.log(1 - qb + eps))
    rng = np.random.default_rng(seed)
    d_ll, d_auc = [], []
    for i in range(N_BOOT):
        w = rng.poisson(1.0, len(y_te))
        d_ll.append(float(((lb - la) * w).sum() / w.sum()))
        if i < 300:  # AUC on 45k rows is the slow part
            d_auc.append(roc_auc_score(y_te, qb, sample_weight=w) - roc_auc_score(y_te, qa, sample_weight=w))
    return {"logloss_score_only": float(log_loss(y_te, qa)), "logloss_with_signal": float(log_loss(y_te, qb)),
            "d_logloss": float(lb.mean() - la.mean()), "d_logloss_ci": np.percentile(d_ll, [2.5, 97.5]).tolist(),
            "auc_score_only": float(roc_auc_score(y_te, qa)), "auc_with_signal": float(roc_auc_score(y_te, qb)),
            "d_auc_ci": np.percentile(d_auc, [2.5, 97.5]).tolist(), "signal_coef": float(b.coef_[0][-1])}


def matched_auc(p_pos, s_pos, p_neg, s_neg, n_strata=5):
    """Fraud-weighted mean, over score strata, of the within-stratum AUC of the signal (positives vs negatives)."""
    edges = np.unique(np.quantile(p_pos, np.linspace(0, 1, n_strata + 1)))
    if len(edges) < 2:
        return float("nan"), []
    edges[0], edges[-1] = -np.inf, np.inf
    total, wsum, per = 0.0, 0, []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mp, mn = (p_pos >= lo) & (p_pos < hi), (p_neg >= lo) & (p_neg < hi)
        if mp.sum() == 0 or mn.sum() == 0:
            continue
        y = np.r_[np.ones(mp.sum()), np.zeros(mn.sum())]
        auc = roc_auc_score(y, np.r_[s_pos[mp], s_neg[mn]])
        per.append({"lo": float(lo), "hi": float(hi), "n_fraud": int(mp.sum()), "n_legit": int(mn.sum()),
                    "auc": float(auc)})
        total += auc * mp.sum()
        wsum += mp.sum()
    return (total / wsum if wsum else float("nan")), per


def matched_boot(p_pos, s_pos, p_neg, s_neg, seed, n=300):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(p_pos), len(p_pos))
        j = rng.integers(0, len(p_neg), len(p_neg))
        out.append(matched_auc(p_pos[i], s_pos[i], p_neg[j], s_neg[j])[0])
    return np.nanpercentile(out, [2.5, 97.5]).tolist()


def mcnemar(before: np.ndarray, after: np.ndarray) -> dict:
    gained, lost = int((~before & after).sum()), int((before & ~after).sum())
    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
    return {"flagged_clean": int(before.sum()), "flagged_attacked": int(after.sum()), "gained": gained, "lost": lost,
            "p_exact": float(p)}


def main():
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    y_val, y_te = val[config.TARGET].to_numpy(), test[config.TARGET].to_numpy()
    legit = y_te == 0
    rows = []
    for s in SEEDS:
        base, ens, ood = load(s, "base"), load(s, "ensemble"), load(s, "ood")
        if base is None or ood is None:
            continue
        signals = {"ood_score": (ood["val_score"], ood["test_score"], lambda a, o=ood: o[f"att_{a}_score"])}
        if ens is not None:
            signals["log_ensemble_std"] = (np.log(ens["val"].std(1) + 1e-6), np.log(ens["test"].std(1) + 1e-6),
                                           lambda a, e=ens: np.log(e[f"att_{a}"].std(1) + 1e-6))
        cut = float(ood["cutoff"][0])
        for name, (sv, st, att) in signals.items():
            r = {"seed": s, "signal": name, **stacking(base["val"], sv, y_val, base["test"], st, y_te, s)}
            p_f, s_f = base["test"][~legit], st[~legit]
            # ood.md's "attack-detection ROC-AUC" (attacked frauds vs legit) next to its control (clean frauds vs legit)
            r["raw_auc_clean_fraud_vs_legit"] = float(roc_auc_score(np.r_[np.ones(len(s_f)), np.zeros(legit.sum())],
                                                                    np.r_[s_f, st[legit]]))
            for a in ATTACKS:
                sa = att(a)
                r[f"raw_auc_{a}_vs_legit"] = float(roc_auc_score(np.r_[np.ones(len(sa)), np.zeros(legit.sum())],
                                                                 np.r_[sa, st[legit]]))
            r["matched_auc_clean_fraud"], _ = matched_auc(p_f, s_f, base["test"][legit], st[legit])
            r["matched_auc_clean_fraud_ci"] = matched_boot(p_f, s_f, base["test"][legit], st[legit], s)
            for a in ATTACKS:
                pa, sa = base[f"att_{a}"], att(a)
                auc, per = matched_auc(pa, sa, base["test"][legit], st[legit])
                r[f"matched_auc_{a}"] = auc
                r[f"matched_auc_{a}_ci"] = matched_boot(pa, sa, base["test"][legit], st[legit], s)
                r[f"strata_{a}"] = per
                if name == "ood_score":
                    before = (ood["test_score"][~legit] >= cut) | ood["test_env"][~legit]
                    after = (ood[f"att_{a}_score"] >= cut) | ood[f"att_{a}_env"]
                    r[f"flags_{a}"] = mcnemar(before, after)
                else:
                    std_clean, std_att = ens["test"][~legit].std(1), ens[f"att_{a}"].std(1)
                    r[f"flags_{a}"] = mcnemar(std_clean >= 0.10, std_att >= 0.10)
            r["legit_flag_rate"] = float((((ood["test_score"] >= cut) | ood["test_env"])[legit]).mean()
                                         if name == "ood_score" else (ens["test"][legit].std(1) >= 0.10).mean())
            rows.append(r)
            print(f"seed {s} {name}: d_logloss {r['d_logloss']:+.5f} CI {np.round(r['d_logloss_ci'], 5)}; "
                  f"AUC {r['auc_score_only']:.4f} -> {r['auc_with_signal']:.4f}; matched AUC clean "
                  f"{r['matched_auc_clean_fraud']:.3f}, combined {r['matched_auc_combined']:.3f}, small "
                  f"{r['matched_auc_small_amounts']:.3f}; flags combined {r['flags_combined']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals_given_score.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"wrote {OUT / 'signals_given_score.json'}")


if __name__ == "__main__":
    main()
