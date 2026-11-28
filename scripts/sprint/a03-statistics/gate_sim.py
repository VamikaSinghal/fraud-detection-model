"""How often does the release gate promote a worse model or hold a better one? (sprint a03-statistics)

Champion: models/best.joblib. Challengers are retrained on the champion's own training split, as a real retrain
would be (each with its threshold tuned on the champion's validation split):

- seed_t        the shipped recipe with training seed t (t = 1..4): identical up to training seed;
- more_data_t   the recipe trained on the training split plus a second fresh training split (2x rows, 546 frauds;
                t = 1, 2);
- half_data_t   the recipe on a stratified half of the training split (expected worse; t = 1, 2);
- default_1     the untuned train.py defaults (AUD-16 suggests worse);
- planted_segment  more_data_1 with scores damped (logit - 3) on rows whose destination has no prior transaction:
                   better overall, much worse on frauds to new (mule) destinations, which the gate never checks;
- planted_later    more_data_1 with scores damped (logit - 3) on rows after the training window (step > 743):
                   identical on any in-window test split, worse on the next month.

Population values of every check come from `release._measure` on the fresh pool (pool.py) and, for the later
window, on the same pool shifted one month (step + 744; account history is unchanged by a constant shift). The
"oracle" decision applies the gate's own rule to population values. The gate itself (`release.checks` +
`release.decide`, unchanged) is then run on 60 fresh test-sized sets (10 files x 6 chunks of 45,000 rows / 58
frauds), each standing in for "the test split".

    $PY scripts/sprint/a03-statistics/gate_sim.py train
    $PY scripts/sprint/a03-statistics/gate_sim.py population
    $PY scripts/sprint/a03-statistics/gate_sim.py run --files 3001 3002 3003 3004 3005
    $PY scripts/sprint/a03-statistics/gate_sim.py analyse
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh  # noqa: E402
import pool  # noqa: E402
import seed_variance  # noqa: E402

from fraud_detection import config, data, release, stats  # noqa: E402
from fraud_detection.evaluate import tune_threshold  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402
from fraud_detection.train import build_models, fit  # noqa: E402

OUT = fresh.RESULTS / "gate"
MODELS = fresh.CACHE / "gate_models"
EXTRA_TRAIN_SEED = 4001
GATE_FILES = tuple(range(3001, 3011))
TRAINING_WINDOW_END = 743  # synth draws step in [1, 744)
CHECKS = ("feature contract", "test PR-AUC", "recall at own threshold", "recall under combined attack",
          "calibration error (ECE)", "worst FPR disparity")
SEQUENCE = ("seed_1", "seed_2", "seed_3", "seed_4")  # equivalent retrains, gated one after another


class Damped:
    """Wrap a model: subtract `shift` from the logit of rows selected by `rule(X)`; a planted, known defect."""

    def __init__(self, model, rule: str, shift: float = 3.0):
        self.model, self.rule, self.shift = model, rule, shift

    def mask(self, X: pd.DataFrame) -> np.ndarray:
        if self.rule == "new_destination":
            return (X["dest_prior_txns"] == 0).to_numpy()
        if self.rule == "after_training_window":
            return (X["step"] > TRAINING_WINDOW_END).to_numpy()
        raise ValueError(self.rule)

    def predict_proba(self, X):
        p = np.clip(self.model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
        z = np.log(p / (1 - p)) - self.shift * self.mask(X)
        q = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - q, q])


def champion() -> dict:
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    return {k: b[k] for k in ("name", "model", "columns", "threshold")}


def shipped_splits():
    return tuple(pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test"))


def train():
    MODELS.mkdir(parents=True, exist_ok=True)
    cols = champion()["columns"]
    tr, va, te = shipped_splits()
    (X_tr, y_tr), (X_va, y_va) = seed_variance.xy(tr, cols), seed_variance.xy(va, cols)
    extra = data.split(fresh.cached(EXTRA_TRAIN_SEED), seed=config.SEED)[0]
    X_ex, y_ex = seed_variance.xy(extra, cols)
    # sized for a shared, heavily loaded machine (one fit took 134 s instead of 9 s): 4 + 2 + 2 + 1 challengers
    jobs = [("check_seed_42", lambda: seed_variance.recipe(42), None)]
    jobs += [(f"seed_{t}", lambda t=t: seed_variance.recipe(t), None) for t in range(1, 5)]
    jobs += [(f"more_data_{t}", lambda t=t: seed_variance.recipe(t), "more") for t in range(1, 3)]
    jobs += [(f"half_data_{t}", lambda t=t: seed_variance.recipe(t), "half") for t in range(1, 3)]
    jobs += [("default_1", lambda: build_models(1.0, seed=1)["hist_gradient_boosting"], None)]
    t0 = time.time()
    for name, make, variant in jobs:
        path = MODELS / f"{name}.joblib"
        if path.exists():
            continue
        Xa, ya = X_tr, y_tr
        if variant == "more":
            Xa, ya = pd.concat([X_tr, X_ex], ignore_index=True), np.r_[y_tr, y_ex]
        elif variant == "half":
            rng = np.random.default_rng(int(name.split("_")[-1]))
            keep = np.r_[rng.choice(np.flatnonzero(y_tr == 1), (y_tr == 1).sum() // 2, replace=False),
                         rng.choice(np.flatnonzero(y_tr == 0), (y_tr == 0).sum() // 2, replace=False)]
            Xa, ya = X_tr.iloc[np.sort(keep)], y_tr[np.sort(keep)]
        m = make()
        fit(m, "hist_gradient_boosting", Xa, ya, X_va, y_va)
        thr, _ = tune_threshold(y_va, m.predict_proba(X_va)[:, 1])
        joblib.dump({"name": "hist_gradient_boosting", "model": m, "columns": cols, "threshold": thr}, path)
        print(f"{name}: {len(ya):,} rows, threshold {thr:.4f} ({time.time() - t0:.0f}s)", flush=True)
    X_te, y_te = seed_variance.xy(te, cols)
    c42 = joblib.load(MODELS / "check_seed_42.joblib")
    ship = champion()
    same = np.array_equal(c42["model"].predict_proba(X_te)[:, 1], ship["model"].predict_proba(X_te)[:, 1])
    print("recipe(42) reproduces the shipped model's test scores exactly:", same)
    (OUT.mkdir(parents=True, exist_ok=True), (OUT / "recipe_check.json").write_text(
        json.dumps({"recipe_seed_42_reproduces_shipped_scores": bool(same),
                    "threshold_match": abs(c42["threshold"] - ship["threshold"]) < 1e-12}, indent=2)))


def bundles() -> dict:
    out = {"champion": champion()}
    for p in sorted(MODELS.glob("*.joblib")):
        if not p.stem.startswith("check_"):
            out[p.stem] = joblib.load(p)
    base = out["more_data_1"]
    out["planted_segment"] = {**base, "model": Damped(base["model"], "new_destination")}
    out["planted_later"] = {**base, "model": Damped(base["model"], "after_training_window")}
    return out


def measured(bundle, df, X, y, seed=config.SEED) -> dict:
    p = bundle["model"].predict_proba(X)[:, 1]
    m = release._measure(bundle, df, y, p, float(bundle["threshold"]), seed)
    m["_proba"] = p
    return m


def population():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pool.frame()
    later = df.assign(step=df["step"] + 744)
    y = df[config.TARGET].to_numpy()
    rows = {}
    t0 = time.time()
    for name, b in bundles().items():
        X = matrix(b, df)
        m = measured(b, df, X, y)
        new_dest = (X["dest_prior_txns"] == 0).to_numpy() & (y == 1)
        pred = m["_proba"] >= m["threshold"]
        XL = matrix(b, later)
        pl = b["model"].predict_proba(XL)[:, 1]
        rows[name] = {**{k: v for k, v in m.items() if k not in ("columns", "_proba", "name")},
                      "recall_new_destination": float(pred[new_dest].mean()),
                      "recall_known_destination": float(pred[(y == 1) & ~new_dest].mean()),
                      "later_pr_auc": stats.average_precision_from_counts(*stats.score_counts(y, pl)),
                      "later_recall": float((pl[y == 1] >= m["threshold"]).mean())}
        print(f"{name}: pop AP {rows[name]['pr_auc']:.4f} recall {rows[name]['recall']:.3f} "
              f"later AP {rows[name]['later_pr_auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "population.json").write_text(json.dumps(rows, indent=2, default=float))


def oracle(champ: dict, chal: dict) -> str:
    cols = ["c"]
    table = release.checks({**champ, "columns": cols}, {**chal, "columns": cols})
    return release.decide(table)[0]


def run(files):
    OUT.mkdir(parents=True, exist_ok=True)
    bs = bundles()
    names = [n for n in bs if n != "champion"]
    rows, seq = [], []
    t0 = time.time()
    for f in files:
        df = fresh.cached(f)
        for c, idx in enumerate(fresh.chunks(df, f)):
            te = df.iloc[idx].reset_index(drop=True)
            y = te[config.TARGET].to_numpy()
            X = matrix(bs["champion"], te)
            meas = {n: measured(b, te, X, y) for n, b in bs.items()}
            champ = meas["champion"]
            for n in names:
                chal = meas[n]
                table = release.checks(champ, chal)
                verdict, _ = release.decide(table)
                failed = table.loc[~table.passed, "check"].tolist()
                cb = stats.CellBootstrap(y, [champ["_proba"], chal["_proba"]],
                                         [champ["threshold"], chal["threshold"]])
                a, b = cb.metrics(*cb.sample(np.random.default_rng(f * 10 + c), 1000, stratified=True))
                d_ap, d_rec = b["pr_auc"] - a["pr_auc"], b["recall"] - a["recall"]
                rows.append({"file": f, "chunk": c, "challenger": n, "verdict": verdict,
                             "failed": ";".join(failed),
                             **{f"champ_{k}": champ[k] for k in ("pr_auc", "recall", "attack_recall", "ece",
                                                                 "disparity", "threshold")},
                             **{f"chal_{k}": chal[k] for k in ("pr_auc", "recall", "attack_recall", "ece",
                                                               "disparity")},
                             "boot_sd_d_pr_auc": float(np.nanstd(d_ap, ddof=1)),
                             "boot_sd_d_recall": float(np.nanstd(d_rec, ddof=1)),
                             "boot_lo90_d_pr_auc": float(np.nanpercentile(d_ap, 5)),
                             "boot_lo90_d_recall": float(np.nanpercentile(d_rec, 5))})
            # AUD-33: the same split decides every retrain. Gate the equivalent retrains in turn, each against the
            # current champion, and keep whichever survives; its test PR-AUC is what the next report would quote.
            current = "champion"
            for n in SEQUENCE:
                if release.decide(release.checks(meas[current], meas[n]))[0] == "promote":
                    current = n
            seq.append({"file": f, "chunk": c, "final_champion": current,
                        "final_test_pr_auc": meas[current]["pr_auc"], "original_test_pr_auc": champ["pr_auc"]})
            print(f"file {f} chunk {c}: {len(rows)} decisions ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"decisions_{files[0]}_{files[-1]}.csv", index=False)
    pd.DataFrame(seq).to_csv(OUT / f"sequence_{files[0]}_{files[-1]}.csv", index=False)


PROPOSED_MARGIN = {"pr_auc": 0.02, "recall": 0.05}  # non-inferiority margins of the proposed rule


def analyse():
    pop = json.loads((OUT / "population.json").read_text())
    dec = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("decisions_*.csv"))], ignore_index=True)
    seq = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("sequence_*.csv"))], ignore_index=True)
    champ = pop["champion"]
    out = {"test_sets": int(dec[["file", "chunk"]].drop_duplicates().shape[0]), "champion_population": champ,
           "challengers": {}}
    for n, g in dec.groupby("challenger", sort=False):
        p = pop[n]
        o = oracle(champ, p)
        k = int((g.verdict == "promote").sum())
        prop = (g.boot_lo90_d_pr_auc > -PROPOSED_MARGIN["pr_auc"]) & (g.boot_lo90_d_recall > -PROPOSED_MARGIN["recall"])
        fails = {c: float(g.failed.fillna("").str.contains(c, regex=False).mean()) for c in CHECKS[1:]}
        promoted = g[g.verdict == "promote"]
        d_ap = g.chal_pr_auc - g.champ_pr_auc
        ap_pass = d_ap >= -release.TOLERANCE["pr_auc"]
        ap_fail = ~ap_pass
        out["challengers"][n] = {
            "population": {k2: p[k2] for k2 in ("pr_auc", "recall", "threshold", "later_pr_auc",
                                                "recall_new_destination")},
            "population_delta": {k2: p[k2] - champ[k2] for k2 in ("pr_auc", "recall", "attack_recall", "ece",
                                                                  "disparity", "later_pr_auc", "later_recall",
                                                                  "recall_new_destination")},
            "oracle_verdict": o, "promote_rate": k / len(g), "promote_wilson95": stats.wilson_interval(k, len(g)),
            "error_rate": (k / len(g)) if o == "hold" else 1 - k / len(g),
            "error_kind": "false promote" if o == "hold" else "false hold",
            "check_failure_rate": fails,
            "proposed_rule_promote_rate": float(prop.mean()),
            "proposed_rule_promote_wilson95": stats.wilson_interval(int(prop.sum()), len(g)),
            "mean_test_delta_pr_auc_if_promoted": float((promoted.chal_pr_auc - promoted.champ_pr_auc).mean())
            if len(promoted) else None,
            "mean_test_delta_pr_auc_all": float((g.chal_pr_auc - g.champ_pr_auc).mean()),
            "sd_test_delta_pr_auc": float((g.chal_pr_auc - g.champ_pr_auc).std(ddof=1)),
            "sd_test_delta_recall": float((g.chal_recall - g.champ_recall).std(ddof=1)),
            "mean_boot_sd_d_pr_auc": float(g.boot_sd_d_pr_auc.mean()),
            "mean_boot_sd_d_recall": float(g.boot_sd_d_recall.mean()),
            # AUD-33: what the next report would quote for a challenger that passed, against all draws (same model,
            # so the pool's own offset cancels)
            "selection_bias_test_pr_auc_if_promoted": float(promoted.chal_pr_auc.mean() - g.chal_pr_auc.mean())
            if len(promoted) else None,
            "selection_bias_test_pr_auc_if_pr_auc_check_passed": float(g.chal_pr_auc[ap_pass].mean()
                                                                       - g.chal_pr_auc.mean())
            if ap_pass.any() else None,
            "pr_auc_check_pass_rate": float(ap_pass.mean()),
            "pr_auc_holds_within_2_boot_sd": float((d_ap[ap_fail].abs() <= 2 * g.boot_sd_d_pr_auc[ap_fail]).mean())
            if ap_fail.any() else None}
    pop_ap = {n: v["pr_auc"] for n, v in pop.items()}
    seq["final_population_pr_auc"] = seq.final_champion.map(pop_ap)
    out["sequential_retrains"] = {
        "retrains_gated": list(SEQUENCE),
        "share_ending_with_a_new_champion": float((seq.final_champion != "champion").mean()),
        "final_champion_counts": seq.final_champion.value_counts().to_dict(),
        "reported_minus_population_pr_auc_final": float((seq.final_test_pr_auc - seq.final_population_pr_auc).mean()),
        "reported_minus_population_pr_auc_final_se": float((seq.final_test_pr_auc - seq.final_population_pr_auc)
                                                           .std(ddof=1) / np.sqrt(len(seq))),
        "reported_minus_population_pr_auc_no_gating": float((seq.original_test_pr_auc - pop_ap["champion"]).mean()),
        "reported_minus_population_pr_auc_no_gating_se": float((seq.original_test_pr_auc - pop_ap["champion"])
                                                               .std(ddof=1) / np.sqrt(len(seq))),
        "population_pr_auc_final_mean": float(seq.final_population_pr_auc.mean()),
        "population_pr_auc_original": pop_ap["champion"]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sub.add_parser("population")
    r = sub.add_parser("run")
    r.add_argument("--files", type=int, nargs="+", required=True)
    sub.add_parser("analyse")
    a = ap.parse_args()
    {"train": train, "population": population, "analyse": analyse}.get(a.cmd, lambda: run(a.files))()
