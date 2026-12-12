"""Independent verifier check for a19-calibration. Does NOT import the specialist's lib.py.
Fresh seeds (eval 7000-7009, pool 8000-8009) so this is a replication on new draws, with sklearn's
LogisticRegression (unsmoothed MLE) as the Platt fit rather than the specialist's smoothed-target L-BFGS.
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fraud_detection import calibration, config, schema, sequence, synth
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import matrix

T = 1 / 11
CFN, CFP = 10.0, 1.0
BAND = (0.0091, 0.9)
OUT = sys.argv[1]
t0 = time.time()
b = joblib.load(config.MODELS_DIR / "best.joblib")
model = b["model"]


def processed(seed):
    df = synth.generate(300_000, 0.0013, seed=seed)
    schema.validate_or_raise(df, require_label=True)
    df = df.drop(columns=config.LEAKAGE_COLS)
    return sequence.add_account_history(df).reset_index(drop=True)


def score(df):
    return model.predict_proba(matrix(b, df))[:, 1]


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


class Platt:
    def __init__(self, s, y):
        lr = LogisticRegression(C=1e8, max_iter=5000, tol=1e-10)
        lr.fit(logit(s)[:, None], y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    def predict(self, s):
        return 1 / (1 + np.exp(-(self.a * logit(s) + self.b)))


def metrics(p, y):
    n, n1 = len(y), y.sum()
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    flag = p >= T
    cost = CFN * np.sum((y == 1) & ~flag) + CFP * np.sum((y == 0) & flag)
    d = calibration.decide(p, T, BAND)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "logloss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log1p(-pc))),
        "eo": float(p.sum() / n1),
        "cost45k": float(cost / n * 45_000),
        "p0_frauds": float(np.mean(p[y == 1] <= 0)),
        "fraud_blocked": float(np.mean(d[y == 1] == "fraud")),
        "review_rows_45k": float(np.mean(d == "review") * 45_000),
        "self_pred_cost45k": float(np.sum(np.where(flag, CFP * (1 - p), CFN * p)) / n * 45_000),
    }


def cost_at(s, y, cut):
    flag = s >= cut
    return float((CFN * np.sum((y == 1) & ~flag) + CFP * np.sum((y == 0) & flag)) / len(y) * 45_000)


res = {}

# ---- shipped artefacts
val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
tr_y = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=[config.TARGET])[config.TARGET].to_numpy()
s_val, y_val = score(val), val[config.TARGET].to_numpy().astype(int)
s_te, y_te = score(te), te[config.TARGET].to_numpy().astype(int)
iso = calibration.fit_calibrator(s_val, y_val)
grid = np.linspace(0, 1, 100001)
res["iso_refit_equals_served"] = bool(np.array_equal(iso.predict(grid), b["calibrator"].predict(grid)))
lv = np.unique(b["calibrator"].y_thresholds_)
res["served_iso_levels"] = [float(x) for x in lv]
res["served_iso_first_positive_knot_x"] = float(b["calibrator"].X_thresholds_[b["calibrator"].y_thresholds_ > 0].min())
res["served_band"] = b["review_band"]
res["served_threshold_raw"] = float(b["threshold"])
p_te = iso.predict(s_te)
res["test_frauds_p0"] = [int(np.sum(p_te[y_te == 1] <= 0)), int(y_te.sum())]
platt_ship = Platt(s_val, y_val)
res["platt_shipped_params"] = [platt_ship.a, platt_ship.b]
n0, n1 = int((tr_y == 0).sum()), int((tr_y == 1).sum())
prior_b = np.log(n1 / n0)
res["test"] = {"isotonic": metrics(p_te, y_te), "platt": metrics(platt_ship.predict(s_te), y_te)}

# ---- fresh evaluation population
EV = range(7000, 7010)
S, Y, D = [], [], []
shift = {}
for i, seed in enumerate(EV):
    df = processed(seed)
    s = score(df)
    y = df[config.TARGET].to_numpy().astype(int)
    S.append(s); Y.append(y); D.append(np.full(len(y), i))
    if i < 5:  # next-month check: step + 744 only
        df2 = df.copy(); df2["step"] = df2["step"] + 744
        s2 = score(df2)
        p1, p2 = iso.predict(s), iso.predict(s2)
        shift[seed] = {"eo_now": float(p1.sum() / y.sum()), "eo_next": float(p2.sum() / y.sum()),
                       "share_rows_changed": float(np.mean(s != s2)), "share_frauds_changed": float(np.mean(s[y == 1] != s2[y == 1])),
                       "cost_now": cost_at(p1, y, T), "cost_next": cost_at(p2, y, T),
                       "recall_now": float(np.mean(p1[y == 1] >= T)), "recall_next": float(np.mean(p2[y == 1] >= T))}
    del df
    print(f"eval {seed} {time.time()-t0:.0f}s", flush=True)
S, Y, D = np.concatenate(S), np.concatenate(Y), np.concatenate(D)
res["eval"] = {"rows": int(len(Y)), "frauds": int(Y.sum())}
res["next_month"] = shift

# E1 replication: calibrators from the shipped validation split
p_prior = 1 / (1 + np.exp(-(logit(S) + prior_b)))
res["e1"] = {"raw": metrics(S, Y), "isotonic": metrics(iso.predict(S), Y), "platt": metrics(platt_ship.predict(S), Y),
             "prior": metrics(p_prior, Y), "raw_cost_at_0.6053": cost_at(S, Y, b["threshold"])}
# oracle
order = np.argsort(-S, kind="stable")
ss, yy = S[order], Y[order]
tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
c = CFN * (yy.sum() - tp) + CFP * fp
last = np.r_[ss[1:] != ss[:-1], True]
c = np.where(last, c, np.inf)
res["e1"]["oracle_cost45k"] = float(c.min() / len(Y) * 45_000)
res["e1"]["oracle_thr"] = float(ss[int(np.argmin(c))])
# per-file paired iso - platt
pi_, pp_ = iso.predict(S), platt_ship.predict(S)
per = []
for d in range(len(EV)):
    m = D == d
    a, bb = metrics(pi_[m], Y[m]), metrics(pp_[m], Y[m])
    per.append({k: a[k] - bb[k] for k in ("brier", "logloss", "cost45k")})
res["e1"]["iso_minus_platt_per_file"] = per

# ---- E2/E8 replication: 59-fraud calibration sets from pool files
rng = np.random.default_rng(12345)
rows = []
for seed in range(8000, 8010):
    df = processed(seed)
    s = score(df); y = df[config.TARGET].to_numpy().astype(int)
    del df
    pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
    nneg = round(59 / 0.0013) - 59
    for k in range(6):
        idx = np.r_[pos[k * 59:(k + 1) * 59], neg[k * nneg:(k + 1) * nneg]]
        sc, yc = s[idx], y[idx]
        ic = calibration.fit_calibrator(sc, yc)
        pc = Platt(sc, yc)
        thr, vcost = tune_threshold(yc, sc)
        mi, mp = metrics(ic.predict(S), Y), metrics(pc.predict(S), Y)
        iso_in = cost_at(ic.predict(sc), yc, T)
        platt_in = cost_at(pc.predict(sc), yc, T)
        # own band selection on the calibration set (repository procedure)
        tab = calibration.selective_table(yc, ic.predict(sc), T)
        ch = calibration.choose_band(tab, 0.005)
        rows.append({"file": seed, "iso": mi, "platt": mp, "tuned_cut": thr,
                     "tuned_in_cost45k": vcost / len(yc) * 45_000, "iso_in_cost45k": iso_in, "platt_in_cost45k": platt_in,
                     "tuned_pop_cost45k": cost_at(S, Y, thr), "band": [float(ch.lo), float(ch.hi)],
                     "platt_a": pc.a, "platt_b": pc.b,
                     "iso_p_at_0.6053": float(ic.predict([0.6053])[0]), "iso_p_at_0.99": float(ic.predict([0.99])[0])})
    print(f"pool {seed} {time.time()-t0:.0f}s", flush=True)
res["sets"] = rows
res["runtime_s"] = time.time() - t0
json.dump(res, open(OUT, "w"), indent=1)
print("done", res["runtime_s"])
