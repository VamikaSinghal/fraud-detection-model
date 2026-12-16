"""Checks added in the correction pass after the independent verification of the a03-statistics audit.

Reads committed files only; it fits nothing, loads no model and takes a few seconds:

- `benchmarks/results/benchmark-v1/within.json`: the C1 re-check the verifier asked for. The same unpaired z-test
  as `claims.py` (SE from each percentile interval's width), then Holm and Benjamini-Hochberg across the four C1
  tests, the test prevalence and ROC-AUC of each split and seed, and whether the benchmark's seeds change the test
  sets at all (`runner.split_spec` freezes the random split at seed 0; the temporal split is fixed by time).
- `experiments/results/a03-statistics/gate/population.json` and `gate/decisions_3001_3005.csv`: the release gate's
  rule (`release.checks` and `release.decide`, unchanged) re-applied with each model of the shipped recipe on the
  shipped data as the champion in turn, both to the population values (the oracle) and to the per-set measurements
  recorded on the 30 fresh test sets. Replaying the recorded decisions with the shipped champion must reproduce
  them exactly, or the script stops.
- `models/fairness.json`: for each flagged segment, the groups with neither a test fraud nor a false positive, and
  the worst-group ratio recomputed without them.
- `coverage/summary.json`: how often 57 or 58 of 58 frauds are caught at the true recall (the cases in which the
  project's percentile interval for recall misses).
- `seed_variance/summary.json`: the population PR-AUC SD of each seed family and its chi-square interval, recomputed
  from the stored per-run values (the verifier traced the values but did not recompute the SD). This checks the
  arithmetic, not the fits.

    $PY scripts/sprint/a03-statistics/corrections.py
    # -> experiments/results/a03-statistics/corrections/corrections.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

from fraud_detection import config, release, stats
from fraud_detection.benchmark import runner

RESULTS = config.ROOT / "experiments" / "results" / "a03-statistics"
OUT = RESULTS / "corrections" / "corrections.json"
WITHIN = config.ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json"
FAIRNESS = config.MODELS_DIR / "fairness.json"

# The pool behind population.json (pool.py: four fresh 300k-row files, 1,560 frauds in 1.2M rows); cost per 45,000
# rows exactly as pool.population computes it.
POOL_PREVALENCE = 1_560 / 1_200_000
SHIPPED_RECIPE = ("champion", "seed_1", "seed_2", "seed_3", "seed_4")  # the shipped recipe on the shipped data
DUPLICATES = {"planted_later": "more_data_1"}  # identical in-window scores, so identical in every check
METRICS = ("pr_auc", "recall", "attack_recall", "ece", "disparity")


def c1_recheck() -> dict:
    rows = pd.DataFrame(json.loads(WITHIN.read_text()))
    nat = rows[(rows.featureset == "native") & rows.pr_auc.notna()]
    recorded = json.loads((RESULTS / "claims" / "claims.json").read_text())["benchmark_verdicts"]
    per_ds = {}
    for ds, g in nat.groupby("dataset", sort=False):
        r0 = g[(g.split == "random") & (g.seed == g.seed.min())]
        t0 = g[(g.split == "temporal") & (g.seed == g.seed.min())]
        if not (len(r0) and len(t0)):
            continue
        (rl, rh), (tl, th) = r0.pr_auc_ci95.iloc[0], t0.pr_auc_ci95.iloc[0]
        se = float(np.hypot((rh - rl) / (2 * stats.Z975), (th - tl) / (2 * stats.Z975)))
        d = float(r0.pr_auc.iloc[0] - t0.pr_auc.iloc[0])
        p = float(2 * st.norm.sf(abs(d) / se))
        assert abs(p - recorded[ds]["C1"]["p_unpaired"]) < 1e-12, (ds, p)  # same test as claims.py
        splits = {}
        for split in ("random", "temporal"):
            s = g[g.split == split].sort_values("seed")
            splits[split] = {
                "seeds": s.seed.astype(int).tolist(), "test_rows": s.n.astype(int).tolist(),
                "test_frauds": s.frauds.astype(int).tolist(), "prevalence": s.prevalence.tolist(),
                "pr_auc": s.pr_auc.tolist(), "roc_auc": s.roc_auc.tolist(),
                "pr_auc_over_prevalence": (s.pr_auc / s.prevalence).tolist(),
                "same_test_set_every_seed": bool(s.n.nunique() == 1 and s.frauds.nunique() == 1)}
        per_ds[ds] = {"random_minus_temporal_seed0": d, "se_unpaired": se, "p_unpaired": p,
                      "intervals_overlap": bool(not (rl > th or tl > rh)), "splits": splits,
                      "roc_auc_random_minus_temporal_by_seed": (np.array(splits["random"]["roc_auc"])
                                                                - np.array(splits["temporal"]["roc_auc"])).tolist()}
    names = list(per_ds)
    p = [per_ds[n]["p_unpaired"] for n in names]
    holm, bh = stats.holm(p), stats.benjamini_hochberg(p)
    for n, h, b in zip(names, holm, bh, strict=True):
        per_ds[n].update({"p_holm_4": float(h), "p_bh_4": float(b),
                          "verdict_after_holm": "inconclusive" if h >= 0.05 else
                          ("holds" if per_ds[n]["random_minus_temporal_seed0"] > 0 else "contradicted")})
    # For two independent estimates with equal standard errors, two 95% intervals fail to overlap only when
    # |d| > 2 * 1.96 * SE, i.e. when the difference's z exceeds 1.96 * sqrt(2): the alpha of the non-overlap rule.
    z = stats.Z975 * np.sqrt(2)
    return {"datasets": per_ds, "family": names,
            "non_overlap_rule_alpha_equal_widths": float(2 * st.norm.sf(z)),
            "random_split_seed": runner.split_spec("random", {}).seed,
            "note": "Benchmark seeds change only the model's random_state (runner.make_model); the random split is "
                    "frozen at seed 0 and the temporal split is fixed by time, so seeds 1 and 2 reuse seed 0's test "
                    "sets. The two PR-AUCs come from different models evaluated on different test sets."}


def _cost(m: dict) -> float:
    return 45_000 * (config.COST_FALSE_NEGATIVE * POOL_PREVALENCE * (1 - m["recall"])
                     + config.COST_FALSE_POSITIVE * (1 - POOL_PREVALENCE) * m["fpr"])


def _decide(champ: dict, chal: dict) -> tuple[str, list[str]]:
    cols = ["same"]  # every model here shares the champion's 28 columns
    table = release.checks({**champ, "columns": cols}, {**chal, "columns": cols})
    verdict, _ = release.decide(table)
    return verdict, table.loc[~table.passed, "check"].tolist()


def gate_by_champion() -> dict:
    pop = json.loads((RESULTS / "gate" / "population.json").read_text())
    dec = pd.read_csv(RESULTS / "gate" / "decisions_3001_3005.csv")
    sets = {}  # (file, chunk) -> model -> measured metrics on that test set
    for (f, c), g in dec.groupby(["file", "chunk"], sort=True):
        first = g.iloc[0]
        models = {"champion": {k: float(first[f"champ_{k}"]) for k in METRICS}}
        for r in g.itertuples():
            models[r.challenger] = {k: float(getattr(r, f"chal_{k}")) for k in METRICS}
        sets[(int(f), int(c))] = models
    # the replay must reproduce every recorded decision of the unchanged gate against the shipped champion
    for r in dec.itertuples():
        verdict, _ = _decide(sets[(r.file, r.chunk)]["champion"], sets[(r.file, r.chunk)][r.challenger])
        assert verdict == r.verdict, (r.file, r.chunk, r.challenger, verdict, r.verdict)
    names = [m for m in pop if m not in DUPLICATES]
    cost = {m: _cost(pop[m]) for m in names}
    out = {}
    for champ in SHIPPED_RECIPE:
        rows = []
        for chal in names:
            if chal == champ:
                continue
            oracle, oracle_failed = _decide(pop[champ], pop[chal])
            promoted = [_decide(s[champ], s[chal])[0] == "promote" for s in sets.values()]
            k, n = int(np.sum(promoted)), len(promoted)
            rows.append({"challenger": chal, "threshold": pop[chal]["threshold"],
                         "population_delta_pr_auc": pop[chal]["pr_auc"] - pop[champ]["pr_auc"],
                         "population_delta_cost": cost[chal] - cost[champ],
                         "oracle": oracle, "oracle_failed": oracle_failed,
                         "promoted": k, "test_sets": n, "promote_rate": k / n,
                         "promote_rate_wilson95": list(stats.wilson_interval(k, n))})
        # "worse": lower population PR-AUC by more than the gate's own tolerance AND a higher population cost
        worse = [r for r in rows if r["population_delta_pr_auc"] < -release.TOLERANCE["pr_auc"]
                 and r["population_delta_cost"] > 0]
        out[champ] = {"threshold": pop[champ]["threshold"], "population_pr_auc": pop[champ]["pr_auc"],
                      "population_cost": cost[champ], "challengers": rows,
                      "oracle_promotes": [r["challenger"] for r in rows if r["oracle"] == "promote"],
                      "worse_in_population": {"challengers": [r["challenger"] for r in worse],
                                              "promoted": int(sum(r["promoted"] for r in worse)),
                                              "decisions": int(sum(r["test_sets"] for r in worse))}}
    return {"by_champion": out, "population_cost_per_45k_rows": cost, "test_sets": len(sets),
            "excluded_duplicates": DUPLICATES,
            "replay_reproduces_recorded_decisions": True}


def fairness_without_zero_groups() -> dict:
    fj = json.loads(FAIRNESS.read_text())
    groups = pd.DataFrame(fj["groups"])
    groups["frauds"] = (groups.n * groups.fraud_rate).round().astype(int)
    groups["negatives"] = groups.n - groups.frauds
    assert np.allclose(groups.fp / groups.negatives, groups.fpr), "fairness.json FPRs are not fp / negatives"
    out = {}
    for s in fj["summary"]:
        g = groups[groups.segment == s["segment"]]
        zero = g[(g.frauds == 0) & (g.fp == 0)]
        rest = g.drop(zero.index)
        carrying = g[g.frauds > 0]
        pooled_rest = rest.fp.sum() / rest.negatives.sum()
        out[s["segment"]] = {
            "published_ratio": s["disparity_ratio"], "worst_group": s["fpr_worst_group"],
            "zero_fraud_zero_fp_groups": zero.group.astype(str).tolist(),
            "their_share_of_negatives": float(zero.negatives.sum() / g.negatives.sum()),
            "ratio_without_them": float(rest.fpr.max() / pooled_rest),
            "fraud_carrying_groups": {str(r.group): {"frauds": int(r.frauds), "fp": int(r.fp),
                                                     "negatives": int(r.negatives)} for r in carrying.itertuples()},
            "worst_over_best_fraud_carrying": float(carrying.fpr.max() / carrying.fpr.min())
            if (carrying.fpr > 0).all() and len(carrying) > 1 else None}
    return {"threshold": fj["threshold"], "segments": out,
            "note": "Point values from the shipped test split's counts; no interval was computed for the ratios "
                    "without the zero groups."}


def recall_boundary() -> dict:
    cov = json.loads((RESULTS / "coverage" / "summary.json").read_text())
    p, n = cov["truth"]["recall"], 58
    return {"true_recall": p, "frauds": n, "p_57_or_58_caught": float(st.binom.sf(56, n, p)),
            "p_58_caught": float(p ** n)}


def seed_sd_recheck() -> dict:
    summary = json.loads((RESULTS / "seed_variance" / "summary.json").read_text())["metrics"]["pr_auc"]
    out = {}
    for family in ("train", "split", "data"):
        v = np.asarray(summary[family]["population_values"])
        sd, k = float(np.std(v, ddof=1)), len(v) - 1
        ci = [sd * float(np.sqrt(k / st.chi2.ppf(0.975, k))), sd * float(np.sqrt(k / st.chi2.ppf(0.025, k)))]
        rec = summary[family]["population"]
        assert abs(sd - rec["sd"]) < 1e-12 and np.allclose(ci, rec["ci95"], rtol=1e-9), family
        out[family] = {"runs": len(v), "population_pr_auc_sd": sd, "chi2_ci95": ci}
    return out


def main() -> int:
    res = {"c1": c1_recheck(), "gate": gate_by_champion(), "fairness": fairness_without_zero_groups(),
           "recall_boundary": recall_boundary(), "seed_sd": seed_sd_recheck()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    c1 = res["c1"]["datasets"]
    for ds, v in c1.items():
        sp = v["splits"]
        print(f"C1 {ds:17s} p {v['p_unpaired']:.4f} Holm {v['p_holm_4']:.3f} BH {v['p_bh_4']:.3f}; prevalence "
              f"random {np.round(np.array(sp['random']['prevalence']) * 100, 3)}% temporal "
              f"{np.round(np.array(sp['temporal']['prevalence']) * 100, 3)}%; ROC-AUC random "
              f"{np.round(sp['random']['roc_auc'], 4)} temporal {np.round(sp['temporal']['roc_auc'], 4)}")
    print(f"non-overlap alpha (equal widths) {res['c1']['non_overlap_rule_alpha_equal_widths']:.4f}")
    for champ, v in res["gate"]["by_champion"].items():
        w = v["worse_in_population"]
        print(f"champion {champ:9s} thr {v['threshold']:.3f} cost {v['population_cost']:.1f}: oracle promotes "
              f"{v['oracle_promotes'] or 'nothing'}; worse challengers promoted {w['promoted']}/{w['decisions']}")
        for r in v["challengers"]:
            if r["promoted"] or r["oracle"] == "promote":
                print(f"    {r['challenger']:16s} {r['promoted']:2d}/{r['test_sets']} promoted, oracle {r['oracle']}, "
                      f"pop dPR-AUC {r['population_delta_pr_auc']:+.4f} dcost {r['population_delta_cost']:+.1f}")
    for seg, v in res["fairness"]["segments"].items():
        print(f"fairness {seg:15s} published {v['published_ratio']:.2f} without {v['zero_fraud_zero_fp_groups']}: "
              f"{v['ratio_without_them']:.2f}")
    print("recall boundary", res["recall_boundary"])
    for family, v in res["seed_sd"].items():
        print(f"seed family {family:5s} ({v['runs']} runs): population PR-AUC SD {v['population_pr_auc_sd']:.4f} "
              f"[{v['chi2_ci95'][0]:.4f}, {v['chi2_ci95'][1]:.4f}]")
    print(f"wrote {OUT.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
