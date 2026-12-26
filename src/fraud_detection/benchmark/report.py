"""Write reports/benchmark_datasets.md and reports/benchmark_transfer.md from a benchmark run's results.

Nothing is computed from data here: every number comes from within.json, transfer.json and manifest.json in the
run's results folder. Results are always grouped by dataset nature (synthetic, synthetic-from-real, real-anonymized),
and a dataset that could not be obtained is listed with its reason and no numbers.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from fraud_detection import config
from fraud_detection.benchmark.registry import REGISTRY

REPORTS = config.ROOT / "reports"
NATURE_ORDER = ["real", "real-anonymized", "synthetic-from-real", "synthetic"]
NATURE_LABEL = {"real": "real", "real-anonymized": "REAL (anonymized)", "synthetic-from-real": "SYNTHETIC (from real)",
                "synthetic": "SYNTHETIC"}
SD_BOUND = 0.02  # C7's claim: the standard deviation of test PR-AUC across seeds is below this
MIN_SEEDS = 5  # the statistics audit asks for C7's interval over at least this many seeds (its proposal P5)


def _load(results_dir: Path):
    within = pd.read_json(results_dir / "within.json")
    transfer = pd.read_json(results_dir / "transfer.json")
    manifest = json.loads((results_dir / "manifest.json").read_text())
    return within, transfer, manifest


def _ms(s: pd.Series, fmt: str = ".3f") -> str:
    s = s.dropna()
    if s.empty:
        return "-"
    return f"{s.mean():{fmt}}" + (f" ± {s.std(ddof=1):{fmt}}" if len(s) > 1 else "")


def _agg(df: pd.DataFrame, keys) -> pd.DataFrame:
    return df.groupby(keys, sort=False)


def _order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_n"] = df["nature"].map({n: i for i, n in enumerate(NATURE_ORDER)})
    return df.sort_values(["_n", "dataset"], kind="stable").drop(columns="_n")


def _header(manifest: dict, title: str) -> list[str]:
    code = manifest["code"]
    return [f"# {title}", "",
            f"_Generated from `{manifest['config_path']}` (run `{manifest['config']['name']}`), code "
            f"`{code['commit'][:10]}`{' with uncommitted changes in src/' if code['dirty'] else ''}, finished "
            f"{manifest['finished']}. Seeds {manifest['seeds']}. Reproduce: `uv run fraud-benchmark run "
            f"{manifest['config_path']}` then `uv run fraud-benchmark report {manifest['config_path']}`._", ""]


# ------------------------------------------------------------------------------------------------ dataset comparison
def _ci(g: pd.DataFrame, col: str):
    v = g[col].dropna() if col in g else pd.Series(dtype=object)
    return v.iloc[0] if len(v) else None


def _three(ci, holds_if: str, bound: float = 0.0) -> str:
    """'holds' / 'contradicted' / 'inconclusive' from a 95% interval of a difference."""
    if ci is None:
        return "inconclusive"
    lo, hi = ci
    if holds_if == "negative":
        return "holds" if hi < bound else "contradicted" if lo > bound else "inconclusive"
    return "holds" if lo > bound else "contradicted" if hi < bound else "inconclusive"


def _unpaired(ci_a, ci_b) -> str:
    """Does A exceed B? Only when their 95% intervals do not overlap."""
    if ci_a is None or ci_b is None:
        return "inconclusive"
    return "holds" if ci_a[0] > ci_b[1] else "contradicted" if ci_b[0] > ci_a[1] else "inconclusive"


def sd_interval_factors(n: int, level: float = 0.95) -> tuple[float, float]:
    """What a sample standard deviation over n values is multiplied by to give its chi-square `level` interval, under
    a normal model with n - 1 degrees of freedom. Three values give 0.52 and 6.28: a factor of twelve."""
    k, a = n - 1, (1 - level) / 2
    return float(np.sqrt(k / chi2.ppf(1 - a, k))), float(np.sqrt(k / chi2.ppf(a, k)))


def sd_interval(values, level: float = 0.95) -> tuple[float, float, float] | None:
    """Sample standard deviation (ddof 1) of `values` and its chi-square `level` interval, as (sd, low, high). None for
    fewer than two values, where there is no spread to estimate."""
    v = pd.Series(values, dtype=float).dropna().to_numpy()
    if len(v) < 2:
        return None
    s = float(np.std(v, ddof=1))
    lo, hi = sd_interval_factors(len(v), level)
    return s, s * lo, s * hi


def conclusions(within: pd.DataFrame) -> pd.DataFrame:
    """Re-test, on every dataset, conclusions the project drew from its synthetic data. Verdicts are three-valued:
    'holds', 'contradicted' (the interval excludes the claim's direction) or 'inconclusive' (it does not exclude
    either). The intervals are 95% bootstrap intervals on the test set (seed 0), except C7's, which is a chi-square
    95% interval for the standard deviation of test PR-AUC over the seeds (`sd_interval`). Only that interval decides
    C7, never the point sd: with three seeds it runs from 0.52 to 6.28 times the sample sd, so any spread that is not
    far from 0.02 is 'inconclusive'. C4 compares point values."""
    rows = []
    w = within[within["pr_auc"].notna()] if "pr_auc" in within else within
    for ds, g in w.groupby("dataset", sort=False):
        nat = g[g.featureset == "native"]
        nature = g["nature"].iloc[0]

        def first(split, frame=nat):
            return frame[(frame.split == split) & (frame.seed == frame.seed.min())]

        def fmt(ci, signed=True):
            if not ci:
                return "no interval"
            return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if signed else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        t0, r0, g0 = first("temporal"), first("random"), first("temporal_grouped")
        res = {}
        if len(t0) and len(r0):
            res["C1 random split overstates PR-AUC vs temporal"] = (
                _unpaired(_ci(r0, "pr_auc_ci95"), _ci(t0, "pr_auc_ci95")),
                f"random {r0.pr_auc.iloc[0]:.3f} {fmt(_ci(r0, 'pr_auc_ci95'), False)}, temporal "
                f"{t0.pr_auc.iloc[0]:.3f} {fmt(_ci(t0, 'pr_auc_ci95'), False)}")
        if len(t0) and len(g0):
            res["C2 entity-grouped split lowers PR-AUC vs temporal"] = (
                _unpaired(_ci(t0, "pr_auc_ci95"), _ci(g0, "pr_auc_ci95")),
                f"grouped {g0.pr_auc.iloc[0]:.3f} {fmt(_ci(g0, 'pr_auc_ci95'), False)}")
        elif len(t0):
            res["C2 entity-grouped split lowers PR-AUC vs temporal"] = (None, "no entities, or too few test frauds")
        if len(t0):
            tt = nat[nat.split == "temporal"]
            res["C3 isotonic calibration on a held-out split improves Brier"] = (
                _three(_ci(t0, "brier_delta_ci95"), "negative"),
                f"Brier {tt.brier_raw.mean():.5f} -> {tt.brier_cal.mean():.5f}, "
                f"delta CI {fmt(_ci(t0, 'brier_delta_ci95'))}")
            agree = (tt.ece_cal.mean() < tt.ece_raw.mean()) == (tt.brier_cal.mean() < tt.brier_raw.mean())
            res["C4 ECE and Brier agree on whether calibration helped"] = (
                "holds" if agree else "contradicted", f"ECE {tt.ece_raw.mean():.4f} -> {tt.ece_cal.mean():.4f}")
            res["C5 a cost-tuned threshold beats 0.5 on test cost"] = (
                _three(_ci(t0, "cost_delta_ci95"), "negative"),
                f"cost {tt['cost_at_0.5'].mean():.0f} -> {tt.cost.mean():.0f}, "
                f"delta CI {fmt(_ci(t0, 'cost_delta_ci95'))}")
            res["C6 abstaining on the 5% least certain lowers the error rate"] = (
                _three(_ci(t0, "risk_delta_ci95"), "negative"),
                f"risk {tt['risk_at_1.00'].mean():.4f} -> {tt['risk_at_0.95'].mean():.4f}, "
                f"delta CI {fmt(_ci(t0, 'risk_delta_ci95'))}")
            sd = sd_interval(tt.pr_auc)
            res["C7 PR-AUC is stable across seeds (sd < 0.02)"] = (
                (None, f"{len(tt)} seed: no spread to estimate") if sd is None else
                (_three(sd[1:], "negative", SD_BOUND),
                 f"sd {sd[0]:.4f} over {len(tt)} seeds, 95% CI [{sd[1]:.4f}, {sd[2]:.4f}]"))
            le = _ci(t0, "late_minus_early_ci95")
            verdict = None if le is None else ("contradicted" if le[1] < 0 else "holds" if le[0] > -0.05 else
                                               "inconclusive")
            res["C8 no decay inside the test window (late - early PR-AUC)"] = (
                verdict or "inconclusive", f"early {tt.pr_auc_test_early.mean():.3f}, late "
                                           f"{tt.pr_auc_test_late.mean():.3f}, delta CI {fmt(le)}")
        for k, (v, val) in res.items():
            rows.append({"dataset": ds, "nature": nature, "conclusion": k, "verdict": v or "n/a", "value": val})
    return pd.DataFrame(rows)


def datasets_report(results_dir: Path, path: Path | None = None) -> Path:
    within, _, manifest = _load(results_dir)
    path = path or REPORTS / "benchmark_datasets.md"
    L = _header(manifest, "Multi-dataset benchmark: within-dataset results")
    L += ["Central question: how much of the fraud-detection performance, and of the project's trust conclusions, "
          "survives when the data-generating process changes? Every table is split by what the data is. A result on "
          "synthetic data is a statement about that generator; only rows marked REAL describe real transactions.", "",
          "## Datasets", "",
          "| Dataset | Nature | Domain | Rows | Frauds | Prevalence | Status | Entities | Time of day |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, d in manifest["datasets"].items():
        spec = REGISTRY[key]
        rows = d.get("rows")
        L.append(f"| `{key}` | {NATURE_LABEL.get(d['nature'], d['nature'])} | {spec.domain} | "
                 f"{rows:,} | {d.get('frauds', 0):,} | {d['frauds'] / rows:.3%} | {d['status']} | "
                 f"{', '.join(e for e in spec.entities if e) or 'none'} | {spec.time_of_day} |" if rows else
                 f"| `{key}` | {NATURE_LABEL.get(d['nature'], d['nature'])} | {spec.domain} | - | - | - | "
                 f"{d['status']} | {', '.join(e for e in spec.entities if e) or 'none'} | {spec.time_of_day} |")
    L += ["", "Unavailable datasets produce no numbers; see `docs/dataset_provenance.md` for how to obtain them.", ""]
    w = within[within["pr_auc"].notna()] if "pr_auc" in within else within
    w = _order(w)
    skipped = within[within["skipped"].notna()] if "skipped" in within else pd.DataFrame()
    for nature in NATURE_ORDER:
        part = w[w.nature == nature]
        if part.empty:
            continue
        L += [f"## {NATURE_LABEL[nature]} data", ""]
        L += ["### Ranking and threshold metrics (mean ± sd over seeds; threshold chosen on validation)", "",
              "| Dataset | Split | Features | PR-AUC | PR-AUC 95% CI (seed 0) | Prevalence | ROC-AUC | Precision | "
              "Recall | F1 | FP / 1,000 | Cost / 1,000 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (ds, sp, fs), g in _agg(part, ["dataset", "split", "featureset"]):
            ci = g.pr_auc_ci95.dropna()
            ci_s = f"[{ci.iloc[0][0]:.3f}, {ci.iloc[0][1]:.3f}]" if len(ci) else "-"
            L.append(f"| `{ds}` | {sp} | {fs} | {_ms(g.pr_auc)} | {ci_s} | {g.prevalence.mean():.4f} | "
                     f"{_ms(g.roc_auc)} | {_ms(g.precision)} | {_ms(g.recall)} | {_ms(g.f1)} | "
                     f"{_ms(g.fp_per_1000, '.2f')} | {_ms(g.cost_per_1000, '.2f')} |")
        L += ["", "### Operating points", "",
              "| Dataset | Split | Features | Recall @ P 0.5 | Recall @ P 0.8 | Recall @ P 0.9 | Precision @ R 0.5 | "
              "Precision @ R 0.8 | Precision @ R 0.9 |", "|---|---|---|---|---|---|---|---|---|"]
        for (ds, sp, fs), g in _agg(part, ["dataset", "split", "featureset"]):
            ops = [f"recall_at_precision_{t}" for t in ("0.5", "0.8", "0.9")]
            ops += [f"precision_at_recall_{t}" for t in ("0.5", "0.8", "0.9")]
            cells = [_ms(g[c]) if c in g else "-" for c in ops]
            L.append(f"| `{ds}` | {sp} | {fs} | " + " | ".join(cells) + " |")
        L += ["", "### Calibration and selective prediction (calibrator fitted on the calibration partition)", "",
              "| Dataset | Split | Features | Brier raw | Brier calibrated | Log loss raw | Log loss calibrated | "
              "ECE raw | ECE calibrated | Adaptive ECE calibrated | Risk @ 100% | Risk @ 95% | Risk @ 90% | AURC |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (ds, sp, fs), g in _agg(part, ["dataset", "split", "featureset"]):
            L.append(f"| `{ds}` | {sp} | {fs} | {_ms(g.brier_raw, '.5f')} | {_ms(g.brier_cal, '.5f')} | "
                     f"{_ms(g.logloss_raw, '.4f')} | {_ms(g.logloss_cal, '.4f')} | {_ms(g.ece_raw, '.4f')} | "
                     f"{_ms(g.ece_cal, '.4f')} | {_ms(g.ece_adaptive_cal, '.4f')} | {_ms(g['risk_at_1.00'], '.4f')} | "
                     f"{_ms(g['risk_at_0.95'], '.4f')} | {_ms(g['risk_at_0.90'], '.4f')} | {_ms(g.aurc, '.4f')} |")
        L.append("")
    L += ["## Performance under temporal shift", "",
          "Native features. 'Random' is the stratified random split the main pipeline uses; 'temporal' trains on the "
          "past and tests on the future; 'grouped' also keeps test entities out of training. Early and late are the "
          "two halves of the temporal test window.", "",
          "| Dataset | Nature | Random PR-AUC | Temporal PR-AUC | Grouped PR-AUC | Random - temporal | Test early | "
          "Test late |", "|---|---|---|---|---|---|---|---|"]
    nat = w[w.featureset == "native"]
    for ds, g in _order(nat).groupby("dataset", sort=False):
        def m(split, col="pr_auc", g=g):
            v = g.loc[g.split == split, col].dropna()
            return v.mean() if len(v) else np.nan
        r, t, gr = m("random"), m("temporal"), m("temporal_grouped")
        L.append(f"| `{ds}` | {NATURE_LABEL[g.nature.iloc[0]]} | {r:.3f} | {t:.3f} | "
                 f"{'-' if np.isnan(gr) else f'{gr:.3f}'} | {r - t:+.3f} | {m('temporal', 'pr_auc_test_early'):.3f} | "
                 f"{m('temporal', 'pr_auc_test_late'):.3f} |")
    if len(skipped):
        L += ["", "Splits not run: " + "; ".join(f"`{r.dataset}` {r.split} ({r.skipped})"
                                                 for r in skipped.itertuples()) + "."]
    C = conclusions(within)
    L += ["", "## Do the trust conclusions survive?", "",
          "Each conclusion is one the project drew from its own synthetic data. It is re-tested here on every dataset "
          "with the same code. Verdicts come from 95% bootstrap intervals on the test set: **holds**, **contradicted** "
          "(the interval excludes the claim) or **inconclusive** (the test set cannot tell). "
          "C1 and C2 compare different test sets (the random split tests on all periods, the grouped split only on "
          "held-out entities), so they measure how much the evaluation design changes the headline number, not a "
          "paired difference.", "", c7_note(len(manifest["seeds"])), ""]
    datasets = list(dict.fromkeys(_order(w)["dataset"]))
    L += ["| Conclusion | " + " | ".join(f"`{d}` ({NATURE_LABEL[REGISTRY[d].nature]})" for d in datasets) + " |",
          "|---|" + "---|" * len(datasets)]
    for concl, g in C.groupby("conclusion", sort=False):
        cells = []
        for d in datasets:
            r = g[g.dataset == d]
            if r.empty:
                cells.append("-")
                continue
            cells.append(f"**{r.verdict.iloc[0]}**: {r.value.iloc[0]}")
        L.append(f"| {concl} | " + " | ".join(cells) + " |")
    L += ["", "## Answer to the central question", ""] + answer(w, C) + [""]
    path.write_text("\n".join(L))
    return path


def c7_note(n_seeds: int) -> str:
    """How the report decides C7, for a run with n_seeds seeds."""
    if n_seeds < 2:
        return "C7 needs at least two seeds: with one there is no spread to estimate, so it is n/a."
    lo, hi = sd_interval_factors(n_seeds)
    k = n_seeds - 1
    few = ""
    if n_seeds < MIN_SEEDS:
        lo5, hi5 = sd_interval_factors(MIN_SEEDS)
        few = (f" The statistics audit asks for at least {MIN_SEEDS} seeds (`docs/statistical_reliability_audit.md`, "
               f"P5); with {MIN_SEEDS} the interval would run from {lo5:.2f} to {hi5:.2f} times the sample sd.")
    return (f"C7 is decided differently: from the spread of test PR-AUC over the {n_seeds} seeds (temporal split, "
            f"native features), with a chi-square 95% interval for the standard deviation (normal model, {k} "
            f"degree{'s' if k > 1 else ''} of freedom). The seeds change only the model's random state and every seed "
            "is scored on the same test set, so the spread is training randomness alone, without test-set sampling "
            f"noise. With {n_seeds} seeds the interval runs from {lo:.2f} to {hi:.2f} times the sample sd, so C7 holds "
            f"only when the whole interval is below {SD_BOUND:g}, is contradicted only when all of it is above, and is "
            "otherwise inconclusive (the seeds cannot tell)." + few)


def answer(w: pd.DataFrame, C: pd.DataFrame) -> list[str]:
    out = []
    nat = w[(w.featureset == "native") & (w.split == "temporal")]
    by = nat.groupby("dataset").agg(pr=("pr_auc", "mean"), prev=("prevalence", "mean"), nature=("nature", "first"))
    if len(by):
        lo, hi = by.pr.idxmin(), by.pr.idxmax()
        out.append(f"- **Performance does not transfer as a number.** With one fixed model configuration and a "
                   f"forward-in-time split, test PR-AUC ranges from {by.pr.min():.3f} (`{lo}`, "
                   f"{NATURE_LABEL[by.nature[lo]]}) to {by.pr.max():.3f} (`{hi}`, {NATURE_LABEL[by.nature[hi]]}). "
                   "A single dataset's PR-AUC says more about its generator than about the method.")
    for concl, g in C.groupby("conclusion", sort=False):
        counts = g.verdict.value_counts().to_dict()
        real = g[g.nature.isin(["real", "real-anonymized"])]
        real_s = f" On real data: {real.verdict.iloc[0]}." if len(real) else ""
        out.append(f"- **{concl[3:]}**: " + ", ".join(f"{v} on {n}" for v, n in counts.items()) + "." + real_s)
    out.append("- Conclusions that hold only on the synthetic generators are properties of those generators until a "
               "real dataset reproduces them.")
    return out


# ------------------------------------------------------------------------------------------------ transfer
VALIDITY = {
    "1-2 within": "Valid baseline: the model is trained and tested on the same dataset, but only on the shared "
                  "features, so it is weaker than the native model and is the reference for transfer.",
    "3 transfer, target-adapted": "Valid as 'reuse a model, re-choose its threshold and calibration with a few target "
                                  "labels'. Not zero-shot: target validation and calibration labels are used. Ranking "
                                  "metrics (PR-AUC, ROC-AUC) are identical to zero-shot because adaptation only moves "
                                  "the threshold and the calibration.",
    "5 transfer, zero-shot": "Valid as a strict out-of-distribution test: nothing from the target is used except its "
                             "unlabelled training amounts, which define amount_pct. Threshold metrics are only "
                             "meaningful if the two datasets' fraud prevalence and cost structure are similar.",
    "4 pooled A+B": "Valid, with a caveat: the larger dataset dominates the loss, so pooled training can hide a "
                    "regression on the smaller one; it is reported for each target separately.",
    "6 target-only small": "The low-resource baseline the fine-tuned model must beat: a model trained only on the "
                           "small labelled target sample.",
    "6 source + fine-tune": "Valid low-resource adaptation: the source model is continued with extra boosting rounds "
                            "on the same small target sample. A gain over target-only means the source helped. With "
                            "gradient boosting this is a weak method: the source's trees keep their (possibly "
                            "wrong-signed) contribution and the extra rounds start from it, so it can do worse than "
                            "training on the target sample alone (negative transfer).",
    "6 target + source score": "Valid alternative: a model trained on the small target sample with the source "
                               "model's score as one extra input (schema: the shared features plus source_score, "
                               "documented here because it differs from the shared schema). It can use the source "
                               "where it helps and ignore it where it does not.",
}


def transfer_report(results_dir: Path, path: Path | None = None) -> Path:
    _, transfer, manifest = _load(results_dir)
    path = path or REPORTS / "benchmark_transfer.md"
    L = _header(manifest, "Multi-dataset benchmark: cross-dataset generalisation")
    L += ["Models are trained on one dataset and evaluated on another, using only the common features both datasets "
          "genuinely have (`common:v1`, see `src/fraud_detection/benchmark/features.py`). Amounts are compared as "
          "percentiles within each dataset because currencies and scales differ; entity counts are compared as "
          "'transactions by the sender / receiver in the last day or week' although customers, accounts and terminals "
          "are not the same thing. A pair with no shared feature is refused by the schema guard and not run.", "",
          "## Which features transfer", "", "| Pair | Shared features | Dropped (source) | Dropped (target) | Status |",
          "|---|---|---|---|---|"]
    for (a, b), g in transfer.groupby(["source", "target"], sort=False):
        r = g.iloc[0]
        if r.experiment == "not run":
            reason = r.get("reason", "")
            guard = r.get("guard") if isinstance(r.get("guard"), str) else ""
            L.append(f"| `{a}` - `{b}` | none | {', '.join(r.get('source_features') or []) or '-'} | "
                     f"{', '.join(r.get('target_features') or []) or '-'} | not run: {reason}"
                     + (f" (guard: {guard[:140]}...)" if guard else "") + " |")
        else:
            L.append(f"| `{a}` - `{b}` | {', '.join(r.shared_features)} | {', '.join(r.dropped_from_source) or '-'} | "
                     f"{', '.join(r.dropped_from_target) or '-'} | run |")
    ran = transfer[~transfer.experiment.isin(["not run", "6 skipped"])]
    within, _, _ = _load(results_dir)
    wt = within[(within.split == "temporal") & within["pr_auc"].notna()] if "pr_auc" in within else within.iloc[:0]
    if len(wt):
        piv = wt.groupby(["dataset", "featureset"]).pr_auc.mean().unstack()
        prev = wt.groupby("dataset").prevalence.mean()
        L += ["", "## How much signal survives the shared schema", "",
              "Within-dataset temporal PR-AUC with each dataset's native features against the common features it "
              "genuinely has. Transfer can only ever use the common columns, so this caps every result below.", "",
              "| Dataset | Nature | Native PR-AUC | Common PR-AUC | Prevalence (chance level) |",
              "|---|---|---|---|---|"]
        for ds in piv.index:
            nat, com = piv.loc[ds].get("native", np.nan), piv.loc[ds].get("common", np.nan)
            L.append(f"| `{ds}` | {NATURE_LABEL[REGISTRY[ds].nature]} | {nat:.3f} | "
                     f"{'-' if pd.isna(com) else f'{com:.3f}'} | {prev[ds]:.4f} |")
        L += ["", "The shared, scale-free schema keeps little of what each model uses: balance arithmetic, PCA "
              "components, terminal risk and application fields have no counterpart in another dataset. Cross-dataset "
              "numbers below are therefore a test of whether *relative amount, time of day and entity activity* "
              "transfer, not of whether the fraud models transfer.", ""]
    if ran.empty:
        L += ["", "No pair could be run.", ""]
        path.write_text("\n".join(L))
        return path
    L += ["", "## Results (mean ± sd over seeds)", "",
          "PR-AUC lift is PR-AUC divided by the target's fraud prevalence (1.0 = no better than chance).", ""]
    for (a, b), g in ran.groupby(["source", "target"], sort=False):
        src_nat, tgt_nat = REGISTRY[a].nature, REGISTRY[b].nature
        L += [f"### `{a}` ({NATURE_LABEL[src_nat]}) and `{b}` ({NATURE_LABEL[tgt_nat]})", "",
              f"Shared features: {', '.join(g.shared_features.iloc[0])}.", "",
              "| Experiment | Direction | Fine-tune fraction | PR-AUC | Lift | ROC-AUC | Recall | Precision | "
              "Cost / 1,000 | Brier (cal) |", "|---|---|---|---|---|---|---|---|---|---|"]
        g = g.copy()
        g["finetune_fraction"] = g.get("finetune_fraction", pd.Series(np.nan, index=g.index))
        for (exp, d, f), h in g.groupby(["experiment", "direction", "finetune_fraction"], sort=False, dropna=False):
            lift = (h.pr_auc / h.prevalence)
            L.append(f"| {exp} | {d} | {'-' if pd.isna(f) else f'{f:.0%}'} | {_ms(h.pr_auc)} | {_ms(lift, '.1f')} | "
                     f"{_ms(h.roc_auc)} | {_ms(h.recall)} | {_ms(h.precision)} | {_ms(h.cost_per_1000, '.2f')} | "
                     f"{_ms(h.brier_cal, '.5f')} |")
        L += ["", "Reading it:"] + transfer_reading(g) + [""]
    L += ["## Why each comparison is valid (or not)", ""]
    L += [f"- **{k}.** {v}" for k, v in VALIDITY.items()]
    L += ["- **Invalid comparisons the benchmark refuses.** A model trained on native features of one dataset cannot "
          "be evaluated on another dataset's native features: the schema fingerprints differ and "
          "`schema.check_compatible` raises unless a written justification is passed, which is then recorded. Pairs "
          "with no shared common feature (for example account applications against card payments) are not run.", ""]
    path.write_text("\n".join(L))
    return path


def transfer_reading(g: pd.DataFrame) -> list[str]:
    out = []
    for d in [x for x in g.direction.unique() if "->" in x and not x.startswith("->")]:
        s, t = d.split("->")
        if s == t:
            continue
        within_t = g[(g.experiment == "1-2 within") & (g.direction == f"{t}->{t}")].pr_auc.mean()
        zs = g[(g.experiment == "5 transfer, zero-shot") & (g.direction == d)].pr_auc.mean()
        if np.isfinite(within_t) and np.isfinite(zs) and within_t > 0:
            out.append(f"- `{d}` zero-shot reaches {zs:.3f} PR-AUC, {zs / within_t:.0%} of the {within_t:.3f} a model "
                       f"trained on `{t}` itself gets with the same features.")
        ft = g[(g.direction == d) & g.experiment.str.startswith("6")]

        def effect(x, own):
            return "helps" if x > own + 0.01 else "no clear gain" if x > own - 0.01 else "hurts"
        for f, h in ft.groupby("finetune_fraction"):
            own = h[h.experiment == "6 target-only small"].pr_auc.mean()
            tuned = h[h.experiment == "6 source + fine-tune"].pr_auc.mean()
            stack = h[h.experiment == "6 target + source score"].pr_auc.mean()
            if np.isfinite(own) and np.isfinite(tuned):
                out.append(f"  - with {f:.0%} of `{t}`'s training labels: target-only {own:.3f}; warm-start fine-tune "
                           f"{tuned:.3f} ({effect(tuned, own)}); source score as a feature "
                           f"{stack:.3f} ({effect(stack, own) if np.isfinite(stack) else 'n/a'}).")
    return out or ["- See the table."]


def write_all(results_dir) -> list[Path]:
    results_dir = Path(results_dir)
    return [datasets_report(results_dir), transfer_report(results_dir)]
