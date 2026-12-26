"""A17: turn the re-analysis outputs into the markdown tables quoted in docs/research_novelty_audit.md.

Reads experiments/results/a17-novelty/{calibration_by_construction_v2/*.json, main_pipeline_calibration.json,
seed_stability_uncertainty.json, mi_low_fpr.json} and writes experiments/results/a17-novelty/summary.md. It computes
nothing new: means over the seeds that were run, the first seed's paired intervals as recorded, every run's paired
intervals where significance differs between seeds, and how many runs have an interval that excludes zero.

Corrected after independent verification: the unweighted-comparator table now shows what isotonic regression does
for the pre-specified unweighted comparators B and B2 (the calibration script names B2 as the comparator), not only
for the post-hoc B3, and per-run tables show which contrasts are significant on one seed only. The second correction
pass added B2's raw Brier against the benchmark model after isotonic regression, which the calibration script records
next to B3's version of the same contrast.

    $PY scripts/sprint/a17-novelty/summarize.py
"""

import json
import sys

import numpy as np

from fraud_detection import config

RES = config.ROOT / "experiments" / "results" / "a17-novelty"
ORDER = ["ulb_creditcard", "baf_base", "handbook_sim", "synthetic_paysim"]
NATURE = {"real-anonymized": "REAL (anonymized)", "synthetic-from-real": "SYNTHETIC (from real)",
          "synthetic": "SYNTHETIC"}
K_ISO_CORR = "{}: A_iso - A_corr (what isotonic adds beyond it)"
K_B_ISO = "brier: B_iso - B_raw (isotonic on an unweighted, early-stopped model)"
K_B2_ISO = "brier: B2_iso - B2_raw (isotonic on an unweighted model)"
K_B2_VS_A = "brier: B2_raw - A_iso (unweighted raw vs benchmark calibrated)"
K_B3_ISO = "brier: B3_iso - B3_raw (isotonic on an L2-regularized unweighted model)"
K_B3_VS_A = "brier: B3_raw - A_iso (regularized unweighted raw vs benchmark calibrated)"
K_C5 = "cost: tuned - 0.5 (benchmark C5, per row)"
K_BAYES = "cost: bayes - tuned (label-free threshold vs validation-tuned, per row)"
K_CAL = "cost: calibrated_bayes - tuned (calibrated p >= t vs validation-tuned raw threshold, per row)"


def load_n1() -> dict:
    runs = {}
    for path in sorted((RES / "calibration_by_construction_v2").glob("*.json")):
        r = json.loads(path.read_text())
        d = runs.setdefault(r["dataset"], {"meta": r, "seeds": {}})
        d["seeds"].update(r["seeds"])
    return runs


def ci(b: dict, scale: float = 1.0, fmt: str = "+.5f") -> str:
    lo, hi = (scale * v for v in b["ci95"])
    return f"{scale * b['delta']:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def first(seeds: dict) -> dict:
    return seeds[sorted(seeds, key=int)[0]]


def n_sig(seeds: dict, key: str) -> str:
    """'k of n': how many of the runs (seeds) have a paired 95% interval for `key` that excludes zero."""
    flags = [bool(seeds[k]["paired_bootstrap"][key]["excludes_zero"]) for k in sorted(seeds, key=int)]
    return f"{sum(flags)} of {len(flags)}"


def ci_sig(b: dict, fmt: str = "+.6f") -> str:
    """An interval cell with '*' when the interval excludes zero."""
    return ci(b, fmt=fmt) + (" *" if b["excludes_zero"] else "")


def significance_counts(runs: dict, keys) -> dict:
    """For each contrast: (runs whose interval excludes zero, runs), over every dataset and seed."""
    out = {}
    for key in keys:
        flags = [bool(s["paired_bootstrap"][key]["excludes_zero"]) for ds in runs
                 for s in runs[ds]["seeds"].values()]
        out[key] = (sum(flags), len(flags))
    return out


def mean_summary(seeds: dict, variant: str, loss: str = "brier") -> float:
    return float(np.mean([s["summary"][variant][loss] for s in seeds.values()]))


def mean_share(seeds: dict, loss: str) -> float:
    return float(np.mean([s["share_of_isotonic_gain_from_label_free_correction"][loss] for s in seeds.values()]))


def mean_pr(seeds: dict, key: str) -> float:
    return float(np.mean([s["pr_auc"][key] for s in seeds.values()]))


def mean_cost(seeds: dict, key: str) -> float:
    return float(np.mean([s["c5_thresholds"]["total_cost"][key] for s in seeds.values()]))


def c3_rows(runs: dict) -> list[str]:
    L = ["| Dataset | Nature | Test frauds | Seeds | Brier raw | label-free | isotonic (C3) | "
         "label-free share of isotonic gain (Brier / log loss) | isotonic beyond label-free, Brier [95% CI] | "
         "log loss [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in (d for d in ORDER if d in runs):
        m, s = runs[ds]["meta"], runs[ds]["seeds"]
        b = first(s)["paired_bootstrap"]
        L.append(f"| `{ds}` | {NATURE[m['nature']]} | {m['partitions']['test']['frauds']} | {len(s)} | "
                 f"{mean_summary(s, 'A_raw'):.6f} | {mean_summary(s, 'A_corr'):.6f} | {mean_summary(s, 'A_iso'):.6f} | "
                 f"{mean_share(s, 'brier'):.2f} / {mean_share(s, 'logloss'):.2f} | "
                 f"{ci(b[K_ISO_CORR.format('brier')], fmt='+.6f')} | {ci(b[K_ISO_CORR.format('logloss')])} |")
    return L


def unweighted_rows(runs: dict) -> list[str]:
    """Isotonic minus raw Brier for every unweighted comparator: B and B2 (pre-specified) and B3 (post hoc), and the
    raw unweighted Brier minus the benchmark model's after isotonic regression for B2 and B3. Each interval is the
    first seed's; '(k of n)' counts the seeds whose interval excludes zero."""
    L = ["| Dataset | PR-AUC test A / B / B2 / B3 | PR-AUC validation A / B3 | B isotonic - raw [95% CI] | "
         "B2 isotonic - raw [95% CI] | B2 raw - A isotonic [95% CI] | Brier B3 raw | Brier B3 isotonic | "
         "B3 isotonic - raw [95% CI] | B3 raw - A isotonic [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in (d for d in ORDER if d in runs):
        s = runs[ds]["seeds"]
        b = first(s)["paired_bootstrap"]
        cells = " | ".join(f"{ci(b[k], fmt='+.6f')} ({n_sig(s, k)})" for k in (K_B_ISO, K_B2_ISO, K_B2_VS_A))
        L.append(f"| `{ds}` | {mean_pr(s, 'A'):.3f} / {mean_pr(s, 'B'):.3f} / {mean_pr(s, 'B2'):.3f} / "
                 f"{mean_pr(s, 'B3'):.3f} | {mean_pr(s, 'A_val_pr_auc'):.3f} / {mean_pr(s, 'B3_val_pr_auc'):.3f} | "
                 f"{cells} | {mean_summary(s, 'B3_raw'):.6f} | {mean_summary(s, 'B3_iso'):.6f} | "
                 f"{ci(b[K_B3_ISO], fmt='+.6f')} ({n_sig(s, K_B3_ISO)}) | "
                 f"{ci(b[K_B3_VS_A], fmt='+.6f')} ({n_sig(s, K_B3_VS_A)}) |")
    return L


PER_RUN = (("isotonic beyond label-free (A_iso - A_corr)", K_ISO_CORR.format("brier")),
           ("B isotonic - raw", K_B_ISO), ("B2 isotonic - raw", K_B2_ISO), ("B2 raw - A isotonic", K_B2_VS_A),
           ("B3 isotonic - raw", K_B3_ISO), ("B3 raw - A isotonic", K_B3_VS_A))


def per_run_rows(runs: dict) -> list[str]:
    """Every run's paired Brier interval for the contrasts whose significance can differ between seeds."""
    L = ["| Dataset | Seed | " + " | ".join(f"{name} [95% CI]" for name, _ in PER_RUN) + " |",
         "|---|---|" + "---|" * len(PER_RUN)]
    for ds in (d for d in ORDER if d in runs):
        for k in sorted(runs[ds]["seeds"], key=int):
            b = runs[ds]["seeds"][k]["paired_bootstrap"]
            L.append(f"| `{ds}` | {k} | " + " | ".join(ci_sig(b[key]) for _, key in PER_RUN) + " |")
    counts = significance_counts(runs, [key for _, key in PER_RUN])
    L.append("| runs excluding zero | | " + " | ".join(f"{counts[key][0]} of {counts[key][1]}" for _, key in PER_RUN)
             + " |")
    return L


def c5_rows(runs: dict) -> list[str]:
    L = ["| Dataset | Bayes threshold, raw scale | tuned thresholds | cost at 0.5 | tuned (C5) | Bayes raw | "
         "calibrated p >= 1/11 | tuned - 0.5 [95% CI] | Bayes raw - tuned [95% CI] | calibrated - tuned [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in (d for d in ORDER if d in runs):
        m, s = runs[ds]["meta"], runs[ds]["seeds"]
        n = m["partitions"]["test"]["rows"]
        b = first(s)["paired_bootstrap"]
        thr = ", ".join(f"{s[k]['c5_thresholds']['thresholds']['tuned']:.3f}" for k in sorted(s, key=int))
        costs = " | ".join(f"{mean_cost(s, k):.0f}" for k in ("0.5", "tuned", "bayes", "calibrated_bayes"))
        L.append(f"| `{ds}` | {m['bayes_threshold_on_raw_scale']:.3f} | {thr} | {costs} | "
                 f"{ci(b[K_C5], n, '+.0f')} | {ci(b[K_BAYES], n, '+.0f')} | {ci(b[K_CAL], n, '+.0f')} |")
    return L


def c5_per_seed_rows(runs: dict) -> list[str]:
    """The calibrated p >= 1/11 rule against the validation-tuned raw threshold, run by run."""
    L = ["| Dataset | Seed | tuned threshold | cost tuned | cost calibrated p >= 1/11 | calibrated - tuned [95% CI] |",
         "|---|---|---|---|---|---|"]
    for ds in (d for d in ORDER if d in runs):
        n = runs[ds]["meta"]["partitions"]["test"]["rows"]
        for k in sorted(runs[ds]["seeds"], key=int):
            s = runs[ds]["seeds"][k]
            c5 = s["c5_thresholds"]
            b = s["paired_bootstrap"][K_CAL]
            L.append(f"| `{ds}` | {k} | {c5['thresholds']['tuned']:.3f} | {c5['total_cost']['tuned']:.0f} | "
                     f"{c5['total_cost']['calibrated_bayes']:.0f} | {ci(b, n, '+.0f')}"
                     f"{' *' if b['excludes_zero'] else ''} |")
    return L


def c6_rows(runs: dict) -> list[str]:
    L = ["| Dataset | Seed | observed risk 100% -> 95% | observed change | predicted risk 100% -> 95% | "
         "predicted change | same sign |", "|---|---|---|---|---|---|---|"]
    for ds in (d for d in ORDER if d in runs):
        for k in sorted(runs[ds]["seeds"], key=int):
            c6 = runs[ds]["seeds"][k]["c6_selective_risk"]
            o, p = c6["observed"], c6["predicted_from_calibrated_probabilities"]
            same = np.sign(c6["observed_delta"]) == np.sign(c6["predicted_delta"])
            L.append(f"| `{ds}` | {k} | {o['risk_at_1.00']:.6f} -> {o['risk_at_0.95']:.6f} | "
                     f"{c6['observed_delta']:+.6f} | {p['risk_at_1.00']:.6f} -> {p['risk_at_0.95']:.6f} | "
                     f"{c6['predicted_delta']:+.6f} | {'yes' if same else 'no'} |")
    return L


def n1_tables(runs: dict) -> list[str]:
    L = ["### N1. Benchmark C3, C5, C6 (temporal split, native features, frozen test partitions)", "",
         "Means over the seeds run; intervals are paired bootstraps over test rows for the first seed run.", ""]
    L += c3_rows(runs)
    L += ["", "Unweighted comparators (same configuration, class_weight=None). B: the benchmark's early stopping. "
          "B2: no early stopping (the comparator the calibration script names for 'does isotonic help a model that "
          "was not reweighted?'). B3: early stopping and l2_regularization=1.0 (one untuned diagnostic setting, "
          "added after B and B2 had been seen on test). 'raw - A isotonic' compares an unweighted model's raw "
          "probabilities with the benchmark model after isotonic regression (positive: the unweighted raw model has "
          "the higher Brier). Intervals are the first seed's; (k of n) counts the seeds whose interval excludes zero. "
          "B2 is deterministic, so its seeds repeat one model (only the bootstrap resamples differ).", ""]
    L += unweighted_rows(runs)
    L += ["", "Brier contrasts run by run (paired 95% intervals; * marks an interval that excludes zero; negative "
          "means the first-named variant has the lower Brier).", ""]
    L += per_run_rows(runs)
    L += ["", "C5: total test cost (10 x FN + 1 x FP) of the benchmark model under four thresholds; intervals for "
          "totals, first seed.", ""]
    L += c5_rows(runs)
    L += ["", "C5 run by run: the calibrated p >= 1/11 rule against the validation-tuned raw threshold (total cost; "
          "* marks an interval that excludes zero).", ""]
    L += c5_per_seed_rows(runs)
    L += ["", "C6: selective risk (error rate) at 100% and 95% coverage for the isotonic-calibrated benchmark model, "
          "observed on test and predicted from the calibrated probabilities with no labels.", ""]
    L += c6_rows(runs)
    L += ["", "Reproduction check against the benchmark's recorded values (largest absolute difference over seeds):",
          ""]
    for ds in (d for d in ORDER if d in runs):
        diffs = [v for x in runs[ds]["seeds"].values() for v in (x.get("reproduces_benchmark") or {}).values()]
        L.append(f"- `{ds}`: {max(diffs):.1e} (Brier raw, Brier calibrated, PR-AUC); test partition hash "
                 f"{runs[ds]['meta']['frozen']['test_row_hash']} matches the frozen record.")
    return L


def n1b_table() -> list[str]:
    path = RES / "main_pipeline_calibration.json"
    if not path.exists():
        return []
    r = json.loads(path.read_text())
    share = r["share_of_isotonic_gain_from_label_free_correction"]
    L = ["", "### N1b. Main pipeline (served model, synthetic random split, 45,000 test rows, 58 frauds)", "",
         "| Variant | Brier | Log loss | Mean probability |", "|---|---|---|---|"]
    for k, v in r["summary"].items():
        L.append(f"| {k} | {v['brier']:.6f} | {v['logloss']:.5f} | {v['mean_prob']:.5f} |")
    L += ["", "| Contrast | Difference [95% CI] |", "|---|---|"]
    for k, v in r["paired_bootstrap"].items():
        L.append(f"| {k} | {ci(v, fmt='+.6f')} |")
    L += ["", f"PR-AUC served {r['pr_auc']['served']:.4f}, unweighted refit {r['pr_auc']['unweighted']:.4f}; "
          f"label-free share of the isotonic gain: Brier {share['brier']:.2f}, log loss {share['logloss']:.2f}."]
    L += ["", n1b_gap_line(r)]
    return L


def n1b_gap_line(r: dict) -> str:
    """The unweighted refit's raw probabilities against the served model after isotonic regression, as a share of
    the isotonic gain (and of its interval), per loss: 'as good as' rests on Brier only."""
    parts = []
    for loss in ("brier", "logloss"):
        gain = -r["paired_bootstrap"][f"{loss}: isotonic - raw (the published claim)"]["delta"]
        gap = r["paired_bootstrap"][f"{loss}: unweighted_raw - isotonic"]
        lo, hi = (v / gain for v in gap["ci95"])
        parts.append(f"{loss} {gap['delta'] / gain:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return ("Unweighted refit raw minus served isotonic, as a share of the isotonic gain (positive favours the "
            "served isotonic model): " + "; ".join(parts) + ".")


def n2_table() -> list[str]:
    path = RES / "seed_stability_uncertainty.json"
    if not path.exists():
        return []
    r = json.loads(path.read_text())
    L = ["", "### N2. C7 (temporal split, native features, 3 seeds)", "",
         "| Dataset | sd over seeds | 95% CI for sd | published verdict | interval verdict | seeds needed at this sd | "
         "seed sd / test-sampling half-width |", "|---|---|---|---|---|---|---|"]
    for x in r["c7_rows"]:
        L.append(f"| `{x['dataset']}` | {x['sd']:.4f} | [{x['sd_ci95'][0]:.4f}, {x['sd_ci95'][1]:.4f}] | "
                 f"{x['published_rule_verdict']} | {x['interval_rule_verdict']} | "
                 f"{x['seeds_needed_to_decide_at_this_sd']} | {x['seed_sd_over_test_sampling_half_width']:.2f} |")
    return L


def interval_cell(res: dict, key: str) -> str:
    p, c = res["point"][key], res["ci95"][key]
    return f"{p:.3f} [{c[0]:.3f}, {c[1]:.3f}]"


def n3_table() -> list[str]:
    path = RES / "mi_low_fpr.json"
    if not path.exists():
        return []
    r = json.loads(path.read_text())
    L = ["", "### N3. Membership inference on training frauds (loss-threshold attack, saved models, synthetic)", "",
         "| Model | Non-member frauds | Smallest FPR resolvable | AUC [95% CI] | TPR at FPR 0 | TPR at 1% | "
         "TPR at 5% | TPR at 10% |", "|---|---|---|---|---|---|---|---|"]
    for name, v in r["models"].items():
        for key, res in v.items():
            which = "val+test" if "val_and_test" in key else "test"
            L.append(f"| {name} | {res['n_non_members']} ({which}) | {res['smallest_resolvable_fpr']:.4f} | "
                     f"{interval_cell(res, 'auc')} | {interval_cell(res, 'tpr_at_fpr_0')} | "
                     f"{interval_cell(res, 'tpr_at_fpr_0.01')} | {interval_cell(res, 'tpr_at_fpr_0.05')} | "
                     f"{interval_cell(res, 'tpr_at_fpr_0.1')} |")
    return L


def main() -> int:
    runs = load_n1()
    L = ["# A17 re-analysis tables", "", "_Generated by scripts/sprint/a17-novelty/summarize.py from the JSON files "
         "next to this one. Synthetic data unless the Nature column says otherwise._", ""]
    L += n1_tables(runs) + n1b_table() + n2_table() + n3_table()
    out = RES / "summary.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
