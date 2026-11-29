"""Hand-written mutation testing of the test suite (sprint a12-testing).

Each mutant is one realistic bug written as exact text replacements in one source file. For every mutant the harness
checks that each replaced text occurs exactly once, applies the mutant, runs pytest with a JUnit report, and restores
the file with `git checkout -- <file>` in a `finally` block (then verifies `git diff --quiet`). A mutant is *killed*
by every test whose outcome went from passed / xfailed / skipped (unmutated run) to failed / error.

Run it in a scratch copy of the worktree, never in the worktree you are editing, so a crash can never leave a mutant
in code you might commit, and write the results back into the worktree (a scratch directory does not survive a
restart; the first version of this audit lost its results and its new test file that way):

    rsync -a --exclude .git --exclude __pycache__ <worktree>/ <scratch>/mut/    # includes data/ and models/
    cd <scratch>/mut
    $PY scripts/sprint/a12-testing/mutate.py --commit <sha> --out <worktree>/experiments/results/a12-testing/x.json

Outside a git checkout the mutated file is restored from the text read before the edit (and compared with it); inside
one, `git checkout -- <file>` and `git diff --quiet` are used as well.

`--only M01 M07` restricts the mutants; `--no-baseline` reuses the unmutated outcomes stored in an earlier output;
`--random 8 --seed 0` runs held-out mechanical mutants R01-R08 (random_mutants.py) instead of M01-M24;
`--targeted` runs each mutant against the new tests written for it; `--confirm-from old.json --tests <files>` runs
each mutant an earlier result file shows as killed against the tests that killed it there, and each earlier survivor
against the given files (used to carry results from an earlier commit forward without running the whole suite).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

_GIT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
IN_GIT = _GIT.returncode == 0
ROOT = Path(_GIT.stdout.strip()) if IN_GIT else Path.cwd()

# id, file, [(old, new), ...], what the bug is, category
MUTANTS = [
    ("M01", "src/fraud_detection/evaluate.py",
     [('thr, cost = tune_threshold(y_val, b["model"].predict_proba(Xv)[:, 1])',
       'thr, cost = tune_threshold(y_te, b["model"].predict_proba(Xt)[:, 1])')],
     "decision threshold tuned on the test labels instead of validation", "leakage"),
    ("M02", "src/fraud_detection/sequence.py",
     [("np.maximum(step - window, 0)", "np.maximum(step - window + 1, 0)")],
     "off-by-one in the 24-step history window (a row exactly 24 steps earlier no longer counts)", "numerical"),
    ("M03", "src/fraud_detection/sequence.py",
     [('before_now = np.searchsorted(skey, key, side="left")',
       'before_now = np.searchsorted(skey, key, side="right")')],
     "history counts rows at the same step, including the row itself", "leakage"),
    ("M04", "src/fraud_detection/sequence.py",
     [('out[f"{prefix}_prior_txns"] = before_now - group_start',
       'out[f"{prefix}_prior_txns"] = np.searchsorted(skey, (codes + 1) * width, side="left") - group_start - 1')],
     "prior-transaction count is the account's lifetime count minus one (future rows leak into history)", "leakage"),
    ("M05", "src/fraud_detection/predict.py",
     [('out["decision"] = decide(out["calibrated_probability"].to_numpy()',
       'out["decision"] = decide(out["fraud_probability"].to_numpy()')],
     "deployed decision drops calibration: the cost threshold and band are applied to the raw score", "integration"),
    ("M06", "src/fraud_detection/calibration.py",
     [('return np.where((p_cal >= lo) & (p_cal < hi), "review"',
       'return np.where((p_cal < lo) | (p_cal >= hi), "review"')],
     "review band inverted: everything outside the band goes to review", "integration"),
    ("M07", "src/fraud_detection/conformal.py",
     [("k = int(np.ceil((n + 1) * (1 - alpha)))", "k = int(np.ceil(n * (1 - alpha)))")],
     "conformal quantile without the finite-sample (n + 1) correction", "statistical"),
    ("M08", "src/fraud_detection/uncertainty.py",
     [("ens_thr, _ = tune_threshold(y_val.to_numpy(), predict(members, X_val)[0])",
       'ens_thr = bundle.get("threshold", 0.5)')],
     "ensemble abstention curve reuses the single model's threshold (AUD-30 regression)", "statistical"),
    ("M09", "src/fraud_detection/drift.py",
     [("edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))",
       "edges = np.unique(np.quantile(actual, np.linspace(0, 1, bins + 1)))")],
     "PSI bins taken from the new sample instead of the reference", "statistical"),
    ("M10", "src/fraud_detection/narrate.py",
     [("math.isclose(n, a, rel_tol=1e-3, abs_tol=0.011)", "math.isclose(n, a, rel_tol=0.1, abs_tol=0.011)")],
     "faithfulness gate number tolerance widened from 0.1% to 10%", "security"),
    ("M11", "src/fraud_detection/api.py",
     [('expected = os.environ.get("FRAUD_API_KEY")', 'expected = os.environ.get("FRAUD_API_TOKEN")')],
     "API key check reads a renamed environment variable, so the key is never enforced", "security"),
    ("M12", "src/fraud_detection/calibration.py",
     [("calibrator = fit_calibrator(p_val, y_val)", "calibrator = fit_calibrator(p_raw, y_te)")],
     "isotonic calibrator fitted on the test labels", "leakage"),
    ("M13", "src/fraud_detection/features.py",
     [('out["errorBalanceDest"] = out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]',
       'out["errorBalanceDest"] = out["newbalanceDest"] + out["amount"] - out["oldbalanceDest"]')],
     "destination balance-error feature computed with the balances swapped", "numerical"),
    ("M14", "src/fraud_detection/data.py",
     [("stratify=df[config.TARGET]", "stratify=None"), ("stratify=rest[config.TARGET]", "stratify=None")],
     "train/val/test split no longer stratified on the label", "data"),
    ("M15", "src/fraud_detection/monitor.py",
     [('se = sqrt(ref["alert_rate"] * (1 - ref["alert_rate"]) / max(n, 1)) or 1e-9',
       'se = sqrt(ref["alert_rate"] * (1 - ref["alert_rate"]) / max(ref["n"], 1)) or 1e-9')],
     "monitor alert-rate z-test uses the reference size instead of the batch size", "statistical"),
    ("M16", "src/fraud_detection/drift.py",
     [("df[(df.step > q70) & (df.step <= q85)], df[df.step > q85]",
       "df[(df.step > q70) & (df.step <= q85)], df[df.step > q70]")],
     "temporal test window overlaps the validation window", "leakage"),
    ("M17", "src/fraud_detection/narrate.py",
     [('"oldbalanceDest", "newbalanceDest"]', '"oldbalanceDest", "newbalanceDest", "nameOrig"]')],
     "case-note facts carry the account identifier, so text in it reaches the LLM prompt", "security"),
    ("M18", "src/fraud_detection/predict.py",
     [('out.loc[out["is_ood"], "decision"] = "review"', 'pass  # mutant: the OOD override is gone')],
     "out-of-distribution rows are no longer forced to review", "integration"),
    ("M19", "src/fraud_detection/calibration.py",
     [("within = table[table.review_rate <= review_budget]", "within = table[table.review_rate >= review_budget]")],
     "review-band choice keeps bands at or over the review budget instead of within it", "integration"),
    ("M20", "src/fraud_detection/evaluate.py",
     [("precision, recall = precision[:-1], recall[:-1]", "precision, recall = precision[1:], recall[1:]")],
     "cost-tuned threshold paired with the precision/recall of the next threshold (off-by-one alignment)",
     "numerical"),
    ("M21", "src/fraud_detection/confidence.py",
     [("m.set_params(random_state=s)", "pass  # mutant: every retrain uses the bundle's seed")],
     "seed-variance study retrains with the same seed every time (reports zero seed variance)", "reproducibility"),
    ("M22", "src/fraud_detection/train.py",
     [("n_iter_no_change=50,\n            random_state=seed,",
       "n_iter_no_change=50,\n            random_state=config.SEED,")],
     "build_models ignores its seed argument for the served model class", "reproducibility"),
    ("M23", "src/fraud_detection/calibration.py",
     [("y_max=1.0).fit(p_val, y_val)", "y_max=1.0).fit(p_val, p_val)")],
     "the isotonic calibrator is the identity (AUD-40's 'identity calibrator', re-tested)", "statistical"),
    # added after replay_reference.py showed the suite's replay test passes with every pre-shift day alerting,
    # to see whether anything else in the suite asks the monitor to stay quiet (one test does)
    ("M24", "src/fraud_detection/monitor.py",
     [("reasons, level = [], 0", "reasons, level = [], 2")],
     "the label-free monitor always says 'alert'", "statistical"),
]


NEW_TESTS = "tests/test_sprint_testing.py"
TARGETS = {  # mutant -> the new tests written against it (docs/test_suite_audit.md, section 5.2)
    "M01": ["test_decision_rules_do_not_depend_on_test_labels"],
    "M02": ["test_history_matches_a_brute_force_reference", "test_history_window_boundary_is_pinned"],
    "M03": ["test_history_matches_a_brute_force_reference"],
    "M04": ["test_history_matches_a_brute_force_reference"],
    "M05": ["test_deployed_decision_is_the_calibrated_three_way_rule"],
    "M06": ["test_deployed_decision_is_the_calibrated_three_way_rule"],
    "M07": ["test_conformal_coverage_matches_finite_sample_theory"],
    "M08": ["test_ensemble_abstention_uses_the_ensembles_own_threshold"],
    "M09": ["test_psi_by_hand_uses_the_reference_deciles"],
    "M10": ["test_faithfulness_gate_number_tolerance"],
    "M12": ["test_decision_rules_do_not_depend_on_test_labels"],
    "M13": ["test_balance_error_and_delta_features_by_hand"],
    "M14": ["test_stratified_split_puts_the_expected_fraud_count_in_each_part"],
    "M15": ["test_monitor_alert_rate_z_uses_the_batch_size"],
    "M16": ["test_temporal_split_windows_are_disjoint_and_in_time_order"],
    "M18": ["test_out_of_distribution_rows_are_always_reviewed"],
    "M19": ["test_chosen_review_band_respects_the_budget"],
    "M20": ["test_cost_tuned_threshold_is_the_brute_force_optimum"],
    "M21": ["test_seed_variance_study_retrains_with_each_seed"],
    "M22": ["test_same_seed_gives_identical_predictions_and_the_seed_matters"],
    "M23": ["test_isotonic_calibration_repairs_class_weight_inflation"],
    "M24": ["test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved"],
}


def outcomes(xml_path: Path) -> dict[str, str]:
    """nodeid-like key -> passed | failed | error | xfailed | skipped (worst outcome wins)."""
    rank = {"passed": 0, "skipped": 1, "xfailed": 1, "failed": 2, "error": 3}
    res: dict[str, str] = {}
    for tc in ET.parse(xml_path).iter("testcase"):
        key = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        kind = "passed"
        for child in tc:
            if child.tag == "failure":
                kind = "failed"
            elif child.tag == "error":
                kind = "error"
            elif child.tag == "skipped":
                kind = "xfailed" if child.get("type") == "pytest.xfail" else "skipped"
        if key not in res or rank[kind] > rank[res[key]]:
            res[key] = kind
    return res


def clean_bytecode():
    for d in list((ROOT / "src").rglob("__pycache__")) + list((ROOT / "tests").rglob("__pycache__")):
        shutil.rmtree(d, ignore_errors=True)


def run_tests(tests: list[str], xml: Path, timeout: int) -> dict:
    clean_bytecode()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--continue-on-collection-errors",
           f"--junitxml={xml}", *tests]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    return {"returncode": rc, "seconds": round(time.time() - t0, 1), "tail": tail,
            "outcomes": outcomes(xml) if xml.exists() else {}}


def apply(file: str, edits: list[tuple[str, str]]) -> str:
    """Apply the edits; returns the original text, which `restore` writes back."""
    path = ROOT / file
    original = text = path.read_text()
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise RuntimeError(f"{file}: expected exactly one occurrence of {old!r}, found {n}")
        text = text.replace(old, new)
    path.write_text(text)
    return original


def restore(file: str, original: str | None):
    if original is not None:
        (ROOT / file).write_text(original)
        if (ROOT / file).read_text() != original:
            raise RuntimeError(f"{file} differs from its original text after restore")
    if IN_GIT:
        subprocess.run(["git", "checkout", "--", file], cwd=ROOT, check=True)
        if subprocess.run(["git", "diff", "--quiet", "--", file], cwd=ROOT).returncode != 0:
            raise RuntimeError(f"{file} is still modified after restore")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tests", nargs="*", default=[], help="test paths (default: the whole suite)")
    p.add_argument("--only", nargs="*", default=None, help="mutant ids to run")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=int, default=1500)
    p.add_argument("--no-baseline", action="store_true", help="reuse the baseline stored in --out")
    p.add_argument("--random", type=int, default=0, help="run N held-out mechanical mutants instead (R01...)")
    p.add_argument("--seed", type=int, default=0, help="seed for --random")
    p.add_argument("--targeted", action="store_true",
                   help="run each mutant only against the new tests written for it (TARGETS)")
    p.add_argument("--commit", default=None, help="commit the scratch copy was taken from (outside a git checkout)")
    p.add_argument("--confirm-from", default=None,
                   help="earlier result file: re-run its killers per mutant; its survivors run against --tests")
    a = p.parse_args()
    mutants = MUTANTS
    if a.random:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from random_mutants import sample

        mutants = sample(a.random, a.seed)
    if IN_GIT and subprocess.run(["git", "diff", "--quiet", "--", "src"], cwd=ROOT).returncode != 0:
        raise SystemExit("src/ has uncommitted changes; run the harness on a clean checkout")
    if not IN_GIT and not a.commit:
        raise SystemExit("outside a git checkout: pass --commit <sha of the worktree the copy was taken from>")
    out_path = Path(a.out)
    xml_dir = out_path.parent / (out_path.stem + "_xml")
    xml_dir.mkdir(parents=True, exist_ok=True)
    commit = a.commit or subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip()
    result = json.loads(out_path.read_text()) if a.no_baseline else {"commit": commit, "tests": a.tests or ["(all)"],
                                                                       "mutants": {}}
    earlier = json.loads(Path(a.confirm_from).read_text())["mutants"] if a.confirm_from else {}

    def node_id(key: str) -> str:  # "tests.test_x::test_y[p]" (JUnit) -> "tests/test_x.py::test_y[p]" (pytest)
        module, name = key.split("::", 1)
        return module.replace(".", "/") + ".py::" + name

    def tests_for(mid: str) -> list[str]:
        if a.targeted:
            return [f"{NEW_TESTS}::{name}" for name in TARGETS.get(mid, ())]
        if a.confirm_from:  # an earlier kill is confirmed by its killers; an earlier survivor meets --tests
            return [node_id(t) for t in earlier.get(mid, {}).get("killed_by", [])] or a.tests
        return a.tests

    if not a.no_baseline:
        print("baseline run ...", flush=True)
        chosen = [m[0] for m in mutants if not a.only or m[0] in a.only]
        base_tests = (sorted({t for m in chosen for t in tests_for(m)}) if a.targeted or a.confirm_from
                      else a.tests)
        result["tests"] = base_tests or ["(all)"]
        result["baseline"] = run_tests(base_tests, xml_dir / "baseline.xml", a.timeout)
        out_path.write_text(json.dumps(result, indent=1))
        if not result["baseline"]["outcomes"]:  # nothing collected: every mutant would look like a survivor
            raise SystemExit("the unmutated run produced no test outcomes:\n" + result["baseline"]["tail"])
    base = result["baseline"]["outcomes"]
    red = {"failed", "error"}
    for mid, file, edits, what, category in mutants:
        if (a.only and mid not in a.only) or (a.targeted and not tests_for(mid)):
            continue
        print(f"{mid} {what} ...", flush=True)
        original = None
        try:
            original = apply(file, edits)
            run = run_tests(tests_for(mid), xml_dir / f"{mid}.xml", a.timeout)
        finally:
            restore(file, original)
        got = run.pop("outcomes")
        killed = sorted(k for k, v in got.items() if v in red and base.get(k) not in red)
        weakened = sorted(k for k, v in got.items() if v == "skipped" and base.get(k) == "passed")
        # a run cut off by the timeout has no JUnit file: record it as inconclusive, never as a survivor
        result["mutants"][mid] = {"file": file, "what": what, "category": category, "edits": edits,
                                  "tests": tests_for(mid) or ["(all)"], "killed_by": killed, "weakened": weakened,
                                  "inconclusive": run["returncode"] == "timeout" or not got, **run}
        print(f"   killed by {len(killed)} test(s) in {run['seconds']}s"
              + (" (INCONCLUSIVE: no test outcomes)" if result["mutants"][mid]["inconclusive"] else ""), flush=True)
        out_path.write_text(json.dumps(result, indent=1))
    clean_bytecode()


if __name__ == "__main__":
    main()
