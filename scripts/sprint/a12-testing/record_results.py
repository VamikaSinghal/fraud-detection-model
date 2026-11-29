"""Write the a12-testing headline results to the experiment registry (run after the code that produced them is
committed, so the recorded commit describes it).

    $PY scripts/sprint/a12-testing/record_results.py
"""

import json
from pathlib import Path

from fraud_detection import synth, tracking

RES = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a12-testing"
STUDY = "a12-testing"
SPRINT_ADDED = ("test_sprint_", "test_tracking", "test_research_dashboard")  # test files added after 4e2fb2f


def _load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def _score(r: dict) -> dict:
    ids = sorted(m for m, v in r["mutants"].items() if not v.get("inconclusive"))
    killed = [m for m in ids if r["mutants"][m]["killed_by"]]
    return {"commit": r["commit"], "n": len(ids), "killed": killed, "survived": [m for m in ids if m not in killed],
            "inconclusive": sorted(set(r["mutants"]) - set(ids)),
            "seconds": sum(r["mutants"][m]["seconds"] for m in r["mutants"])}


def main():
    workspace = dict(
        study=STUDY, dataset="synthetic_paysim (tests' workspace: synth.generate(6000, 0.02, seed=1))",
        split="random 70/15/15", model="logistic_regression + hist_gradient_boosting (tests/conftest.py)",
        dataset_fingerprint=tracking.frame_fingerprint(synth.generate(rows=6000, fraud_rate=0.02, seed=1)))

    before_raw, after_raw = _load("mutation_before.json"), _load("mutation_after.json")
    before, after = _score(before_raw), _score(after_raw)
    pre_sprint = [m for m in before["killed"]
                  if any(not t.split("::")[0].split(".")[-1].startswith(SPRINT_ADDED)
                         for t in before_raw["mutants"][m]["killed_by"])]
    union = sorted(set(before["killed"]) | set(after["killed"]))
    tracking.record(
        "mutation_score_existing_suite", **workspace, seeds=[1],
        config={"mutants": before["n"], "suite_commit": before["commit"], "test_files": len(before_raw["tests"]),
                "harness": "scripts/sprint/a12-testing/mutate.py (scratch copy of the worktree)"},
        metrics={"mutants": before["n"], "killed": len(before["killed"]), "survived": len(before["survived"]),
                 "mutation_score": len(before["killed"]) / before["n"],
                 "killed_by_pre_sprint_test_files": len(pre_sprint),
                 "tests_in_unmutated_run": len(before_raw["baseline"]["outcomes"])},
        runtime_s=before["seconds"], notes="survivors: " + ", ".join(before["survived"]),
        artifacts=[RES / "mutation_before.json"])
    tracking.record(
        "mutation_score_with_new_tests", **workspace, seeds=[1],
        config={"mutants": before["n"], "mutants_with_a_targeted_test": after["n"], "suite_commit": after["commit"],
                "new_tests": "tests/test_sprint_testing.py"},
        metrics={"mutants": before["n"], "survivors_of_existing_suite": len(before["survived"]),
                 "killed_by_targeted_new_tests": len(after["killed"]),
                 "survivors_killed_by_new_tests": len(set(after["killed"]) & set(before["survived"])),
                 "killed_by_either": len(union), "mutation_score": len(union) / before["n"],
                 "survive_everything": before["n"] - len(union)},
        runtime_s=after["seconds"], notes="killed by the new tests: " + ", ".join(after["killed"]),
        artifacts=[RES / "mutation_after.json"])

    rnd = _load("mutation_random.json")
    ok = {m: r for m, r in rnd["mutants"].items() if not r.get("inconclusive")}
    k_old = [m for m, r in ok.items() if any("test_sprint_testing" not in t for t in r["killed_by"])]
    k_new = [m for m, r in ok.items() if any("test_sprint_testing" in t for t in r["killed_by"])]
    tracking.record(
        "held_out_mechanical_mutants", **workspace, seeds=[0],
        config={"mutants": len(ok), "sampler": "scripts/sprint/a12-testing/random_mutants.py, seed 0",
                "suite_commit": rnd["commit"]},
        metrics={"mutants": len(ok), "killed_by_existing_tests": len(k_old), "killed_by_new_tests": len(k_new),
                 "killed_only_by_new_tests": len(set(k_new) - set(k_old)),
                 "killed_by_either": len(set(k_old) | set(k_new))},
        runtime_s=sum(r["seconds"] for r in rnd["mutants"].values()),
        notes="; ".join(f"{m}: {r['what']}" for m, r in rnd["mutants"].items()),
        artifacts=[RES / "mutation_random.json"])

    iso = _load("isolation.json")
    runs = iso["runs"]
    differing = sorted({d["test"] for name, r in runs.items() if name != "reference" for d in r["differences"]})
    ref = runs["reference"]
    dur = sorted(ref["durations"].values(), reverse=True)
    tracking.record(
        "order_dependence_and_runtime", **workspace, seeds=[1],
        config={"runs": sorted(runs), "suite_commit": iso["commit"],
                "harness": "scripts/sprint/a12-testing/isolation.py"},
        metrics={"tests": len(ref["outcomes"]), "runs": len(runs),
                 "tests_with_order_or_isolation_differences": len(differing),
                 "files_written_into_repo": len(ref["writes_into_repo"]["changed"])
                 + len(ref["writes_into_repo"]["new"]),
                 "suite_seconds": ref["seconds"], "share_of_time_in_top10": sum(dur[:10]) / max(sum(dur), 1e-9)},
        runtime_s=sum(r["seconds"] for r in runs.values()), notes="differing tests: " + ", ".join(differing),
        artifacts=[RES / "isolation.json"])

    li = _load("label_invariance.json")
    tracking.record(
        "decision_rules_under_garbled_test_labels", **workspace, seeds=[0],
        config={"steps": [s[0] for s in li["steps"]], "garbling": li["garbling"],
                "harness": "scripts/sprint/a12-testing/label_invariance.py"},
        metrics={"bundles_compared": len(li["bundles"]),
                 "bundle_components_compared": sum(len(c) for c in li["bundles"].values()),
                 "bundle_components_that_differ": len(li["bundle_components_that_differ"]),
                 "json_files_compared": len(li["json"]),
                 "json_files_with_a_difference": sum(1 for j in li["json"].values() if j["different"])},
        runtime_s=sum(sum(v.values()) for v in li["seconds"].values()),
        notes="bundle components that differ: " + (", ".join(li["bundle_components_that_differ"]) or "none"),
        artifacts=[RES / "label_invariance.json"])

    rr = _load("replay_reference.json")
    own, real = rr["own_validation_reference"], rr["real_reference_file"]
    tracking.record(
        "replay_test_with_a_real_reference", **{**workspace, "model": "the tests' workspace model"}, seeds=[1],
        config={"scenario": "population", "label_lag": 2, "real_reference_sha256": rr["real_reference"]["sha256"]},
        metrics={"pre_shift_days": own["pre_shift_days"],
                 "pre_shift_alert_days_own_reference": own["pre_shift_alert_days"],
                 "pre_shift_alert_days_real_reference": real["pre_shift_alert_days"],
                 "pre_shift_warn_days_own_reference": own["pre_shift_warn_days"],
                 "pre_shift_warn_days_real_reference": real["pre_shift_warn_days"]},
        notes="the suite's replay test reads monitor.REFERENCE_PATH (repository models/) when it exists",
        artifacts=[RES / "replay_reference.json"])

    ps = _load("pin_stability.json")
    tracking.record(
        "data_dependent_pins_flip", study=STUDY,
        dataset="synthetic_paysim (tests' workspace rebuilt per generator seed: 6,000 rows, 2% fraud)",
        dataset_fingerprint="synth.generate(6000, 0.02, seed=s), s in "
                            + str([r["generator_seed"] for r in ps["rows"]]),
        split="random 70/15/15", seeds=[r["generator_seed"] for r in ps["rows"]],
        model="logistic_regression + hist_gradient_boosting (conftest recipe)",
        config={"pins": ["test_aud08_test_frauds_go_to_destinations_unseen_in_training",
                         "test_aud09_reported_recall_is_the_deployed_auto_block_recall"]},
        metrics={"workspaces": len(ps["rows"]), "aud09_flip_rate": ps["aud09_flip_rate"],
                 "aud08_flip_rate": ps["aud08_flip_rate"]},
        notes="a flip means the pin's assertion passes, which strict mode reports as the issue being fixed",
        artifacts=[RES / "pin_stability.json"])


if __name__ == "__main__":
    main()
