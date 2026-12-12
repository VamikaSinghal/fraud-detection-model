"""Exact-equality checks and paired timings for the rewritten `predict.score` and the prototypes in fast_paths.py.

    $PY scripts/sprint/a14-performance/compare_fast_paths.py            # everything (about 3 minutes)
    $PY scripts/sprint/a14-performance/compare_fast_paths.py --quick    # smaller samples, for a smoke run

Equality means equal, not close: `pandas.testing.assert_frame_equal(check_exact=True)` for frames,
`np.array_equal` for arrays and `==` for the API's response dicts and log lines. Scope of each check:

  predict.score (owned file)      new vs the shipped version (legacy.py): whole test split as one batch, 45 batches
                                  of 1,000, 1,000 single rows plus every test fraud, a threshold override
  sequence.add_history            raw synthetic file (300,000 rows), both account columns
  features.engineer / matrix      raw file (history computed) and the train / val / test splits (history present);
                                  per-row and per-batch frames as the API builds them
  ood.flag                        train + val + test matrices (300,000 rows) and 2,000 single rows
  api._score                      every test row: 45 batches of 1,000 and 1,000 single rows plus every test fraud;
                                  reasons on 150 single rows and two batches of 200
  api._log                        the lines written for a 1,000-row batch and for single rows

The API timings include building the `Scored` response models on both sides. Timings alternate the variants call by
call (so load drift on this shared machine hits all of them alike) and report the median, the 95th percentile and
the ratio of medians. Results: experiments/results/a14-performance/fast_paths.json.
Synthetic PaySim-shaped data.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["FRAUD_LOG_REQUESTS"] = "0"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pandas.testing import assert_frame_equal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_paths as fp  # noqa: E402
from legacy import legacy_score  # noqa: E402

from fraud_detection import api, config, ood, predict  # noqa: E402
from fraud_detection.data import load_raw  # noqa: E402
from fraud_detection.explain import explain_rows  # noqa: E402
from fraud_detection.features import engineer, matrix  # noqa: E402
from fraud_detection.sequence import add_history  # noqa: E402

OUT = config.ROOT / "experiments" / "results" / "a14-performance" / "fast_paths.json"
RAW_COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest"]


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        assert_frame_equal(a, b, check_exact=True, check_dtype=True, check_column_type=True, check_index_type=True)
    except AssertionError as e:
        print("   NOT EQUAL:", str(e)[:300])
        return False
    return True


def paired(variants: dict, reps: int, warm: int = 3) -> dict:
    """Alternate the variants `reps` times; ms median / p95 per variant and the ratio to the first."""
    for f in variants.values():
        for _ in range(warm):
            f()
    lat = {k: [] for k in variants}
    for _ in range(reps):
        for k, f in variants.items():
            t0 = time.perf_counter()
            f()
            lat[k].append((time.perf_counter() - t0) * 1000)
    first = next(iter(variants))
    base = float(np.median(lat[first]))
    return {k: {"median_ms": round(float(np.median(v)), 4), "p95_ms": round(float(np.percentile(v, 95)), 4),
                "n": len(v), "speedup_vs_" + first: round(base / float(np.median(v)), 2)} for k, v in lat.items()}


def txns_from(df: pd.DataFrame) -> list:
    rows = df[RAW_COLS].to_dict(orient="records")
    return [api.Transaction(**{**r, "step": int(r["step"]), "type": str(r["type"])}) for r in rows]


def shipped_score(txns, explain):
    return [s.model_dump() for s in api._score(txns, explain)]


def as_models(scored: list[dict]) -> list:
    """The response models `api._score` returns. The timings build them for the prototypes too, so both sides do the
    same work up to the point FastAPI takes over (equality is checked on the dicts)."""
    return [api.Scored(**d) for d in scored]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--sections", nargs="+", default=["predict", "features", "ood", "api", "log"],
                   help="subset to (re)run; results are merged into the existing JSON")
    a = p.parse_args()
    n_single = 150 if a.quick else 1000
    reps = 15 if a.quick else 60
    res = {"data": config.data_source(), "equality": {}, "timing": {}, "quick": a.quick}
    if OUT.exists() and len(a.sections) < 5:
        res = json.loads(OUT.read_text())
    eq, tm = res["equality"], res["timing"]

    bundle = api.get_bundle()
    ens = api.get_ensemble()
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    test_raw = test[RAW_COLS].copy()
    test_raw["type"] = test_raw["type"].astype(str)
    fraud_idx = test.index[test[config.TARGET] == 1].tolist()
    rng = np.random.default_rng(config.SEED)
    single_idx = sorted(set(rng.choice(len(test), size=n_single, replace=False).tolist()) | set(fraud_idx))
    batches = [test_raw.iloc[i:i + 1000].reset_index(drop=True) for i in range(0, len(test_raw), 1000)]
    if a.quick:
        batches = batches[:5]

    one, thousand = test_raw.iloc[[7]].reset_index(drop=True), batches[0]
    compiled = fp.CompiledOOD(bundle)

    # ------------------------------------------------------------------ predict.score, new vs shipped
    if "predict" in a.sections:
        print("predict.score ...")
        eq["predict_score_whole_test_split"] = frames_equal(legacy_score(test, bundle), predict.score(test, bundle))
        eq["predict_score_test_raw_columns"] = frames_equal(legacy_score(test_raw, bundle),
                                                            predict.score(test_raw, bundle))
        eq["predict_score_batches_of_1000"] = all(frames_equal(legacy_score(b, bundle), predict.score(b, bundle))
                                                  for b in batches)
        eq["predict_score_single_rows"] = all(frames_equal(legacy_score(test_raw.iloc[[i]], bundle),
                                                           predict.score(test_raw.iloc[[i]], bundle))
                                              for i in single_idx)
        eq["predict_score_single_rows_n"] = len(single_idx)
        eq["predict_score_threshold_override"] = frames_equal(legacy_score(test, bundle, 0.2),
                                                              predict.score(test, bundle, 0.2))
        bare = {k: v for k, v in bundle.items() if k in ("name", "model", "columns", "threshold")}
        eq["predict_score_bundle_without_attachments"] = frames_equal(legacy_score(test, bare),
                                                                      predict.score(test, bare))
        s_new, X_new = predict.score_with_matrix(test, bundle)
        eq["score_with_matrix_returns_the_matrix"] = frames_equal(X_new, matrix(bundle, test))
        tm["predict_score_1_row"] = paired({"shipped": lambda: legacy_score(one, bundle),
                                            "new": lambda: predict.score(one, bundle)}, reps * 2)
        tm["predict_score_1000_rows"] = paired({"shipped": lambda: legacy_score(thousand, bundle),
                                                "new": lambda: predict.score(thousand, bundle)}, reps)
        tm["predict_score_45000_rows"] = paired({"shipped": lambda: legacy_score(test, bundle),
                                                 "new": lambda: predict.score(test, bundle)}, 5, warm=1)

    # ------------------------------------------------------------------ sequence / features
    if "features" in a.sections:
        print("history and features ...")
        raw = load_raw(config.RAW_DIR / "synthetic.csv").drop(columns=config.LEAKAGE_COLS)
        for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
            eq[f"add_history_{prefix}_raw_300k"] = frames_equal(add_history(raw, col, prefix),
                                                                fp.add_history_fast(raw, col, prefix))
            tm[f"add_history_{prefix}_300k"] = paired(
                {"shipped": lambda c=col, q=prefix: add_history(raw, c, q),
                 "prototype": lambda c=col, q=prefix: fp.add_history_fast(raw, c, q)}, 5, warm=1)
        eq["engineer_raw_300k"] = frames_equal(engineer(raw), fp.engineer_fast(raw))
        tm["engineer_raw_300k"] = paired({"shipped": lambda: engineer(raw), "prototype": lambda: fp.engineer_fast(raw)},
                                         5, warm=1)
        eq["matrix_raw_300k"] = frames_equal(matrix(bundle, raw), fp.matrix_fast(bundle, raw))
        tm["matrix_raw_300k"] = paired({"shipped": lambda: matrix(bundle, raw),
                                        "prototype": lambda: fp.matrix_fast(bundle, raw)}, 5, warm=1)
        raw = None  # free the 300,000-row frame
        for name in ("train", "val", "test"):
            df = test if name == "test" else pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")
            eq[f"engineer_{name}_split"] = frames_equal(engineer(df), fp.engineer_fast(df))
            eq[f"matrix_{name}_split"] = frames_equal(matrix(bundle, df), fp.matrix_fast(bundle, df))
        eq["matrix_api_batches_of_1000"] = all(frames_equal(matrix(bundle, b), fp.matrix_fast(bundle, b))
                                               for b in batches)
        eq["matrix_api_single_rows"] = all(frames_equal(matrix(bundle, test_raw.iloc[[i]]),
                                                        fp.matrix_fast(bundle, test_raw.iloc[[i]])) for i in single_idx)
        for label, frame, r in (("1_row", one, reps * 2), ("1000_rows", thousand, reps), ("45000_rows", test, 5)):
            tm[f"engineer_{label}"] = paired({"shipped": lambda f=frame: engineer(f),
                                              "prototype": lambda f=frame: fp.engineer_fast(f)}, r, warm=1)
            tm[f"matrix_{label}"] = paired({"shipped": lambda f=frame: matrix(bundle, f),
                                            "prototype": lambda f=frame: fp.matrix_fast(bundle, f)}, r, warm=1)

    # ------------------------------------------------------------------ ood.flag
    if "ood" in a.sections:
        print("OOD detector ...")
        mats = {name: matrix(bundle, test if name == "test" else
                             pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet"))
                for name in ("train", "val", "test")}
        for name, X in mats.items():
            s0, f0 = ood.flag(bundle, X)
            s1, f1 = compiled.flag(X.to_numpy())
            eq[f"ood_flag_{name}_matrix"] = bool(np.array_equal(s0, s1) and np.array_equal(f0, f1))
            eq[f"ood_flag_{name}_rows"] = int(len(X))
        X_test = mats["test"]
        rows = single_idx[:2000]
        eq["ood_flag_single_rows"] = all(
            np.array_equal(ood.flag(bundle, X_test.iloc[[i]])[0], compiled.flag(X_test.iloc[[i]].to_numpy())[0])
            and np.array_equal(ood.flag(bundle, X_test.iloc[[i]])[1], compiled.flag(X_test.iloc[[i]].to_numpy())[1])
            for i in rows)
        X1, X1000 = X_test.iloc[[7]], X_test.iloc[:1000]
        v1, v1000, v_all = X1.to_numpy(), X1000.to_numpy(), X_test.to_numpy()
        tm["ood_flag_1_row"] = paired({"shipped": lambda: ood.flag(bundle, X1), "prototype": lambda: compiled.flag(v1)},
                                      reps * 2)
        tm["ood_flag_1000_rows"] = paired({"shipped": lambda: ood.flag(bundle, X1000),
                                           "prototype": lambda: compiled.flag(v1000)}, reps)
        tm["ood_flag_45000_rows"] = paired({"shipped": lambda: ood.flag(bundle, X_test),
                                            "prototype": lambda: compiled.flag(v_all)}, 5, warm=1)
        mats = None

    # ------------------------------------------------------------------ api._score
    if "api" in a.sections:
        print("api._score ...")
        explainer = fp.CachedExplainer()
        variants = {
            "minimal_patch": lambda t, e: fp.score_request(t, e, bundle, ens)[0],
            "plus_fast_features": lambda t, e: fp.score_request(t, e, bundle, ens, fast_features=True)[0],
            "plus_compiled_ood": lambda t, e: fp.score_request(t, e, bundle, ens, compiled=compiled)[0],
            "all_three": lambda t, e: fp.score_request(t, e, bundle, ens, compiled=compiled, explainer=explainer,
                                                       fast_features=True)[0],
        }
        batch_txns = [txns_from(b) for b in batches]
        single_txns = [txns_from(test_raw.iloc[[i]]) for i in single_idx]
        ok = {k: True for k in variants}
        for group in (batch_txns, single_txns):
            for t in group:
                want = shipped_score(t, False)
                for k, f in variants.items():
                    if f(t, False) != want:
                        ok[k] = False
        for k, v in ok.items():
            eq[f"api_score_{k}"] = v
        eq["api_score_rows_in_batches"] = int(sum(len(t) for t in batch_txns))
        eq["api_score_single_rows"] = len(single_txns)
        ok = {k: True for k in variants}
        for t in single_txns[:40 if a.quick else 150] + [txns_from(b.iloc[:200]) for b in batches[:2]]:
            want = shipped_score(t, True)
            for k, f in variants.items():
                if f(t, True) != want:
                    ok[k] = False
        for k, v in ok.items():
            eq[f"api_score_with_reasons_{k}"] = v

        original_score = api.score
        api.score = legacy_score  # "shipped" timings use the predict.score that shipped
        try:
            hundred = txns_from(batches[0].iloc[:100])
            for label, t, r in (("1_row", single_txns[3], reps * 2), ("100_rows", hundred, reps),
                                ("1000_rows", batch_txns[0], max(reps // 3, 8))):
                tm[f"api_score_{label}"] = paired(
                    {"shipped": lambda t=t: api._score(t, False),
                     **{k: (lambda t=t, f=f: as_models(f(t, False))) for k, f in variants.items()}}, r)
            t = single_txns[3]
            tm["api_score_1_row_with_reasons"] = paired(
                {"shipped": lambda: api._score(t, True),
                 "minimal_patch": lambda: as_models(variants["minimal_patch"](t, True)),
                 "all_three": lambda: as_models(variants["all_three"](t, True))}, max(reps // 2, 10))
            tm["explain_1_row"] = paired(
                {"shipped": lambda: explain_rows(bundle, one),
                 "prototype": lambda: fp.reasons_from(explainer.shap_values(bundle["model"], matrix(bundle, one)),
                                                      matrix(bundle, one))}, max(reps // 2, 10))
        finally:
            api.score = original_score

    # ------------------------------------------------------------------ api._log
    if "log" in a.sections:
        print("api._log ...")
        os.environ["FRAUD_LOG_REQUESTS"] = "1"
        tmp = Path(tempfile.mkdtemp(prefix="a14-log-")) / "requests.jsonl"
        original_path = api.requests_log_path
        api.requests_log_path = lambda: tmp
        try:
            ok = True
            for t in (batch_txns[0], single_txns[0], single_txns[1]):
                tmp.unlink(missing_ok=True)
                scored, X = fp.score_request(t, False, bundle, ens)
                api._log(X, scored)
                written = tmp.read_text().splitlines(keepends=True)
                stamp = json.loads(written[0])["time"]
                ok = ok and written == fp.log_lines(X, scored, stamp, None)
            eq["api_log_lines"] = ok
            scored1000, X1000m = fp.score_request(batch_txns[0], False, bundle, ens)
            scored1, X1m = fp.score_request(single_txns[0], False, bundle, ens)

            def write_fast(X, scored):
                lines = fp.log_lines(X, scored, "2026-01-01T00:00:00+00:00", None)
                with tmp.open("a") as f:
                    f.writelines(lines)

            tm["api_log_1_row"] = paired({"shipped": lambda: api._log(X1m, scored1),
                                          "prototype": lambda: write_fast(X1m, scored1)}, reps * 2)
            tm["api_log_1000_rows"] = paired({"shipped": lambda: api._log(X1000m, scored1000),
                                              "prototype": lambda: write_fast(X1000m, scored1000)}, max(reps // 3, 8))
            res["log_bytes_per_row"] = round(tmp.stat().st_size / max(sum(1 for _ in tmp.open()), 1), 1)
        finally:
            api.requests_log_path = original_path
            os.environ["FRAUD_LOG_REQUESTS"] = "0"
            tmp.unlink(missing_ok=True)

    res["all_equal"] = all(v for v in eq.values() if isinstance(v, bool))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("\nequality:")
    for k, v in eq.items():
        print(f"  {k}: {v}")
    print("\ntiming (median ms; speed-up vs shipped):")
    for k, v in tm.items():
        print(f"  {k}: " + "; ".join(f"{name} {d['median_ms']:.3f}" + (f" (x{d.get('speedup_vs_shipped')})"
                                                                     if name != "shipped" else "")
                                     for name, d in v.items()))
    print("\nall equal:", res["all_equal"], "- wrote", OUT.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
