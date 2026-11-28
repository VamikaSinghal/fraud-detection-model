"""Check that the in-memory harness reproduces the shipped pipeline before using it on other variants.

    PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
    $PY scripts/sprint/a02-data-realism/repro_check.py

1. synth.generate default output: sha256 of the CSV bytes against the pre-change baseline hash.
2. In-memory splits equal data/processed/{train,val,test}.parquet (if present).
3. HGB with tuned params, threshold tuned on validation: test PR-AUC and recall against models/test_metrics.json.
"""

import hashlib
import io
import time

import common as C
import pandas as pd

BASELINE_SHA256 = "ccd154d720c0020e31ea15027f707cb1a696ae60da4a7d6f1c07cc709c98636d"  # before this branch's edits


def main():
    t0 = time.time()
    out = {}
    buf = io.StringIO()
    C.synth.generate(C.ROWS, C.FRAUD_RATE).to_csv(buf, index=False)
    sha = hashlib.sha256(buf.getvalue().encode()).hexdigest()
    out["default_csv_sha256"] = sha
    out["default_csv_byte_identical_to_baseline"] = sha == BASELINE_SHA256
    full, tr, va, te = C.splits("default", 42)
    proc = C.ROOT / "data" / "processed"
    if (proc / "test.parquet").exists():
        for name, part in (("train", tr), ("val", va), ("test", te)):
            ref = pd.read_parquet(proc / f"{name}.parquet")
            mine = part.reset_index(drop=True)
            same_shape = ref.shape == mine.shape
            eq = same_shape and all((ref[c].astype(str).to_numpy() == mine[c].astype(str).to_numpy()).all()
                                    for c in ref.columns)
            out[f"{name}_matches_processed_parquet"] = bool(eq)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = C.matrices(tr, va, te)
    m, _, _, _ = C.fit_eval(C.hgb(42), Xtr, ytr, Xva, yva, Xte, yte)
    out["hgb_seed42"] = m
    shipped = C.ROOT / "models" / "test_metrics.json"
    if shipped.exists():
        import json
        s = json.loads(shipped.read_text())["hist_gradient_boosting"]
        out["shipped"] = {k: s[k] for k in ("pr_auc", "recall", "precision", "threshold")}
        out["reproduces_shipped_pr_auc"] = round(m["pr_auc"], 4) == s["pr_auc"]
    out["seconds"] = round(time.time() - t0, 1)
    print(out)
    C.save("repro_check.json", out)


if __name__ == "__main__":
    main()
