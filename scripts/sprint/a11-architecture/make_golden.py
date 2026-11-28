"""Freeze the document generators' output on a fixed artifact set, so a refactor can prove the text did not change.

Copies the JSON artifacts (this worktree's models/*.json plus release, feedback, poison and bench from the sprint
worktree, which the baseline snapshot lacks) and the reports REPORT.md embeds into
experiments/results/a11-architecture/golden/{models,reports}/, then writes what the CURRENT code generates from them:
MODEL_CARD.md, THREAT_MODEL.md, REPORT.md and the README summary block. The date line is normalised to 2000-01-01
and the provenance stamp is forced to the synthetic one (the fixture is synthetic data), so the files do not depend on
the day or on whether a Kaggle file sits in data/raw.

Run once, before the refactor, from the repository root:
    $PY scripts/sprint/a11-architecture/make_golden.py            # refuses to overwrite an existing golden set
tests/test_sprint_architecture.py then rebuilds the documents from golden/{models,reports} and compares. After an
intended wording change: `make_golden.py --text-only` (same artifacts, new texts), and review the diff.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

from fraud_detection import config, model_card, report, threat_model

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = ROOT / "experiments" / "results" / "a11-architecture" / "golden"
SPRINT_MODELS = Path("/Users/vamikasinghal/new_project/.claude/worktrees/sprint/models")
EXTRA = ("release.json", "feedback.json", "poison.json", "bench.json")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
DOCS = ("MODEL_CARD.md", "THREAT_MODEL.md", "REPORT.md", "README_summary.md")


def normalise(text: str) -> str:
    return DATE.sub("2000-01-01", text)


def build_all() -> dict[str, str]:
    """The four documents from whatever config currently points at (callers point it at the fixture)."""
    return {"MODEL_CARD.md": normalise(model_card.build()),
            "THREAT_MODEL.md": normalise(threat_model.build()),
            "REPORT.md": normalise(report.build()),
            "README_summary.md": normalise("\n".join(report.executive_summary()))}


def point_config_at(fixture: Path, monkey=None):
    """Point config at a fixture folder (models/ and reports/ inside it). Returns the previous values."""
    names = ("MODELS_DIR", "ROOT", "RAW_CSV")
    old = {n: getattr(config, n) for n in names}
    new = {"MODELS_DIR": fixture / "models", "ROOT": fixture, "RAW_CSV": fixture / "no-kaggle-file.csv"}
    for n, v in new.items():
        if monkey is not None:
            monkey.setattr(config, n, v)
        else:
            setattr(config, n, v)
    return old


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true", help="overwrite an existing golden set (fixture and text)")
    p.add_argument("--text-only", action="store_true",
                   help="keep the frozen artifacts, regenerate only the four texts (after an intended wording change)")
    a = p.parse_args()
    if a.text_only:
        if not GOLDEN.exists():
            sys.exit(f"{GOLDEN} does not exist; run without --text-only first")
    elif GOLDEN.exists() and not a.force:
        sys.exit(f"{GOLDEN} exists; the golden set is meant to be made once, before the refactor")
    else:
        if GOLDEN.exists():
            shutil.rmtree(GOLDEN)
        (GOLDEN / "models").mkdir(parents=True)
        (GOLDEN / "reports").mkdir()
        for src in sorted((ROOT / "models").glob("*.json")):
            shutil.copy(src, GOLDEN / "models" / src.name)
        for name in EXTRA:
            if not (GOLDEN / "models" / name).exists():
                shutil.copy(SPRINT_MODELS / name, GOLDEN / "models" / name)
        for name in report.ORDER:
            src = ROOT / "reports" / f"{name}.md"
            if src.exists():
                shutil.copy(src, GOLDEN / "reports" / src.name)
    old = point_config_at(GOLDEN)
    try:
        docs = build_all()
    finally:
        for n, v in old.items():
            setattr(config, n, v)
    for name, text in docs.items():
        (GOLDEN / name).write_text(text)
        print(f"wrote {name}: {len(text):,} characters")


if __name__ == "__main__":
    main()
