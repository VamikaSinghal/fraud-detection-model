"""Two follow-ups to the sprint's cross-audit fixes (26 December 2026), each failing on the code before them:

- MODEL_CARD.md ended its ensemble bullet with "so disagreement doubles as an evasion signal", the conclusion the
  independent audit invalidated (AUD-11: the disagreement mostly reflects the score and adds little beyond it). The
  bullet now carries the audit's verdict in the words the README summary uses (`report.SPREAD_SCOPE`). Its review-band
  bullet gave the band's share as the share of traffic sent to a human; the deployed decision also reviews every row the
  OOD detector flags, so the bullet now says it is the band alone and gives the bound the two shares put on the deployed
  decision's review share, as the summary's Calibration bullet does.
- `lineage --strict` reported README.md stale after a rerun that left its summary block unchanged: lineage dates every
  document by its file time against the newest report, and `report.sync_readme` wrote the file only when the block
  changed, so a second identical `make reproduce` failed the check. `sync_readme` now refreshes the file time when the
  block is already current.
"""

import json
import os
import shutil
from pathlib import Path

import pytest

from fraud_detection import config, model_card, report

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "experiments" / "results" / "a11-architecture" / "golden"
OLD_SPREAD = "so disagreement doubles as an evasion signal"


def flat(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """The frozen artifact set of the golden tests (tests/test_sprint_architecture.py), with config pointed at it."""
    shutil.copytree(GOLDEN / "models", tmp_path / "models")
    shutil.copytree(GOLDEN / "reports", tmp_path / "reports")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "RAW_CSV", tmp_path / "no-kaggle-file.csv")
    return tmp_path


def _bullet(card: str, start: str) -> str:
    return next(ln for ln in card.splitlines() if ln.startswith(start))


# ------------------------------------------------------------------------------------- model card (AUD-11, AUD-09)
def test_model_card_gives_the_audits_verdict_on_disagreement(frozen):
    card = model_card.build()
    line = _bullet(card, "- Bootstrap ensemble (")
    assert line.endswith(f"with std > 0.1); {report.SPREAD_SCOPE}.")
    assert OLD_SPREAD not in card and "evasion signal" not in line


def test_model_card_bounds_the_deployed_review_share(frozen):
    """Band 137 and detector 398 of the 45,000 frozen test rows: 0.30% and 0.88%, at most 1.19% together."""
    line = _bullet(model_card.build(), "- Review band [")
    assert line.endswith("of traffic to a human instead of deciding automatically. That is the band alone: the "
                         "deployed decision also sends every row the OOD detector flags to review (0.88% of the test "
                         f"split), so at most 1.19% goes to a human ({report.REVIEW_SCOPE}).")


def test_model_card_without_the_detector_gives_the_band_alone(frozen):
    (frozen / "models" / "ood.json").unlink()
    line = _bullet(model_card.build(), "- Review band [")
    assert line.endswith("sends 0.30% of traffic to a human instead of deciding automatically.")
    assert "band alone" not in line and report.REVIEW_SCOPE not in line


def test_golden_model_card_carries_both_changes():
    card = (GOLDEN / "MODEL_CARD.md").read_text()
    assert OLD_SPREAD not in card
    assert f"with std > 0.1); {report.SPREAD_SCOPE}." in card
    assert "That is the band alone: the deployed decision also sends every row the OOD detector flags" in card


# ------------------------------------------------------------------------------------- README file time (lineage)
def _readme(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(report, "executive_summary", lambda: ["**Test.** One line."])
    monkeypatch.setattr(config, "data_source", lambda: "test data")
    a, b = report.MARKERS
    path = tmp_path / "README.md"
    path.write_text(f"# Title\n\n{a}\nold block\n{b}\n\nHand-written text.\n")
    return path


def test_sync_readme_writes_a_changed_block(tmp_path, monkeypatch):
    path = _readme(tmp_path, monkeypatch)
    assert report.sync_readme(path) is True
    text = path.read_text()
    assert "- **Test.** One line." in text and "old block" not in text and text.endswith("Hand-written text.\n")


def test_sync_readme_refreshes_the_file_time_of_a_current_block(tmp_path, monkeypatch):
    """The second sync changes nothing in the file but leaves it dated now, so lineage reads it as fresh."""
    path = _readme(tmp_path, monkeypatch)
    report.sync_readme(path)
    text = path.read_text()
    old = 1_000_000_000  # 2001: older than any report a run writes
    os.utime(path, (old, old))
    assert report.sync_readme(path) is False
    assert path.read_text() == text
    assert path.stat().st_mtime > old + 1e8


def test_sync_readme_leaves_a_readme_without_markers_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "executive_summary", lambda: ["**Test.** One line."])
    path = tmp_path / "README.md"
    path.write_text("# Title\n\nNo markers here.\n")
    old = 1_000_000_000
    os.utime(path, (old, old))
    assert report.sync_readme(path) is False
    assert path.stat().st_mtime == old


def test_lineage_reads_a_resynced_readme_as_fresh(tmp_path, monkeypatch):
    """The false alarm itself: a report newer than README.md makes lineage call the summary stale until the next
    sync, which now dates the README after it."""
    from fraud_detection import lineage
    path = _readme(tmp_path, monkeypatch)
    report.sync_readme(path)
    old = 1_000_000_000
    os.utime(path, (old, old))
    reports = tmp_path / "reports"
    reports.mkdir()
    newest = reports / "newest.md"
    newest.write_text("x")
    assert path.stat().st_mtime < newest.stat().st_mtime  # before the sync: stale by lineage's rule
    report.sync_readme(path)
    assert path.stat().st_mtime >= newest.stat().st_mtime
    assert json.dumps(lineage.DOCS["readme summary"].name) == '"README.md"'
