"""Generated-document wording after the sprint's cross-audit check (26 December 2026), each pinned here and failing on
the text the generators wrote before:

- reports/ood.md said "Ensemble disagreement is the stronger evasion signal here" from a ROC-AUC of combined-attack
  frauds against legitimate traffic. The independent audit found that the disagreement mostly reflects the score and
  adds little beyond it (AUD-11, evidence E10, made on that same comparison), so the report now says which signal
  separates the two groups better and gives the audit's verdict, as reports/uncertainty.md does
  (`uncertainty.SPREAD_VERDICT`). The other branch used to print "The ood score". The closing sentence said the two
  signals "measure different things", right after the verdict that the disagreement mostly reflects the score; it now
  says what each is designed to ask.
- The README/REPORT summary's Uncertainty bullet gave the disagreement ratio, the headline AUD-11 invalidates, with
  no verdict; it now carries the verdict in a few words (`report.SPREAD_SCOPE`).
- The Calibration bullet said the review band "sends 0.30% of traffic to a human". That is the band alone; the deployed
  decision also sends every row the OOD detector flags to review. The bullet now gives the detector's share of the
  test split (ood.json) and the bound the two shares put on the deployed decision's review share (at most their sum),
  and quotes the share measured for the published model, 1.17% of the synthetic test split (AUD-09;
  `docs/operational_realism_audit.md` section 6.1), with that scope (`report.REVIEW_SCOPE`): no artifact holds the
  deployed share, and another run has another model, band and detector. Without ood.json (the detector not attached)
  the band is all the deployed decision reviews, and the bullet says only that.

The golden copies (experiments/results/a11-architecture/golden/) carry the new text: reports/ood.md's paragraph is
the one the new `ood.write_report` writes from the golden ood.json (checked below), and REPORT.md and
README_summary.md were rebuilt with .claude/sprint/rebuild_golden.py, which changed only these lines.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection import config, ood, report, uncertainty

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "experiments" / "results" / "a11-architecture" / "golden"
DOCS = REPO / "docs"
# the verdict every disagreement sentence shares with uncertainty.SPREAD_VERDICT
VERDICT = "adds little beyond the score itself, so spread is not established as an attack signal (audit AUD-11"
OLD_OOD = "is the stronger evasion signal here"
OLD_OOD_CLOSING = "They measure different things"
OOD_CLOSING = (" By design the two signals ask different things: the ensemble whether the training data pins down the "
               "answer, the detector whether the input is the kind of thing the training data contains at all.")
# the Calibration bullet on the frozen artifact set: band 137 and detector 398 of the 45,000 test rows
CAL_FROZEN = ("sends 0.30% of traffic to a human on its own; the deployed decision also sends every "
              "out-of-distribution row to review (0.88% of the test split), so at most 1.19% goes to a human")
OLD_REVIEW_SCOPE = "for the shipped model, sends 1.17% of the test split there"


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


def _summary(label: str) -> str:
    return next(s for s in report.executive_summary() if s.startswith(f"**{label}.**"))


def _finding(fid: str) -> dict:
    return next(f for f in json.loads((DOCS / "audit_findings.json").read_text())["findings"] if f["id"] == fid)


def _aud11() -> dict:
    return _finding("AUD-11")


# ------------------------------------------------------------------------------------- OOD report (AUD-11)
def _ood_report(tmp_path, attack_auc: dict) -> str:
    d = json.loads((GOLDEN / "models" / "ood.json").read_text())
    summary = {k: d[k] for k in ("model", "n_estimators", "flag_rate", "cutoff")}
    path = tmp_path / "ood.md"
    ood.write_report(summary, pd.DataFrame(d["rates"]), attack_auc, pd.DataFrame(d["policy"]),
                     pd.DataFrame(d["quality"]), path=path)
    return path.read_text()


@pytest.mark.parametrize(("attack_auc", "sentence"), [
    ({"ood_score": 0.82, "ensemble_std": 0.99},
     "Ensemble disagreement separates the two groups better than the OOD score here. "),
    ({"ood_score": 0.90, "ensemble_std": 0.70},
     "The OOD score separates the two groups better than ensemble disagreement here. "),
])
def test_ood_report_says_which_signal_separates_better_and_gives_the_audits_verdict(tmp_path, attack_auc, sentence):
    """The AUCs compare combined-attack frauds with legitimate traffic, the comparison AUD-11's evidence E10 made: the
    report states which signal separates the two groups better and the audit's verdict on spread, and calls neither an
    evasion signal."""
    finding = _aud11()
    assert finding["title"] == "Ensemble disagreement is a proxy for the score, not an evasion detector"
    assert "adds little information beyond the score itself" in finding["impact"]
    assert "separating combined-attack frauds from legit traffic" in finding["evidence"]
    text = _ood_report(tmp_path, attack_auc)
    assert "ROC-AUC for separating combined-attack frauds from legitimate test traffic:" in text
    assert sentence + ood.SPREAD_NOTE + OOD_CLOSING + "\n" in text
    assert OLD_OOD not in text and "evasion signal" not in text and OLD_OOD_CLOSING not in text


def test_ood_report_without_an_ensemble_draws_no_comparison(tmp_path):
    text = _ood_report(tmp_path, {"ood_score": 0.82})
    assert "- ood score: 0.820" in text
    assert "separates the two groups" not in text and ood.SPREAD_NOTE not in text and OOD_CLOSING not in text


def test_disagreement_verdicts_agree_across_the_generators():
    """The OOD report, the summary bullet and reports/uncertainty.md give one verdict, in the same words."""
    for verdict in (ood.SPREAD_NOTE, report.SPREAD_SCOPE, uncertainty.SPREAD_VERDICT):
        assert VERDICT in verdict, verdict
    assert ood.SPREAD_NOTE.endswith("(audit AUD-11, on the project's synthetic data).")
    assert "mostly reflects the score" in report.SPREAD_SCOPE and "mostly reflects the score" in ood.SPREAD_NOTE


# ------------------------------------------------------------------------------------- summary bullets
def test_uncertainty_summary_gives_the_audits_verdict_with_the_ratio(frozen):
    unc = json.loads((frozen / "models" / "uncertainty.json").read_text())
    d = {r["group"]: r for r in unc["disagreement"]}
    ratio = d["combined"]["mean_std"] / max(d["legit"]["mean_std"], 1e-9)
    line = _summary("Uncertainty")
    assert line == (f"**Uncertainty.** A {unc['k']}-member bootstrap ensemble disagrees {ratio:.0f}x more on "
                    f"combined-attack frauds than on legitimate traffic (PR-AUC {unc['ensemble_pr_auc']:.3f} as an "
                    f"ensemble); {report.SPREAD_SCOPE}.")


def test_calibration_summary_bounds_the_deployed_review_share_from_the_artifacts(frozen):
    """The band's share (calibration.json) and the detector's (ood.json) are both shares of the test split, and the
    deployed decision reviews the rows of either, so at most their sum. The share measured for the published model is
    AUD-09's, which the operational audit's section 6.1 reproduces; both sources are checked for the figure the bullet
    quotes, and the frozen artifacts, which are that model's, give a bound above it."""
    aud09 = flat((DOCS / "critical_issues.md").read_text())
    assert "Its review load is 1.17% of traffic: 0.30% from the band and 0.88% from the OOD detector" in aud09
    assert "Review share 1.17% of traffic (526 rows)" in _finding("AUD-09")["evidence"]
    ops = (DOCS / "operational_realism_audit.md").read_text()
    section = ops.split("### 6.1 Where the frauds and the fraud money go", 1)[1].split("### 6.2", 1)[0]
    row = next(ln for ln in section.splitlines() if ln.startswith("| deployed, project test split (58 frauds) |"))
    assert row.rstrip().endswith("| 1.17% |")
    cal = json.loads((frozen / "models" / "calibration.json").read_text())
    o = json.loads((frozen / "models" / "ood.json").read_text())
    n = sum(q["n"] for q in o["quality"])  # the test split: its in- and out-of-distribution rows
    band, flagged = round(cal["review_rate"] * n), round(o["test_flag_rate"] * n)
    assert n == 45_000 and (band, flagged) == (137, 398)
    assert max(band, flagged) <= 526 <= band + flagged  # AUD-09's reviewed rows: a union of the two sets of rows
    line = _summary("Calibration")
    assert line == (f"**Calibration.** ECE {cal['ece_raw']:.4f} -> {cal['ece_cal']:.4f}; a review band of "
                    f"[{cal['review_band'][0]:.3f}, {cal['review_band'][1]:.3f}) {CAL_FROZEN} "
                    f"({report.REVIEW_SCOPE}).")
    assert report.REVIEW_SCOPE == ("1.17% for the published model on the synthetic test split: audit AUD-09; "
                                   "`docs/operational_realism_audit.md`, section 6.1")
    assert OLD_REVIEW_SCOPE not in line


def test_calibration_summary_follows_another_runs_artifacts(frozen):
    """On another run (a PaySim run, or one where xgboost loads, REP-01) the band, the detector and so the bound are
    that run's; 1.17% is quoted only as the published model's."""
    paths = {name: frozen / "models" / f"{name}.json" for name in ("calibration", "ood")}
    cal, o = (json.loads(p.read_text()) for p in paths.values())
    paths["calibration"].write_text(json.dumps({**cal, "review_rate": 0.0045}))
    paths["ood"].write_text(json.dumps({**o, "test_flag_rate": 0.013}))
    line = _summary("Calibration")
    assert ("sends 0.45% of traffic to a human on its own; the deployed decision also sends every out-of-distribution "
            "row to review (1.30% of the test split), so at most 1.75% goes to a human (1.17% for the published model "
            "on the synthetic test split: audit AUD-09;") in line
    assert _summary("Novelty").startswith("**Novelty.** The OOD detector flags 1.30% of test traffic for review;")


def test_calibration_summary_without_the_detector_gives_the_band_alone(frozen):
    """ood.json is written by the step that attaches the detector; without it the band is all the deployed decision
    reviews, and the summary names the step that was not run."""
    (frozen / "models" / "ood.json").unlink()
    summary = report.executive_summary()
    line = next(s for s in summary if s.startswith("**Calibration.**"))
    assert line.endswith(") sends 0.30% of traffic to a human.")
    assert "out-of-distribution" not in line and report.REVIEW_SCOPE not in line
    assert summary[-1].startswith("_Not run:") and "`make ood`" in summary[-1]


# ------------------------------------------------------------------------------------- golden copies
@pytest.mark.parametrize("name", ["reports/ood.md", "REPORT.md"])
def test_golden_copies_carry_the_ood_verdict(name, tmp_path):
    """The golden paragraph is the one `ood.write_report` writes from the golden ood.json's AUCs."""
    d = json.loads((GOLDEN / "models" / "ood.json").read_text())
    written = next(ln for ln in _ood_report(tmp_path, d["attack_auc"]).splitlines() if "separates the two groups" in ln)
    assert written == ("Ensemble disagreement separates the two groups better than the OOD score here. "
                       + ood.SPREAD_NOTE + OOD_CLOSING)
    text = (GOLDEN / name).read_text()
    assert written + "\n" in text
    assert OLD_OOD not in text and OLD_OOD_CLOSING not in text


@pytest.mark.parametrize("name", ["README_summary.md", "REPORT.md"])
def test_golden_copies_carry_the_summary_scopes(name):
    text = (GOLDEN / name).read_text()
    assert f"(PR-AUC 0.889 as an ensemble); {report.SPREAD_SCOPE}." in text
    assert f"{CAL_FROZEN} ({report.REVIEW_SCOPE})." in text
    assert "sends 0.30% of traffic to a human." not in text and OLD_REVIEW_SCOPE not in text
